use anyhow::{Context, Result, bail};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use rustc_hash::FxHashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;

const CHAR_BITS: u32 = 16;
const CHAR_MASK: u128 = (1 << CHAR_BITS) - 1;
const MAX_N: usize = 6;
const SENTENCE_END: char = '$';

#[derive(Debug, Parser)]
#[command(about = "Build a Rime octagram .gram from Traditional Chinese character 2-6 grams")]
struct Args {
    #[arg(long)]
    corpus: PathBuf,

    #[arg(long, default_value = "work/rime-gram")]
    work_dir: PathBuf,

    #[arg(long, default_value = "out")]
    output_dir: PathBuf,

    #[arg(long, default_value = "zh-hant-quick-2-6")]
    language: String,

    #[arg(long, default_value_t = 750)]
    min_count_2: u64,

    #[arg(long, default_value_t = 500)]
    min_count_3: u64,

    #[arg(long, default_value_t = 200)]
    min_count_4: u64,

    #[arg(long, default_value_t = 100)]
    min_count_5: u64,

    #[arg(long, default_value_t = 50)]
    min_count_6: u64,

    /// Worker count. Zero chooses min(logical CPUs, 8).
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Flush each worker after this many unique keys.
    #[arg(long, default_value_t = 1_000_000)]
    map_keys: usize,

    /// Power-of-two external aggregation partitions.
    #[arg(long, default_value_t = 512)]
    shards: usize,

    /// Path to librime-octagram's build_grammar executable. Required unless --skip-build is used.
    #[arg(long)]
    build_grammar: Option<PathBuf>,

    /// Discard this builder's binary partitions and checkpoints first.
    #[arg(long)]
    restart: bool,

    #[arg(long)]
    skip_build: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    validate_args(&args)?;
    fs::create_dir_all(&args.work_dir)?;
    fs::create_dir_all(&args.output_dir)?;
    let partitions_dir = args.work_dir.join("partitions");
    let results_dir = args.work_dir.join("shard-results");
    if args.restart {
        for path in [&partitions_dir, &results_dir] {
            if path.exists() {
                println!("[restart] removing {}", path.display());
                fs::remove_dir_all(path)?;
            }
        }
    }
    fs::create_dir_all(&partitions_dir)?;
    fs::create_dir_all(&results_dir)?;

    let file_size = args.corpus.metadata()?.len();
    let workers = chosen_threads(args.threads);
    println!(
        "[count] corpus={} ({:.2} GiB), workers={}, map_keys/worker={}, shards={}",
        args.corpus.display(),
        file_size as f64 / 1024_f64.powi(3),
        workers,
        args.map_keys,
        args.shards
    );
    count_parallel(
        &args.corpus,
        &partitions_dir,
        file_size,
        workers,
        args.map_keys,
        args.shards,
    )?;

    aggregate_shards(
        &partitions_dir,
        &results_dir,
        workers,
        args.shards,
        args.min_count_2,
        args.min_count_3,
        args.min_count_4,
        args.min_count_5,
        args.min_count_6,
    )?;

    let tsv = args
        .output_dir
        .join(format!("{}.2_6gram.tsv", args.language));
    concatenate_results(&results_dir, args.shards, &tsv)?;
    if !args.skip_build {
        build_gram(
            args.build_grammar.as_ref().expect("validated above"),
            &args.output_dir,
            &args.language,
            &tsv,
        )?;
    }
    Ok(())
}

fn validate_args(args: &Args) -> Result<()> {
    if !args.corpus.is_file() {
        bail!("corpus not found: {}", args.corpus.display());
    }
    if args.map_keys == 0
        || args.min_count_2 == 0
        || args.min_count_3 == 0
        || args.min_count_4 == 0
        || args.min_count_5 == 0
        || args.min_count_6 == 0
    {
        bail!("map and frequency thresholds must be positive");
    }
    if !args.shards.is_power_of_two() || !(16..=4096).contains(&args.shards) {
        bail!("--shards must be a power of two between 16 and 4096");
    }
    if args.language.trim().is_empty()
        || args
            .language
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '/' | '\\'))
    {
        bail!("language must be a non-empty safe file name");
    }
    if !args.skip_build {
        let Some(executable) = args.build_grammar.as_ref() else {
            bail!("--build-grammar is required unless --skip-build is used");
        };
        if !executable.is_file() {
            bail!("build_grammar not found: {}", executable.display());
        }
    }
    Ok(())
}

fn chosen_threads(requested: usize) -> usize {
    if requested == 0 {
        thread::available_parallelism()
            .map_or(4, usize::from)
            .min(8)
    } else {
        requested
    }
}

fn progress_bar(total: u64, description: &'static str) -> Result<ProgressBar> {
    let progress = ProgressBar::new(total);
    progress.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {bytes}/{total_bytes} {bytes_per_sec} ETA {eta_precise}",
        )?
        .progress_chars("=>-"),
    );
    progress.set_message(description);
    progress.enable_steady_tick(std::time::Duration::from_millis(250));
    Ok(progress)
}

fn count_parallel(
    corpus: &Path,
    partitions_dir: &Path,
    file_size: u64,
    workers: usize,
    map_keys: usize,
    shards: usize,
) -> Result<()> {
    let progress = Arc::new(progress_bar(file_size, "count")?);
    let mut handles = Vec::with_capacity(workers);
    for worker in 0..workers {
        let start = file_size * worker as u64 / workers as u64;
        let end = file_size * (worker + 1) as u64 / workers as u64;
        let corpus = corpus.to_owned();
        let partitions_dir = partitions_dir.to_owned();
        let progress = Arc::clone(&progress);
        handles.push(thread::spawn(move || {
            run_count_worker(
                worker,
                &corpus,
                &partitions_dir,
                start,
                end,
                map_keys,
                shards,
                &progress,
            )
        }));
    }
    for handle in handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("count worker panicked"))??;
    }
    progress.finish_with_message("character n-gram partitioning complete");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_count_worker(
    worker: usize,
    corpus: &Path,
    partitions_dir: &Path,
    requested_start: u64,
    end: u64,
    map_keys: usize,
    shards: usize,
    progress: &ProgressBar,
) -> Result<()> {
    let done = partitions_dir.join(format!("worker-{worker:03}.done"));
    if done.exists() {
        progress.inc(end.saturating_sub(requested_start));
        return Ok(());
    }
    remove_worker_partitions(partitions_dir, worker)?;

    let mut file = File::open(corpus)?;
    let actual_start = seek_to_line_start(&mut file, requested_start)?;
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut position = actual_start;
    let mut line = Vec::with_capacity(512);
    let mut counts: FxHashMap<u128, u64> = FxHashMap::default();
    let mut writers = ShardWriters::new(partitions_dir, worker, shards);

    while position < end {
        line.clear();
        let read = reader.read_until(b'\n', &mut line)?;
        if read == 0 {
            break;
        }
        position += read as u64;
        progress.inc(read as u64);
        let text = std::str::from_utf8(&line)
            .with_context(|| format!("invalid UTF-8 near byte {}", position - read as u64))?;
        count_text(text, &mut counts);
        if counts.len() >= map_keys {
            writers.write_counts(&mut counts)?;
        }
    }
    if !counts.is_empty() {
        writers.write_counts(&mut counts)?;
    }
    writers.finish()?;
    fs::write(&done, format!("start={actual_start}\nend={position}\n"))?;
    Ok(())
}

struct ShardWriters {
    directory: PathBuf,
    worker: usize,
    writers: Vec<Option<BufWriter<File>>>,
}

impl ShardWriters {
    fn new(directory: &Path, worker: usize, shards: usize) -> Self {
        Self {
            directory: directory.to_owned(),
            worker,
            writers: (0..shards).map(|_| None).collect(),
        }
    }

    fn write_counts(&mut self, counts: &mut FxHashMap<u128, u64>) -> Result<()> {
        for (key, frequency) in counts.drain() {
            let shard = shard_for(key, self.writers.len());
            if self.writers[shard].is_none() {
                let path = worker_shard_path(&self.directory, self.worker, shard, true);
                let file = OpenOptions::new().create(true).append(true).open(path)?;
                self.writers[shard] = Some(BufWriter::with_capacity(128 * 1024, file));
            }
            let output = self.writers[shard].as_mut().expect("writer initialized");
            output.write_all(&key.to_le_bytes())?;
            output.write_all(&frequency.to_le_bytes())?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        for shard in 0..self.writers.len() {
            if let Some(mut output) = self.writers[shard].take() {
                output.flush()?;
                drop(output);
                let partial = worker_shard_path(&self.directory, self.worker, shard, true);
                let final_path = worker_shard_path(&self.directory, self.worker, shard, false);
                fs::rename(partial, final_path)?;
            }
        }
        Ok(())
    }
}

fn worker_shard_path(directory: &Path, worker: usize, shard: usize, partial: bool) -> PathBuf {
    let suffix = if partial { ".bin.partial" } else { ".bin" };
    directory.join(format!("worker-{worker:03}-shard-{shard:04}{suffix}"))
}

fn remove_worker_partitions(directory: &Path, worker: usize) -> Result<()> {
    let prefix = format!("worker-{worker:03}-shard-");
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with(&prefix))
        {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

fn seek_to_line_start(file: &mut File, requested: u64) -> Result<u64> {
    if requested == 0 {
        file.seek(SeekFrom::Start(0))?;
        return Ok(0);
    }
    file.seek(SeekFrom::Start(requested - 1))?;
    let mut previous = [0_u8; 1];
    file.read_exact(&mut previous)?;
    if previous[0] == b'\n' {
        file.seek(SeekFrom::Start(requested))?;
        return Ok(requested);
    }
    file.seek(SeekFrom::Start(requested))?;
    let mut reader = BufReader::new(file);
    let mut discarded = Vec::new();
    reader.read_until(b'\n', &mut discarded)?;
    let aligned = requested + discarded.len() as u64;
    reader.into_inner().seek(SeekFrom::Start(aligned))?;
    Ok(aligned)
}

fn count_text(text: &str, counts: &mut FxHashMap<u128, u64>) {
    let mut window = [0_u16; MAX_N];
    let mut length = 0_usize;
    for current in text.chars() {
        if let Some(encoded) = encode_character(current) {
            if length < MAX_N {
                window[length] = encoded;
                length += 1;
            } else {
                window.copy_within(1..MAX_N, 0);
                window[MAX_N - 1] = encoded;
            }
            for size in 2..=length.min(MAX_N) {
                increment(counts, encode_ids(&window[length - size..length]));
            }
        } else {
            finish_han_run(counts, &window[..length]);
            window.fill(0);
            length = 0;
        }
    }
    finish_han_run(counts, &window[..length]);
}

fn finish_han_run(counts: &mut FxHashMap<u128, u64>, window: &[u16]) {
    let end = encode_character(SENTENCE_END).expect("sentence-end encoding");
    for size in 2..=(window.len() + 1).min(MAX_N) {
        let mut ids = [0_u16; MAX_N];
        ids[..size - 1].copy_from_slice(&window[window.len() - (size - 1)..]);
        ids[size - 1] = end;
        increment(counts, encode_ids(&ids[..size]));
    }
}

#[inline]
fn increment(counts: &mut FxHashMap<u128, u64>, key: u128) {
    *counts.entry(key).or_insert(0) += 1;
}

#[inline]
fn encode_character(c: char) -> Option<u16> {
    let codepoint = c as u32;
    match codepoint {
        0x24 => Some(1),
        0x3400..=0x4dbf => Some((codepoint - 0x3400 + 2) as u16),
        0x4e00..=0x9fff => Some((codepoint - 0x4e00 + 6_594) as u16),
        0xf900..=0xfaff => Some((codepoint - 0xf900 + 27_586) as u16),
        _ => None,
    }
}

#[inline]
fn decode_character(value: u16) -> Option<char> {
    let codepoint = match value {
        1 => 0x24,
        2..=6_593 => value as u32 - 2 + 0x3400,
        6_594..=27_585 => value as u32 - 6_594 + 0x4e00,
        27_586..=28_097 => value as u32 - 27_586 + 0xf900,
        _ => return None,
    };
    char::from_u32(codepoint)
}

#[inline]
fn encode_ids(ids: &[u16]) -> u128 {
    ids.iter().enumerate().fold(0_u128, |key, (index, value)| {
        key | ((*value as u128) << (index as u32 * CHAR_BITS))
    })
}

#[inline]
fn shard_for(key: u128, shards: usize) -> usize {
    let folded = key as u64 ^ (key >> 64) as u64;
    let mut value = folded.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((value ^ (value >> 31)) as usize) & (shards - 1)
}

fn decode_key(key: u128) -> Result<String> {
    let mut result = String::with_capacity(MAX_N * 3);
    for index in 0..MAX_N {
        let value = ((key >> (index as u32 * CHAR_BITS)) & CHAR_MASK) as u16;
        if value == 0 {
            break;
        }
        result.push(decode_character(value).context("invalid compact character encoding")?);
    }
    Ok(result)
}

fn key_length(key: u128) -> usize {
    (0..MAX_N)
        .take_while(|index| ((key >> (*index as u32 * CHAR_BITS)) & CHAR_MASK) != 0)
        .count()
}

#[allow(clippy::too_many_arguments)]
fn aggregate_shards(
    partitions_dir: &Path,
    results_dir: &Path,
    workers: usize,
    shards: usize,
    min_2: u64,
    min_3: u64,
    min_4: u64,
    min_5: u64,
    min_6: u64,
) -> Result<()> {
    let mut shard_bytes = vec![0_u64; shards];
    for (shard, bytes) in shard_bytes.iter_mut().enumerate() {
        for worker in 0..workers {
            let path = worker_shard_path(partitions_dir, worker, shard, false);
            *bytes += path.metadata().map_or(0, |metadata| metadata.len());
        }
    }
    let total_bytes = shard_bytes.iter().sum();
    println!(
        "[aggregate] {} shards, {:.2} GiB partition data",
        shards,
        total_bytes as f64 / 1024_f64.powi(3)
    );
    let progress = Arc::new(progress_bar(total_bytes, "aggregate")?);
    let next = Arc::new(AtomicUsize::new(0));
    let kept_total = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();
    for _ in 0..workers.min(shards) {
        let partitions_dir = partitions_dir.to_owned();
        let results_dir = results_dir.to_owned();
        let progress = Arc::clone(&progress);
        let next = Arc::clone(&next);
        let kept_total = Arc::clone(&kept_total);
        let shard_bytes = shard_bytes.clone();
        handles.push(thread::spawn(move || -> Result<()> {
            loop {
                let shard = next.fetch_add(1, Ordering::Relaxed);
                if shard >= shards {
                    break;
                }
                let kept = aggregate_one_shard(
                    &partitions_dir,
                    &results_dir,
                    workers,
                    shard,
                    min_2,
                    min_3,
                    min_4,
                    min_5,
                    min_6,
                    shard_bytes[shard],
                    &progress,
                )?;
                kept_total.fetch_add(kept, Ordering::Relaxed);
            }
            Ok(())
        }));
    }
    for handle in handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("aggregate worker panicked"))??;
    }
    progress.finish_with_message("exact shard aggregation complete");
    println!(
        "[aggregate] kept {} entries (2/3/4/5/6 >= {}/{}/{}/{}/{})",
        kept_total.load(Ordering::Relaxed),
        min_2,
        min_3,
        min_4,
        min_5,
        min_6
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn aggregate_one_shard(
    partitions_dir: &Path,
    results_dir: &Path,
    workers: usize,
    shard: usize,
    min_2: u64,
    min_3: u64,
    min_4: u64,
    min_5: u64,
    min_6: u64,
    input_bytes: u64,
    progress: &ProgressBar,
) -> Result<u64> {
    let result = results_dir.join(format!("shard-{shard:04}.tsv"));
    let done = results_dir.join(format!("shard-{shard:04}.done"));
    if result.is_file() && done.is_file() {
        progress.inc(input_bytes);
        return Ok(fs::read_to_string(done)?.trim().parse()?);
    }

    let mut counts: FxHashMap<u128, u64> = FxHashMap::default();
    for worker in 0..workers {
        let path = worker_shard_path(partitions_dir, worker, shard, false);
        if !path.is_file() {
            continue;
        }
        let mut input = BufReader::with_capacity(4 * 1024 * 1024, File::open(path)?);
        while let Some((key, frequency)) = read_record(&mut input)? {
            *counts.entry(key).or_insert(0) += frequency;
            progress.inc(24);
        }
    }

    let partial = result.with_extension("tsv.partial");
    let mut output = BufWriter::with_capacity(1024 * 1024, File::create(&partial)?);
    let mut kept = 0_u64;
    for (key, frequency) in counts {
        let threshold = match key_length(key) {
            2 => min_2,
            3 => min_3,
            4 => min_4,
            5 => min_5,
            6 => min_6,
            length => bail!("invalid n-gram length: {length}"),
        };
        if frequency >= threshold {
            writeln!(output, "{}\t{frequency}", decode_key(key)?)?;
            kept += 1;
        }
    }
    output.flush()?;
    drop(output);
    fs::rename(partial, &result)?;
    fs::write(done, kept.to_string())?;
    Ok(kept)
}

fn read_record(input: &mut impl Read) -> Result<Option<(u128, u64)>> {
    let mut key = [0_u8; 16];
    match input.read_exact(&mut key) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    let mut frequency = [0_u8; 8];
    input.read_exact(&mut frequency)?;
    Ok(Some((
        u128::from_le_bytes(key),
        u64::from_le_bytes(frequency),
    )))
}

fn concatenate_results(results_dir: &Path, shards: usize, output_path: &Path) -> Result<()> {
    println!("[export] {}", output_path.display());
    let partial = output_path.with_extension("tsv.partial");
    let mut output = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&partial)?);
    for shard in 0..shards {
        let path = results_dir.join(format!("shard-{shard:04}.tsv"));
        let mut input = BufReader::with_capacity(1024 * 1024, File::open(path)?);
        std::io::copy(&mut input, &mut output)?;
    }
    output.flush()?;
    drop(output);
    fs::rename(partial, output_path)?;
    Ok(())
}

fn build_gram(executable: &Path, output_dir: &Path, language: &str, tsv: &Path) -> Result<()> {
    let executable = executable
        .canonicalize()
        .with_context(|| format!("cannot resolve {}", executable.display()))?;
    println!("[build] {} -> {language}.gram", tsv.display());
    let stdin = File::open(tsv)?;
    let status = Command::new(&executable)
        .arg(language)
        .current_dir(output_dir)
        .stdin(Stdio::from(stdin))
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .with_context(|| format!("failed to start {}", executable.display()))?;
    if !status.success() {
        bail!("build_grammar exited with {status}");
    }
    let gram = output_dir.join(format!("{language}.gram"));
    if !gram.is_file() {
        bail!("build_grammar did not create {}", gram.display());
    }
    println!(
        "[done] {} ({:.2} MiB)",
        gram.display(),
        gram.metadata()?.len() as f64 / 1024_f64.powi(2)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(text: &str) -> u128 {
        let ids: Vec<u16> = text
            .chars()
            .map(|character| encode_character(character).unwrap())
            .collect();
        encode_ids(&ids)
    }

    #[test]
    fn counts_expected_character_grams_and_boundaries() {
        let mut counts = FxHashMap::default();
        count_text("今天天氣很好。", &mut counts);
        assert_eq!(counts[&key("今天")], 1);
        assert_eq!(counts[&key("天氣很")], 1);
        assert_eq!(counts[&key("今天天氣")], 1);
        assert_eq!(counts[&key("今天天氣很")], 1);
        assert_eq!(counts[&key("今天天氣很好")], 1);
        assert_eq!(counts[&key("好$")], 1);
        assert_eq!(counts[&key("天天氣很好$")], 1);
    }

    #[test]
    fn key_round_trip_and_stable_shard() {
        assert_eq!(decode_key(key("天$")).unwrap(), "天$");
        let encoded = key("繁體中文輸入");
        assert_eq!(decode_key(encoded).unwrap(), "繁體中文輸入");
        assert_eq!(key_length(encoded), 6);
        assert_eq!(shard_for(encoded, 512), shard_for(encoded, 512));
    }
}
