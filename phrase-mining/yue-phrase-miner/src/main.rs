use anyhow::{Context, Result, bail};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

const FORMAT_VERSION: &str = "yue-phrase-miner-v3";
const MAX_TOKEN_WIDTH: usize = 10;
const TOKEN_BITS: usize = 23;
const TOKEN_LIMIT: u32 = 1 << TOKEN_BITS;
const CHAR_TOKEN_MAX: u32 = 0x11_0000;
const MULTI_TOKEN_BASE: u32 = CHAR_TOKEN_MAX + 1;
const BOUNDARY_TOKEN: u32 = 0;
const LEFT_SIDE: u8 = 0;
const RIGHT_SIDE: u8 = 1;

const FUNCTION_WORDS: &[&str] = &[
    "嘅", "係", "喺", "咗", "唔", "呢", "嗰", "啲", "嚟", "冇", "都", "就", "而", "與", "和", "及",
    "或", "的", "地", "得", "了", "着", "過", "在", "為", "是", "有", "被", "把", "由", "從", "向",
    "於", "以", "同", "跟", "一", "個", "一個", "其", "之", "所",
];

#[derive(Debug, Parser)]
#[command(about = "Mine exact unknown Yue phrases from a preprocessed corpus")]
struct Args {
    #[arg(long)]
    corpus: PathBuf,

    #[arg(long)]
    known_words: PathBuf,

    #[arg(long)]
    tokenizer_words: PathBuf,

    #[arg(long)]
    work_dir: PathBuf,

    #[arg(long)]
    output_dir: PathBuf,

    #[arg(long)]
    input_fingerprint: String,

    #[arg(long, default_value_t = 2)]
    min_n: usize,

    #[arg(long, default_value_t = 10)]
    max_n: usize,

    #[arg(long, default_value_t = 6)]
    tokenizer_max_word_length: usize,

    #[arg(long, default_value_t = 2)]
    min_known_extensions: u8,

    /// Internal exact-count pruning threshold. Final output has a separate inclusive threshold.
    #[arg(long, default_value_t = 20)]
    min_frequency_exclusive: u64,

    #[arg(long, default_value_t = 100)]
    min_output_frequency: u64,

    #[arg(long, default_value_t = 4.0)]
    min_pmi: f64,

    #[arg(long, default_value_t = 1.5)]
    min_entropy: f64,

    /// One Simplified-only character per line. Omit to disable the filter.
    #[arg(long)]
    simplified_characters: Option<PathBuf>,

    /// Zero chooses min(logical CPUs, 12).
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Maximum distinct keys buffered by each worker before a binary shard flush.
    #[arg(long, default_value_t = 500_000)]
    map_keys: usize,

    /// Power-of-two external aggregation shard count.
    #[arg(long, default_value_t = 256)]
    shards: usize,

    #[arg(long)]
    restart: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct WorkConfig {
    format: String,
    corpus: String,
    known_words: String,
    tokenizer_words: String,
    input_fingerprint: String,
    min_n: usize,
    max_n: usize,
    tokenizer_max_word_length: usize,
    min_known_extensions: u8,
    min_frequency_exclusive: u64,
    threads: usize,
    map_keys: usize,
    shards: usize,
}

#[derive(Debug, Serialize)]
struct BackendReport {
    backend: &'static str,
    backend_format: &'static str,
    threads: usize,
    shards: usize,
    map_keys_per_worker: usize,
    total_tokens: u64,
    frequent_by_token_width: BTreeMap<usize, u64>,
    preliminary_candidate_phrases: u64,
    known_edge_fragments_rejected: u64,
    candidate_phrases: usize,
    unknown_phrases_output: usize,
    min_output_frequency: u64,
    min_pmi: f64,
    min_left_and_right_entropy: f64,
    simplified_character_filter_size: usize,
    below_output_frequency_rejected: u64,
    simplified_phrases_rejected: u64,
    result_path: String,
    detail_path: String,
    elapsed_seconds: f64,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct PackedKey {
    words: [u64; 4],
}

impl PackedKey {
    fn from_ids(ids: &[u32]) -> Result<Self> {
        if ids.is_empty() || ids.len() > MAX_TOKEN_WIDTH {
            bail!("invalid token width {}", ids.len());
        }
        let mut key = Self { words: [0; 4] };
        for (index, &id) in ids.iter().enumerate() {
            if id == BOUNDARY_TOKEN || id >= TOKEN_LIMIT {
                bail!("token id {id} cannot be packed into {TOKEN_BITS} bits");
            }
            let bit = index * TOKEN_BITS;
            let word = bit / 64;
            let shift = bit % 64;
            key.words[word] |= (id as u64) << shift;
            if shift + TOKEN_BITS > 64 {
                key.words[word + 1] |= (id as u64) >> (64 - shift);
            }
        }
        Ok(key)
    }

    #[inline]
    fn token(self, index: usize) -> u32 {
        let bit = index * TOKEN_BITS;
        let word = bit / 64;
        let shift = bit % 64;
        let mut value = self.words[word] >> shift;
        if shift + TOKEN_BITS > 64 {
            value |= self.words[word + 1] << (64 - shift);
        }
        (value as u32) & (TOKEN_LIMIT - 1)
    }

    fn width(self) -> usize {
        (0..MAX_TOKEN_WIDTH)
            .take_while(|&index| self.token(index) != 0)
            .count()
    }

    fn ids(self) -> Vec<u32> {
        (0..self.width()).map(|index| self.token(index)).collect()
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct CharacterKey {
    words: [u64; 4],
}

impl CharacterKey {
    fn from_text(text: &str) -> Option<Self> {
        let characters: Vec<u32> = text.chars().map(|character| character as u32 + 1).collect();
        if characters.is_empty() || characters.len() > MAX_TOKEN_WIDTH {
            return None;
        }
        let mut key = Self { words: [0; 4] };
        for (index, id) in characters.into_iter().enumerate() {
            let bit = index * 21;
            let word = bit / 64;
            let shift = bit % 64;
            key.words[word] |= (id as u64) << shift;
            if shift + 21 > 64 {
                key.words[word + 1] |= (id as u64) >> (64 - shift);
            }
        }
        Some(key)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ContextKey {
    candidate_id: u32,
    context: u32,
    side: u8,
}

#[derive(Clone, Debug)]
struct Candidate {
    key: PackedKey,
    freq: u64,
    width: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
struct CandidateFilterReport {
    preliminary: u64,
    rejected_known_edge_fragments: u64,
    kept: u64,
}

struct Dictionary {
    known_words: FxHashSet<Arc<str>>,
    tokenizer_lookup: FxHashMap<Arc<str>, u32>,
    multi_tokens: Vec<Arc<str>>,
    multi_lengths: Vec<u8>,
    max_token_id: u32,
    tokenizer_max_word_length: usize,
}

impl Dictionary {
    fn load(
        known_path: &Path,
        tokenizer_path: &Path,
        max_n: usize,
        tokenizer_max_word_length: usize,
    ) -> Result<Self> {
        println!(
            "[dictionary] loading exclusion lexicon {}",
            known_path.display()
        );
        let input = BufReader::with_capacity(8 * 1024 * 1024, File::open(known_path)?);
        let mut known_words = FxHashSet::default();
        for line in input.lines() {
            let word = line?;
            let word = word.trim();
            if word.is_empty() {
                continue;
            }
            let length = word.chars().count();
            if (2..=max_n + 1).contains(&length) {
                known_words.insert(Arc::from(word));
            }
        }

        println!(
            "[dictionary] loading trusted tokenizer lexicon {}",
            tokenizer_path.display()
        );
        let input = BufReader::with_capacity(8 * 1024 * 1024, File::open(tokenizer_path)?);
        let mut tokenizer_lookup = FxHashMap::default();
        let mut multi_tokens = Vec::new();
        let mut multi_lengths = Vec::new();
        for line in input.lines() {
            let word = line?;
            let word = word.trim();
            if word.is_empty() {
                continue;
            }
            let length = word.chars().count();
            if !(2..=tokenizer_max_word_length.min(max_n)).contains(&length)
                || tokenizer_lookup.contains_key(word)
            {
                continue;
            }
            let id = MULTI_TOKEN_BASE + multi_tokens.len() as u32;
            if id >= TOKEN_LIMIT {
                bail!(
                    "too many dictionary tokens for the exact {TOKEN_BITS}-bit encoding; next id={id}"
                );
            }
            let shared = known_words
                .get(word)
                .cloned()
                .unwrap_or_else(|| Arc::from(word));
            known_words.insert(Arc::clone(&shared));
            tokenizer_lookup.insert(Arc::clone(&shared), id);
            multi_tokens.push(shared);
            multi_lengths.push(length as u8);
        }
        let max_token_id = MULTI_TOKEN_BASE + multi_tokens.len().saturating_sub(1) as u32;
        println!(
            "[dictionary] {} exclusion words, {} trusted tokenizer entries, max token id {}",
            known_words.len(),
            multi_tokens.len(),
            max_token_id
        );
        Ok(Self {
            known_words,
            tokenizer_lookup,
            multi_tokens,
            multi_lengths,
            max_token_id,
            tokenizer_max_word_length,
        })
    }

    #[inline]
    fn token_length(&self, id: u32) -> usize {
        if id <= CHAR_TOKEN_MAX {
            1
        } else {
            self.multi_lengths[(id - MULTI_TOKEN_BASE) as usize] as usize
        }
    }

    fn token_text(&self, id: u32) -> Result<&str> {
        if id <= CHAR_TOKEN_MAX {
            bail!("single-character token requires token_char(), not a borrowed string")
        }
        self.multi_tokens
            .get((id - MULTI_TOKEN_BASE) as usize)
            .map(AsRef::as_ref)
            .context("invalid multi-character token id")
    }

    fn append_token(&self, id: u32, output: &mut String) -> Result<()> {
        if id <= CHAR_TOKEN_MAX {
            let character = char::from_u32(id - 1).context("invalid character token id")?;
            output.push(character);
        } else {
            output.push_str(self.token_text(id)?);
        }
        Ok(())
    }

    fn decode_key(&self, key: PackedKey) -> Result<String> {
        let mut result = String::new();
        for id in key.ids() {
            self.append_token(id, &mut result)?;
        }
        Ok(result)
    }

    fn function_ids(&self) -> FxHashSet<u32> {
        let mut ids = FxHashSet::default();
        for &word in FUNCTION_WORDS {
            if word.chars().count() == 1 {
                let character = word.chars().next().expect("one character");
                ids.insert(character as u32 + 1);
            } else if let Some(&id) = self.tokenizer_lookup.get(word) {
                ids.insert(id);
            }
        }
        ids
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    validate_args(&args)?;
    let started = Instant::now();
    let workers = chosen_threads(args.threads);
    let config = WorkConfig {
        format: FORMAT_VERSION.to_owned(),
        corpus: args.corpus.canonicalize()?.display().to_string(),
        known_words: args.known_words.canonicalize()?.display().to_string(),
        tokenizer_words: args.tokenizer_words.canonicalize()?.display().to_string(),
        input_fingerprint: args.input_fingerprint.clone(),
        min_n: args.min_n,
        max_n: args.max_n,
        tokenizer_max_word_length: args.tokenizer_max_word_length,
        min_known_extensions: args.min_known_extensions,
        min_frequency_exclusive: args.min_frequency_exclusive,
        threads: workers,
        map_keys: args.map_keys,
        shards: args.shards,
    };
    prepare_work_directory(&args.work_dir, args.restart, &config)?;
    fs::create_dir_all(&args.output_dir)?;

    let mut dictionary = Arc::new(Dictionary::load(
        &args.known_words,
        &args.tokenizer_words,
        args.max_n,
        args.tokenizer_max_word_length,
    )?);
    let token_dir = args.work_dir.join("tokens");
    let token_parts = tokenize_parallel(
        &args.corpus,
        &token_dir,
        workers,
        args.max_n,
        Arc::clone(&dictionary),
    )?;
    let total_tokens = token_parts.iter().map(|part| part.tokens).sum();
    println!("[tokens] total={total_tokens}");

    let mut frequent_paths = Vec::new();
    let mut frequent_by_width = BTreeMap::new();
    let (width_one_path, width_one_count) = count_unigrams(
        &token_parts,
        &args.work_dir,
        dictionary.max_token_id,
        args.min_frequency_exclusive,
    )?;
    frequent_paths.push(width_one_path);
    frequent_by_width.insert(1, width_one_count);

    for width in 2..=args.max_n.min(MAX_TOKEN_WIDTH) {
        let previous = load_frequent_set(
            frequent_paths
                .last()
                .expect("width one frequency file exists"),
        )?;
        let (path, count) = count_width(
            width,
            &token_parts,
            &args.work_dir,
            args.max_n,
            args.min_frequency_exclusive,
            args.map_keys,
            args.shards,
            previous,
            Arc::clone(&dictionary),
            workers,
        )?;
        frequent_paths.push(path);
        frequent_by_width.insert(width, count);
        if count == 0 {
            break;
        }
    }

    let function_ids = dictionary.function_ids();
    let (candidate_path, candidate_filter_report) = build_candidates(
        &frequent_paths,
        &args.work_dir,
        args.min_n,
        args.max_n,
        &dictionary,
        &function_ids,
        args.min_known_extensions,
    )?;
    let candidates = Arc::new(read_candidates(&candidate_path)?);
    println!("[candidates] {} phrases", candidates.len());
    let dictionary_mut = Arc::get_mut(&mut dictionary)
        .context("dictionary still shared after frequency counting")?;
    dictionary_mut.known_words.clear();
    dictionary_mut.known_words.shrink_to_fit();
    dictionary_mut.tokenizer_lookup.clear();
    dictionary_mut.tokenizer_lookup.shrink_to_fit();

    let entropy_path = collect_contexts(
        &token_parts,
        &args.work_dir,
        Arc::clone(&candidates),
        args.map_keys,
        args.shards,
        workers,
    )?;
    let entropies = load_entropies(&entropy_path, candidates.len())?;
    let simplified_characters = load_simplified_characters(args.simplified_characters.as_deref())?;
    let result_path = args.output_dir.join(format!(
        "yue.unknown_ngrams.f_ge_{}.txt",
        args.min_output_frequency
    ));
    let detail_path = args.output_dir.join("yue.unknown_ngrams.scored.tsv");
    let score_report = score_and_write(
        &frequent_paths,
        &candidates,
        &entropies,
        &dictionary,
        total_tokens,
        args.min_output_frequency,
        args.min_pmi,
        args.min_entropy,
        &simplified_characters,
        &result_path,
        &detail_path,
    )?;

    let report = BackendReport {
        backend: "rust",
        backend_format: FORMAT_VERSION,
        threads: workers,
        shards: args.shards,
        map_keys_per_worker: args.map_keys,
        total_tokens,
        frequent_by_token_width: frequent_by_width,
        preliminary_candidate_phrases: candidate_filter_report.preliminary,
        known_edge_fragments_rejected: candidate_filter_report.rejected_known_edge_fragments,
        candidate_phrases: candidates.len(),
        unknown_phrases_output: score_report.kept,
        min_output_frequency: args.min_output_frequency,
        min_pmi: args.min_pmi,
        min_left_and_right_entropy: args.min_entropy,
        simplified_character_filter_size: simplified_characters.len(),
        below_output_frequency_rejected: score_report.below_output_frequency,
        simplified_phrases_rejected: score_report.simplified_rejected,
        result_path: result_path.display().to_string(),
        detail_path: detail_path.display().to_string(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
    };
    write_json_atomic(&args.work_dir.join("backend-report.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn validate_args(args: &Args) -> Result<()> {
    if !args.corpus.is_file() {
        bail!("corpus not found: {}", args.corpus.display());
    }
    if !args.known_words.is_file() {
        bail!(
            "known-word export not found: {}",
            args.known_words.display()
        );
    }
    if !args.tokenizer_words.is_file() {
        bail!(
            "tokenizer-word export not found: {}",
            args.tokenizer_words.display()
        );
    }
    if args.min_n < 2
        || args.max_n < args.min_n
        || args.max_n > MAX_TOKEN_WIDTH
        || args.tokenizer_max_word_length < 2
        || args.tokenizer_max_word_length > args.max_n
        || args.map_keys == 0
        || args.min_output_frequency <= args.min_frequency_exclusive
        || args.min_pmi < 0.0
        || args.min_entropy < 0.0
    {
        bail!("invalid n-gram or scoring option");
    }
    if !args.shards.is_power_of_two() || !(16..=4096).contains(&args.shards) {
        bail!("--shards must be a power of two between 16 and 4096");
    }
    Ok(())
}

fn chosen_threads(requested: usize) -> usize {
    if requested == 0 {
        thread::available_parallelism()
            .map_or(4, usize::from)
            .min(12)
    } else {
        requested
    }
}

fn prepare_work_directory(path: &Path, restart: bool, config: &WorkConfig) -> Result<()> {
    if restart && path.exists() {
        println!("[restart] removing {}", path.display());
        fs::remove_dir_all(path)?;
    }
    fs::create_dir_all(path)?;
    let config_path = path.join("config.json");
    if config_path.is_file() {
        let old: WorkConfig = serde_json::from_reader(File::open(&config_path)?)?;
        if old != *config {
            bail!(
                "existing Rust work state belongs to different inputs/options; use --restart or a new --work-dir"
            );
        }
    } else {
        write_json_atomic(&config_path, config)?;
    }
    Ok(())
}

fn progress_bar(total: u64, label: impl Into<String>) -> Result<ProgressBar> {
    let progress = ProgressBar::new(total);
    progress.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} {msg} [{elapsed_precise}] [{bar:40.cyan/blue}] {bytes}/{total_bytes} {bytes_per_sec} ETA {eta_precise}",
        )?
        .progress_chars("=>-"),
    );
    progress.set_message(label.into());
    progress.enable_steady_tick(std::time::Duration::from_millis(250));
    Ok(progress)
}

#[derive(Clone, Debug)]
struct TokenPart {
    path: PathBuf,
    tokens: u64,
}

fn tokenize_parallel(
    corpus: &Path,
    token_dir: &Path,
    workers: usize,
    max_n: usize,
    dictionary: Arc<Dictionary>,
) -> Result<Vec<TokenPart>> {
    fs::create_dir_all(token_dir)?;
    let file_size = corpus.metadata()?.len();
    let progress = Arc::new(progress_bar(file_size, "tokenize")?);
    let mut handles = Vec::with_capacity(workers);
    for worker in 0..workers {
        let corpus = corpus.to_owned();
        let token_dir = token_dir.to_owned();
        let dictionary = Arc::clone(&dictionary);
        let progress = Arc::clone(&progress);
        let requested_start = file_size * worker as u64 / workers as u64;
        let end = file_size * (worker + 1) as u64 / workers as u64;
        handles.push(thread::spawn(move || {
            tokenize_worker(
                worker,
                &corpus,
                &token_dir,
                requested_start,
                end,
                max_n,
                &dictionary,
                &progress,
            )
        }));
    }
    let mut parts = Vec::with_capacity(workers);
    for handle in handles {
        parts.push(
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("tokenization worker panicked"))??,
        );
    }
    parts.sort_by(|left, right| left.path.cmp(&right.path));
    progress.finish_with_message("token cache complete");
    Ok(parts)
}

#[allow(clippy::too_many_arguments)]
fn tokenize_worker(
    worker: usize,
    corpus: &Path,
    token_dir: &Path,
    requested_start: u64,
    end: u64,
    max_n: usize,
    dictionary: &Dictionary,
    progress: &ProgressBar,
) -> Result<TokenPart> {
    let final_path = token_dir.join(format!("worker-{worker:03}.tokens"));
    let done_path = token_dir.join(format!("worker-{worker:03}.done"));
    if final_path.is_file() && done_path.is_file() {
        progress.inc(end.saturating_sub(requested_start));
        let tokens = fs::read_to_string(&done_path)?.trim().parse()?;
        return Ok(TokenPart {
            path: final_path,
            tokens,
        });
    }
    let partial = final_path.with_extension("tokens.partial");
    remove_file_if_exists(&partial)?;
    remove_file_if_exists(&final_path)?;
    remove_file_if_exists(&done_path)?;

    let mut file = File::open(corpus)?;
    let actual_start = seek_to_line_start(&mut file, requested_start)?;
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let output_file = File::create(&partial)?;
    let mut output = BufWriter::with_capacity(8 * 1024 * 1024, output_file);
    let mut position = actual_start;
    let mut raw_line = Vec::with_capacity(16 * 1024);
    let mut token_count = 0_u64;
    while position < end {
        raw_line.clear();
        let read = reader.read_until(b'\n', &mut raw_line)?;
        if read == 0 {
            break;
        }
        position += read as u64;
        progress.inc(read as u64);
        let text = std::str::from_utf8(&raw_line).with_context(|| {
            format!("invalid UTF-8 near corpus byte {}", position - read as u64)
        })?;
        token_count += tokenize_text(text, max_n, dictionary, &mut output)?;
    }
    output.flush()?;
    drop(output);
    replace_file(&partial, &final_path)?;
    write_text_atomic(&done_path, &format!("{token_count}\n"))?;
    Ok(TokenPart {
        path: final_path,
        tokens: token_count,
    })
}

fn tokenize_text(
    text: &str,
    max_n: usize,
    dictionary: &Dictionary,
    output: &mut impl Write,
) -> Result<u64> {
    let mut run_start = None;
    let mut token_count = 0_u64;
    for (byte_index, character) in text.char_indices() {
        if is_han(character) {
            run_start.get_or_insert(byte_index);
        } else if let Some(start) = run_start.take() {
            token_count += tokenize_run(&text[start..byte_index], max_n, dictionary, output)?;
            write_u32(output, BOUNDARY_TOKEN)?;
        }
    }
    if let Some(start) = run_start {
        token_count += tokenize_run(&text[start..], max_n, dictionary, output)?;
        write_u32(output, BOUNDARY_TOKEN)?;
    }
    Ok(token_count)
}

#[derive(Clone, Copy)]
struct SegmentationChoice {
    tokens: u32,
    single_characters: u32,
    squared_lengths: u64,
    id: u32,
    length: usize,
}

fn segmentation_is_better(candidate: SegmentationChoice, current: SegmentationChoice) -> bool {
    (
        candidate.tokens,
        candidate.single_characters,
        candidate.squared_lengths,
    ) < (
        current.tokens,
        current.single_characters,
        current.squared_lengths,
    ) || (
        candidate.tokens,
        candidate.single_characters,
        candidate.squared_lengths,
    ) == (
        current.tokens,
        current.single_characters,
        current.squared_lengths,
    ) && candidate.length > current.length
}

fn tokenize_run(
    run: &str,
    max_n: usize,
    dictionary: &Dictionary,
    output: &mut impl Write,
) -> Result<u64> {
    let mut offsets: Vec<usize> = run.char_indices().map(|(index, _)| index).collect();
    offsets.push(run.len());
    let character_count = offsets.len() - 1;
    let mut best: Vec<Option<SegmentationChoice>> = vec![None; character_count + 1];
    best[character_count] = Some(SegmentationChoice {
        tokens: 0,
        single_characters: 0,
        squared_lengths: 0,
        id: 0,
        length: 0,
    });
    let max_word_length = max_n.min(dictionary.tokenizer_max_word_length);
    for position in (0..character_count).rev() {
        let character = run[offsets[position]..offsets[position + 1]]
            .chars()
            .next()
            .expect("one character slice");
        let suffix = best[position + 1].expect("single-character fallback is reachable");
        let mut selected = SegmentationChoice {
            tokens: suffix.tokens + 1,
            single_characters: suffix.single_characters + 1,
            squared_lengths: suffix.squared_lengths + 1,
            id: character as u32 + 1,
            length: 1,
        };
        for length in 2..=max_word_length.min(character_count - position) {
            let text = &run[offsets[position]..offsets[position + length]];
            if let Some(&id) = dictionary.tokenizer_lookup.get(text) {
                let suffix = best[position + length].expect("suffix is reachable");
                let candidate = SegmentationChoice {
                    tokens: suffix.tokens + 1,
                    single_characters: suffix.single_characters,
                    squared_lengths: suffix.squared_lengths + (length * length) as u64,
                    id,
                    length,
                };
                if segmentation_is_better(candidate, selected) {
                    selected = candidate;
                }
            }
        }
        best[position] = Some(selected);
    }

    let mut position = 0;
    let mut tokens = 0_u64;
    while position < character_count {
        let selected = best[position].expect("segmentation path exists");
        write_u32(output, selected.id)?;
        tokens += 1;
        position += selected.length;
    }
    Ok(tokens)
}

#[inline]
fn is_han(character: char) -> bool {
    matches!(
        character as u32,
        0x3400..=0x4dbf
            | 0x4e00..=0x9fff
            | 0xf900..=0xfaff
            | 0x20000..=0x2ebef
            | 0x30000..=0x323af
    )
}

fn count_unigrams(
    token_parts: &[TokenPart],
    work_dir: &Path,
    max_token_id: u32,
    threshold: u64,
) -> Result<(PathBuf, u64)> {
    let output_path = work_dir.join("frequent-w01.bin");
    let done_path = work_dir.join("frequent-w01.done");
    if output_path.is_file() && done_path.is_file() {
        let count = fs::read_to_string(&done_path)?.trim().parse()?;
        println!("[count width=1] reusing {count} frequent tokens");
        return Ok((output_path, count));
    }
    remove_file_if_exists(&output_path)?;
    remove_file_if_exists(&done_path)?;
    let progress_total = token_parts
        .iter()
        .map(|part| part.path.metadata().map_or(0, |metadata| metadata.len()))
        .sum();
    let progress = Arc::new(progress_bar(progress_total, "count width=1")?);
    let slots = max_token_id as usize + 1;
    let mut handles = Vec::with_capacity(token_parts.len());
    for part in token_parts {
        let path = part.path.clone();
        let progress = Arc::clone(&progress);
        handles.push(thread::spawn(move || -> Result<Vec<u64>> {
            let mut counts = vec![0_u64; slots];
            let mut input = BufReader::with_capacity(8 * 1024 * 1024, File::open(path)?);
            while let Some(id) = read_u32(&mut input)? {
                progress.inc(4);
                if id != BOUNDARY_TOKEN {
                    counts[id as usize] += 1;
                }
            }
            Ok(counts)
        }));
    }
    let mut totals = vec![0_u64; slots];
    for handle in handles {
        let local = handle
            .join()
            .map_err(|_| anyhow::anyhow!("unigram worker panicked"))??;
        for (target, value) in totals.iter_mut().zip(local) {
            *target += value;
        }
    }
    progress.finish_with_message("width=1 counted");
    let partial = output_path.with_extension("bin.partial");
    let mut output = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&partial)?);
    let mut kept = 0_u64;
    for (id, frequency) in totals.into_iter().enumerate().skip(1) {
        if frequency > threshold {
            let key = PackedKey::from_ids(&[id as u32])?;
            write_frequency_record(&mut output, key, frequency)?;
            kept += 1;
        }
    }
    output.flush()?;
    drop(output);
    replace_file(&partial, &output_path)?;
    write_text_atomic(&done_path, &format!("{kept}\n"))?;
    println!("[count width=1] {kept} frequent tokens");
    Ok((output_path, kept))
}

fn load_frequent_set(path: &Path) -> Result<Arc<FxHashSet<PackedKey>>> {
    let mut result = FxHashSet::default();
    let mut input = BufReader::with_capacity(8 * 1024 * 1024, File::open(path)?);
    while let Some((key, _frequency)) = read_frequency_record(&mut input)? {
        result.insert(key);
    }
    println!(
        "[apriori] loaded {} previous-width keys from {}",
        result.len(),
        path.display()
    );
    Ok(Arc::new(result))
}

#[allow(clippy::too_many_arguments)]
fn count_width(
    width: usize,
    token_parts: &[TokenPart],
    work_dir: &Path,
    max_characters: usize,
    threshold: u64,
    map_keys: usize,
    shards: usize,
    previous: Arc<FxHashSet<PackedKey>>,
    dictionary: Arc<Dictionary>,
    workers: usize,
) -> Result<(PathBuf, u64)> {
    let output_path = work_dir.join(format!("frequent-w{width:02}.bin"));
    let done_path = work_dir.join(format!("frequent-w{width:02}.done"));
    if output_path.is_file() && done_path.is_file() {
        let count = fs::read_to_string(&done_path)?.trim().parse()?;
        println!("[count width={width}] reusing {count} frequent sequences");
        return Ok((output_path, count));
    }
    remove_file_if_exists(&output_path)?;
    remove_file_if_exists(&done_path)?;
    let stage_dir = work_dir.join(format!("count-w{width:02}"));
    let count_done = stage_dir.join("count.done");
    if !count_done.is_file() {
        if stage_dir.exists() {
            fs::remove_dir_all(&stage_dir)?;
        }
        fs::create_dir_all(&stage_dir)?;
        count_width_partitions(
            width,
            token_parts,
            &stage_dir,
            max_characters,
            map_keys,
            shards,
            previous,
            dictionary,
        )?;
        write_text_atomic(&count_done, "ok\n")?;
    } else {
        println!("[count width={width}] reusing completed binary partitions");
    }
    let kept = aggregate_frequency_shards(
        width,
        &stage_dir,
        &output_path,
        threshold,
        token_parts.len(),
        shards,
        workers,
    )?;
    write_text_atomic(&done_path, &format!("{kept}\n"))?;
    fs::remove_dir_all(&stage_dir)?;
    println!("[count width={width}] {kept} frequent sequences");
    Ok((output_path, kept))
}

#[allow(clippy::too_many_arguments)]
fn count_width_partitions(
    width: usize,
    token_parts: &[TokenPart],
    stage_dir: &Path,
    max_characters: usize,
    map_keys: usize,
    shards: usize,
    previous: Arc<FxHashSet<PackedKey>>,
    dictionary: Arc<Dictionary>,
) -> Result<()> {
    let total_bytes = token_parts
        .iter()
        .map(|part| part.path.metadata().map_or(0, |metadata| metadata.len()))
        .sum();
    let progress = Arc::new(progress_bar(total_bytes, format!("count width={width}"))?);
    let mut handles = Vec::with_capacity(token_parts.len());
    for (worker, part) in token_parts.iter().enumerate() {
        let path = part.path.clone();
        let stage_dir = stage_dir.to_owned();
        let previous = Arc::clone(&previous);
        let dictionary = Arc::clone(&dictionary);
        let progress = Arc::clone(&progress);
        handles.push(thread::spawn(move || {
            let mut counter: FxHashMap<PackedKey, u64> = FxHashMap::default();
            let mut writers = FrequencyShardWriters::new(&stage_dir, worker, shards);
            for_each_token_run(&path, &progress, |run| {
                count_run_width(
                    run,
                    width,
                    max_characters,
                    &previous,
                    &dictionary,
                    &mut counter,
                )?;
                if counter.len() >= map_keys {
                    writers.flush(&mut counter)?;
                }
                Ok(())
            })?;
            if !counter.is_empty() {
                writers.flush(&mut counter)?;
            }
            writers.finish()
        }));
    }
    for handle in handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("width counting worker panicked"))??;
    }
    progress.finish_with_message("width partitions complete");
    Ok(())
}

fn count_run_width(
    run: &[u32],
    width: usize,
    max_characters: usize,
    previous: &FxHashSet<PackedKey>,
    dictionary: &Dictionary,
    counter: &mut FxHashMap<PackedKey, u64>,
) -> Result<()> {
    if run.len() < width {
        return Ok(());
    }
    let mut character_width: usize = run[..width]
        .iter()
        .map(|&id| dictionary.token_length(id))
        .sum();
    for start in 0..=run.len() - width {
        if character_width <= max_characters {
            let ids = &run[start..start + width];
            let prefix = PackedKey::from_ids(&ids[..width - 1])?;
            if previous.contains(&prefix) {
                let suffix = PackedKey::from_ids(&ids[1..])?;
                if previous.contains(&suffix) {
                    let key = PackedKey::from_ids(ids)?;
                    *counter.entry(key).or_insert(0) += 1;
                }
            }
        }
        if start + width < run.len() {
            character_width += dictionary.token_length(run[start + width]);
            character_width -= dictionary.token_length(run[start]);
        }
    }
    Ok(())
}

struct FrequencyShardWriters {
    stage_dir: PathBuf,
    worker: usize,
    writers: Vec<Option<BufWriter<File>>>,
}

impl FrequencyShardWriters {
    fn new(stage_dir: &Path, worker: usize, shards: usize) -> Self {
        Self {
            stage_dir: stage_dir.to_owned(),
            worker,
            writers: (0..shards).map(|_| None).collect(),
        }
    }

    fn flush(&mut self, counter: &mut FxHashMap<PackedKey, u64>) -> Result<()> {
        for (key, frequency) in counter.drain() {
            let shard = frequency_shard(key, self.writers.len());
            if self.writers[shard].is_none() {
                let path = frequency_partition_path(&self.stage_dir, self.worker, shard, true);
                let file = OpenOptions::new().create(true).append(true).open(path)?;
                self.writers[shard] = Some(BufWriter::with_capacity(64 * 1024, file));
            }
            write_frequency_record(
                self.writers[shard].as_mut().expect("writer initialized"),
                key,
                frequency,
            )?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        for shard in 0..self.writers.len() {
            if let Some(mut output) = self.writers[shard].take() {
                output.flush()?;
                drop(output);
                let partial = frequency_partition_path(&self.stage_dir, self.worker, shard, true);
                let final_path =
                    frequency_partition_path(&self.stage_dir, self.worker, shard, false);
                replace_file(&partial, &final_path)?;
            }
        }
        Ok(())
    }
}

fn frequency_partition_path(
    stage_dir: &Path,
    worker: usize,
    shard: usize,
    partial: bool,
) -> PathBuf {
    let suffix = if partial { ".partial" } else { ".bin" };
    stage_dir.join(format!("worker-{worker:03}-shard-{shard:04}{suffix}"))
}

fn aggregate_frequency_shards(
    width: usize,
    stage_dir: &Path,
    output_path: &Path,
    threshold: u64,
    worker_count: usize,
    shards: usize,
    workers: usize,
) -> Result<u64> {
    let results_dir = stage_dir.join("results");
    fs::create_dir_all(&results_dir)?;
    let mut shard_bytes = vec![0_u64; shards];
    for (shard, bytes) in shard_bytes.iter_mut().enumerate() {
        for worker in 0..worker_count {
            let path = frequency_partition_path(stage_dir, worker, shard, false);
            *bytes += path.metadata().map_or(0, |metadata| metadata.len());
        }
    }
    let progress = Arc::new(progress_bar(
        shard_bytes.iter().sum(),
        "aggregate frequency shards",
    )?);
    let next = Arc::new(AtomicUsize::new(0));
    let kept_total = Arc::new(AtomicU64::new(0));
    let shard_bytes = Arc::new(shard_bytes);
    let mut handles = Vec::new();
    for _ in 0..workers.min(shards) {
        let stage_dir = stage_dir.to_owned();
        let results_dir = results_dir.clone();
        let next = Arc::clone(&next);
        let kept_total = Arc::clone(&kept_total);
        let progress = Arc::clone(&progress);
        let shard_bytes = Arc::clone(&shard_bytes);
        handles.push(thread::spawn(move || -> Result<()> {
            loop {
                let shard = next.fetch_add(1, Ordering::Relaxed);
                if shard >= shards {
                    break;
                }
                let result = results_dir.join(format!("shard-{shard:04}.bin"));
                let done = results_dir.join(format!("shard-{shard:04}.done"));
                if result.is_file() && done.is_file() {
                    let kept: u64 = fs::read_to_string(done)?.trim().parse()?;
                    kept_total.fetch_add(kept, Ordering::Relaxed);
                    progress.inc(shard_bytes[shard]);
                    continue;
                }
                let mut counts: FxHashMap<PackedKey, u64> = FxHashMap::default();
                for worker in 0..worker_count {
                    let path = frequency_partition_path(&stage_dir, worker, shard, false);
                    if !path.is_file() {
                        continue;
                    }
                    let mut input = BufReader::with_capacity(4 * 1024 * 1024, File::open(path)?);
                    while let Some((key, frequency)) = read_frequency_record(&mut input)? {
                        *counts.entry(key).or_insert(0) += frequency;
                        progress.inc(40);
                    }
                }
                let partial = result.with_extension("bin.partial");
                let mut output = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&partial)?);
                let mut kept = 0_u64;
                for (key, frequency) in counts {
                    if key.width() != width {
                        bail!("invalid key width in width-{width} aggregate");
                    }
                    if frequency > threshold {
                        write_frequency_record(&mut output, key, frequency)?;
                        kept += 1;
                    }
                }
                output.flush()?;
                drop(output);
                replace_file(&partial, &result)?;
                write_text_atomic(&done, &format!("{kept}\n"))?;
                kept_total.fetch_add(kept, Ordering::Relaxed);
            }
            Ok(())
        }));
    }
    for handle in handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("frequency aggregation worker panicked"))??;
    }
    progress.finish_with_message("frequency shards aggregated");

    let partial = output_path.with_extension("bin.partial");
    let mut output = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&partial)?);
    for shard in 0..shards {
        let path = results_dir.join(format!("shard-{shard:04}.bin"));
        let mut input = BufReader::with_capacity(4 * 1024 * 1024, File::open(path)?);
        std::io::copy(&mut input, &mut output)?;
    }
    output.flush()?;
    drop(output);
    replace_file(&partial, output_path)?;
    Ok(kept_total.load(Ordering::Relaxed))
}

#[inline]
fn frequency_shard(key: PackedKey, shards: usize) -> usize {
    let mut value = key.words[0] ^ key.words[1].rotate_left(13);
    value ^= key.words[2].rotate_left(29) ^ key.words[3].rotate_left(47);
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((value ^ (value >> 31)) as usize) & (shards - 1)
}

fn build_candidates(
    frequent_paths: &[PathBuf],
    work_dir: &Path,
    min_n: usize,
    max_n: usize,
    dictionary: &Dictionary,
    function_ids: &FxHashSet<u32>,
    min_known_extensions: u8,
) -> Result<(PathBuf, CandidateFilterReport)> {
    let output_path = work_dir.join("candidates.bin");
    let done_path = work_dir.join("candidates.done");
    if output_path.is_file() && done_path.is_file() {
        let report = serde_json::from_reader(File::open(&done_path)?)?;
        return Ok((output_path, report));
    }
    remove_file_if_exists(&output_path)?;
    remove_file_if_exists(&done_path)?;
    let preliminary_path = work_dir.join("candidates.preliminary.bin");
    remove_file_if_exists(&preliminary_path)?;
    let preliminary_partial = preliminary_path.with_extension("bin.partial");
    let mut preliminary =
        BufWriter::with_capacity(8 * 1024 * 1024, File::create(&preliminary_partial)?);
    let mut preliminary_count = 0_u64;
    for path in frequent_paths.iter().skip(1) {
        let mut input = BufReader::with_capacity(8 * 1024 * 1024, File::open(path)?);
        while let Some((key, frequency)) = read_frequency_record(&mut input)? {
            let width = key.width();
            if width < 2 {
                continue;
            }
            let word = dictionary.decode_key(key)?;
            let character_length = word.chars().count();
            if !(min_n..=max_n).contains(&character_length)
                || dictionary.known_words.contains(word.as_str())
                || function_ids.contains(&key.token(0))
                || function_ids.contains(&key.token(width - 1))
            {
                continue;
            }
            write_frequency_record(&mut preliminary, key, frequency)?;
            preliminary_count += 1;
        }
    }
    preliminary.flush()?;
    drop(preliminary);
    replace_file(&preliminary_partial, &preliminary_path)?;

    if min_known_extensions == 0 {
        replace_file(&preliminary_path, &output_path)?;
        let report = CandidateFilterReport {
            preliminary: preliminary_count,
            rejected_known_edge_fragments: 0,
            kept: preliminary_count,
        };
        write_json_atomic(&done_path, &report)?;
        return Ok((output_path, report));
    }

    println!(
        "[candidates] indexing {preliminary_count} surface forms for known-edge-fragment filtering"
    );
    let mut extension_counts: FxHashMap<CharacterKey, [u8; 2]> = FxHashMap::default();
    let mut input = BufReader::with_capacity(8 * 1024 * 1024, File::open(&preliminary_path)?);
    while let Some((key, _frequency)) = read_frequency_record(&mut input)? {
        let word = dictionary.decode_key(key)?;
        if let Some(character_key) = CharacterKey::from_text(&word) {
            extension_counts.entry(character_key).or_insert([0, 0]);
        }
    }
    count_known_edge_extensions(&mut extension_counts, &dictionary.known_words, max_n);

    let partial = output_path.with_extension("bin.partial");
    let mut output = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&partial)?);
    let mut input = BufReader::with_capacity(8 * 1024 * 1024, File::open(&preliminary_path)?);
    let mut kept = 0_u64;
    let mut rejected = 0_u64;
    while let Some((key, frequency)) = read_frequency_record(&mut input)? {
        let word = dictionary.decode_key(key)?;
        let extensions = CharacterKey::from_text(&word)
            .and_then(|character_key| extension_counts.get(&character_key))
            .copied()
            .unwrap_or([0, 0]);
        if extensions[0].max(extensions[1]) >= min_known_extensions {
            rejected += 1;
            continue;
        }
        write_frequency_record(&mut output, key, frequency)?;
        kept += 1;
    }
    output.flush()?;
    drop(output);
    replace_file(&partial, &output_path)?;
    remove_file_if_exists(&preliminary_path)?;
    extension_counts.clear();
    println!("[candidates] known-edge fragments rejected={rejected}, remaining={kept}");
    let report = CandidateFilterReport {
        preliminary: preliminary_count,
        rejected_known_edge_fragments: rejected,
        kept,
    };
    write_json_atomic(&done_path, &report)?;
    Ok((output_path, report))
}

fn count_known_edge_extensions(
    extension_counts: &mut FxHashMap<CharacterKey, [u8; 2]>,
    known_words: &FxHashSet<Arc<str>>,
    max_n: usize,
) {
    for known in known_words {
        let mut offsets: Vec<usize> = known.char_indices().map(|(index, _)| index).collect();
        offsets.push(known.len());
        let length = offsets.len() - 1;
        if !(3..=max_n + 1).contains(&length) {
            continue;
        }
        let suffix = &known[offsets[1]..];
        if let Some(key) = CharacterKey::from_text(suffix)
            && let Some(counts) = extension_counts.get_mut(&key)
        {
            counts[0] = counts[0].saturating_add(1);
        }
        let prefix = &known[..offsets[length - 1]];
        if let Some(key) = CharacterKey::from_text(prefix)
            && let Some(counts) = extension_counts.get_mut(&key)
        {
            counts[1] = counts[1].saturating_add(1);
        }
    }
}

fn read_candidates(path: &Path) -> Result<Vec<Candidate>> {
    let mut result = Vec::new();
    let mut input = BufReader::with_capacity(8 * 1024 * 1024, File::open(path)?);
    while let Some((key, freq)) = read_frequency_record(&mut input)? {
        let width = key.width();
        result.push(Candidate { key, freq, width });
    }
    if result.len() > u32::MAX as usize {
        bail!("too many candidates for the compact context format");
    }
    Ok(result)
}

#[derive(Default)]
struct AcNode {
    next: FxHashMap<u32, usize>,
    fail: usize,
    output_link: Option<usize>,
    outputs: Vec<u32>,
}

struct TokenAutomaton {
    nodes: Vec<AcNode>,
}

impl TokenAutomaton {
    fn build(candidates: &[Candidate]) -> Self {
        let mut nodes = vec![AcNode::default()];
        for (candidate_id, candidate) in candidates.iter().enumerate() {
            let mut state = 0_usize;
            for token in candidate.key.ids() {
                let next = if let Some(&existing) = nodes[state].next.get(&token) {
                    existing
                } else {
                    let created = nodes.len();
                    nodes.push(AcNode::default());
                    nodes[state].next.insert(token, created);
                    created
                };
                state = next;
            }
            nodes[state].outputs.push(candidate_id as u32);
        }

        let mut queue = VecDeque::new();
        let root_children: Vec<usize> = nodes[0].next.values().copied().collect();
        for child in root_children {
            nodes[child].fail = 0;
            queue.push_back(child);
        }
        while let Some(state) = queue.pop_front() {
            let transitions: Vec<(u32, usize)> = nodes[state]
                .next
                .iter()
                .map(|(&token, &next)| (token, next))
                .collect();
            for (token, child) in transitions {
                queue.push_back(child);
                let mut failure = nodes[state].fail;
                while failure != 0 && !nodes[failure].next.contains_key(&token) {
                    failure = nodes[failure].fail;
                }
                let fail_state = nodes[failure].next.get(&token).copied().unwrap_or(0);
                nodes[child].fail = fail_state;
                nodes[child].output_link = if !nodes[fail_state].outputs.is_empty() {
                    Some(fail_state)
                } else {
                    nodes[fail_state].output_link
                };
            }
        }
        println!(
            "[contexts] built token Aho-Corasick automaton: {} candidates, {} states",
            candidates.len(),
            nodes.len()
        );
        Self { nodes }
    }

    #[inline]
    fn advance(&self, mut state: usize, token: u32) -> usize {
        loop {
            if let Some(&next) = self.nodes[state].next.get(&token) {
                return next;
            }
            if state == 0 {
                return 0;
            }
            state = self.nodes[state].fail;
        }
    }

    fn for_each_output(&self, state: usize, mut visit: impl FnMut(u32)) {
        for &candidate in &self.nodes[state].outputs {
            visit(candidate);
        }
        let mut link = self.nodes[state].output_link;
        while let Some(output_state) = link {
            for &candidate in &self.nodes[output_state].outputs {
                visit(candidate);
            }
            link = self.nodes[output_state].output_link;
        }
    }
}

fn collect_contexts(
    token_parts: &[TokenPart],
    work_dir: &Path,
    candidates: Arc<Vec<Candidate>>,
    map_keys: usize,
    shards: usize,
    workers: usize,
) -> Result<PathBuf> {
    let output_path = work_dir.join("entropies.bin");
    let done_path = work_dir.join("entropies.done");
    if output_path.is_file() && done_path.is_file() {
        println!("[contexts] reusing completed entropy stage");
        return Ok(output_path);
    }
    remove_file_if_exists(&output_path)?;
    remove_file_if_exists(&done_path)?;
    if candidates.is_empty() {
        File::create(&output_path)?;
        write_text_atomic(&done_path, "0\n")?;
        return Ok(output_path);
    }
    let stage_dir = work_dir.join("contexts");
    let count_done = stage_dir.join("count.done");
    if !count_done.is_file() {
        if stage_dir.exists() {
            fs::remove_dir_all(&stage_dir)?;
        }
        fs::create_dir_all(&stage_dir)?;
        let automaton = Arc::new(TokenAutomaton::build(&candidates));
        count_context_partitions(
            token_parts,
            &stage_dir,
            candidates,
            automaton,
            map_keys,
            shards,
        )?;
        write_text_atomic(&count_done, "ok\n")?;
    } else {
        println!("[contexts] reusing completed context partitions");
    }
    aggregate_context_shards(&stage_dir, &output_path, token_parts.len(), shards, workers)?;
    write_text_atomic(&done_path, "ok\n")?;
    fs::remove_dir_all(stage_dir)?;
    Ok(output_path)
}

fn count_context_partitions(
    token_parts: &[TokenPart],
    stage_dir: &Path,
    candidates: Arc<Vec<Candidate>>,
    automaton: Arc<TokenAutomaton>,
    map_keys: usize,
    shards: usize,
) -> Result<()> {
    let total_bytes = token_parts
        .iter()
        .map(|part| part.path.metadata().map_or(0, |metadata| metadata.len()))
        .sum();
    let progress = Arc::new(progress_bar(total_bytes, "collect contexts")?);
    let mut handles = Vec::with_capacity(token_parts.len());
    for (worker, part) in token_parts.iter().enumerate() {
        let path = part.path.clone();
        let stage_dir = stage_dir.to_owned();
        let candidates = Arc::clone(&candidates);
        let automaton = Arc::clone(&automaton);
        let progress = Arc::clone(&progress);
        handles.push(thread::spawn(move || {
            let mut counter: FxHashMap<ContextKey, u64> = FxHashMap::default();
            let mut writers = ContextShardWriters::new(&stage_dir, worker, shards);
            for_each_token_run(&path, &progress, |run| {
                count_run_contexts(run, &candidates, &automaton, &mut counter);
                if counter.len() >= map_keys {
                    writers.flush(&mut counter)?;
                }
                Ok(())
            })?;
            if !counter.is_empty() {
                writers.flush(&mut counter)?;
            }
            writers.finish()
        }));
    }
    for handle in handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("context worker panicked"))??;
    }
    progress.finish_with_message("context partitions complete");
    Ok(())
}

fn count_run_contexts(
    run: &[u32],
    candidates: &[Candidate],
    automaton: &TokenAutomaton,
    counter: &mut FxHashMap<ContextKey, u64>,
) {
    let mut state = 0_usize;
    for (end, &token) in run.iter().enumerate() {
        state = automaton.advance(state, token);
        automaton.for_each_output(state, |candidate_id| {
            let candidate = &candidates[candidate_id as usize];
            let start = end + 1 - candidate.width;
            let left = if start == 0 {
                BOUNDARY_TOKEN
            } else {
                run[start - 1]
            };
            let right = if end + 1 == run.len() {
                BOUNDARY_TOKEN
            } else {
                run[end + 1]
            };
            *counter
                .entry(ContextKey {
                    candidate_id,
                    context: left,
                    side: LEFT_SIDE,
                })
                .or_insert(0) += 1;
            *counter
                .entry(ContextKey {
                    candidate_id,
                    context: right,
                    side: RIGHT_SIDE,
                })
                .or_insert(0) += 1;
        });
    }
}

struct ContextShardWriters {
    stage_dir: PathBuf,
    worker: usize,
    writers: Vec<Option<BufWriter<File>>>,
}

impl ContextShardWriters {
    fn new(stage_dir: &Path, worker: usize, shards: usize) -> Self {
        Self {
            stage_dir: stage_dir.to_owned(),
            worker,
            writers: (0..shards).map(|_| None).collect(),
        }
    }

    fn flush(&mut self, counter: &mut FxHashMap<ContextKey, u64>) -> Result<()> {
        for (key, frequency) in counter.drain() {
            let shard = key.candidate_id as usize & (self.writers.len() - 1);
            if self.writers[shard].is_none() {
                let path = context_partition_path(&self.stage_dir, self.worker, shard, true);
                let file = OpenOptions::new().create(true).append(true).open(path)?;
                self.writers[shard] = Some(BufWriter::with_capacity(64 * 1024, file));
            }
            write_context_record(
                self.writers[shard].as_mut().expect("writer initialized"),
                key,
                frequency,
            )?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        for shard in 0..self.writers.len() {
            if let Some(mut output) = self.writers[shard].take() {
                output.flush()?;
                drop(output);
                let partial = context_partition_path(&self.stage_dir, self.worker, shard, true);
                let final_path = context_partition_path(&self.stage_dir, self.worker, shard, false);
                replace_file(&partial, &final_path)?;
            }
        }
        Ok(())
    }
}

fn context_partition_path(stage_dir: &Path, worker: usize, shard: usize, partial: bool) -> PathBuf {
    let suffix = if partial { ".partial" } else { ".bin" };
    stage_dir.join(format!("worker-{worker:03}-shard-{shard:04}{suffix}"))
}

#[derive(Default)]
struct EntropyAccumulator {
    left_total: u64,
    right_total: u64,
    left_sum_c_log_c: f64,
    right_sum_c_log_c: f64,
}

fn aggregate_context_shards(
    stage_dir: &Path,
    output_path: &Path,
    worker_count: usize,
    shards: usize,
    workers: usize,
) -> Result<()> {
    let results_dir = stage_dir.join("results");
    fs::create_dir_all(&results_dir)?;
    let mut shard_bytes = vec![0_u64; shards];
    for (shard, bytes) in shard_bytes.iter_mut().enumerate() {
        for worker in 0..worker_count {
            let path = context_partition_path(stage_dir, worker, shard, false);
            *bytes += path.metadata().map_or(0, |metadata| metadata.len());
        }
    }
    let progress = Arc::new(progress_bar(
        shard_bytes.iter().sum(),
        "aggregate context shards",
    )?);
    let next = Arc::new(AtomicUsize::new(0));
    let shard_bytes = Arc::new(shard_bytes);
    let mut handles = Vec::new();
    for _ in 0..workers.min(shards) {
        let stage_dir = stage_dir.to_owned();
        let results_dir = results_dir.clone();
        let next = Arc::clone(&next);
        let progress = Arc::clone(&progress);
        let shard_bytes = Arc::clone(&shard_bytes);
        handles.push(thread::spawn(move || -> Result<()> {
            loop {
                let shard = next.fetch_add(1, Ordering::Relaxed);
                if shard >= shards {
                    break;
                }
                let result = results_dir.join(format!("shard-{shard:04}.bin"));
                let done = results_dir.join(format!("shard-{shard:04}.done"));
                if result.is_file() && done.is_file() {
                    progress.inc(shard_bytes[shard]);
                    continue;
                }
                let mut counts: FxHashMap<ContextKey, u64> = FxHashMap::default();
                for worker in 0..worker_count {
                    let path = context_partition_path(&stage_dir, worker, shard, false);
                    if !path.is_file() {
                        continue;
                    }
                    let mut input = BufReader::with_capacity(4 * 1024 * 1024, File::open(path)?);
                    while let Some((key, frequency)) = read_context_record(&mut input)? {
                        *counts.entry(key).or_insert(0) += frequency;
                        progress.inc(17);
                    }
                }
                let mut accumulators: FxHashMap<u32, EntropyAccumulator> = FxHashMap::default();
                for (key, frequency) in counts {
                    let accumulator = accumulators.entry(key.candidate_id).or_default();
                    let contribution = frequency as f64 * (frequency as f64).log2();
                    if key.side == LEFT_SIDE {
                        accumulator.left_total += frequency;
                        accumulator.left_sum_c_log_c += contribution;
                    } else {
                        accumulator.right_total += frequency;
                        accumulator.right_sum_c_log_c += contribution;
                    }
                }
                let partial = result.with_extension("bin.partial");
                let mut output = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&partial)?);
                for (candidate_id, accumulator) in accumulators {
                    write_entropy_record(
                        &mut output,
                        candidate_id,
                        entropy_from_accumulator(
                            accumulator.left_total,
                            accumulator.left_sum_c_log_c,
                        ),
                        entropy_from_accumulator(
                            accumulator.right_total,
                            accumulator.right_sum_c_log_c,
                        ),
                    )?;
                }
                output.flush()?;
                drop(output);
                replace_file(&partial, &result)?;
                write_text_atomic(&done, "ok\n")?;
            }
            Ok(())
        }));
    }
    for handle in handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("context aggregation worker panicked"))??;
    }
    progress.finish_with_message("context shards aggregated");
    let partial = output_path.with_extension("bin.partial");
    let mut output = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&partial)?);
    for shard in 0..shards {
        let path = results_dir.join(format!("shard-{shard:04}.bin"));
        let mut input = BufReader::with_capacity(4 * 1024 * 1024, File::open(path)?);
        std::io::copy(&mut input, &mut output)?;
    }
    output.flush()?;
    drop(output);
    replace_file(&partial, output_path)?;
    Ok(())
}

fn entropy_from_accumulator(total: u64, sum_c_log_c: f64) -> f64 {
    if total == 0 {
        0.0
    } else {
        (total as f64).log2() - sum_c_log_c / total as f64
    }
}

fn load_entropies(path: &Path, candidate_count: usize) -> Result<Vec<(f64, f64)>> {
    let mut result = vec![(0.0, 0.0); candidate_count];
    let mut input = BufReader::with_capacity(8 * 1024 * 1024, File::open(path)?);
    while let Some((candidate_id, left, right)) = read_entropy_record(&mut input)? {
        let slot = result
            .get_mut(candidate_id as usize)
            .context("invalid candidate id in entropy file")?;
        *slot = (left, right);
    }
    Ok(result)
}

fn load_simplified_characters(path: Option<&Path>) -> Result<FxHashSet<char>> {
    let mut characters = FxHashSet::default();
    let Some(path) = path else {
        return Ok(characters);
    };
    let input = BufReader::with_capacity(1024 * 1024, File::open(path)?);
    for line in input.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut chars = trimmed.chars();
        let Some(character) = chars.next() else {
            continue;
        };
        if chars.next().is_some() {
            bail!("simplified character file contains a non-single-character line: {trimmed:?}");
        }
        characters.insert(character);
    }
    if characters.is_empty() {
        bail!("simplified character file is empty: {}", path.display());
    }
    Ok(characters)
}

#[derive(Debug)]
struct ScoredPhrase {
    word: String,
    frequency: u64,
    pmi: f64,
    left_entropy: f64,
    right_entropy: f64,
}

#[derive(Debug, Default)]
struct ScoreReport {
    kept: usize,
    below_output_frequency: u64,
    simplified_rejected: u64,
}

#[allow(clippy::too_many_arguments)]
fn score_and_write(
    frequent_paths: &[PathBuf],
    candidates: &[Candidate],
    entropies: &[(f64, f64)],
    dictionary: &Dictionary,
    total_tokens: u64,
    min_output_frequency: u64,
    min_pmi: f64,
    min_entropy: f64,
    simplified_characters: &FxHashSet<char>,
    result_path: &Path,
    detail_path: &Path,
) -> Result<ScoreReport> {
    println!("[score] loading compact frequent-count index");
    let mut frequencies: FxHashMap<PackedKey, u64> = FxHashMap::default();
    for path in frequent_paths {
        let mut input = BufReader::with_capacity(8 * 1024 * 1024, File::open(path)?);
        while let Some((key, frequency)) = read_frequency_record(&mut input)? {
            frequencies.insert(key, frequency);
        }
    }
    println!("[score] {} frequent keys loaded", frequencies.len());
    let mut kept = Vec::new();
    let mut report = ScoreReport::default();
    for (candidate_id, candidate) in candidates.iter().enumerate() {
        if candidate.freq < min_output_frequency {
            report.below_output_frequency += 1;
            continue;
        }
        let ids = candidate.key.ids();
        let mut weakest_pmi = f64::INFINITY;
        let mut complete = true;
        for cut in 1..ids.len() {
            let left_key = PackedKey::from_ids(&ids[..cut])?;
            let right_key = PackedKey::from_ids(&ids[cut..])?;
            let Some(&left_frequency) = frequencies.get(&left_key) else {
                complete = false;
                break;
            };
            let Some(&right_frequency) = frequencies.get(&right_key) else {
                complete = false;
                break;
            };
            let pmi = ((candidate.freq as f64 * total_tokens as f64)
                / (left_frequency as f64 * right_frequency as f64))
                .log2();
            weakest_pmi = weakest_pmi.min(pmi);
        }
        if !complete || !weakest_pmi.is_finite() {
            continue;
        }
        let (left_entropy, right_entropy) = entropies[candidate_id];
        if weakest_pmi < min_pmi || left_entropy.min(right_entropy) < min_entropy {
            continue;
        }
        let redundant = [&ids[1..], &ids[..ids.len() - 1]].into_iter().any(|core| {
            PackedKey::from_ids(core)
                .ok()
                .and_then(|key| frequencies.get(&key).copied())
                .is_some_and(|core_frequency| candidate.freq as f64 / core_frequency as f64 >= 0.90)
        });
        if redundant {
            continue;
        }
        let word = dictionary.decode_key(candidate.key)?;
        if !simplified_characters.is_empty()
            && word
                .chars()
                .any(|character| simplified_characters.contains(&character))
        {
            report.simplified_rejected += 1;
            continue;
        }
        kept.push(ScoredPhrase {
            word,
            frequency: candidate.freq,
            pmi: weakest_pmi,
            left_entropy,
            right_entropy,
        });
    }
    kept.sort_by(|left, right| {
        right
            .frequency
            .cmp(&left.frequency)
            .then_with(|| right.word.chars().count().cmp(&left.word.chars().count()))
            .then_with(|| left.word.cmp(&right.word))
    });

    let result_partial = result_path.with_extension("txt.partial");
    let detail_partial = detail_path.with_extension("tsv.partial");
    let mut result = BufWriter::with_capacity(1024 * 1024, File::create(&result_partial)?);
    let mut detail = BufWriter::with_capacity(1024 * 1024, File::create(&detail_partial)?);
    writeln!(detail, "詞語\t詞頻\tPMI\t左熵\t右熵")?;
    for phrase in &kept {
        writeln!(result, "{}\t{}", phrase.word, phrase.frequency)?;
        writeln!(
            detail,
            "{}\t{}\t{:.4}\t{:.4}\t{:.4}",
            phrase.word, phrase.frequency, phrase.pmi, phrase.left_entropy, phrase.right_entropy
        )?;
    }
    result.flush()?;
    detail.flush()?;
    drop(result);
    drop(detail);
    replace_file(&result_partial, result_path)?;
    replace_file(&detail_partial, detail_path)?;
    report.kept = kept.len();
    println!("[score] {} phrases kept", report.kept);
    Ok(report)
}

fn for_each_token_run(
    path: &Path,
    progress: &ProgressBar,
    mut visit: impl FnMut(&[u32]) -> Result<()>,
) -> Result<()> {
    let mut input = BufReader::with_capacity(8 * 1024 * 1024, File::open(path)?);
    let mut run = Vec::with_capacity(1024);
    while let Some(id) = read_u32(&mut input)? {
        progress.inc(4);
        if id == BOUNDARY_TOKEN {
            if !run.is_empty() {
                visit(&run)?;
                run.clear();
            }
        } else {
            run.push(id);
        }
    }
    if !run.is_empty() {
        visit(&run)?;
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

fn write_frequency_record(output: &mut impl Write, key: PackedKey, frequency: u64) -> Result<()> {
    for word in key.words {
        output.write_all(&word.to_le_bytes())?;
    }
    output.write_all(&frequency.to_le_bytes())?;
    Ok(())
}

fn read_frequency_record(input: &mut impl Read) -> Result<Option<(PackedKey, u64)>> {
    let Some(first) = read_exact_or_eof::<8>(input)? else {
        return Ok(None);
    };
    let mut words = [0_u64; 4];
    words[0] = u64::from_le_bytes(first);
    for word in words.iter_mut().skip(1) {
        *word = u64::from_le_bytes(read_required::<8>(input)?);
    }
    let frequency = u64::from_le_bytes(read_required::<8>(input)?);
    Ok(Some((PackedKey { words }, frequency)))
}

fn write_context_record(output: &mut impl Write, key: ContextKey, frequency: u64) -> Result<()> {
    output.write_all(&key.candidate_id.to_le_bytes())?;
    output.write_all(&key.context.to_le_bytes())?;
    output.write_all(&[key.side])?;
    output.write_all(&frequency.to_le_bytes())?;
    Ok(())
}

fn read_context_record(input: &mut impl Read) -> Result<Option<(ContextKey, u64)>> {
    let Some(candidate) = read_exact_or_eof::<4>(input)? else {
        return Ok(None);
    };
    let context = u32::from_le_bytes(read_required::<4>(input)?);
    let side = read_required::<1>(input)?[0];
    let frequency = u64::from_le_bytes(read_required::<8>(input)?);
    Ok(Some((
        ContextKey {
            candidate_id: u32::from_le_bytes(candidate),
            context,
            side,
        },
        frequency,
    )))
}

fn write_entropy_record(
    output: &mut impl Write,
    candidate_id: u32,
    left: f64,
    right: f64,
) -> Result<()> {
    output.write_all(&candidate_id.to_le_bytes())?;
    output.write_all(&left.to_le_bytes())?;
    output.write_all(&right.to_le_bytes())?;
    Ok(())
}

fn read_entropy_record(input: &mut impl Read) -> Result<Option<(u32, f64, f64)>> {
    let Some(candidate) = read_exact_or_eof::<4>(input)? else {
        return Ok(None);
    };
    let left = f64::from_le_bytes(read_required::<8>(input)?);
    let right = f64::from_le_bytes(read_required::<8>(input)?);
    Ok(Some((u32::from_le_bytes(candidate), left, right)))
}

fn write_u32(output: &mut impl Write, value: u32) -> Result<()> {
    output.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn read_u32(input: &mut impl Read) -> Result<Option<u32>> {
    Ok(read_exact_or_eof::<4>(input)?.map(u32::from_le_bytes))
}

fn read_exact_or_eof<const N: usize>(input: &mut impl Read) -> Result<Option<[u8; N]>> {
    let mut bytes = [0_u8; N];
    let mut filled = 0;
    while filled < N {
        match input.read(&mut bytes[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => bail!("truncated binary record: expected {N} bytes, received {filled}"),
            Ok(read) => filled += read,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(Some(bytes))
}

fn read_required<const N: usize>(input: &mut impl Read) -> Result<[u8; N]> {
    let mut bytes = [0_u8; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn write_text_atomic(path: &Path, text: &str) -> Result<()> {
    let partial = path.with_extension("partial");
    fs::write(&partial, text)?;
    replace_file(&partial, path)
}

fn write_json_atomic(path: &Path, value: &impl Serialize) -> Result<()> {
    let partial = path.with_extension("partial");
    let mut output = BufWriter::new(File::create(&partial)?);
    serde_json::to_writer_pretty(&mut output, value)?;
    output.write_all(b"\n")?;
    output.flush()?;
    drop(output);
    replace_file(&partial, path)
}

fn replace_file(source: &Path, destination: &Path) -> Result<()> {
    remove_file_if_exists(destination)?;
    fs::rename(source, destination)?;
    Ok(())
}

fn remove_file_if_exists(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dictionary(words: &[&str]) -> Dictionary {
        let mut known_words = FxHashSet::default();
        let mut tokenizer_lookup = FxHashMap::default();
        let mut multi_tokens = Vec::new();
        let mut multi_lengths = Vec::new();
        for word in words {
            let id = MULTI_TOKEN_BASE + multi_tokens.len() as u32;
            let shared: Arc<str> = Arc::from(*word);
            known_words.insert(Arc::clone(&shared));
            tokenizer_lookup.insert(Arc::clone(&shared), id);
            multi_tokens.push(shared);
            multi_lengths.push(word.chars().count() as u8);
        }
        Dictionary {
            known_words,
            tokenizer_lookup,
            multi_tokens,
            multi_lengths,
            max_token_id: MULTI_TOKEN_BASE + words.len().saturating_sub(1) as u32,
            tokenizer_max_word_length: MAX_TOKEN_WIDTH,
        }
    }

    #[test]
    fn packed_key_round_trip_crosses_word_boundaries() {
        let ids = [
            1,
            TOKEN_LIMIT - 1,
            3_000_000,
            77,
            88,
            99,
            111,
            222,
            333,
            444,
        ];
        let key = PackedKey::from_ids(&ids).unwrap();
        assert_eq!(key.width(), ids.len());
        assert_eq!(key.ids(), ids);
    }

    #[test]
    fn tokenizer_uses_longest_dictionary_match_and_han_boundaries() {
        let dictionary = dictionary(&["香港", "香港政府", "政府"]);
        let mut bytes = Vec::new();
        let count = tokenize_text("香港政府，政府", 10, &dictionary, &mut bytes).unwrap();
        let mut input = bytes.as_slice();
        let mut ids = Vec::new();
        while let Some(id) = read_u32(&mut input).unwrap() {
            ids.push(id);
        }
        assert_eq!(count, 2);
        assert_eq!(
            ids,
            vec![
                dictionary.tokenizer_lookup["香港政府"],
                BOUNDARY_TOKEN,
                dictionary.tokenizer_lookup["政府"],
                BOUNDARY_TOKEN
            ]
        );
    }

    #[test]
    fn dynamic_programming_avoids_greedy_boundary_stealing() {
        let dictionary = dictionary(&["大孟買市", "大孟買", "市政", "機關"]);
        let mut bytes = Vec::new();
        tokenize_text("大孟買市政機關", 10, &dictionary, &mut bytes).unwrap();
        let mut input = bytes.as_slice();
        let mut ids = Vec::new();
        while let Some(id) = read_u32(&mut input).unwrap() {
            if id != BOUNDARY_TOKEN {
                ids.push(id);
            }
        }
        assert_eq!(
            ids,
            vec![
                dictionary.tokenizer_lookup["大孟買"],
                dictionary.tokenizer_lookup["市政"],
                dictionary.tokenizer_lookup["機關"],
            ]
        );
    }

    #[test]
    fn known_edge_extension_counts_identify_incomplete_fragments() {
        let dictionary = dictionary(&[
            "行政機關",
            "黨政機關",
            "專政機關",
            "黃碧雲",
            "黃碧嬌",
            "雲迪素",
            "雲迪克",
        ]);
        let mut counts = FxHashMap::default();
        for fragment in ["政機關", "黃碧", "雲迪"] {
            counts.insert(CharacterKey::from_text(fragment).unwrap(), [0, 0]);
        }
        count_known_edge_extensions(&mut counts, &dictionary.known_words, 10);
        assert!(counts[&CharacterKey::from_text("政機關").unwrap()][0] >= 3);
        assert!(counts[&CharacterKey::from_text("黃碧").unwrap()][1] >= 2);
        assert!(counts[&CharacterKey::from_text("雲迪").unwrap()][1] >= 2);
    }

    #[test]
    fn apriori_width_count_respects_character_limit() {
        let dictionary = dictionary(&["香港", "政府"]);
        let hk = dictionary.tokenizer_lookup["香港"];
        let gov = dictionary.tokenizer_lookup["政府"];
        let previous: FxHashSet<PackedKey> = [
            PackedKey::from_ids(&[hk]).unwrap(),
            PackedKey::from_ids(&[gov]).unwrap(),
        ]
        .into_iter()
        .collect();
        let mut counts = FxHashMap::default();
        count_run_width(&[hk, gov], 2, 4, &previous, &dictionary, &mut counts).unwrap();
        assert_eq!(counts[&PackedKey::from_ids(&[hk, gov]).unwrap()], 1);
        counts.clear();
        count_run_width(&[hk, gov], 2, 3, &previous, &dictionary, &mut counts).unwrap();
        assert!(counts.is_empty());
    }

    #[test]
    fn automaton_reports_overlapping_candidates() {
        let one = '甲' as u32 + 1;
        let two = '乙' as u32 + 1;
        let candidates = vec![
            Candidate {
                key: PackedKey::from_ids(&[one, two]).unwrap(),
                freq: 2,
                width: 2,
            },
            Candidate {
                key: PackedKey::from_ids(&[one, two, one]).unwrap(),
                freq: 1,
                width: 3,
            },
        ];
        let automaton = TokenAutomaton::build(&candidates);
        let mut contexts = FxHashMap::default();
        count_run_contexts(
            &[one, two, one, two],
            &candidates,
            &automaton,
            &mut contexts,
        );
        assert_eq!(
            contexts[&ContextKey {
                candidate_id: 0,
                context: BOUNDARY_TOKEN,
                side: LEFT_SIDE
            }],
            1
        );
        assert_eq!(
            contexts[&ContextKey {
                candidate_id: 0,
                context: one,
                side: RIGHT_SIDE
            }],
            1
        );
        assert_eq!(
            contexts[&ContextKey {
                candidate_id: 0,
                context: BOUNDARY_TOKEN,
                side: RIGHT_SIDE
            }],
            1
        );
        assert_eq!(
            contexts[&ContextKey {
                candidate_id: 1,
                context: two,
                side: RIGHT_SIDE
            }],
            1
        );
    }

    #[test]
    fn entropy_accumulator_matches_direct_entropy() {
        let total = 6;
        let sum = 3.0 * 3.0_f64.log2() + 2.0 * 2.0_f64.log2();
        let calculated = entropy_from_accumulator(total, sum);
        let direct = -[3.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0]
            .into_iter()
            .map(|p| p * f64::log2(p))
            .sum::<f64>();
        assert!((calculated - direct).abs() < 1e-12);
    }
}
