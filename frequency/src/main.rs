use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use aho_corasick::AhoCorasick;
use anyhow::{bail, Context, Result};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use memmap2::Mmap;
mod boundary;

#[derive(Debug, Parser)]
#[command(about = "Count dictionary terms of any length in a large corpus with Aho-Corasick")]
struct Args {
    /// Independent Jieba dictionary; enables word-boundary counting instead of raw substrings.
    #[arg(long)]
    tokenizer_dict: Option<PathBuf>,
    /// Additional independent Cantonese lexicon in Jieba format.
    #[arg(long)]
    user_dict: Option<PathBuf>,
    /// Explicit rejected terms, one per line.
    #[arg(long)]
    denylist: Option<PathBuf>,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    /// UTF-8 corpus to scan once.
    #[arg(long)]
    corpus: PathBuf,

    /// Rime YAML or tab-separated term/code/frequency file.
    #[arg(long)]
    source: PathBuf,

    #[arg(long, default_value = "work/base.reprocessed.txt")]
    output: PathBuf,

    #[arg(long, default_value = "work/base.filtered.txt")]
    filtered_output: PathBuf,

    /// Filter entries whose new frequency is below this value.
    #[arg(long, default_value_t = 1)]
    low_frequency_threshold: u64,

    /// Apply this threshold when every character in the Rime code is identical.
    #[arg(long, default_value_t = 100)]
    same_code_filter_threshold: u64,

    /// Keep filtered entries in the main output with frequency 1.
    #[arg(long)]
    keep_filtered: bool,
}

#[derive(Debug)]
struct SourceDocument {
    lines: Vec<String>,
    has_rime_header: bool,
    entries_start: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    validate_args(&args)?;

    let document = read_source(&args.source)?;
    let patterns = collect_patterns(&document)?;
    println!("[patterns] {} unique CJK terms", patterns.len());

    let counts = if args.tokenizer_dict.is_some() {
        boundary::run(&args, &patterns)?
    } else {
        count_patterns(&args.corpus, &patterns)?
    };
    write_results(&args, &document, &patterns, &counts)?;
    Ok(())
}

fn validate_args(args: &Args) -> Result<()> {
    if args.tokenizer_dict.is_some() && args.keep_filtered {
        bail!("--keep-filtered would restore rejected fragments; omit it in boundary mode");
    }
    if args.tokenizer_dict.is_some() && args.low_frequency_threshold == 0 {
        bail!("boundary mode requires a positive low-frequency threshold");
    }
    if args.tokenizer_dict.is_none() && (args.user_dict.is_some() || args.denylist.is_some()) {
        bail!("--user-dict and --denylist require --tokenizer-dict");
    }
    if !args.corpus.is_file() {
        bail!("corpus not found: {}", args.corpus.display());
    }
    if !args.source.is_file() {
        bail!("source dictionary not found: {}", args.source.display());
    }
    let source = absolute(&args.source)?;
    let output = absolute(&args.output)?;
    let filtered = absolute(&args.filtered_output)?;
    if output == filtered {
        bail!("--output and --filtered-output must be different files");
    }
    if source == output || source == filtered {
        bail!("output files must not overwrite --source");
    }
    Ok(())
}

fn absolute(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(path))
    }
}

fn read_source(path: &Path) -> Result<SourceDocument> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("source dictionary is not valid UTF-8: {}", path.display()))?;
    let lines: Vec<String> = content.lines().map(str::to_owned).collect();
    let marker = lines.iter().position(|line| line.trim() == "...");
    Ok(SourceDocument {
        has_rime_header: marker.is_some(),
        entries_start: marker.map_or(0, |index| index + 1),
        lines,
    })
}

fn entry_fields(line: &str, line_number: usize) -> Result<Option<(&str, &str, u64)>> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return Ok(None);
    }
    let mut fields = line.split('\t');
    let term = fields.next().unwrap_or_default();
    let code = fields.next();
    let frequency = fields.next();
    if term.is_empty() || code.is_none() || frequency.is_none() || fields.next().is_some() {
        bail!("line {line_number} is not term<TAB>code<TAB>frequency: {line:?}");
    }
    let frequency = frequency
        .unwrap()
        .parse::<u64>()
        .with_context(|| format!("invalid frequency on line {line_number}"))?;
    Ok(Some((term, code.unwrap(), frequency)))
}

fn is_cjk(character: char) -> bool {
    matches!(
        character as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2EBEF | 0x30000..=0x323AF
    )
}

fn collect_patterns(document: &SourceDocument) -> Result<Vec<String>> {
    let mut patterns = Vec::new();
    let mut seen = HashMap::new();
    for (index, line) in document
        .lines
        .iter()
        .enumerate()
        .skip(document.entries_start)
    {
        let Some((term, _, _)) = entry_fields(line, index + 1)? else {
            continue;
        };
        if !term.is_empty() && term.chars().all(is_cjk) && !seen.contains_key(term) {
            seen.insert(term.to_owned(), patterns.len());
            patterns.push(term.to_owned());
        }
    }
    Ok(patterns)
}

fn count_patterns(corpus: &Path, patterns: &[String]) -> Result<Vec<u64>> {
    let mut counts = vec![0_u64; patterns.len()];
    if patterns.is_empty() {
        return Ok(counts);
    }

    let file = File::open(corpus).with_context(|| format!("cannot open {}", corpus.display()))?;
    let file_size = file.metadata()?.len();
    let mapped = unsafe { Mmap::map(&file) }.context("cannot memory-map corpus")?;
    let matcher = AhoCorasick::new(patterns).context("cannot build Aho-Corasick matcher")?;
    let progress = ProgressBar::new(file_size);
    progress.set_style(
        ProgressStyle::with_template(
            "[{elapsed_precise}] [{bar:30}] {bytes}/{total_bytes} ({eta})",
        )?
        .progress_chars("=>-"),
    );

    let mut matches = 0_u64;
    for found in matcher.find_overlapping_iter(&mapped) {
        counts[found.pattern().as_usize()] += 1;
        matches += 1;
        if matches.is_multiple_of(100_000) {
            progress.set_position(found.end() as u64);
        }
    }
    progress.finish_with_message("corpus scanned");
    println!("[count] {matches} total matches");
    Ok(counts)
}

fn write_results(
    args: &Args,
    document: &SourceDocument,
    patterns: &[String],
    counts: &[u64],
) -> Result<()> {
    if let Some(parent) = args
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    if let Some(parent) = args
        .filtered_output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }

    let frequencies: HashMap<&str, u64> = patterns
        .iter()
        .zip(counts)
        .map(|(term, &count)| (term.as_str(), count))
        .collect();
    let mut output = BufWriter::new(File::create(&args.output)?);
    let mut filtered_output = BufWriter::new(File::create(&args.filtered_output)?);

    if document.has_rime_header {
        for line in &document.lines[..document.entries_start] {
            writeln!(output, "{line}")?;
        }
    }

    let mut total = 0_u64;
    let mut kept = 0_u64;
    let mut filtered = 0_u64;
    let mut restored = 0_u64;
    for (index, line) in document
        .lines
        .iter()
        .enumerate()
        .skip(document.entries_start)
    {
        let Some((term, code, old_frequency)) = entry_fields(line, index + 1)? else {
            if document.has_rime_header {
                writeln!(output, "{line}")?;
            }
            continue;
        };
        let frequency = frequencies.get(term).copied().unwrap_or(0);
        let uniform_code = !code.is_empty()
            && code
                .chars()
                .all(|character| character == code.chars().next().unwrap());
        let should_filter = frequency < args.low_frequency_threshold
            || (uniform_code && frequency < args.same_code_filter_threshold);
        total += 1;
        if should_filter {
            writeln!(
                filtered_output,
                "{term}\t{code}\t{old_frequency}\t{frequency}"
            )?;
            filtered += 1;
            if args.keep_filtered {
                writeln!(output, "{term}\t{code}\t1")?;
                restored += 1;
            }
        } else {
            writeln!(output, "{term}\t{code}\t{frequency}")?;
            kept += 1;
        }
    }
    output.flush()?;
    filtered_output.flush()?;
    println!("[done] {total} entries; {kept} kept, {filtered} filtered, {restored} restored");
    println!("[done] output: {}", args.output.display());
    println!("[done] filtered: {}", args.filtered_output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_matches_are_counted() -> Result<()> {
        let patterns = vec!["香港".to_owned(), "香港香".to_owned(), "中文".to_owned()];
        let matcher = AhoCorasick::new(&patterns)?;
        let mut counts = vec![0_u64; patterns.len()];
        for found in matcher.find_overlapping_iter("香港香港香中文".as_bytes()) {
            counts[found.pattern().as_usize()] += 1;
        }
        assert_eq!(counts, vec![2, 2, 1]);
        Ok(())
    }

    #[test]
    fn rime_header_and_patterns_are_detected() -> Result<()> {
        let document = SourceDocument {
            lines: vec![
                "---".to_owned(),
                "name: test".to_owned(),
                "...".to_owned(),
                "香港\thk\t1".to_owned(),
                "單\ts\t1".to_owned(),
                "這是一條很長的詞語\tlong\t1".to_owned(),
                "# comment".to_owned(),
            ],
            has_rime_header: true,
            entries_start: 3,
        };
        assert_eq!(
            collect_patterns(&document)?,
            vec!["香港", "單", "這是一條很長的詞語"]
        );
        Ok(())
    }
}
