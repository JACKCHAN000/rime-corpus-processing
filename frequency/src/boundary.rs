//! Count complete-token spans, preserving multi-token input phrases.
use super::*;
use jieba_rs::Jieba;
use std::collections::HashSet;
use std::io::BufReader;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Default, Debug)]
struct Count {
    raw: u64,
    span: u64,
    token: u64,
}

fn is_fragment(known: bool, count: Count) -> bool {
    !known
        && count.raw >= 100
        && count.span < 100
        && count.span.saturating_mul(100) < count.raw
        && count.token == 0
}

fn count_text(text: &str, jieba: &Jieba, matcher: &AhoCorasick, counts: &mut [Count]) {
    // Split at real sentence separators only; never manufacture adjacent Han text.
    for sentence in text.split_inclusive(['。', '！', '？', '\n', '\r', '；']) {
        let mut boundaries = vec![false; sentence.len() + 1];
        let mut token_ends = vec![usize::MAX; sentence.len() + 1];
        for token in jieba.cut(sentence, false) {
            boundaries[token.byte_start] = true;
            boundaries[token.byte_end] = true;
            token_ends[token.byte_start] = token.byte_end;
        }
        for found in matcher.find_overlapping_iter(sentence.as_bytes()) {
            let count = &mut counts[found.pattern().as_usize()];
            count.raw += 1;
            if boundaries[found.start()] && boundaries[found.end()] {
                count.span += 1;
                if token_ends[found.start()] == found.end() {
                    count.token += 1;
                }
            }
        }
    }
}

pub(super) fn run(args: &Args, patterns: &[String]) -> Result<Vec<u64>> {
    if args.threads == 0 || args.threads > 64 {
        bail!("threads must be in 1..=64");
    }
    let mut jieba = Jieba::with_dict(&mut BufReader::new(File::open(
        args.tokenizer_dict.as_ref().unwrap(),
    )?))?;
    if let Some(path) = &args.user_dict {
        jieba.load_dict(&mut BufReader::new(File::open(path)?))?;
    }
    let denied: HashSet<String> = if let Some(path) = &args.denylist {
        fs::read_to_string(path)?
            .lines()
            .filter(|s| !s.is_empty() && !s.starts_with('#'))
            .map(str::to_owned)
            .collect()
    } else {
        HashSet::new()
    };
    let matcher = AhoCorasick::new(patterns)?;
    let file = File::open(&args.corpus)?;
    let size = file.metadata()?.len();
    let mut counts = vec![Count::default(); patterns.len()];
    if size > 0 {
        let mapped = unsafe { Mmap::map(&file) }?;
        let mut cuts = vec![0];
        for worker in 1..args.threads {
            let mut cut = mapped.len() * worker / args.threads;
            while cut > 0 && cut < mapped.len() && mapped[cut - 1] != b'\n' {
                cut += 1;
            }
            cuts.push(cut);
        }
        cuts.push(mapped.len());
        let processed = AtomicU64::new(0);
        let progress = ProgressBar::new(size);
        progress.set_style(ProgressStyle::with_template(
            "[{elapsed_precise}] {bytes}/{total_bytes} ETA {eta}",
        )?);
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::new();
            for range in cuts.windows(2) {
                let data = &mapped[range[0]..range[1]];
                let (jieba, matcher, processed, progress) =
                    (&jieba, &matcher, &processed, &progress);
                handles.push(scope.spawn(move || -> Result<Vec<Count>> {
                    let text = std::str::from_utf8(data).context("corpus must be UTF-8")?;
                    let mut local = vec![Count::default(); patterns.len()];
                    let mut pending = 0;
                    for line in text.split_inclusive('\n') {
                        count_text(line, jieba, matcher, &mut local);
                        pending += line.len() as u64;
                        if pending >= 1_000_000 {
                            let previous = processed.fetch_add(pending, Ordering::Relaxed);
                            progress.set_position(previous + pending);
                            if previous / 500_000_000 != (previous + pending) / 500_000_000 {
                                eprintln!("[boundary] {} / {} bytes", previous + pending, size);
                            }
                            pending = 0;
                        }
                    }
                    progress
                        .set_position(processed.fetch_add(pending, Ordering::Relaxed) + pending);
                    Ok(local)
                }));
            }
            for handle in handles {
                let local = handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("worker panicked"))??;
                for (total, part) in counts.iter_mut().zip(local) {
                    total.raw += part.raw;
                    total.span += part.span;
                    total.token += part.token;
                }
            }
            Ok(())
        })?;
        progress.finish();
    }
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut audit = BufWriter::new(File::create(args.output.with_extension("audit.tsv"))?);
    writeln!(
        audit,
        "term\traw_count\tspan_count\ttoken_count\trejected_count\tweight\treason"
    )?;
    let mut result = Vec::with_capacity(patterns.len());
    for (term, count) in patterns.iter().zip(counts) {
        // Conservative automatic removal: almost exclusively cut through known tokens,
        // absent from the independent lexicon. Keep other ambiguous phrases for review.
        let fragment = is_fragment(jieba.has_word(term), count);
        let reason = if denied.contains(term) {
            "denylist"
        } else if fragment {
            "boundary_fragment"
        } else if count.span == 0 {
            "no_valid_span"
        } else {
            "kept"
        };
        let weight = if denied.contains(term) || fragment {
            0
        } else {
            count.span
        };
        writeln!(
            audit,
            "{term}\t{}\t{}\t{}\t{}\t{weight}\t{reason}",
            count.raw,
            count.span,
            count.token,
            count.raw - count.span
        )?;
        result.push(weight);
    }
    audit.flush()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fragment_filter_requires_low_absolute_support_too() {
        assert!(is_fragment(
            false,
            Count {
                raw: 10000,
                span: 10,
                token: 0
            }
        ));
        assert!(!is_fragment(
            false,
            Count {
                raw: 100000,
                span: 474,
                token: 0
            }
        ));
        assert!(!is_fragment(
            true,
            Count {
                raw: 10000,
                span: 10,
                token: 0
            }
        ));
        assert!(!is_fragment(
            false,
            Count {
                raw: 10000,
                span: 10,
                token: 1
            }
        ));
    }
    fn tokenizer() -> Jieba {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/segmentation/dict.txt.big");
        let mut j = Jieba::with_dict(&mut BufReader::new(File::open(path).unwrap())).unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/segmentation/cantonese.txt");
        j.load_dict(&mut BufReader::new(File::open(path).unwrap()))
            .unwrap();
        j
    }
    #[test]
    fn rejects_cross_word_fragments_and_preserves_phrases() {
        let j = tokenizer();
        let terms = ["新成", "速成", "速成輸入法", "唔知", "做緊嘢"];
        let ac = AhoCorasick::new(terms).unwrap();
        let mut counts = vec![Count::default(); terms.len()];
        count_text("新成員加入。新成屋。公司新成立。最新成果。創新成果。市場快速成長。我使用速成輸入法。今天練習速成。你係咪用速成打字㗎？唔知。做緊嘢。", &j, &ac, &mut counts);
        assert_eq!(counts[0].raw, 5);
        assert_eq!(counts[0].span, 0);
        assert_eq!(counts[1].raw, 4);
        assert_eq!(counts[1].span, 3);
        for index in 2..5 {
            assert_eq!(counts[index].span, 1);
        }
    }
    #[test]
    fn offsets_and_repeated_occurrences() {
        let j = tokenizer();
        let ac = AhoCorasick::new(["香港", "速成", "港速"]).unwrap();
        let mut counts = vec![Count::default(); 3];
        count_text("𠮷🙂香港香港check速成\n香港。速成", &j, &ac, &mut counts);
        assert_eq!(counts[0].span, 3);
        assert_eq!(counts[1].span, 2);
        assert_eq!(counts[2].raw, 0);
    }
}
