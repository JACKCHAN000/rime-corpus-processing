#!/usr/bin/env python3
"""Process the local HK content corpus and mine unknown words/phrases.

The n-gram stages use SQLite so their memory use is bounded even for multi-GiB
corpora.  The work database is retained by default and lets completed stages be
reused after a failure.
"""

from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import heapq
import importlib.util
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path


HAN_RUN = re.compile(r"[㐀-䶿一-鿿豈-﫿\U00020000-\U0002EBEF\U00030000-\U000323AF]+")
BOUNDARY = "<B>"
SEPARATOR = "\x1f"  # Cannot occur in normalized Han tokens.
STATE_VERSION = 2
RUST_BACKEND_VERSION = "yue-phrase-miner-v3"
TOKENIZER_EXCLUDED_RIME_DICTIONARIES = {
    "correlation.dict.yaml",
    "emoji.dict.yaml",
    "poetry.dict.yaml",
    "suggestion_one.dict.yaml",
    "suggestion_two.dict.yaml",
}
FUNCTION_WORDS = {
    "嘅", "係", "喺", "咗", "唔", "呢", "嗰", "啲", "嚟", "冇", "都", "就", "而", "與", "和", "及", "或", "的", "地", "得", "了", "着", "過", "在", "為", "是", "有", "被", "把", "由", "從", "向", "於", "以", "同", "跟", "一", "個", "一個", "其", "之", "所",
}


def normalize(text: object) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).strip() if isinstance(text, str) else ""


def iter_yue(dataset_dir: Path, dataset_pattern: str = "*.csv"):
    """Yield CSV text rows in bounded PyArrow batches."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv
    import pyarrow.dataset as ds
    from tqdm import tqdm

    csv_paths = sorted(path for path in dataset_dir.glob(dataset_pattern) if path.is_file())
    if not csv_paths:
        raise FileNotFoundError(f"No files matching {dataset_pattern!r} found in: {dataset_dir}")
    csv_format = ds.CsvFileFormat(
        parse_options=pacsv.ParseOptions(delimiter="\x1f", quote_char=False),
        read_options=pacsv.ReadOptions(skip_rows=1, column_names=["text"], block_size=16 << 20, use_threads=True),
        convert_options=pacsv.ConvertOptions(column_types={"text": pa.string()}, check_utf8=False),
    )
    print(f"Reading {len(csv_paths)} CSV files with PyArrow: {dataset_dir}", flush=True)
    scanner = ds.dataset([str(path) for path in csv_paths], format=csv_format).scanner(columns=["text"], batch_size=65_536, use_threads=True)
    total_bytes = sum(path.stat().st_size for path in csv_paths)
    with tqdm(total=total_bytes, desc="Preprocessing CSV", unit="B", unit_scale=True, unit_divisor=1024, dynamic_ncols=True) as progress:
        for batch in scanner.to_batches():
            text_column = batch.column(0)
            progress.update((pc.sum(pc.binary_length(text_column)).as_py() or 0) + batch.num_rows)
            yield from text_column.to_pylist()
        if progress.n < total_bytes:
            progress.update(total_bytes - progress.n)


def iter_corpus_lines(path: Path, description: str):
    """Yield decoded corpus lines with byte-level progress."""
    from tqdm import tqdm

    with path.open("rb") as corpus, tqdm(total=path.stat().st_size, desc=description, unit="B", unit_scale=True, unit_divisor=1024, dynamic_ncols=True) as progress:
        for raw_line in corpus:
            progress.update(len(raw_line))
            yield raw_line.decode("utf-8", errors="replace")


def load_dictionary_words(paths: list[Path]) -> set[str]:
    words: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                word = normalize(line.rstrip("\r\n").split("\t", 1)[0])
                if word:
                    words.add(word)
    return words


def load_rime_yaml_words(paths: tuple[Path, ...]) -> set[str]:
    words: set[str] = set()
    for path in paths:
        in_entries = False
        with path.open(encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                stripped = line.rstrip("\r\n")
                if not in_entries:
                    in_entries = stripped.strip() == "..."
                    continue
                if not stripped or stripped.lstrip().startswith("#"):
                    continue
                word = normalize(stripped.split("\t", 1)[0])
                if word:
                    words.add(word)
    return words


def minhash_signature(text: str) -> tuple[int, ...]:
    hashes = {int.from_bytes(hashlib.blake2b(text[i:i + 3].encode(), digest_size=8).digest(), "little") for i in range(len(text) - 2)}
    return tuple(heapq.nsmallest(8, hashes))


def is_near_duplicate(sentence: str, accepted: list[str], fingerprints: list[tuple[int, ...]], buckets: dict[tuple[int, int], list[int]]) -> bool:
    if len(sentence) < 12:
        fingerprints.append(())
        return False
    fp = minhash_signature(sentence)
    candidates: set[int] = set()
    keys = list(zip(fp, fp[1:]))
    for key in keys:
        candidates.update(buckets.get(key, ())[-24:])
    for idx in candidates:
        old = accepted[idx]
        if min(len(sentence), len(old)) / max(len(sentence), len(old)) >= 0.85 and SequenceMatcher(None, sentence, old).ratio() >= 0.90:
            return True
    idx = len(accepted)
    fingerprints.append(fp)
    for key in keys:
        bucket = buckets[key]
        bucket.append(idx)
        if len(bucket) > 24:
            del bucket[0]
    return False


def segment(run: str, words_by_length: dict[int, set[str]], lengths: list[int]) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(run):
        token = run[pos]
        for length in lengths:
            if pos + length <= len(run) and run[pos:pos + length] in words_by_length[length]:
                token = run[pos:pos + length]
                break
        tokens.append(token)
        pos += len(token)
    return tokens


def token_runs(sentence: str, words_by_length: dict[int, set[str]], lengths: list[int]):
    for run in HAN_RUN.findall(sentence):
        yield segment(run, words_by_length, lengths)


def encode_seq(tokens: tuple[str, ...] | list[str]) -> str:
    return SEPARATOR.join(tokens)


def decode_seq(sequence: str) -> tuple[str, ...]:
    return tuple(sequence.split(SEPARATOR))


def save_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def open_database(path: Path, cache_mib: int) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute(f"PRAGMA cache_size=-{cache_mib * 1024}")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS counts (
            width INTEGER NOT NULL, sequence TEXT NOT NULL, freq INTEGER NOT NULL,
            PRIMARY KEY (width, sequence)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS frequent (
            width INTEGER NOT NULL, sequence TEXT NOT NULL, freq INTEGER NOT NULL,
            PRIMARY KEY (width, sequence)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS candidates (
            width INTEGER NOT NULL, sequence TEXT NOT NULL, freq INTEGER NOT NULL,
            PRIMARY KEY (width, sequence)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS contexts (
            side TEXT NOT NULL, width INTEGER NOT NULL, sequence TEXT NOT NULL,
            context TEXT NOT NULL, freq INTEGER NOT NULL,
            PRIMARY KEY (side, width, sequence, context)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS scored (
            width INTEGER NOT NULL, sequence TEXT NOT NULL, freq INTEGER NOT NULL,
            pmi REAL NOT NULL, left_entropy REAL NOT NULL, right_entropy REAL NOT NULL,
            kept INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (width, sequence)
        ) WITHOUT ROWID;
    """)
    return connection


def flush_counts(counter: Counter[str], connection: sqlite3.Connection, width: int) -> None:
    if not counter:
        return
    connection.executemany(
        "INSERT INTO counts(width, sequence, freq) VALUES (?, ?, ?) ON CONFLICT(width, sequence) DO UPDATE SET freq = freq + excluded.freq",
        ((width, seq, freq) for seq, freq in counter.items()),
    )
    connection.commit()
    counter.clear()


def flush_contexts(counter: Counter[tuple[str, int, str, str]], connection: sqlite3.Connection) -> None:
    if not counter:
        return
    connection.executemany(
        "INSERT INTO contexts(side, width, sequence, context, freq) VALUES (?, ?, ?, ?, ?) ON CONFLICT(side, width, sequence, context) DO UPDATE SET freq = freq + excluded.freq",
        ((side, width, seq, context, freq) for (side, width, seq, context), freq in counter.items()),
    )
    connection.commit()
    counter.clear()


@functools.lru_cache(maxsize=250_000)
def has_frequent(connection: sqlite3.Connection, width: int, sequence: str) -> bool:
    return connection.execute("SELECT 1 FROM frequent WHERE width = ? AND sequence = ?", (width, sequence)).fetchone() is not None


def count_widths(corpus_path: Path, connection: sqlite3.Connection, state: dict, words_by_length: dict[int, set[str]], lengths: list[int], max_n: int, threshold: int, batch_keys: int) -> int:
    total_tokens = int(state.get("total_tokens", 0))
    if state.get("counting_complete"):
        print("N-gram counting: using completed SQLite stages", flush=True)
        return total_tokens
    completed = set(state.get("completed_widths", []))
    for width in range(1, max_n + 1):
        if width in completed:
            print(f"token width={width}: using completed SQLite stage", flush=True)
            continue
        # An interrupted stage has no completion marker, so discard its partial
        # aggregate before recounting it. Completed earlier widths remain reusable.
        connection.execute("DELETE FROM counts WHERE width = ?", (width,))
        connection.execute("DELETE FROM frequent WHERE width = ?", (width,))
        connection.commit()
        has_frequent.cache_clear()
        counts: Counter[str] = Counter()
        if width == 1:
            total_tokens = 0
        for sentence in iter_corpus_lines(corpus_path, f"Counting width {width}"):
            for tokens in token_runs(sentence, words_by_length, lengths):
                if width == 1:
                    total_tokens += len(tokens)
                for i in range(len(tokens) - width + 1):
                    seq_tokens = tuple(tokens[i:i + width])
                    if sum(map(len, seq_tokens)) > max_n:
                        continue
                    sequence = encode_seq(seq_tokens)
                    if width == 1 or (has_frequent(connection, width - 1, encode_seq(seq_tokens[:-1])) and has_frequent(connection, width - 1, encode_seq(seq_tokens[1:]))):
                        counts[sequence] += 1
                        if len(counts) >= batch_keys:
                            flush_counts(counts, connection, width)
        flush_counts(counts, connection, width)
        connection.execute("INSERT INTO frequent(width, sequence, freq) SELECT width, sequence, freq FROM counts WHERE width = ? AND freq > ?", (width, threshold))
        connection.commit()
        has_frequent.cache_clear()
        candidate_count = connection.execute("SELECT COUNT(*) FROM frequent WHERE width = ?", (width,)).fetchone()[0]
        print(f"token width={width}: {candidate_count:,} frequent candidates", flush=True)
        completed.add(width)
        state["completed_widths"] = sorted(completed)
        state["total_tokens"] = total_tokens
        save_state(Path(state["state_path"]), state)
        if not candidate_count:
            break
    state["counting_complete"] = True
    save_state(Path(state["state_path"]), state)
    return total_tokens


def build_candidates(connection: sqlite3.Connection, state: dict, known: set[str], min_n: int, max_n: int) -> int:
    if state.get("candidates_complete"):
        return connection.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
    is_candidate.cache_clear()
    connection.execute("DELETE FROM candidates")
    for width, sequence, freq in connection.execute("SELECT width, sequence, freq FROM frequent WHERE width >= 2"):
        tokens = decode_seq(sequence)
        word = "".join(tokens)
        if min_n <= len(word) <= max_n and word not in known and tokens[0] not in FUNCTION_WORDS and tokens[-1] not in FUNCTION_WORDS:
            connection.execute("INSERT INTO candidates(width, sequence, freq) VALUES (?, ?, ?)", (width, sequence, freq))
    connection.commit()
    is_candidate.cache_clear()
    state["candidates_complete"] = True
    save_state(Path(state["state_path"]), state)
    return connection.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]


@functools.lru_cache(maxsize=250_000)
def is_candidate(connection: sqlite3.Connection, width: int, sequence: str) -> bool:
    return connection.execute("SELECT 1 FROM candidates WHERE width = ? AND sequence = ?", (width, sequence)).fetchone() is not None


def collect_contexts(corpus_path: Path, connection: sqlite3.Connection, state: dict, words_by_length: dict[int, set[str]], lengths: list[int], max_n: int, batch_keys: int) -> None:
    if state.get("contexts_complete"):
        print("Collecting contexts: using completed SQLite stage", flush=True)
        return
    connection.execute("DELETE FROM contexts")
    connection.commit()
    buffer: Counter[tuple[str, int, str, str]] = Counter()
    for sentence in iter_corpus_lines(corpus_path, "Collecting contexts"):
        for tokens in token_runs(sentence, words_by_length, lengths):
            for i in range(len(tokens)):
                for width in range(2, min(max_n, len(tokens) - i) + 1):
                    seq_tokens = tuple(tokens[i:i + width])
                    if sum(map(len, seq_tokens)) > max_n:
                        break
                    sequence = encode_seq(seq_tokens)
                    if not is_candidate(connection, width, sequence):
                        continue
                    buffer[("L", width, sequence, tokens[i - 1] if i else BOUNDARY)] += 1
                    end = i + width
                    buffer[("R", width, sequence, tokens[end] if end < len(tokens) else BOUNDARY)] += 1
                    if len(buffer) >= batch_keys:
                        flush_contexts(buffer, connection)
    flush_contexts(buffer, connection)
    state["contexts_complete"] = True
    save_state(Path(state["state_path"]), state)


def context_entropy(connection: sqlite3.Connection, side: str, width: int, sequence: str) -> float:
    values = [row[0] for row in connection.execute("SELECT freq FROM contexts WHERE side = ? AND width = ? AND sequence = ?", (side, width, sequence))]
    total = sum(values)
    return -sum((n / total) * math.log2(n / total) for n in values) if total else 0.0


def score_candidates(
    connection: sqlite3.Connection,
    state: dict,
    total_tokens: int,
    min_output_frequency: int,
    min_pmi: float,
    min_entropy: float,
) -> None:
    if state.get("scoring_complete"):
        print("Scoring candidates: using completed SQLite stage", flush=True)
        return
    connection.execute("DELETE FROM scored")
    for width, sequence, freq in connection.execute("SELECT width, sequence, freq FROM candidates"):
        tokens = decode_seq(sequence)
        pmi_parts = []
        for cut in range(1, len(tokens)):
            left = connection.execute("SELECT freq FROM counts WHERE width = ? AND sequence = ?", (cut, encode_seq(tokens[:cut]))).fetchone()
            right_width = len(tokens) - cut
            right = connection.execute("SELECT freq FROM counts WHERE width = ? AND sequence = ?", (right_width, encode_seq(tokens[cut:]))).fetchone()
            if left is None or right is None:
                pmi_parts = []
                break
            pmi_parts.append(math.log2((freq * total_tokens) / (left[0] * right[0])))
        if not pmi_parts:
            continue
        left_entropy = context_entropy(connection, "L", width, sequence)
        right_entropy = context_entropy(connection, "R", width, sequence)
        if (
            freq >= min_output_frequency
            and min(pmi_parts) >= min_pmi
            and min(left_entropy, right_entropy) >= min_entropy
        ):
            connection.execute("INSERT INTO scored(width, sequence, freq, pmi, left_entropy, right_entropy) VALUES (?, ?, ?, ?, ?, ?)", (width, sequence, freq, min(pmi_parts), left_entropy, right_entropy))
    connection.commit()
    state["scoring_complete"] = True
    save_state(Path(state["state_path"]), state)


def mark_nonredundant(connection: sqlite3.Connection) -> int:
    connection.execute("UPDATE scored SET kept = 0")
    for width, sequence, freq in connection.execute("SELECT width, sequence, freq FROM scored ORDER BY length(replace(sequence, char(31), '')), freq DESC"):
        tokens = decode_seq(sequence)
        redundant = False
        for core in (tokens[1:], tokens[:-1]):
            row = connection.execute("SELECT freq FROM counts WHERE width = ? AND sequence = ?", (len(core), encode_seq(core))).fetchone()
            if row and freq / row[0] >= 0.90:
                redundant = True
                break
        if not redundant:
            connection.execute("UPDATE scored SET kept = 1 WHERE width = ? AND sequence = ?", (width, sequence))
    connection.commit()
    return connection.execute("SELECT COUNT(*) FROM scored WHERE kept = 1").fetchone()[0]


def file_signature(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _find_opencc_assets(explicit_dictionary: Path | None) -> tuple[Path, Path | None]:
    """Locate OpenCC's STCharacters dictionary and its dictionary converter."""
    if explicit_dictionary is not None:
        dictionary = explicit_dictionary.resolve()
        if not dictionary.is_file():
            raise FileNotFoundError(f"OpenCC character dictionary not found: {dictionary}")
    else:
        dictionary = None

    package_dir = None
    spec = importlib.util.find_spec("opencc")
    if spec is not None and spec.origin:
        package_dir = Path(spec.origin).resolve().parent
    package_dictionary = (
        package_dir / "clib" / "share" / "opencc" / "STCharacters.ocd2"
        if package_dir is not None
        else None
    )
    converter_candidates = []
    if package_dir is not None:
        converter_candidates.extend(
            (
                package_dir / "clib" / "bin" / "opencc_dict.exe",
                package_dir / "clib" / "bin" / "opencc_dict",
            )
        )
    converter_command = shutil.which("opencc_dict")
    if converter_command:
        converter_candidates.append(Path(converter_command))
    converter = next((path.resolve() for path in converter_candidates if path.is_file()), None)

    if dictionary is None and package_dictionary is not None and package_dictionary.is_file():
        dictionary = package_dictionary.resolve()
    if dictionary is None:
        program_roots = tuple(
            Path(value)
            for name in ("ProgramFiles(x86)", "ProgramFiles")
            if (value := os.environ.get(name))
        )
        installed = [
            path
            for root in program_roots
            for path in root.glob("Rime/weasel-*/data/opencc/STCharacters.ocd2")
            if path.is_file()
        ]
        if installed:
            dictionary = max(installed, key=lambda path: path.stat().st_mtime_ns).resolve()
    if dictionary is None:
        raise RuntimeError(
            "Cannot locate OpenCC STCharacters.ocd2. Install Python opencc or pass "
            "--opencc-character-dictionary. Use --no-filter-simplified only to disable this filter."
        )
    if dictionary.suffix.lower() not in {".txt", ".tsv"} and converter is None:
        raise RuntimeError(
            f"Located {dictionary}, but cannot locate opencc_dict to export it. "
            "Install Python opencc or pass a text STCharacters dictionary."
        )
    return dictionary, converter


def _parse_simplified_only_characters(mapping_path: Path) -> set[str]:
    """Return only unambiguous Simplified source characters from STCharacters.

    OpenCC lists all legal Traditional alternatives.  A source character is
    considered Simplified-only only when that exact glyph is absent from its
    alternatives.  This deliberately retains ambiguous Traditional-valid
    glyphs such as 台、里、后、干、云.
    """
    simplified: set[str] = set()
    with mapping_path.open(encoding="utf-8-sig", errors="strict") as source:
        for line in source:
            line = line.strip()
            if not line or line.startswith("#") or "\t" not in line:
                continue
            character, alternatives = line.split("\t", 1)
            targets = alternatives.split()
            if len(character) == 1 and targets and character not in targets:
                simplified.add(character)
    if len(simplified) < 1_000:
        raise RuntimeError(
            f"OpenCC character mapping yielded only {len(simplified)} Simplified-only characters; "
            "the dictionary format may be incompatible."
        )
    return simplified


def export_simplified_characters(
    cache_dir: Path,
    explicit_dictionary: Path | None,
) -> tuple[Path, set[str], dict[str, object]]:
    """Export a cached, conservative one-character-per-line Simplified set."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dictionary, converter = _find_opencc_assets(explicit_dictionary)
    characters_path = cache_dir / "simplified_only_characters.opencc.txt"
    mapping_path = cache_dir / "STCharacters.opencc.txt"
    metadata_path = cache_dir / "simplified_only_characters.meta.json"
    sources = {"dictionary": file_signature(dictionary)}
    if converter is not None:
        sources["converter"] = file_signature(converter)
    if characters_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("sources") == sources:
            characters = {
                line.strip()
                for line in characters_path.read_text(encoding="utf-8").splitlines()
                if len(line.strip()) == 1 and not line.startswith("#")
            }
            if len(characters) == metadata.get("character_count"):
                print(
                    f"Reusing OpenCC Simplified-only character cache ({len(characters):,} chars): "
                    f"{characters_path}",
                    flush=True,
                )
                return characters_path, characters, metadata

    source_mapping = dictionary
    if dictionary.suffix.lower() not in {".txt", ".tsv"}:
        assert converter is not None
        temporary_mapping = mapping_path.with_suffix(".tmp")
        subprocess.run(
            [
                str(converter),
                "-i", str(dictionary),
                "-o", str(temporary_mapping),
                "-f", "ocd2",
                "-t", "text",
            ],
            check=True,
        )
        os.replace(temporary_mapping, mapping_path)
        source_mapping = mapping_path
    characters = _parse_simplified_only_characters(source_mapping)
    temporary = characters_path.with_suffix(".tmp")
    digest = hashlib.sha256()
    with temporary.open("wb") as output:
        for character in sorted(characters, key=ord):
            encoded = character.encode("utf-8") + b"\n"
            output.write(encoded)
            digest.update(encoded)
    os.replace(temporary, characters_path)
    metadata = {
        "format": "opencc-simplified-only-characters-v1",
        "rule": "source glyph is absent from all STCharacters Traditional alternatives",
        "sources": sources,
        "character_count": len(characters),
        "content_sha256": digest.hexdigest(),
    }
    save_state(metadata_path, metadata)
    print(
        f"Exported {len(characters):,} OpenCC Simplified-only characters: {characters_path}",
        flush=True,
    )
    return characters_path, characters, metadata


def corpus_fingerprint(path: Path) -> dict[str, object]:
    """Return a cheap but content-sensitive fingerprint for a multi-GiB corpus."""
    stat = path.stat()
    sample_size = 1 << 20
    digest = hashlib.sha256()
    with path.open("rb") as corpus:
        digest.update(corpus.read(sample_size))
        if stat.st_size > sample_size:
            corpus.seek(max(0, stat.st_size - sample_size))
            digest.update(corpus.read(sample_size))
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "head_tail_sha256": digest.hexdigest(),
    }


def export_known_words(
    known: set[str],
    source_paths: tuple[Path, ...],
    cache_dir: Path,
) -> tuple[Path, str]:
    """Create a deterministic normalized word list for the Rust tokenizer."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    words_path = cache_dir / "known_words.normalized.txt"
    metadata_path = cache_dir / "known_words.meta.json"
    sources = [file_signature(path) for path in sorted(source_paths)]
    if words_path.is_file() and words_path.stat().st_size and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("sources") == sources and metadata.get("word_count") == len(known):
            print(f"Reusing normalized known-word cache: {words_path}", flush=True)
            return words_path, str(metadata["content_sha256"])

    temporary = words_path.with_suffix(".tmp")
    digest = hashlib.sha256()
    with temporary.open("wb") as output:
        for word in sorted(known):
            encoded = word.encode("utf-8") + b"\n"
            output.write(encoded)
            digest.update(encoded)
    os.replace(temporary, words_path)
    metadata = {
        "format": "normalized-known-words-v1",
        "sources": sources,
        "word_count": len(known),
        "content_sha256": digest.hexdigest(),
    }
    save_state(metadata_path, metadata)
    print(f"Exported {len(known):,} normalized known words: {words_path}", flush=True)
    return words_path, digest.hexdigest()


def export_tokenizer_words(
    plain_paths: tuple[Path, ...],
    rime_paths: tuple[Path, ...],
    cache_dir: Path,
    max_word_length: int,
) -> tuple[Path, str, int]:
    """Export only trusted lexical entries used to establish token boundaries."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    words_path = cache_dir / "tokenizer_words.normalized.txt"
    metadata_path = cache_dir / "tokenizer_words.meta.json"
    source_paths = (*plain_paths, *rime_paths)
    sources = [file_signature(path) for path in sorted(source_paths)]
    if words_path.is_file() and words_path.stat().st_size and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("sources") == sources
            and metadata.get("max_word_length") == max_word_length
        ):
            print(f"Reusing trusted tokenizer-word cache: {words_path}", flush=True)
            return (
                words_path,
                str(metadata["content_sha256"]),
                int(metadata["exported_rows"]),
            )

    temporary = words_path.with_suffix(".tmp")
    digest = hashlib.sha256()
    exported_rows = 0
    with temporary.open("wb") as output:
        for path in plain_paths:
            with path.open(encoding="utf-8-sig", errors="replace") as source:
                for line in source:
                    word = normalize(line.rstrip("\r\n").split("\t", 1)[0])
                    if not (2 <= len(word) <= max_word_length):
                        continue
                    encoded = word.encode("utf-8") + b"\n"
                    output.write(encoded)
                    digest.update(encoded)
                    exported_rows += 1
        for path in rime_paths:
            in_entries = False
            with path.open(encoding="utf-8-sig", errors="replace") as source:
                for line in source:
                    stripped = line.rstrip("\r\n")
                    if not in_entries:
                        in_entries = stripped.strip() == "..."
                        continue
                    if not stripped or stripped.lstrip().startswith("#"):
                        continue
                    word = normalize(stripped.split("\t", 1)[0])
                    if not (2 <= len(word) <= max_word_length):
                        continue
                    encoded = word.encode("utf-8") + b"\n"
                    output.write(encoded)
                    digest.update(encoded)
                    exported_rows += 1
    os.replace(temporary, words_path)
    metadata = {
        "format": "trusted-tokenizer-words-v1",
        "sources": sources,
        "max_word_length": max_word_length,
        "excluded_rime_dictionaries": sorted(TOKENIZER_EXCLUDED_RIME_DICTIONARIES),
        "exported_rows": exported_rows,
        "content_sha256": digest.hexdigest(),
    }
    save_state(metadata_path, metadata)
    print(
        f"Exported {exported_rows:,} trusted tokenizer rows: {words_path}",
        flush=True,
    )
    return words_path, digest.hexdigest(), exported_rows


def ensure_rust_backend(root: Path) -> Path:
    crate_dir = root / "yue-phrase-miner"
    manifest = crate_dir / "Cargo.toml"
    lockfile = crate_dir / "Cargo.lock"
    source = crate_dir / "src" / "main.rs"
    executable_name = "yue-phrase-miner.exe" if os.name == "nt" else "yue-phrase-miner"
    executable = crate_dir / "target" / "release" / executable_name
    newest_source = max(
        manifest.stat().st_mtime_ns,
        source.stat().st_mtime_ns,
        lockfile.stat().st_mtime_ns,
    )
    if not executable.is_file() or executable.stat().st_mtime_ns < newest_source:
        print("Building optimized Rust phrase-miner backend ...", flush=True)
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "--manifest-path", str(manifest)],
            cwd=root,
            check=True,
        )
    return executable


def run_rust_backend(
    args: argparse.Namespace,
    root: Path,
    output_dir: Path,
    work_dir: Path,
    corpus_path: Path,
    known_words_path: Path,
    known_words_digest: str,
    tokenizer_words_path: Path,
    tokenizer_words_digest: str,
    simplified_characters_path: Path | None,
) -> dict:
    executable = ensure_rust_backend(root)
    backend_work_dir = work_dir / RUST_BACKEND_VERSION
    fingerprint_payload = {
        "backend": RUST_BACKEND_VERSION,
        "corpus": corpus_fingerprint(corpus_path),
        "known_words_sha256": known_words_digest,
        "tokenizer_words_sha256": tokenizer_words_digest,
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    command = [
        str(executable),
        "--corpus", str(corpus_path),
        "--known-words", str(known_words_path),
        "--tokenizer-words", str(tokenizer_words_path),
        "--work-dir", str(backend_work_dir),
        "--output-dir", str(output_dir),
        "--input-fingerprint", fingerprint,
        "--min-n", str(args.min_n),
        "--max-n", str(args.max_n),
        "--tokenizer-max-word-length", str(args.tokenizer_max_word_length),
        "--min-known-extensions", str(args.min_known_extensions),
        "--min-frequency-exclusive", str(args.min_frequency_exclusive),
        "--min-output-frequency", str(args.min_output_frequency),
        f"--min-pmi={args.min_pmi}",
        f"--min-entropy={args.min_entropy}",
        "--threads", str(args.threads),
        "--map-keys", str(args.rust_map_keys),
        "--shards", str(args.shards),
    ]
    if simplified_characters_path is not None:
        command.extend(("--simplified-characters", str(simplified_characters_path)))
    if args.restart:
        command.append("--restart")
    subprocess.run(command, cwd=root, check=True)
    return json.loads((backend_work_dir / "backend-report.json").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to REPOSITORY/out/phrase-mining)",
    )
    ap.add_argument("--dataset-dir", type=Path, required=True, help="Directory containing the source CSV files")
    ap.add_argument("--dataset-pattern", default="*.csv")
    ap.add_argument(
        "--rime-dictionary-dir",
        type=Path,
        required=True,
        help="Directory containing the installed Rime *.yaml dictionaries",
    )
    ap.add_argument(
        "--dictionary",
        type=Path,
        action="append",
        default=[],
        help="Optional extra tab-separated known-word file; may be repeated",
    )
    ap.add_argument("--min-n", type=int, default=2)
    ap.add_argument("--max-n", type=int, default=10)
    ap.add_argument(
        "--min-frequency-exclusive",
        type=int,
        default=20,
        help="Internal counting threshold; keep below the final output frequency so checkpoints stay reusable",
    )
    ap.add_argument(
        "--min-output-frequency",
        type=int,
        default=100,
        help="Inclusive frequency threshold for final phrases (default: >=100)",
    )
    ap.add_argument("--min-pmi", type=float, default=4.0)
    ap.add_argument("--min-entropy", type=float, default=1.5)
    ap.add_argument(
        "--filter-simplified",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove phrases containing unambiguous Simplified-only OpenCC characters",
    )
    ap.add_argument(
        "--opencc-character-dictionary",
        type=Path,
        help="Optional STCharacters.ocd2 or exported text dictionary; auto-detected by default",
    )
    ap.add_argument(
        "--backend",
        choices=("rust", "sqlite"),
        default="rust",
        help="Counting backend; Rust is the scalable default and SQLite is retained for comparison",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        help="Checkpoint/temp directory (defaults to REPOSITORY/work/phrase-mining)",
    )
    ap.add_argument("--batch-keys", type=int, default=100_000, help="Maximum distinct keys buffered before SQLite flush")
    ap.add_argument("--sqlite-cache-mib", type=int, default=128, help="SQLite page cache per process in MiB")
    ap.add_argument("--threads", type=int, default=0, help="Rust worker count; zero chooses automatically")
    ap.add_argument("--rust-map-keys", type=int, default=500_000, help="Distinct keys buffered per Rust worker")
    ap.add_argument("--shards", type=int, default=256, help="Power-of-two Rust aggregation shard count")
    ap.add_argument(
        "--tokenizer-max-word-length",
        type=int,
        default=6,
        help="Maximum trusted lexicon word length used by dynamic-programming segmentation",
    )
    ap.add_argument(
        "--min-known-extensions",
        type=int,
        default=2,
        help="Reject a candidate that is a one-character edge fragment of this many known words; zero disables",
    )
    ap.add_argument(
        "--min-free-gib",
        type=float,
        default=64.0,
        help="Required free space on the Rust work drive; zero disables the guard",
    )
    ap.add_argument("--restart", action="store_true", help="Discard this script's existing work state")
    ap.add_argument("--cleanup-work", action="store_true", help="Delete work files after a successful run")
    args = ap.parse_args()
    args.tokenizer_max_word_length = min(
        args.tokenizer_max_word_length,
        args.max_n,
    )
    if (
        args.min_n < 2
        or args.max_n < args.min_n
        or args.max_n > 10
        or args.min_frequency_exclusive < 0
        or args.min_output_frequency <= args.min_frequency_exclusive
        or args.min_pmi < 0
        or args.min_entropy < 0
        or args.batch_keys < 1
        or args.sqlite_cache_mib < 1
        or args.threads < 0
        or args.rust_map_keys < 1
        or args.min_free_gib < 0
        or args.tokenizer_max_word_length < 2
        or not 0 <= args.min_known_extensions <= 255
        or args.shards < 16
        or args.shards > 4096
        or args.shards & (args.shards - 1)
    ):
        raise SystemExit(
            "invalid n-gram/scoring/resource option; --min-output-frequency must be "
            "greater than --min-frequency-exclusive"
        )
    root = Path(__file__).resolve().parent
    repository_root = root.parent
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else repository_root / "out" / "phrase-mining"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = args.dataset_dir.resolve()
    rime_dictionary_dir = args.rime_dictionary_dir.resolve()
    dictionary_paths = tuple(path.resolve() for path in args.dictionary)
    missing_dictionaries = [path for path in dictionary_paths if not path.is_file()]
    if missing_dictionaries:
        raise FileNotFoundError(
            "Extra dictionary files not found: "
            + ", ".join(map(str, missing_dictionaries))
        )
    work_dir = (
        args.work_dir.resolve()
        if args.work_dir
        else repository_root / "work" / "phrase-mining"
    )
    database_path = work_dir / "yue_ngrams.sqlite3"
    state_path = work_dir / "state.json"
    corpus_path = output_dir / "yue.deduplicated.preprocessed.txt"
    if args.backend == "rust" and args.min_free_gib:
        disk_probe = work_dir.parent
        while not disk_probe.exists() and disk_probe != disk_probe.parent:
            disk_probe = disk_probe.parent
        free_gib = shutil.disk_usage(disk_probe).free / (1024 ** 3)
        print(f"Rust work drive free space: {free_gib:.1f} GiB", flush=True)
        if free_gib < args.min_free_gib:
            raise SystemExit(
                f"Rust work drive has only {free_gib:.1f} GiB free; "
                f"{args.min_free_gib:.1f} GiB is required. Choose a larger --work-dir "
                "or explicitly lower --min-free-gib."
            )
    if args.restart and work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    simplified_characters_path = None
    simplified_characters: set[str] = set()
    simplified_metadata: dict[str, object] | None = None
    if args.filter_simplified:
        (
            simplified_characters_path,
            simplified_characters,
            simplified_metadata,
        ) = export_simplified_characters(
            work_dir / "dictionary-cache",
            args.opencc_character_dictionary,
        )

    known = load_dictionary_words(list(dictionary_paths))
    rime_yaml_paths = tuple(sorted(rime_dictionary_dir.glob("*.yaml")))
    if not rime_yaml_paths:
        raise FileNotFoundError(f"No Rime YAML dictionaries found in: {rime_dictionary_dir}")
    print(f"Loading {len(rime_yaml_paths)} Rime YAML dictionaries ...", flush=True)
    rime_words = load_rime_yaml_words(rime_yaml_paths)
    known.update(rime_words)
    config = {
        "version": STATE_VERSION,
        "dataset_dir": str(dataset_dir),
        "dataset_pattern": args.dataset_pattern,
        "min_n": args.min_n,
        "max_n": args.max_n,
        "min_frequency_exclusive": args.min_frequency_exclusive,
    }
    if args.backend == "sqlite":
        config.update(
            {
                "min_output_frequency": args.min_output_frequency,
                "min_pmi": args.min_pmi,
                "min_entropy": args.min_entropy,
                "filter_simplified": args.filter_simplified,
            }
        )
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if any(state.get(key) != value for key, value in config.items()):
            raise RuntimeError("Existing work state belongs to a different configuration. Use --restart to discard it.")
    else:
        state = dict(config)
        state.update({"state_path": str(state_path), "completed_widths": [], "counting_complete": False, "candidates_complete": False, "contexts_complete": False, "scoring_complete": False})
        save_state(state_path, state)
    state["state_path"] = str(state_path)

    raw_rows = exact_duplicates = near_duplicates = 0
    if not state.get("preprocessing_complete"):
        if corpus_path.is_file() and corpus_path.stat().st_size:
            print(f"Reusing existing preprocessed corpus: {corpus_path}", flush=True)
            state["preprocessing_complete"] = True
            state["corpus_bytes"] = corpus_path.stat().st_size
        else:
            exact: set[str] = set()
            accepted: list[str] = []
            fingerprints: list[tuple[int, ...]] = []
            buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
            with corpus_path.open("w", encoding="utf-8", newline="\n") as out:
                for raw in iter_yue(dataset_dir, args.dataset_pattern):
                    raw_rows += 1
                    sentence = normalize(raw)
                    if not sentence or sentence in exact:
                        exact_duplicates += 1
                        continue
                    exact.add(sentence)
                    if is_near_duplicate(sentence, accepted, fingerprints, buckets):
                        near_duplicates += 1
                        continue
                    accepted.append(sentence)
                    out.write(sentence + "\n")
            state.update({"preprocessing_complete": True, "corpus_bytes": corpus_path.stat().st_size, "raw_yue_rows": raw_rows, "retained_after_deduplication": len(accepted), "exact_or_empty_duplicates": exact_duplicates, "near_duplicates": near_duplicates})
        save_state(state_path, state)

    if args.backend == "rust":
        dictionary_word_count = len(known)
        rime_word_count = len(rime_words)
        dictionary_sources = (*dictionary_paths, *rime_yaml_paths)
        known_words_path, known_words_digest = export_known_words(
            known,
            dictionary_sources,
            work_dir / "dictionary-cache",
        )
        tokenizer_rime_paths = tuple(
            path
            for path in rime_yaml_paths
            if path.name not in TOKENIZER_EXCLUDED_RIME_DICTIONARIES
        )
        tokenizer_words_path, tokenizer_words_digest, tokenizer_exported_rows = (
            export_tokenizer_words(
                dictionary_paths,
                tokenizer_rime_paths,
                work_dir / "dictionary-cache",
                args.tokenizer_max_word_length,
            )
        )
        del known
        del rime_words
        gc.collect()
        backend_report = run_rust_backend(
            args,
            root,
            output_dir,
            work_dir,
            corpus_path,
            known_words_path,
            known_words_digest,
            tokenizer_words_path,
            tokenizer_words_digest,
            simplified_characters_path,
        )
        previous_report_path = output_dir / "yue.processing_report.json"
        previous_report = (
            json.loads(previous_report_path.read_text(encoding="utf-8"))
            if previous_report_path.is_file()
            else {}
        )
        report = {
            "dataset_directory": str(dataset_dir),
            "dataset_pattern": args.dataset_pattern,
            "output_directory": str(output_dir),
            "raw_yue_rows": state.get("raw_yue_rows", previous_report.get("raw_yue_rows")),
            "retained_after_deduplication": state.get(
                "retained_after_deduplication",
                previous_report.get("retained_after_deduplication"),
            ),
            "exact_or_empty_duplicates": state.get(
                "exact_or_empty_duplicates",
                previous_report.get("exact_or_empty_duplicates"),
            ),
            "near_duplicates": state.get("near_duplicates", previous_report.get("near_duplicates")),
            "dictionary_words": dictionary_word_count,
            "rime_yaml_dictionary_words": rime_word_count,
            "rime_yaml_dictionary_files": len(rime_yaml_paths),
            "rime_yaml_dictionary_directory": str(rime_dictionary_dir),
            "tokenizer_dictionary_files": [path.name for path in tokenizer_rime_paths],
            "tokenizer_excluded_dictionary_files": sorted(
                TOKENIZER_EXCLUDED_RIME_DICTIONARIES
            ),
            "tokenizer_exported_rows": tokenizer_exported_rows,
            "tokenizer_max_word_length": args.tokenizer_max_word_length,
            "min_known_edge_extensions": args.min_known_extensions,
            "character_length": [args.min_n, args.max_n],
            "counting_frequency_rule": f"> {args.min_frequency_exclusive}",
            "frequency_rule": f">= {args.min_output_frequency}",
            "min_pmi": args.min_pmi,
            "min_left_and_right_entropy": args.min_entropy,
            "filter_simplified_characters": args.filter_simplified,
            "simplified_character_rule": (
                simplified_metadata.get("rule") if simplified_metadata else None
            ),
            "simplified_character_count": len(simplified_characters),
            "ngram_work_directory": str(work_dir),
            **backend_report,
        }
        previous_report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.cleanup_work:
            shutil.rmtree(work_dir)
        return

    words_by_length = {n: {w for w in known if len(w) == n} for n in range(2, args.max_n + 1)}
    lengths = sorted(words_by_length, reverse=True)
    connection = open_database(database_path, args.sqlite_cache_mib)
    try:
        total_tokens = count_widths(corpus_path, connection, state, words_by_length, lengths, args.max_n, args.min_frequency_exclusive, args.batch_keys)
        candidate_count = build_candidates(connection, state, known, args.min_n, args.max_n)
        print(f"candidate phrases={candidate_count:,}", flush=True)
        collect_contexts(corpus_path, connection, state, words_by_length, lengths, args.max_n, args.batch_keys)
        score_candidates(
            connection,
            state,
            total_tokens,
            args.min_output_frequency,
            args.min_pmi,
            args.min_entropy,
        )
        mark_nonredundant(connection)
        result_path = output_dir / f"yue.unknown_ngrams.f_ge_{args.min_output_frequency}.txt"
        detail_path = output_dir / "yue.unknown_ngrams.scored.tsv"
        kept_count = 0
        simplified_phrases_rejected = 0
        with result_path.open("w", encoding="utf-8", newline="\n") as out, detail_path.open("w", encoding="utf-8", newline="\n") as detail:
            detail.write("詞語\t詞頻\tPMI\t左熵\t右熵\n")
            for sequence, freq, pmi, left_h, right_h in connection.execute("SELECT sequence, freq, pmi, left_entropy, right_entropy FROM scored WHERE kept = 1 ORDER BY freq DESC, length(replace(sequence, char(31), '')) DESC, replace(sequence, char(31), '')"):
                word = "".join(decode_seq(sequence))
                if simplified_characters and any(
                    character in simplified_characters for character in word
                ):
                    simplified_phrases_rejected += 1
                    continue
                out.write(f"{word}\t{freq}\n")
                detail.write(f"{word}\t{freq}\t{pmi:.4f}\t{left_h:.4f}\t{right_h:.4f}\n")
                kept_count += 1
    finally:
        connection.close()
    report = {"dataset_directory": str(dataset_dir), "dataset_pattern": args.dataset_pattern, "output_directory": str(output_dir), "raw_yue_rows": state.get("raw_yue_rows"), "retained_after_deduplication": state.get("retained_after_deduplication"), "exact_or_empty_duplicates": state.get("exact_or_empty_duplicates"), "near_duplicates": state.get("near_duplicates"), "dictionary_words": len(known), "rime_yaml_dictionary_words": len(rime_words), "rime_yaml_dictionary_files": len(rime_yaml_paths), "rime_yaml_dictionary_directory": str(rime_dictionary_dir), "unknown_phrases_output": kept_count, "simplified_phrases_rejected": simplified_phrases_rejected, "filter_simplified_characters": args.filter_simplified, "simplified_character_count": len(simplified_characters), "character_length": [args.min_n, args.max_n], "counting_frequency_rule": f"> {args.min_frequency_exclusive}", "frequency_rule": f">= {args.min_output_frequency}", "min_pmi": args.min_pmi, "min_left_and_right_entropy": args.min_entropy, "ngram_work_directory": str(work_dir), "ngram_store": str(database_path), "batch_keys": args.batch_keys, "sqlite_cache_mib": args.sqlite_cache_mib, "completed_widths": state.get("completed_widths", [])}
    (output_dir / "yue.processing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.cleanup_work:
        shutil.rmtree(work_dir)


if __name__ == "__main__":
    main()
