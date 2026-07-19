from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
from itertools import chain
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import urlparse

import ijson
import zstandard as zstd
from huggingface_hub import snapshot_download
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LINKS = PROJECT_ROOT / "data" / "sources.txt"
DEFAULT_WORK_DIR = PROJECT_ROOT / "work" / "corpus"
DATASET_ALLOW_PATTERNS = {
    "agentlans/traditional-chinese": ["taiwan-style-quality/*.jsonl.zst"],
    "liswei/Taiwan-Text-Excellence-2B": ["data/*.parquet"],
    "yuhuanstudio/PTT-pretrain-zhtw": ["ppt_pretrain.json"],
    "SolarisCipher/hk_content_corpus": ["*.csv"],
}
TEXT_COLUMN_HINTS = (
    "text",
    "content",
    "body",
    "article",
    "title",
    "message",
    "comment",
    "post",
    "review",
    "description",
)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_RE = re.compile(r"[ \t\r\f\v]+")
CHINESE_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def read_links(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def parse_hf_dataset_id(url: str) -> str | None:
    parsed = urlparse(url)
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if parsed.netloc != "huggingface.co" or len(parts) < 3 or parts[0] != "datasets":
        return None
    return "/".join(parts[1:3])


def parse_github_repo(url: str) -> tuple[str, str] | None:
    parsed = urlparse(url)
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if parsed.netloc != "github.com" or len(parts) < 2:
        return None
    return parts[0], parts[1]


def ensure_git() -> None:
    if shutil.which("git") is None:
        raise RuntimeError("找不到 git，請先安裝 Git for Windows。")


def download_github_repo(url: str, raw_dir: Path) -> None:
    repo = parse_github_repo(url)
    if repo is None:
        raise ValueError(f"不是 GitHub repo URL: {url}")
    owner, name = repo
    target = raw_dir / "github" / f"{owner}__{name}"
    if target.exists():
        print(f"[skip] GitHub repo already exists: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    ensure_git()
    print(f"[download] {url} -> {target}")
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(target)],
        check=True,
    )


def download_hf_dataset(repo_id: str, raw_dir: Path) -> None:
    local_dir = raw_dir / "huggingface" / repo_id.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)
    allow_patterns = DATASET_ALLOW_PATTERNS.get(repo_id)
    print(f"[download] huggingface dataset {repo_id} -> {local_dir}")
    if allow_patterns:
        print(f"[download] allow patterns: {', '.join(allow_patterns)}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
        allow_patterns=allow_patterns,
        ignore_patterns=[".git/*", "*.md", ".gitattributes"],
    )


def download_sources(links: Iterable[str], raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for link in links:
        hf_id = parse_hf_dataset_id(link)
        if hf_id:
            download_hf_dataset(hf_id, raw_dir)
            continue
        if parse_github_repo(link):
            download_github_repo(link, raw_dir)
            continue
        print(f"[warn] unsupported link, skipped: {link}")


def open_text_file(path: Path) -> Iterator[str]:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".zst"):
        with path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                yield from text
        return
    encodings = ("utf-8-sig", "utf-8", "cp950", "big5", "big5hkscs")
    for encoding in encodings:
        try:
            with path.open("r", encoding=encoding) as fh:
                yield from fh
            return
        except UnicodeDecodeError:
            continue
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        yield from fh


def iter_json_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        hinted = [
            v
            for k, v in value.items()
            if isinstance(v, str) and any(hint in k.lower() for hint in TEXT_COLUMN_HINTS)
        ]
        if hinted:
            yield from hinted
        else:
            for child in value.values():
                yield from iter_json_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_json_strings(child)


def iter_jsonl_texts(path: Path) -> Iterator[str]:
    for line in open_text_file(path):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        yield from iter_json_strings(item)


def iter_json_texts(path: Path) -> Iterator[str]:
    with path.open("rb") as fh:
        for item in ijson.items(fh, "item"):
            yield from iter_json_strings(item)


def iter_csv_texts(path: Path) -> Iterator[str]:
    raise_csv_field_limit()
    lines = open_text_file(path)
    sample = []
    for _, line in zip(range(20), lines):
        sample.append(line)
    if not sample:
        return
    text = "".join(sample)
    try:
        dialect = csv.Sniffer().sniff(text)
    except csv.Error:
        dialect = csv.excel
    chained = chain(sample, lines)
    reader = csv.DictReader(chained, dialect=dialect)
    if not reader.fieldnames:
        return
    hinted_fields = [
        field
        for field in reader.fieldnames
        if field and any(hint in field.lower() for hint in TEXT_COLUMN_HINTS)
    ]
    fields = hinted_fields or reader.fieldnames
    for row in reader:
        pieces = []
        for field in fields:
            value = row.get(field)
            if value and CHINESE_RE.search(value):
                pieces.append(value)
        if pieces:
            yield "\n".join(pieces)


def iter_parquet_texts(path: Path) -> Iterator[str]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("處理 parquet 需要 pyarrow：python -m pip install pyarrow") from exc

    parquet_file = pq.ParquetFile(path)
    schema = parquet_file.schema_arrow
    string_fields = [
        field.name
        for field in schema
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type)
    ]
    hinted_fields = [
        field
        for field in string_fields
        if any(hint in field.lower() for hint in TEXT_COLUMN_HINTS)
    ]
    fields = hinted_fields or string_fields
    if not fields:
        return

    for batch in parquet_file.iter_batches(batch_size=4096, columns=fields):
        columns = batch.to_pydict()
        if not columns:
            continue
        row_count = len(next(iter(columns.values())))
        for index in range(row_count):
            pieces = []
            for field in fields:
                value = columns[field][index]
                if isinstance(value, str) and CHINESE_RE.search(value):
                    pieces.append(value)
            if pieces:
                yield "\n".join(pieces)


def iter_plain_texts(path: Path) -> Iterator[str]:
    yield from open_text_file(path)


def iter_source_texts(path: Path) -> Iterator[str]:
    name = path.name.lower()
    suffixes = "".join(path.suffixes).lower()
    if name in {"readme.md", ".gitattributes"} or "\\.git\\" in str(path).lower():
        return
    if suffixes.endswith(".jsonl") or suffixes.endswith(".jsonl.zst"):
        yield from iter_jsonl_texts(path)
    elif suffixes.endswith(".json"):
        yield from iter_json_texts(path)
    elif suffixes.endswith(".parquet"):
        yield from iter_parquet_texts(path)
    elif suffixes.endswith(".csv") or suffixes.endswith(".csv.zst"):
        yield from iter_csv_texts(path)
    elif path.suffix.lower() in {".txt", ".md"}:
        yield from iter_plain_texts(path)


def clean_text(text: str) -> str:
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = CONTROL_RE.sub(" ", text)
    text = text.replace("\u3000", " ")
    text = SPACE_RE.sub(" ", text)
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def enough_chinese(text: str, min_chinese_chars: int) -> bool:
    return len(CHINESE_RE.findall(text)) >= min_chinese_chars


def iter_candidate_files(raw_dir: Path) -> list[Path]:
    suffixes = (
        ".txt",
        ".md",
        ".json",
        ".jsonl",
        ".jsonl.zst",
        ".parquet",
        ".csv",
        ".csv.zst",
    )
    files = []
    for path in raw_dir.rglob("*"):
        if not path.is_file():
            continue
        lower = str(path).lower()
        if "\\.git\\" in lower or "/.git/" in lower:
            continue
        if any(lower.endswith(suffix) for suffix in suffixes):
            files.append(path)
    return sorted(files)


def preprocess(raw_dir: Path, processed_dir: Path, min_chinese_chars: int) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = processed_dir / "corpus.txt"
    manifest_path = processed_dir / "manifest.json"
    stats = {
        "raw_dir": str(raw_dir),
        "processed_dir": str(processed_dir),
        "files": [],
        "documents": 0,
        "kept_lines": 0,
        "chinese_chars": 0,
    }

    files = iter_candidate_files(raw_dir)
    print(f"[preprocess] candidate files: {len(files)}")
    with corpus_path.open("w", encoding="utf-8", newline="\n") as out:
        for path in tqdm(files, desc="preprocess files"):
            print(f"[preprocess] {path}", flush=True)
            file_docs = 0
            file_lines = 0
            for text in iter_source_texts(path):
                cleaned = clean_text(text)
                if not cleaned or not enough_chinese(cleaned, min_chinese_chars):
                    continue
                out.write(cleaned)
                out.write("\n")
                file_docs += 1
                stats["documents"] += 1
                for line in cleaned.splitlines():
                    if enough_chinese(line, min_chinese_chars):
                        file_lines += 1
                        stats["kept_lines"] += 1
                    chars = CHINESE_RE.findall(line)
                    stats["chinese_chars"] += len(chars)
            stats["files"].append(
                {
                    "path": str(path),
                    "documents": file_docs,
                    "kept_lines": file_lines,
                    "size_bytes": path.stat().st_size,
                }
            )

    manifest_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[done] corpus: {corpus_path}")
    print(f"[done] manifest: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preprocess traditional Chinese corpora.")
    parser.add_argument("--links", type=Path, default=DEFAULT_LINKS)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--preprocess-only", action="store_true")
    parser.add_argument("--min-chinese-chars", type=int, default=5)
    args = parser.parse_args()

    work_dir = args.work_dir
    raw_dir = work_dir / "raw"
    processed_dir = work_dir / "processed"
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.download_only and args.preprocess_only:
        print("不能同時使用 --download-only 和 --preprocess-only", file=sys.stderr)
        sys.exit(2)

    if not args.preprocess_only:
        links = read_links(args.links)
        download_sources(links, raw_dir)

    if not args.download_only:
        preprocess(raw_dir, processed_dir, args.min_chinese_chars)


if __name__ == "__main__":
    main()
