"""
build-lotus3-corpus.py

MAXIMUM PERFORMANCE VERSION - Loads documents into RAM, parallel tokenization.

Optimized for:
  - 96GB RAM: Loads entire parquet files into memory
  - 9950X (32 threads): Multiprocessing pool for tokenization
  - Bypasses HuggingFace datasets overhead entirely (uses PyArrow directly)

Usage
-----
    # Full run (80 B tokens):
    uv run python data-cleaning/build-lotus3-corpus.py

    # Dry-run / smoke test (50 M tokens):
    uv run python data-cleaning/build-lotus3-corpus.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from glob import glob
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow.parquet as pq
import tiktoken
import yaml
from datasketch import MinHash, MinHashLSH
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Performance tuning constants
# ---------------------------------------------------------------------------

# Number of parallel worker processes for tokenization
NUM_WORKERS = cpu_count() or 32

# Documents per chunk sent to each worker
CHUNK_SIZE = 5000

# Tokens to buffer before flushing to HDF5 (500M tokens = 1GB)
FLUSH_THRESHOLD = 500_000_000

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def human_tokens(n: int) -> str:
    if n >= 1e9:
        return f"{n/1e9:.2f}B"
    if n >= 1e6:
        return f"{n/1e6:.1f}M"
    return f"{n:,}"


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    raw = re.sub(r"(\d)_(\d)", r"\1\2", raw)
    raw = re.sub(r"(\d)_(\d)", r"\1\2", raw)
    return yaml.safe_load(raw)


def tokenizer_sha256(enc) -> str:
    blob = f"{enc.name}:{enc.n_vocab}".encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Global tokenizer for multiprocessing workers
# ---------------------------------------------------------------------------

_worker_enc = None
_worker_eot = None


def _init_worker(encoding_name: str):
    """Initialize tokenizer in each worker process."""
    global _worker_enc, _worker_eot
    _worker_enc = tiktoken.get_encoding(encoding_name)
    _worker_eot = _worker_enc.eot_token


def _tokenize_chunk(texts: list[str]) -> list[list[int]]:
    """Tokenize a chunk of texts in a worker process."""
    global _worker_enc, _worker_eot
    results = []
    for text in texts:
        tokens = _worker_enc.encode_ordinary(text)
        tokens.append(_worker_eot)
        results.append(tokens)
    return results


# ---------------------------------------------------------------------------
# Fast parquet loading (bypasses HuggingFace entirely)
# ---------------------------------------------------------------------------

def load_parquet_batch(file_paths: list[str], text_field: str) -> list[str]:
    """Load a batch of parquet files into RAM."""
    texts = []
    for pf in file_paths:
        try:
            table = pq.read_table(pf, columns=[text_field])
            column = table.column(text_field)
            for chunk in column.chunks:
                for val in chunk:
                    if val.is_valid:
                        text = val.as_py()
                        if text and isinstance(text, str):
                            texts.append(text)
        except Exception as e:
            print(f"    Warning: Failed to read {pf}: {e}")
            continue
    return texts


def get_parquet_files(local_dir: str) -> list[str]:
    """Get sorted list of all parquet files in directory."""
    parquet_files = sorted(glob(str(Path(local_dir) / "**" / "*.parquet"), recursive=True))
    if not parquet_files:
        raise SystemExit(f"[ERROR] No .parquet files found in {local_dir}")
    return parquet_files


def load_streaming_texts(src: dict, limit: int | None = None, seed: int = 42) -> list[str]:
    """Fallback: load from HuggingFace streaming (slower)."""
    from datasets import load_dataset

    dataset_id = src["hf_dataset"]
    config_name = src.get("hf_config")
    split = src.get("hf_split", "train")
    text_field = src.get("text_field", "text")
    gated = src.get("gated", False)

    token = None
    if gated:
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise SystemExit(f"[ERROR] Gated dataset {dataset_id} requires HF_TOKEN")

    load_kwargs: dict[str, Any] = dict(path=dataset_id, split=split, streaming=True)
    if config_name:
        load_kwargs["name"] = config_name
    if token:
        load_kwargs["token"] = token

    print(f"    Streaming from {dataset_id} (slower than local parquet)...")

    ds = load_dataset(**load_kwargs)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)

    texts = []
    for row in tqdm(ds, desc="    Loading docs", unit="doc"):
        text = row.get(text_field, "")
        if text and isinstance(text, str):
            texts.append(text)
            if limit and len(texts) >= limit:
                break

    print(f"    Loaded {len(texts):,} documents")
    return texts


# ---------------------------------------------------------------------------
# HDF5
# ---------------------------------------------------------------------------

def open_h5(h5_path: Path, cfg: dict) -> tuple[h5py.File, h5py.Dataset]:
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    f = h5py.File(h5_path, "a", libver="latest")

    dset_name = cfg["h5_dataset_name"]
    chunk = int(cfg.get("h5_chunk_tokens", 1_048_576))
    comp = cfg.get("h5_compression", "lzf")

    if dset_name not in f:
        dset = f.create_dataset(
            dset_name,
            shape=(0,),
            maxshape=(None,),
            dtype=np.uint16,
            chunks=(chunk,),
            compression=comp,
        )
        dset.attrs["encoding"] = cfg["tokenizer"]
        dset.attrs["tokens_per_source"] = json.dumps({})
    else:
        dset = f[dset_name]
    return f, dset


def append_tokens(dset: h5py.Dataset, tokens: np.ndarray) -> None:
    if tokens.size == 0:
        return
    old = dset.shape[0]
    dset.resize((old + tokens.size,))
    dset[old:] = tokens


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

class Deduplicator:
    def __init__(self, cfg: dict):
        dc = cfg["dedup"]
        self.enabled = bool(dc["enabled"])
        self.num_perm = int(dc["num_perm"])
        self.threshold = float(dc["threshold"])
        self.ngram = int(dc["ngram_size"])
        self.dropped = 0
        self.seen = 0

        if self.enabled:
            self.lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)
            self._key = 0

    def _minhash(self, text: str) -> MinHash:
        m = MinHash(num_perm=self.num_perm)
        text_lower = text.lower()
        for i in range(max(1, len(text_lower) - self.ngram + 1)):
            m.update(text_lower[i:i + self.ngram].encode("utf-8"))
        return m

    def filter(self, texts: list[str]) -> list[str]:
        """Filter out duplicates from a list of texts."""
        if not self.enabled:
            return texts

        result = []
        for text in texts:
            self.seen += 1
            m = self._minhash(text)
            if self.lsh.query(m):
                self.dropped += 1
                continue
            self._key += 1
            try:
                self.lsh.insert(str(self._key), m)
            except ValueError:
                pass
            result.append(text)
        return result

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "docs_seen": self.seen,
            "docs_dropped": self.dropped,
            "drop_rate": round(self.dropped / max(1, self.seen), 4),
        }


# ---------------------------------------------------------------------------
# Main tokenization pipeline
# ---------------------------------------------------------------------------

def tokenize_source(
    name: str,
    src: dict,
    target_tokens: int,
    already_done: int,
    dset: h5py.Dataset,
    f: h5py.File,
    enc,
    dedup: Deduplicator,
    seed: int,
) -> int:
    """Process files in batches of 10: load → dedupe → tokenize → write → clear."""

    if already_done >= target_tokens:
        print(f"  [{name}] Already complete ({human_tokens(already_done)}). Skipping.")
        return 0

    remaining = target_tokens - already_done
    print(f"  [{name}] Target: {human_tokens(target_tokens)} | Done: {human_tokens(already_done)} | Need: {human_tokens(remaining)}")

    local_dir = src.get("local_dir")
    text_field = src.get("text_field", "text")

    if not local_dir:
        # Fallback to streaming (loads all to RAM - may not work for large sources)
        print(f"    No local_dir - falling back to HuggingFace streaming...")
        texts = load_streaming_texts(src, limit=int(remaining / 150) * 2, seed=seed)
        return _tokenize_texts_batch(name, texts, target_tokens, already_done, dset, f, enc, dedup)

    # Get all parquet files
    parquet_files = get_parquet_files(local_dir)
    print(f"    Found {len(parquet_files)} parquet files")
    print(f"    Processing in batches of 10 files...")

    # Split into batches of 10 files
    FILE_BATCH_SIZE = 10
    file_batches = [parquet_files[i:i + FILE_BATCH_SIZE] for i in range(0, len(parquet_files), FILE_BATCH_SIZE)]

    total_token_count = 0

    # Create persistent pool for tokenization
    with Pool(NUM_WORKERS, initializer=_init_worker, initargs=(enc.name,)) as pool:
        pbar = tqdm(total=remaining, desc=f"    {name}", unit="tok", unit_scale=True)

        for batch_idx, file_batch in enumerate(file_batches):
            # Step 1: Load 10 files into RAM
            texts = load_parquet_batch(file_batch, text_field)

            if not texts:
                continue

            # Step 2: Deduplicate
            if dedup.enabled:
                texts = dedup.filter(texts)

            if not texts:
                continue

            # Step 3: Tokenize in parallel
            chunks = [texts[i:i + CHUNK_SIZE] for i in range(0, len(texts), CHUNK_SIZE)]

            all_tokens = []
            for chunk_results in pool.imap(_tokenize_chunk, chunks):
                for tokens in chunk_results:
                    all_tokens.extend(tokens)
                    total_token_count += len(tokens)
                    pbar.update(len(tokens))

                    if already_done + total_token_count >= target_tokens:
                        break

                if already_done + total_token_count >= target_tokens:
                    break

            # Step 4: Write to HDF5
            if all_tokens:
                arr = np.array(all_tokens, dtype=np.uint16)
                append_tokens(dset, arr)
                _save_progress(dset, f, name, already_done + total_token_count)
                f.flush()

            # Clear RAM
            del texts
            del all_tokens

            # Check if done
            if already_done + total_token_count >= target_tokens:
                break

        pbar.close()

    print(f"  [{name}] Written {human_tokens(total_token_count)} tokens")
    return total_token_count


def _tokenize_texts_batch(name, texts, target_tokens, already_done, dset, f, enc, dedup):
    """Helper for streaming fallback - tokenize a list of texts."""
    if dedup.enabled:
        texts = dedup.filter(texts)

    if not texts:
        return 0

    chunks = [texts[i:i + CHUNK_SIZE] for i in range(0, len(texts), CHUNK_SIZE)]
    total_token_count = 0
    all_tokens = []

    with Pool(NUM_WORKERS, initializer=_init_worker, initargs=(enc.name,)) as pool:
        with tqdm(total=len(texts), desc=f"    {name}", unit="doc") as pbar:
            for chunk_results in pool.imap(_tokenize_chunk, chunks):
                for tokens in chunk_results:
                    all_tokens.extend(tokens)
                    total_token_count += len(tokens)
                    pbar.update(1)

                if len(all_tokens) >= FLUSH_THRESHOLD:
                    arr = np.array(all_tokens, dtype=np.uint16)
                    append_tokens(dset, arr)
                    _save_progress(dset, f, name, already_done + total_token_count)
                    all_tokens = []

                if already_done + total_token_count >= target_tokens:
                    break

    if all_tokens:
        arr = np.array(all_tokens, dtype=np.uint16)
        append_tokens(dset, arr)

    _save_progress(dset, f, name, already_done + total_token_count)
    f.flush()
    return total_token_count


def _save_progress(dset: h5py.Dataset, f: h5py.File, name: str, tokens: int) -> None:
    tps = json.loads(dset.attrs.get("tokens_per_source", "{}"))
    tps[name] = tokens
    dset.attrs["tokens_per_source"] = json.dumps(tps)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def write_manifest(out_dir: Path, cfg: dict, enc, per_source: dict, dedup: Deduplicator,
                   total_tokens: int, elapsed: float) -> None:
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(elapsed, 1),
        "tokenizer": cfg["tokenizer"],
        "tokenizer_sha256": tokenizer_sha256(enc),
        "total_tokens_written": total_tokens,
        "target_tokens": cfg["_effective_total"],
        "per_source": per_source,
        "dedup_stats": dedup.stats(),
        "performance": {
            "num_workers": NUM_WORKERS,
            "chunk_size": CHUNK_SIZE,
        },
    }
    manifest_path = out_dir / "run_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    print(f"\nManifest: {manifest_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(cfg: dict) -> None:
    t0 = time.time()

    out_dir = Path(cfg["output_dir"])
    h5_path = out_dir / cfg["h5_filename"]
    total_target = int(cfg["_effective_total"])
    seed = int(cfg.get("seed", 42))

    print("=" * 70)
    print("Lotus 3 Corpus Builder (RAM + Multiprocessing)")
    print("=" * 70)
    print(f"  Output      : {h5_path}")
    print(f"  Target      : {human_tokens(total_target)} tokens")
    print(f"  Workers     : {NUM_WORKERS}")
    print(f"  Dedup       : {'enabled' if cfg['dedup']['enabled'] else 'disabled'}")
    print("=" * 70)

    enc = tiktoken.get_encoding(cfg["tokenizer"])
    dedup = Deduplicator(cfg)

    f, dset = open_h5(h5_path, cfg)
    tps_saved = json.loads(dset.attrs.get("tokens_per_source", "{}"))

    sources = cfg["sources"]
    per_source_results = {}

    try:
        for name, src in sources.items():
            fraction = float(src["fraction"])
            source_target = int(total_target * fraction)
            already_done = tps_saved.get(name, 0)

            new_tokens = tokenize_source(
                name=name,
                src=src,
                target_tokens=source_target,
                already_done=already_done,
                dset=dset,
                f=f,
                enc=enc,
                dedup=dedup,
                seed=seed,
            )

            per_source_results[name] = {
                "hf_dataset": src["hf_dataset"],
                "target_tokens": source_target,
                "tokens_written": already_done + new_tokens,
                "fraction": fraction,
            }

        total_written = int(dset.shape[0])
    finally:
        f.close()

    elapsed = time.time() - t0
    tps = total_written / max(1, elapsed)

    print("\n" + "=" * 70)
    print(f"Done. {human_tokens(total_written)} tokens in {elapsed/3600:.2f}h")
    print(f"Throughput: {human_tokens(int(tps))}/sec")
    if dedup.enabled:
        s = dedup.stats()
        print(f"Dedup: {s['docs_dropped']:,}/{s['docs_seen']:,} dropped ({s['drop_rate']*100:.1f}%)")
    print("=" * 70)

    write_manifest(out_dir, cfg, enc, per_source_results, dedup, total_written, elapsed)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    here = Path(__file__).parent
    default_cfg = here / "lotus3-corpus.yaml"
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(default_cfg))
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    dry_run = args.dry_run or cfg.get("dry_run", {}).get("enabled", False)
    if dry_run:
        dr = cfg.get("dry_run", {})
        cfg["output_dir"] = dr.get("output_dir", cfg["output_dir"] + "-dryrun")
        cfg["_effective_total"] = int(dr.get("total_tokens", 50_000_000))
        print(f"[DRY-RUN] {human_tokens(cfg['_effective_total'])} tokens")
    else:
        cfg["_effective_total"] = int(cfg["total_tokens"])

    run(cfg)


if __name__ == "__main__":
    main()
