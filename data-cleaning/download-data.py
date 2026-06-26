"""
download_pile.py

Downloads all 30 train shards + validation set of monology/pile-uncopyrighted.
Resume-safe: skips files that already exist with a non-zero size.

Usage:
    python download_pile.py

Dependencies:
    uv add requests tqdm
"""

import os
from pathlib import Path

import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path("F:/llm-data")
BASE_URL = "https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/main"

FILES = (
    ["val.jsonl.zst"] +
    [f"train/{i:02d}.jsonl.zst" for i in range(30)]
)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_file(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [SKIP] {dest.name} already exists ({dest.stat().st_size / 1e9:.2f} GB)")
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with (
                open(dest, "wb") as f,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=dest.name,
                    leave=True,
                ) as bar,
            ):
                for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                    f.write(chunk)
                    bar.update(len(chunk))
        return True

    except Exception as e:
        print(f"  [FAIL] {dest.name} — {e}")
        if dest.exists():
            dest.unlink()
        return False


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total = len(FILES)
    failed = []

    for i, path in enumerate(FILES, 1):
        url = f"{BASE_URL}/{path}"
        dest = OUTPUT_DIR / path
        print(f"\n[{i}/{total}] {path}")
        ok = download_file(url, dest)
        if not ok:
            failed.append(path)

    # Summary
    print("\n" + "=" * 50)
    used_gb = sum(
        f.stat().st_size for f in OUTPUT_DIR.rglob("*") if f.is_file()
    ) / 1e9
    print(f"Total on disk : {used_gb:.1f} GB")
    print(f"Downloaded    : {total - len(failed)}/{total} files")

    if failed:
        print("\nFailed (re-run to retry):")
        for f in failed:
            print(f"  - {f}")
    else:
        print("All files downloaded successfully.")


if __name__ == "__main__":
    main()