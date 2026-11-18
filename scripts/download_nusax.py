"""Unduh NusaX-MT (paralel 12 bahasa) dari repo resmi IndoNLP/nusax.

Data TIDAK disimpan di repo ini. Skrip ini mengunduh ke data/nusax_mt/ (diabaikan git).

Lisensi data: CC-BY-SA 4.0 (README IndoNLP/nusax dan kartu dataset indonlp/NusaX-MT).
Sitasi: Winata et al. (2023), "NusaX: Multilingual Parallel Sentiment Dataset for
10 Indonesian Local Languages", EACL 2023.

Pemakaian:
    python scripts/download_nusax.py [--out data/nusax_mt]
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

# Commit dipatok agar hasil audit dapat direproduksi persis.
# Ubah hanya bila sengaja ingin memakai versi data yang lebih baru.
NUSAX_COMMIT = "75b0be5d982348332509f296e10d9bf9cb66d60f"
BASE_URL = "https://raw.githubusercontent.com/IndoNLP/nusax/{commit}/datasets/mt/{split}.csv"
SPLITS = ("train", "valid", "test")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/nusax_mt")
    ap.add_argument("--commit", default=NUSAX_COMMIT)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        url = BASE_URL.format(commit=args.commit, split=split)
        dst = out / f"{split}.csv"
        if not dst.exists():
            print(f"unduh {url}")
            urllib.request.urlretrieve(url, dst)
        print(f"{dst}  sha256={sha256(dst)}")


if __name__ == "__main__":
    main()
