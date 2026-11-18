"""Unduh dan siapkan text8 (Mahoney, 2006) untuk uji kewarasan Fase B.

Pembagian standar: 90M karakter latih, 5M validasi, 5M uji.
Lisensi: turunan Wikipedia Inggris (CC-BY-SA). Data tidak di-commit.

    python scripts/prepare_text8.py --out data/text8
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtp.data import encode  # noqa: E402

URL = "http://mattmahoney.net/dc/text8.zip"
N_TRAIN, N_VALID = 90_000_000, 5_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/text8")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "test.npy").exists():
        print(f"{out} sudah siap")
        return
    zpath = out / "text8.zip"
    if not zpath.exists():
        print(f"unduh {URL}")
        urllib.request.urlretrieve(URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        text = io.TextIOWrapper(z.open("text8"), encoding="ascii").read()
    assert len(text) == 100_000_000, len(text)
    text = text.strip()
    splits = {"train": text[:N_TRAIN], "valid": text[N_TRAIN:N_TRAIN + N_VALID],
              "test": text[N_TRAIN + N_VALID:]}
    for name, part in splits.items():
        np.save(out / f"{name}.npy", encode(part))
        (out / f"{name}.txt").write_text(part)
        print(f"{name}: {len(part):,} karakter")


if __name__ == "__main__":
    main()
