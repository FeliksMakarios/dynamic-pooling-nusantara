"""Unduh wiki40b bahasa Indonesia dan bersihkan dengan aturan text8 versi Indonesia.

Sumber: google/wiki40b (config id) di HuggingFace, berupa parquet.
Lisensi: turunan Wikipedia (CC-BY-SA). Data tidak di-commit.

Mengikuti Bagian 4.1 makalah dan skrip resmi:
- artikel digabung dengan baris baru,
- 400M karakter pertama untuk latih, 2M pertama untuk validasi dan uji,
- huruf kecil, hanya a-z, spasi, baris baru, angka dieja per digit dalam
  bahasa Indonesia (lihat dtp.data.clean_text8_style).

    python scripts/prepare_wiki40b_id.py --out data/wiki40b-id
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtp.data import DIGITS_ID, clean_text8_style, encode  # noqa: E402

REPO = "google/wiki40b"
REVISION = "06bfe584d8193cf58f79c6354ecc2a2b94a7deea"
FILES = {"train": "id/train-00000-of-00001.parquet",
         "valid": "id/validation-00000-of-00001.parquet",
         "test": "id/test-00000-of-00001.parquet"}
MAX_CHARS = {"train": 400_000_000, "valid": 2_000_000, "test": 2_000_000}


def decode_wiki40b(s: str) -> str:
    """Kolom text versi parquet berisi literal bytes Python, mis. "b'\\n_START_ARTICLE_...'".

    ast.literal_eval hanya mengevaluasi literal (aman, tidak menjalankan kode),
    lalu bytes-nya didekode sebagai UTF-8.
    """
    if s.startswith(("b'", 'b"')):
        return ast.literal_eval(s).decode("utf-8")
    return s


def main() -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/wiki40b-id")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, fname in FILES.items():
        if (out / f"{split}.npy").exists():
            print(f"{split} sudah ada")
            continue
        path = hf_hub_download(REPO, fname, repo_type="dataset", revision=REVISION)
        texts = [decode_wiki40b(t) for t in pd.read_parquet(path, columns=["text"])["text"]]
        # Bersihkan per kelompok artikel (bukan per potongan karakter) agar penanda
        # struktur tidak pernah terbelah. Berhenti saat kuota karakter tercapai.
        pieces, total, n_raw, group = [], 0, 0, 2000
        for i in range(0, len(texts), group):
            raw = "\n".join(texts[i:i + group])
            n_raw += len(raw)
            piece = clean_text8_style(raw, DIGITS_ID)
            pieces.append(piece)
            total += len(piece) + 1
            if total >= MAX_CHARS[split]:
                break
        text = "\n".join(pieces)[:MAX_CHARS[split]]
        np.save(out / f"{split}.npy", encode(text))
        (out / f"{split}.txt").write_text(text)
        print(f"{split}: {len(texts):,} artikel, {n_raw:,} karakter mentah dibaca, "
              f"{len(text):,} karakter bersih")


if __name__ == "__main__":
    main()
