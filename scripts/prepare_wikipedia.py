"""Unduh Wikipedia satu bahasa daerah dan bersihkan dengan aturan text8 per bahasa (Fase D).

Sumber: wikimedia/wikipedia snapshot 20231101 di HuggingFace (CC-BY-SA 3.0 dan GFDL).
Data tidak di-commit.

Berbeda dari wiki40b, Wikipedia tidak punya pembagian resmi. Artikel diacak dengan
seed tetap lalu dibagi per artikel (bukan per karakter), sehingga satu artikel tidak
pernah terbelah antara latih, validasi, dan uji:
    uji      : artikel pertama sampai >= 2 juta karakter
    validasi : artikel berikutnya sampai >= 2 juta karakter
    latih    : sisanya

Alfabet per bahasa (huruf khas yang dipertahankan) ditentukan dari frekuensi di
korpus itu sendiri: huruf non-ASCII dengan frekuensi di atas 0,5% dari semua huruf.
    jv : é (1,2%), è (0,6%)
    su : é (2,6%)
Huruf lain yang jarang (ê, ō, á) diubah ke huruf dasarnya. Aksara Jawa, Sunda,
dan Arab dibuang.

    python scripts/prepare_wikipedia.py --lang jv --out data/wiki-jv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtp.data import clean_text8_style, encode, make_alphabet  # noqa: E402

REPO = "wikimedia/wikipedia"
REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
EVAL_CHARS = 2_000_000
SEED = 20231101

# Ejaan angka: per digit, dalam bahasa target (seperti text8 dan makalah).
LANGS = {
    "jv": {"keep": "éè",
           "digits": {"0": "nol", "1": "siji", "2": "loro", "3": "telu", "4": "papat",
                      "5": "lima", "6": "enem", "7": "pitu", "8": "wolu", "9": "sanga"}},
    "su": {"keep": "é",
           "digits": {"0": "nol", "1": "hiji", "2": "dua", "3": "tilu", "4": "opat",
                      "5": "lima", "6": "genep", "7": "tujuh", "8": "dalapan", "9": "salapan"}},
}


def main() -> None:
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=sorted(LANGS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = LANGS[args.lang]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "test.npy").exists():
        print(f"{out} sudah siap")
        return

    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
             if f.startswith(f"20231101.{args.lang}/") and f.endswith(".parquet")]
    texts = []
    for f in sorted(files):
        path = hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION)
        texts += pd.read_parquet(path, columns=["text"])["text"].tolist()

    order = np.random.default_rng(SEED).permutation(len(texts))
    splits = {"test": [], "valid": [], "train": []}
    sizes = {"test": 0, "valid": 0, "train": 0}
    for i in order:
        art = clean_text8_style(texts[i], spec["digits"], keep=spec["keep"])
        if not art:
            continue
        name = ("test" if sizes["test"] < EVAL_CHARS else
                "valid" if sizes["valid"] < EVAL_CHARS else "train")
        splits[name].append(art)
        sizes[name] += len(art) + 1

    alphabet = make_alphabet(spec["keep"])
    (out / "alphabet.txt").write_text(alphabet, encoding="utf-8")
    for name, arts in splits.items():
        text = "\n".join(arts)
        np.save(out / f"{name}.npy", encode(text, alphabet))
        (out / f"{name}.txt").write_text(text, encoding="utf-8")
        print(f"{name}: {len(arts):,} artikel, {len(text):,} karakter")
    print(f"alfabet ({len(alphabet)} karakter): {alphabet!r}")


if __name__ == "__main__":
    main()
