"""Latih SentencePiece Unigram lalu hitung batas Unigram untuk seluruh data latih.

Teks dipecah di spasi lebih dulu (split_by_whitespace), sehingga subword tidak
melintasi kata (Bagian 3.1.2). Hasil:
    <data_dir>/unigram-<V>.model
    <data_dir>/unigram-<V>.train.npy   batas 0/1 selaras dengan train.npy

    python scripts/train_unigram.py --data data/wiki40b-id --vocab 5000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtp.data import ALPHABET, unigram_boundaries  # noqa: E402


def main() -> None:
    import sentencepiece as spm

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vocab", type=int, required=True)
    ap.add_argument("--train-chars", type=int, default=50_000_000,
                    help="jumlah karakter latih untuk melatih tokenizer")
    args = ap.parse_args()

    d = Path(args.data)
    prefix = d / f"unigram-{args.vocab}"
    if (d / "train.txt").exists():
        text = (d / "train.txt").read_text()
    else:  # hanya .npy yang disimpan di Drive: bangun ulang teks dari id karakter
        lut = np.frombuffer(ALPHABET.encode("ascii"), dtype=np.uint8)
        text = lut[np.load(d / "train.npy")].tobytes().decode("ascii")
    if not prefix.with_suffix(".model").exists():
        sample = text[:args.train_chars].replace("\n", " ").split(" ")
        lines = (" ".join(sample[i:i + 200]) for i in range(0, len(sample), 200))
        spm.SentencePieceTrainer.train(
            sentence_iterator=lines, model_prefix=str(prefix), vocab_size=args.vocab,
            model_type="unigram", character_coverage=1.0, split_by_whitespace=True,
            input_sentence_size=2_000_000, shuffle_input_sentence=True)
    sp = spm.SentencePieceProcessor(model_file=str(prefix.with_suffix(".model")))
    b = unigram_boundaries(text, sp)
    np.save(d / f"unigram-{args.vocab}.train.npy", b)
    n_words = text.count(" ") + text.count("\n") + 1
    print(f"SF Unigram = {len(text) / (b.sum() + 1):.2f}, "
          f"rata-rata potongan per kata = {(b.sum() + 1) / n_words:.2f}")


if __name__ == "__main__":
    main()
