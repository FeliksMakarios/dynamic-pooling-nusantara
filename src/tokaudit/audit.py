"""Fase A, langkah 1: hitung token per kalimat untuk setiap (bahasa, tokenizer).

Keluaran: results/fase_a/token_counts.csv.gz dalam format panjang
(satu baris per kalimat x bahasa x tokenizer) dan results/fase_a/meta.json.

Keputusan metodologis (dicatat juga di docs/fase-a-audit-tokenisasi.md):
1. Semua split NusaX-MT digabung (500 + 100 + 400 = 1000 kalimat paralel).
2. Spasi dinormalisasi: spasi ganda dan spasi di tepi dibuang. Data NusaX
   mengandung spasi ganda yang tidak merata antarbahasa (Batak Toba 116
   kalimat, Inggris 17), dan tokenizer byte-level menghitung spasi ekstra
   sebagai token. Tanpa normalisasi, kita mengukur kebersihan anotasi, bukan
   biaya bahasa.
3. Token spesial (BOS, EOS, CLS, SEP) TIDAK dihitung.

Pemakaian:
    python -m tokaudit.audit                # semua tokenizer
    python -m tokaudit.audit --only gpt2 bytes
    python -m tokaudit.audit --verify-llama # butuh akses meta-llama dan HF_TOKEN
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import pandas as pd

from tokaudit.registry import LANGS, TOKENIZERS, TokSpec

SPLITS = ("train", "valid", "test")


def load_nusax(data_dir: Path) -> pd.DataFrame:
    """Kembalikan DataFrame lebar: sent_id, split, lalu satu kolom per kode bahasa."""
    frames = []
    for split in SPLITS:
        path = data_dir / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} tidak ada. Jalankan scripts/download_nusax.py dulu.")
        df = pd.read_csv(path, index_col=0)
        df.insert(0, "split", split)
        df.insert(0, "row", range(len(df)))
        frames.append(df)
    wide = pd.concat(frames, ignore_index=True)
    wide.insert(0, "sent_id", [f"{s}-{r:03d}" for s, r in zip(wide["split"], wide["row"])])
    wide = wide.drop(columns="row").rename(columns=LANGS)
    for code in LANGS.values():
        wide[code] = wide[code].astype(str).map(normalize)
    return wide


def normalize(text: str) -> str:
    return " ".join(text.split())


class ByteTokenizer:
    """Tokenizer byte-level paling sederhana: satu token per byte UTF-8."""

    def count(self, texts: list[str]) -> tuple[list[int], list[int]]:
        return [len(t.encode("utf-8")) for t in texts], [0] * len(texts)


class HFTokenizer:
    def __init__(self, spec: TokSpec, token: str | None = None, hf_id: str | None = None,
                 revision: str | None = None):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(
            hf_id or spec.hf_id, revision=revision or spec.revision, token=token)
        self.unk_id = self.tok.unk_token_id

    def count(self, texts: list[str]) -> tuple[list[int], list[int]]:
        enc = self.tok(texts, add_special_tokens=False)["input_ids"]
        n_unk = [sum(i == self.unk_id for i in ids) if self.unk_id is not None else 0
                 for ids in enc]
        return [len(ids) for ids in enc], n_unk


def build(spec: TokSpec):
    return ByteTokenizer() if spec.hf_id is None else HFTokenizer(spec)


def count_all(wide: pd.DataFrame, specs: list[TokSpec]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        print(f"[audit] {spec.key}", flush=True)
        tok = build(spec)
        for code in LANGS.values():
            texts = wide[code].tolist()
            n_tok, n_unk = tok.count(texts)
            rows.append(pd.DataFrame({
                "sent_id": wide["sent_id"],
                "split": wide["split"],
                "lang": code,
                "tokenizer": spec.key,
                "n_tokens": n_tok,
                "n_unk": n_unk,
                "n_chars": [len(t) for t in texts],
                "n_bytes": [len(t.encode("utf-8")) for t in texts],
                "n_words": [len(t.split()) for t in texts],
            }))
    return pd.concat(rows, ignore_index=True)


def verify_llama(wide: pd.DataFrame) -> None:
    """Bandingkan mirror Unsloth dengan repo resmi Meta (butuh HF_TOKEN dan akses)."""
    import os

    from tokaudit.registry import BY_KEY

    spec = BY_KEY["llama3"]
    mirror = HFTokenizer(spec)
    official = HFTokenizer(spec, token=os.environ.get("HF_TOKEN"),
                           hf_id="meta-llama/Meta-Llama-3-8B", revision="main")
    for code in LANGS.values():
        texts = wide[code].tolist()
        a, _ = mirror.count(texts)
        b, _ = official.count(texts)
        status = "SAMA" if a == b else "BERBEDA"
        print(f"{code}: {status} (mirror {sum(a)}, resmi {sum(b)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nusax_mt")
    ap.add_argument("--out", default="results/fase_a")
    ap.add_argument("--only", nargs="*", help="subset kunci tokenizer")
    ap.add_argument("--verify-llama", action="store_true")
    args = ap.parse_args()

    wide = load_nusax(Path(args.data))
    if args.verify_llama:
        verify_llama(wide)
        return

    specs = [t for t in TOKENIZERS if not args.only or t.key in args.only]
    counts = count_all(wide, specs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out / "token_counts.csv.gz", index=False)

    import tokenizers
    import transformers

    meta = {
        "n_sentences": int(len(wide)),
        "languages": list(LANGS.values()),
        "normalization": "whitespace collapsed and stripped",
        "special_tokens": "excluded",
        "tokenizers": [{"key": t.key, "hf_id": t.hf_id, "revision": t.revision,
                        "algo": t.algo, "license": t.license} for t in specs],
        "versions": {"python": platform.python_version(),
                     "transformers": transformers.__version__,
                     "tokenizers": tokenizers.__version__,
                     "pandas": pd.__version__},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[audit] {len(counts)} baris -> {out / 'token_counts.csv.gz'}")


if __name__ == "__main__":
    main()
