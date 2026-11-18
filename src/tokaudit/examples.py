"""Fase A, langkah 3: contoh segmentasi kualitatif per tokenizer.

Menampilkan bagaimana setiap tokenizer memotong kalimat paralel yang sama dalam
bahasa Indonesia, Batak Toba, dan bahasa lain. Batas potongan ditandai "·".
Contoh ini menjadi titik awal Fase C (membandingkan batas tokenizer dengan batas
kata dan imbuhan).

Keluaran berisi kutipan pendek NusaX-MT (CC-BY-SA 4.0, Winata et al. 2023).

Pemakaian:
    python -m tokaudit.examples --ids test-000 test-017 --langs ind bbc jav
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tokaudit.audit import load_nusax
from tokaudit.registry import BY_KEY, LANG_NAMES

TOKS = ["gpt2", "llama3", "qwen3.5", "gemma4", "xlmr"]


def pieces(tok, text: str) -> list[str]:
    """Token mentah dari tokenizer, dengan penanda spasi (Ġ untuk byte-level BPE,
    ▁ untuk SentencePiece) diseragamkan menjadi "_". Teks NusaX murni ASCII, jadi
    token byte-level tetap terbaca."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return [t.replace("\u0120", "_").replace("\u2581", "_")
            for t in tok.convert_ids_to_tokens(ids)]


def main() -> None:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nusax_mt")
    ap.add_argument("--out", default="results/fase_a/examples.md")
    ap.add_argument("--ids", nargs="+", default=["valid-003", "test-010"])
    ap.add_argument("--langs", nargs="+", default=["ind", "bbc", "jav", "eng"])
    args = ap.parse_args()

    wide = load_nusax(Path(args.data)).set_index("sent_id")
    toks = {k: AutoTokenizer.from_pretrained(BY_KEY[k].hf_id, revision=BY_KEY[k].revision)
            for k in TOKS}
    lines = ["# Fase A: contoh segmentasi", "",
             "Dibuat oleh `python -m tokaudit.examples`. Tanda `·` adalah batas token.",
             "Spasi yang menempel di awal token ditampilkan sebagai `_`.",
             "Kalimat dikutip dari NusaX-MT (CC-BY-SA 4.0, Winata et al., EACL 2023).", ""]
    for sid in args.ids:
        lines += [f"## Kalimat `{sid}`", ""]
        for lang in args.langs:
            text = wide.loc[sid, lang]
            lines += [f"### {lang} ({LANG_NAMES[lang]})", "", f"> {text}", "", "```text"]
            width = max(len(BY_KEY[k].label) for k in TOKS)
            for k in TOKS:
                p = pieces(toks[k], text)
                lines.append(f"{BY_KEY[k].label:<{width}} [{len(p):3d}] " + "·".join(p))
            lines += ["```", ""]
    Path(args.out).write_text("\n".join(lines))
    print(f"[examples] -> {args.out}")


if __name__ == "__main__":
    main()
