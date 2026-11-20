"""Fase C: di mana batas segmen yang dipelajari model jatuh?

Penjelasan sederhana ada di docs/05-fase-c-analisis-batas.md.

Setiap batas b_t = 1 (segmen ditutup setelah karakter t) dikelompokkan menjadi:
    spasi       : karakter t adalah spasi atau baris baru
    akhir kata  : karakter t adalah huruf terakhir kata
    imbuhan     : t adalah batas imbuhan menurut dtp.morfologi (di|kembali|kan)
    dalam kata  : posisi lain di dalam kata
Dari sini dihitung sebaran batas, recall batas kata, recall batas imbuhan
(keseluruhan dan per imbuhan), dan lift terhadap batas acak.

Pemakaian (contoh di Colab, runtime CPU cukup):
    PYTHONPATH=src python -m dtp.analisis_batas \
        --runs /content/drive/MyDrive/dtp-nusantara/runs/wiki40b-id-gumbel-s1 ... \
        --wiki-valid /content/data/wiki40b-id/valid.npy \
        --unigram-model /content/data/wiki40b-id/unigram-5000.model \
        --nusax data/nusax_mt --out /content/drive/MyDrive/dtp-nusantara/fase_c
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dtp.data import (DIGITS_ID, SPACE_ID, clean_text8_style, decode, encode,
                      fixed_boundaries, load_alphabet, unigram_boundaries,
                      whitespace_boundaries)
from dtp.model import HourglassLM, ModelConfig
from dtp.morfologi import segmentasi

KATEGORI = ("spasi", "akhir kata", "imbuhan", "dalam kata")


# --------------------------------------------------------------------- model

def load_model(run_dir: str | Path, device: str = "cpu"):
    """Muat model dari <run_dir>/ckpt.pt. Mengembalikan (model, config, nama run)."""
    run_dir = Path(run_dir)
    ck = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    alphabet = load_alphabet(cfg["data_dir"]) if Path(cfg["data_dir"]).exists() else None
    model_cfg = dict(cfg["model"])
    vocab = ck["model"]["emb.weight"].shape[0]            # paling andal: dari bobot itu sendiri
    model = HourglassLM(ModelConfig(**{**model_cfg, "vocab_size": vocab, "space_id": SPACE_ID}))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, cfg, run_dir.name


@torch.no_grad()
def model_boundaries(model, ids: np.ndarray, total_len: int = 2048, stride: int = 1536,
                     batch_size: int = 4, fixed_sf: int = 2) -> np.ndarray:
    """Batas b_t (0/1) untuk setiap posisi teks, dengan konteks kiri minimal total_len - stride.

    Jendela pertama mencatat semua posisinya. Jendela berikutnya bergeser `stride`
    dan hanya mencatat `stride` posisi terakhir, sehingga setiap posisi dicatat
    tepat sekali dan selalu punya konteks panjang (sama seperti evaluasi BPC).
    """
    device = next(model.parameters()).device
    n = len(ids)
    out = np.zeros(n, dtype=np.uint8)
    starts = [0] + list(range(stride, max(n - (total_len - stride), 1), stride))
    jobs = []
    for s in starts:
        e = min(s + total_len, n)
        keep_from = s if s == 0 else s + total_len - stride
        if keep_from < e:
            jobs.append((s, e, keep_from))
    # Kelompokkan jendela yang panjangnya sama agar bisa di-batch.
    by_len = defaultdict(list)
    for j in jobs:
        by_len[j[1] - j[0]].append(j)
    for length, group in by_len.items():
        for i in range(0, len(group), batch_size):
            chunk = group[i:i + batch_size]
            x = torch.stack([torch.from_numpy(np.asarray(ids[s:e], dtype=np.int64)) for s, e, _ in chunk])
            x = x.to(device)
            t = model.cfg.boundary_type
            gold = (whitespace_boundaries(x) if t == "whitespace" else
                    fixed_boundaries(x, fixed_sf) if t == "fixed" else None)
            b = model(x, gold_b=gold)["boundaries"]
            if b is None:
                continue
            b = b.cpu().numpy().astype(np.uint8)
            for row, (s, e, k) in zip(b, chunk):
                out[k:e] = row[k - s:e - s]
    return out


# --------------------------------------------------------------------- acuan dan kategori

def word_spans(text: str):
    for m in re.finditer(r"[^ \n]+", text):
        yield m.start(), m.end(), m.group()


def gold_affixes(text: str):
    """Batas imbuhan absolut: daftar (himpunan posisi diterima, jenis, peluluhan)."""
    gold, n_kata, n_tersegmen = [], 0, 0
    for s, e, w in word_spans(text):
        n_kata += 1
        seg = segmentasi(w)
        if seg is None:
            continue
        n_tersegmen += 1
        for pos, jenis in zip(seg.batas, seg.jenis):
            gold.append((frozenset(s + p for p in pos), jenis, seg.peluluhan))
    return gold, n_kata, n_tersegmen


def analyse(text: str, b: np.ndarray, gold=None) -> dict:
    """Metrik untuk satu deret batas b pada teks yang sama panjang."""
    n = len(text)
    assert len(b) == n
    is_ws = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    is_ws = (is_ws == ord(" ")) | (is_ws == ord("\n"))
    nxt_ws = np.append(is_ws[1:], True)
    if gold is None:
        gold, _, _ = gold_affixes(text)
    affix_pos = np.zeros(n, dtype=bool)
    for pos, _, _ in gold:
        for p in pos:
            affix_pos[p] = True
    inner = ~is_ws & ~nxt_ws                      # posisi di dalam kata, bukan huruf terakhir
    pred = b.astype(bool)
    cat = {
        "spasi": int((pred & is_ws).sum()),
        "akhir kata": int((pred & ~is_ws & nxt_ws).sum()),
        "imbuhan": int((pred & inner & affix_pos).sum()),
        "dalam kata": int((pred & inner & ~affix_pos).sum()),
    }
    total = int(pred.sum())
    # Recall batas kata: kata yang ujungnya ditandai di huruf terakhir ATAU di spasi sesudahnya.
    ends = [e - 1 for _, e, _ in word_spans(text)]
    word_hit = [pred[e] or (e + 1 < n and pred[e + 1]) for e in ends]
    # Recall batas imbuhan, keseluruhan dan per jenis.
    per_jenis = defaultdict(lambda: [0, 0])
    hit_luluh, n_luluh = 0, 0
    for pos, jenis, luluh in gold:
        h = any(pred[p] for p in pos)
        per_jenis[jenis][0] += h
        per_jenis[jenis][1] += 1
        if luluh:
            hit_luluh += h
            n_luluh += 1
    n_gold = len(gold)
    hit = sum(v[0] for v in per_jenis.values())
    inner_pred = cat["imbuhan"] + cat["dalam kata"]
    chance = affix_pos[inner].mean() if inner.any() else 0.0
    share = cat["imbuhan"] / inner_pred if inner_pred else 0.0
    return {
        "karakter": n, "batas": total, "sf": n / max(total, 1),
        **{f"pct_{k}": cat[k] / max(total, 1) for k in KATEGORI},
        "recall_kata": float(np.mean(word_hit)) if word_hit else 0.0,
        "recall_imbuhan": hit / max(n_gold, 1),
        "recall_imbuhan_luluh": hit_luluh / max(n_luluh, 1),
        "porsi_imbuhan_dalam_kata": share,
        "peluang_acak": float(chance),
        "lift_imbuhan": share / chance if chance else 0.0,
        "per_jenis": {k: {"hit": v[0], "n": v[1], "recall": v[0] / v[1]} for k, v in per_jenis.items()},
    }


def huruf_sebelum(text: str, b: np.ndarray) -> Counter:
    """Huruf terakhir sebelum setiap batas DI DALAM kata (tidak termasuk spasi dan akhir kata).

    Dipakai untuk menguji dugaan bahwa Gumbel memotong setelah huruf tertentu (mis. 's'
    atau 't'), bukan di batas morfem. Dengan b = 1 di semua posisi, hasilnya adalah
    sebaran huruf di posisi dalam kata, yaitu pembanding acaknya.
    """
    c = Counter()
    for i, ch in enumerate(text[:-1]):
        if b[i] and ch not in " \n" and text[i + 1] not in " \n":
            c[ch] += 1
    return c


def render(text: str, b: np.ndarray) -> str:
    """Tampilkan batas di dalam kata dengan '|'. Batas di spasi atau akhir kata tidak ditandai."""
    out = []
    for i, ch in enumerate(text):
        out.append(" ¶ " if ch == "\n" else ch)
        if b[i] and ch not in " \n" and i + 1 < len(text) and text[i + 1] not in " \n":
            out.append("|")
    return "".join(out)


def render_gold(text: str) -> str:
    out, last = [], 0
    for st, e, w in word_spans(text):
        out.append(text[last:st].replace("\n", " ¶ "))
        seg = segmentasi(w)
        out.append("|".join(seg.morfem) if seg else w)
        last = e
    return "".join(out)


# --------------------------------------------------------------------- utama

NUSAX_LANGS = ("indonesian", "javanese", "sundanese", "minangkabau", "banjarese", "madurese",
               "balinese", "acehnese", "buginese", "ngaju", "english")
CODE = {"indonesian": "ind", "javanese": "jav", "sundanese": "sun", "minangkabau": "min",
        "banjarese": "bjn", "madurese": "mad", "balinese": "ban", "acehnese": "ace",
        "buginese": "bug", "ngaju": "nij", "english": "eng"}


def nusax_text(nusax_dir: Path, lang: str, split: str, max_sent: int | None = None) -> str:
    df = pd.read_csv(nusax_dir / f"{split}.csv")
    rows = df[lang].tolist()[:max_sent]
    return "\n".join(clean_text8_style(str(t), DIGITS_ID).replace("\n", " ") for t in rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--wiki-valid", required=True, help="valid.npy wiki40b-id")
    ap.add_argument("--unigram-model", help="model SentencePiece untuk acuan Unigram")
    ap.add_argument("--nusax", help="folder CSV NusaX-MT (untuk uji zero-shot)")
    ap.add_argument("--nusax-split", default="test")
    ap.add_argument("--nusax-max-sent", type=int, default=200,
                    help="kalimat per bahasa untuk zero-shot (200 cukup dan hemat waktu di CPU)")
    ap.add_argument("--zero-shot-runs", nargs="*", default=None,
                    help="nama run untuk zero-shot (default: semua run)")
    ap.add_argument("--max-chars", type=int, default=300_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ids = np.load(args.wiki_valid)[:args.max_chars]
    text = decode(ids)
    gold, n_kata, n_seg = gold_affixes(text)
    print(f"[fase c] {len(text):,} karakter, {n_kata:,} kata, {n_seg / n_kata:.1%} tersegmen, "
          f"{len(gold):,} batas imbuhan", flush=True)

    rows, jenis_rows, zero_rows, huruf_rows, examples = [], [], [], [], {}
    refs = {"acuan: whitespace": whitespace_boundaries(torch.from_numpy(ids.astype(np.int64))[None])[0]
            .numpy().astype(np.uint8)}
    if args.unigram_model:
        import sentencepiece as spm
        refs["acuan: Unigram (tokenizer)"] = unigram_boundaries(
            text, spm.SentencePieceProcessor(model_file=args.unigram_model))
    seqs = dict(refs)
    models = {}
    for run in args.runs:
        model, cfg, name = load_model(run, args.device)
        models[name] = model
        print(f"[fase c] batas dari {name}", flush=True)
        seqs[name] = model_boundaries(model, ids, fixed_sf=cfg["train"].get("fixed_sf", 2))
    for name, b in seqs.items():
        m = analyse(text, b, gold)
        per = m.pop("per_jenis")
        rows.append({"model": name, **m})
        for j, v in per.items():
            jenis_rows.append({"model": name, "imbuhan": j, **v})
        examples[name] = b
    # Huruf sebelum batas dalam kata, plus pembanding: semua posisi dalam kata.
    for name, b in [("semua posisi dalam kata", np.ones(len(text), dtype=np.uint8)), *seqs.items()]:
        c = huruf_sebelum(text, b)
        tot = max(sum(c.values()), 1)
        huruf_rows += [{"model": name, "huruf": h, "n": k, "porsi": k / tot} for h, k in c.most_common()]

    # Zero-shot pada kalimat paralel NusaX (hanya model, bukan acuan).
    if args.nusax:
        for lang in NUSAX_LANGS:
            t = nusax_text(Path(args.nusax), lang, args.nusax_split, args.nusax_max_sent)
            lid = encode(t)
            n_words = sum(1 for _ in word_spans(t))
            for name, model in models.items():
                if args.zero_shot_runs is not None and name not in args.zero_shot_runs:
                    continue
                b = model_boundaries(model, lid)
                m = analyse(t, b, gold=[])
                zero_rows.append({"model": name, "bahasa": CODE[lang], "karakter": len(t),
                                  "sf": m["sf"], "sf_whitespace": len(t) / max(n_words, 1),
                                  "recall_kata": m["recall_kata"],
                                  "pct_tepi_kata": m["pct_spasi"] + m["pct_akhir kata"]})
            print(f"[fase c] zero-shot {CODE[lang]} selesai", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "ringkasan.csv", index=False, float_format="%.4f")
    pd.DataFrame(jenis_rows).to_csv(out / "per-imbuhan.csv", index=False, float_format="%.4f")
    pd.DataFrame(huruf_rows).to_csv(out / "huruf-sebelum-batas.csv", index=False, float_format="%.4f")
    if zero_rows:
        pd.DataFrame(zero_rows).to_csv(out / "zero-shot.csv", index=False, float_format="%.4f")

    # Contoh kualitatif: beberapa potong teks pendek.
    lines = ["# Fase C: contoh batas di dalam kata", "",
             "Tanda `|` adalah batas segmen yang jatuh DI DALAM kata. Batas di spasi dan di",
             "akhir kata tidak ditandai agar mudah dibaca.", ""]
    for start in (1000, 50_000, 120_000):
        seg = slice(start, start + 220)
        sub = text[seg]
        lines += [f"## Potongan mulai karakter {start}", "", "```text",
                  f"{'morfologi':28s} {render_gold(sub)}"]
        for name, b in examples.items():
            lines.append(f"{name:28s} {render(sub, b[seg])}")
        lines += ["```", ""]
    (out / "contoh.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "karakter": len(text), "kata": n_kata, "kata_tersegmen": n_seg,
        "batas_imbuhan": len(gold), "runs": [str(r) for r in args.runs]}, indent=2))
    show = ["model", "sf", "pct_spasi", "pct_akhir kata", "pct_imbuhan", "pct_dalam kata",
            "recall_kata", "recall_imbuhan", "lift_imbuhan"]
    print(df[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
