"""Membuat tabel LaTeX untuk naskah TMLR langsung dari berkas hasil di results/.

Setiap tabel ditulis sebagai satu berkas `naskah/tmlr/tables/<nama>.tex` yang hanya berisi
lingkungan `tabular`. Keterangan (caption) dan label tetap ditulis penulis di berkas bagian
naskah, lalu tabelnya dipanggil dengan `\\input{tables/<nama>}`. Dengan begitu angka di
naskah selalu sama dengan angka di results/, dan tidak ada yang disalin dengan tangan.

Label tabel berbahasa Inggris dan memakai titik desimal, sesuai kebiasaan makalah ML.

Pemakaian:
    python scripts/buat_tabel_latex.py            # tulis ulang semua tabel
    python scripts/buat_tabel_latex.py --check    # gagal bila ada tabel yang belum diperbarui

Tabel yang dibuat:
    main          Tabel utama wiki40b-id (Bagian 5)
    boundaries    Letak batas, Fase C (Bagian 6.2)
    regional      BPC uji model per bahasa, Fase D (Bagian 6.4)
    hparams       Hiperparameter (Lampiran A)
    text8         Uji kewarasan text8 (Lampiran B)
    perseed       BPC per seed wiki40b-id (Lampiran C)
    parity        Parity tokenizer terhadap bahasa Indonesia, Fase A (Lampiran D)
    affix         Recall per imbuhan, Fase C (Lampiran F)
    penalty       Kerugian varian dinamis menurut epoch, Fase D (Lampiran G)
    fit           BPC latih vs validasi, Fase D (Lampiran G)
    segmentation  SF per bahasa, Fase D (Lampiran G)
    compute       Waktu dan GPU per sub-fase (Lampiran H)
"""
from __future__ import annotations

import argparse
import ast
import copy
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "naskah" / "tmlr" / "tables"

sys.path.insert(0, str(ROOT / "scripts"))
import analyze_fase_b as fb  # noqa: E402
import analyze_fase_c as fc  # noqa: E402
import analyze_fase_d as fd  # noqa: E402

A100_UNIT_PER_HOUR = 6.73

LABEL = {"vanilla": "Vanilla", "fixed": "Fixed (SF 2)", "fixed5": "Fixed (SF 5)", "whitespace": "Whitespace",
         "unigram": "Unigram", "entropy": "Entropy", "gumbel": "Gumbel"}


# ------------------------------------------------------------------ format


def f(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}"


def signed(x: float, d: int = 4) -> str:
    """Angka bertanda dalam mode matematika, sehingga tanda minus tercetak benar."""
    return f"${x:+.{d}f}$"


def pval(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def header(source: str) -> str:
    return (f"% Dibuat otomatis oleh scripts/buat_tabel_latex.py dari {source}.\n"
            "% Jangan diedit dengan tangan. Jalankan ulang skrip bila hasil berubah.\n")


def _head(h: str) -> str:
    """Judul kolom tebal. Tanda | memecah judul menjadi dua baris (\\shortstack bawaan LaTeX)."""
    if "|" in h:
        return "\\textbf{\\shortstack{" + " \\\\ ".join(h.split("|")) + "}}"
    return f"\\textbf{{{h}}}"


def tabular(spec: str, head: list[str], rows: list[list[str]], source: str, pre: str = "") -> str:
    lines = [header(source) + pre + f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
             " & ".join(_head(h) for h in head) + " \\\\", "\\midrule"]
    for r in rows:
        lines.append("\\midrule" if r == ["MIDRULE"] else " & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ tabel


def table_main() -> str:
    """Tabel 1: rata-rata dan simpangan baku 3 seed, selisih dan p uji-t berpasangan."""
    df = pd.read_csv(RES / "fase_b" / "runs-wiki40b-id.csv")
    refs = ["vanilla", "fixed", "fixed5"]
    means = df.groupby("variant").test_bpc.mean()
    best = means.idxmin()
    rows = []
    for v in fb.ORDER:
        g = df[df.variant == v]
        bpc = f"{f(g.test_bpc.mean())} $\\pm$ {f(g.test_bpc.std(ddof=1))}"
        if v == best:
            bpc = f"\\textbf{{{f(g.test_bpc.mean())}}} $\\pm$ {f(g.test_bpc.std(ddof=1))}"
        cells = [LABEL[v], bpc, f(g.test_sf.mean(), 2), f"{g.step_ms.mean():.0f}", f(g.peak_mem_gb.mean(), 1)]
        for ref in refs:
            if v == ref:
                cells.append("")
                continue
            d, p, _ = fb.paired(df, v, ref)
            star = "$^\\star$" if p < 0.05 and d < 0 else ""
            cells.append(f"{signed(d)} ({pval(p)}){star}")
        rows.append(cells)
    return tabular("lrrrrlll", ["Variant", "Test BPC", "SF", "ms/|step", "Mem.|(GB)", "vs|Vanilla",
                                "vs Fixed|(SF 2)", "vs Fixed|(SF 5)"], rows,
                   "results/fase_b/runs-wiki40b-id.csv", pre="\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n")


def table_perseed() -> str:
    df = pd.read_csv(RES / "fase_b" / "runs-wiki40b-id.csv")
    rows = []
    for v in fb.ORDER:
        for x in df[df.variant == v].sort_values("seed").itertuples():
            rows.append([LABEL[v], str(x.seed), f(x.test_bpc), f(x.valid_bpc), f(x.test_sf, 2),
                         f"{x.step_ms:.0f}", f(x.peak_mem_gb, 1)])
    return tabular("lrrrrrr", ["Variant", "Seed", "Test BPC", "Valid BPC", "SF", "ms/step", "Mem. (GB)"],
                   rows, "results/fase_b/runs-wiki40b-id.csv", pre="\\small\n")


def table_boundaries() -> str:
    r = pd.read_csv(RES / "fase_c" / "ringkasan.csv")
    r = r.assign(method=r.model.map(fc.method_of))
    cols = [("sf", 2, 1), ("pct_spasi", 1, 100), ("pct_imbuhan", 1, 100), ("recall_kata", 3, 1),
            ("recall_imbuhan", 2, 1), ("lift_imbuhan", 2, 1)]

    def cells(g, sd=None):
        out = []
        for c, d, k in cols:
            s = f(g[c] * k, d)
            if sd is not None:
                s += f" $\\pm$ {f(sd[c] * k, d)}"
            out.append(s)
        return out

    rows = [["Unigram tokenizer"] + cells(r[r.model == fc.TOKENIZER].iloc[0])]
    g = r[r.method == "entropy"]
    rows.append(["Entropy (3 seeds)"] + cells(g.mean(numeric_only=True), g.std(ddof=1, numeric_only=True)))
    for _, x in r[r.method == "gumbel"].sort_values("model").iterrows():
        rows.append([f"Gumbel seed {fc.seed_of(x.model)}"] + cells(x))
    g = r[r.method == "unigram"]
    rows.append(["Unigram pred. (3 seeds)"] + cells(g.mean(numeric_only=True), g.std(ddof=1, numeric_only=True)))
    return tabular("lrrrrrr", ["Segmentation", "SF", "At space|(\\%)", "At affix|(\\%)", "Word|recall",
                               "Affix|recall", "Affix|lift"], rows, "results/fase_c/ringkasan.csv",
                   pre="\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n")


def table_affix() -> str:
    m = fc.affix_matrix(pd.read_csv(RES / "fase_c" / "per-imbuhan.csv"))
    names = {"Tokenizer Unigram": "Tokenizer", "Entropy": "Entropy", "Predictor Unigram": "Unigram pred."}
    cols = [c for c in m.columns if c != "n"]
    head = ["Affix", "$n$"] + [names.get(c, c) for c in cols]
    rows = []
    for k, g in m.iterrows():
        if k == fc.SUFFIX[0]:
            rows.append(["MIDRULE"])
        rows.append([f"\\textit{{{k}}}", str(int(g.n))] + [f(g[c], 2) for c in cols])
    return tabular("lr" + "r" * len(cols), head, rows, "results/fase_c/per-imbuhan.csv", pre="\\small\n")


def table_regional() -> str:
    r = pd.read_csv(RES / "fase_d" / "runs-fase-d.csv")
    langs = list(fd.META)
    rows = []
    for v in fd.ORDER:
        cells = [fd.LABEL[v]]
        for ds in langs:
            g = r[r.dataset == ds].set_index("variant").test_bpc
            s = f(g[v])
            if v == g.idxmin():
                s = f"\\textbf{{{s}}}"
            if v != "vanilla":
                s += f" ({signed(g[v] - g['vanilla'])})"
            cells.append(s)
        rows.append(cells)
    head = ["Variant", "Indonesian (control)", "Javanese", "Sundanese"]
    return tabular("lrrr", head, rows, "results/fase_d/runs-fase-d.csv")


def table_penalty() -> str:
    p = fd.penalty(pd.read_csv(RES / "fase_d" / "runs-fase-d.csv"))
    names = {"Indonesia (kontrol)": "Indonesian (control)", "Jawa": "Javanese", "Sunda": "Sundanese",
             "text8 (Inggris)": "text8 (English)$^\\dagger$"}
    rows = []
    for x in p.itertuples():
        fx = "" if x.fixed != x.fixed else signed(x.fixed)
        rows.append([names[x.dataset], f(x.epoch, 2), f"{signed(x.min)} to {signed(x.max)}", signed(x.mean), fx])
    return tabular("lrlrr", ["Dataset", "Epochs", "Dynamic vs Vanilla|(range)", "Dynamic vs|Vanilla (mean)", "Fixed (SF 2)|vs Vanilla"],
                   rows, "results/fase_d/runs-fase-d.csv dan BPC text8 di scripts/analyze_fase_d.py")


def table_fit() -> str:
    """BPC latih akhir (rata-rata langkah 4.600 sampai 5.000) vs BPC validasi tengah latih di langkah 5.000."""
    t = pd.read_csv(RES / "kurva-latih" / "latih.csv.gz")
    e = pd.read_csv(RES / "kurva-latih" / "evaluasi.csv")
    names = {"wiki40b-id-5k": "Indonesian", "wiki-jv": "Javanese", "wiki-su": "Sundanese"}
    rows = []
    for i, ds in enumerate(fd.META):
        if i:
            rows.append(["MIDRULE"])
        tr = t[(t.dataset == ds) & (t.step > 4500)].groupby("varian").bpc.mean()
        va = e[(e.dataset == ds) & (e.step == 5000)].set_index("varian").val_bpc
        for v in fd.ORDER:
            rows.append([names[ds] if v == "vanilla" else "", fd.LABEL[v], f(tr[v]), f(va[v]),
                         signed(tr[v] - va[v]),
                         "" if v == "vanilla" else signed(tr[v] - tr["vanilla"]),
                         "" if v == "vanilla" else signed(va[v] - va["vanilla"])])
    return tabular("llrrrrr", ["Language", "Variant", "Train|BPC", "Valid|BPC", "Train|$-$ valid",
                               "Train vs|Vanilla", "Valid vs|Vanilla"], rows,
                   "results/kurva-latih/latih.csv.gz dan evaluasi.csv", pre="\\small\n")


def table_segmentation() -> str:
    r = pd.read_csv(RES / "fase_d" / "runs-fase-d.csv")
    names = {"wiki40b-id-5k": "Indonesian", "wiki-jv": "Javanese", "wiki-su": "Sundanese"}
    rows = []
    for ds, m in fd.META.items():
        g = r[r.dataset == ds].set_index("variant").test_sf
        miss = 1 - m["sf_tok"] / g["unigram"]
        rows.append([names[ds], f(m["sf_ws"], 2), f(m["sf_tok"], 2), f(g["unigram"], 2), f"{100 * miss:.0f}",
                     f(g["gumbel"], 2), f(g["entropy"], 2)])
    return tabular("lrrrrrr", ["Language", "Whitespace|(data)", "Unigram tok.|(data)", "Unigram|predictor",
                               "Missed|(\\%)", "Gumbel", "Entropy"], rows,
                   "results/fase_d/runs-fase-d.csv dan META di scripts/analyze_fase_d.py", pre="\\small\n")


def table_text8() -> str:
    """Hasil text8 Tahap 1. Satu-satunya tabel yang angkanya dari laporan, bukan CSV."""
    rows_src = [  # (varian, valid, uji, SF, ms/langkah, memori, GPU, grad_accum) dari tahap1-text8.md
        ("vanilla", 1.432, 1.473, 1.00, 2262, 14.5, "L4", 2),
        ("gumbel", 1.434, 1.478, 4.91, 216, 8.6, "A100 40GB", 2),
        ("whitespace", 1.441, 1.485, 5.83, 828, 13.0, "L4", 1),
    ]
    rows = [[LABEL[v], f(va, 3), f(te, 3), f(sf, 2), f"{ms:,}", f(mem, 1), gpu, str(ga)]
            for v, va, te, sf, ms, mem, gpu, ga in rows_src]
    return tabular("lrrrrrlr", ["Variant", "Valid BPC", "Test BPC", "SF", "ms/step", "Mem. (GB)", "GPU",
                                "Grad. accum."], rows, "results/fase_b/tahap1-text8.md (disalin di skrip ini)",
                   pre="\\small\n")


def table_parity() -> str:
    t = pd.read_csv(RES / "fase_a" / "table_parity_ind.csv", index_col=0)
    langs = list(t.columns)
    rows = [[name] + [f(v, 2) for v in t.loc[name]] for name in t.index]
    return tabular("l" + "r" * len(langs), ["Tokenizer"] + [f"\\texttt{{{c}}}" for c in langs], rows,
                   "results/fase_a/table_parity_ind.csv", pre="\\small\n\\setlength{\\tabcolsep}{4pt}\n")


def table_compute() -> str:
    df = pd.read_csv(RES / "durasi" / "durasi-run.csv")
    gpu_en = {"A100 40 GB": "A100", "L4": "L4", "tidak tercatat (kemungkinan L4)": "L4$^\\ddagger$",
              "CPU (Colab)": "CPU"}
    desc = {
        "B.1": "text8 sanity check (5k steps)",
        "B.2": "wiki40b-id, 6 variants, seed 1 (15k steps)",
        "B.3": "wiki40b-id, seeds 2--3 of 3 variants",
        "B.4": "wiki40b-id, seeds 2--3 of 3 other variants",
        "B.5": "wiki40b-id, fixed SF 5, 3 seeds",
        "C": "Boundary analysis (CPU, run twice)",
        "D.1": "Javanese, 6 variants (5k steps)",
        "D.2": "Sundanese, 6 variants (5k steps)",
        "D.3": "Indonesian control, 6 variants (5k steps)",
    }

    def hm(s: float) -> str:
        h, m = divmod(round(s / 60), 60)
        return f"{h}h {m:02d}m" if h else f"{m}m"

    rows, tot_l, tot_u = [], 0.0, 0.0
    for kode, isi in desc.items():
        g = df[df.subfase == kode]
        gpus = ", ".join(sorted({gpu_en[x] for x in g.gpu}))
        lat = g.latih_s.sum()
        est = g.dinding_s.fillna(g.latih_s * 1.05)
        unit = est[g.gpu == "A100 40 GB"].sum() / 3600 * A100_UNIT_PER_HOUR
        tot_l += lat if lat == lat else 0
        tot_u += unit
        rows.append([kode, isi, str(len(g)), gpus, hm(lat) if lat else "--", f"{unit:.0f}"])
    rows.append(["MIDRULE"])
    n = int((df.subfase != "C").sum())
    rows.append(["Total", "", str(n), "", hm(tot_l), f"{tot_u:.0f}"])
    return tabular("llrlrr", ["Stage", "Content", "Runs", "GPU", "Training|time", "Colab|units"], rows,
                   "results/durasi/durasi-run.csv", pre="\\small\n")


# ------------------------------------------------------------------ hiperparameter


def _defaults() -> tuple[dict, dict]:
    """Baca DEFAULTS (train.py) dan ModelConfig (model.py) tanpa mengimpor torch."""
    train_src = ast.parse((ROOT / "src" / "dtp" / "train.py").read_text())
    train = next(ast.literal_eval(n.value) for n in train_src.body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "DEFAULTS")
    model_src = ast.parse((ROOT / "src" / "dtp" / "model.py").read_text())
    cls = next(n for n in model_src.body if isinstance(n, ast.ClassDef) and n.name == "ModelConfig")
    model = {}
    for n in cls.body:
        if isinstance(n, ast.AnnAssign) and n.value is not None:
            try:
                model[n.target.id] = ast.literal_eval(n.value)
            except ValueError:
                pass
    return train, model


def _merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def table_hparams() -> str:
    train_def, model_def = _defaults()

    def cfg(path: str) -> dict:
        c = _merge(train_def, yaml.safe_load((ROOT / "configs" / path).read_text()))
        c["model"] = _merge(model_def, c["model"])
        return c

    long, short = cfg("wiki40b-id/gumbel.yaml"), cfg("wiki-jv/gumbel.yaml")
    uni, ent, fx5 = cfg("wiki40b-id/unigram.yaml"), cfg("wiki40b-id/entropy.yaml"), cfg("wiki40b-id/fixed5.yaml")
    van = cfg("wiki40b-id/vanilla.yaml")
    m, t = long["model"], long["train"]

    def sci(x: float) -> str:
        mant, exp = f"{x:.1e}".split("e")
        return f"${mant}\\times 10^{{{int(exp)}}}$"

    def both(key: str, fmt=str) -> tuple[str, str]:
        return fmt(long["train"][key]), fmt(short["train"][key])

    a, b = both("max_step", lambda x: f"{x:,}")
    w1, w2 = both("warmup_step", lambda x: f"{x:,}")
    e1, e2 = both("eval_every", lambda x: f"{x:,}")
    pre, mid, post = m["layers"]
    rows = [
        ["Layers (pre, shortened, post)", f"{pre}, {mid}, {post} (vanilla: {van['model']['layers'][0]}, 0, 0)", "same"],
        ["Model dimension / FFN dimension", f"{m['d_model']} / {m['d_inner']}", "same"],
        ["Heads $\\times$ head dimension", f"{m['n_head']} $\\times$ {m['d_head']}", "same"],
        ["Dropout / attention dropout", f"{m['dropout']} / {m['dropatt']}", "same"],
        ["Attention", "relative (Transformer-XL)" if m["attn"] == "rel" else m["attn"], "same"],
        ["Context length (characters)", f"{t['tgt_len']:,}", "same"],
        ["Batch size (sequences)", f"{t['batch_size']} ({t['grad_accum']} accumulation steps)",
         f"{short['train']['batch_size']} ({short['train']['grad_accum']} accumulation steps)"],
        ["Training steps", a, b],
        ["Warm-up steps", w1, w2],
        ["Learning rate schedule", f"linear warm-up, cosine to zero, peak {sci(t['lr'])}", "same"],
        ["Optimizer", f"Adam ($\\beta_1$={t['adam_b1']}, $\\beta_2$={t['adam_b2']}, "
                      f"$\\epsilon$={sci(t['adam_eps'])})", "same"],
        ["Gradient clipping / weight decay", f"{t['clip']} / {t['weight_decay']}", "same"],
        ["Precision", t["amp"], "same"],
        ["Validation every (steps)", e1, e2],
        ["Evaluation window / stride", f"{long['eval']['total_len']:,} / {long['eval']['tgt_len']}", "same"],
        ["Fixed pooling SF", f"{t['fixed_sf']} and {fx5['train']['fixed_sf']}", f"{short['train']['fixed_sf']}"],
        ["Unigram vocabulary size", f'{int(uni["train"]["unigram_gold"].split("-")[1]):,}', "same"],
        ["Entropy window", str(ent["model"]["entropy_window"]), "same"],
        ["Gumbel prior $\\alpha$ / temperature", f"{m['prior']} / {m['temperature']}", "same"],
    ]
    return tabular("lll", ["Setting", "wiki40b-id (15k steps)", "5k-step runs"], rows,
                   "configs/, DEFAULTS di src/dtp/train.py, dan ModelConfig di src/dtp/model.py", pre="\\small\n")


TABLES = {
    "main": table_main, "boundaries": table_boundaries, "regional": table_regional, "hparams": table_hparams,
    "text8": table_text8, "perseed": table_perseed, "parity": table_parity, "affix": table_affix,
    "penalty": table_penalty, "fit": table_fit, "segmentation": table_segmentation, "compute": table_compute,
}


def build() -> dict[str, str]:
    return {name: fn() for name, fn in TABLES.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="bandingkan dengan berkas yang ada tanpa menulis")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    tables = build()
    if args.check:
        stale = [n for n, s in tables.items() if not (args.out / f"{n}.tex").exists()
                 or (args.out / f"{n}.tex").read_text() != s]
        if stale:
            sys.exit("Tabel belum diperbarui: " + ", ".join(stale) + ". Jalankan scripts/buat_tabel_latex.py.")
        print(f"{len(tables)} tabel sesuai dengan results/.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for name, s in tables.items():
        (args.out / f"{name}.tex").write_text(s)
    print(f"{len(tables)} tabel ditulis ke {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")


if __name__ == "__main__":
    main()
