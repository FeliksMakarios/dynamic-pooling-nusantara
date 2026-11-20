"""Analisis Fase C: tabel ringkas dan grafik dari keluaran dtp.analisis_batas.

Masukan : results/fase_c/ringkasan.csv, per-imbuhan.csv, zero-shot.csv
          results/fase_c/huruf-sebelum-batas.csv (opsional, dari versi analisis_batas terbaru)
          results/fase_a/table_parity_ind.csv (premi tokenizer dari Fase A)
Keluaran: results/fase_c/tabel-fase-c.md
          results/fase_c/figures/recall-per-imbuhan.png
          results/fase_c/figures/zero-shot-segmen.png

    python scripts/analyze_fase_c.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "fase_c"
METHOD = {"entropy": "Entropy", "gumbel": "Gumbel", "unigram": "Predictor Unigram"}
TOKENIZER = "acuan: Unigram (tokenizer)"
PREFIX = ["meN-", "di-", "ber-", "ter-", "per-", "peN-", "ke-", "se-"]
SUFFIX = ["-an", "-kan", "-i", "-nya", "-pun"]
REGIONAL = ["jav", "sun", "min", "bjn", "mad", "ban", "ace", "bug", "nij"]

# Palet dataviz bawaan (slot 1 sampai 3 lolos validasi all-pairs) dan token permukaan.
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SERIES = {"unigram": ("#2a78d6", "o"), "gumbel": ("#eb6834", "s"), "entropy": ("#1baf7a", "D")}
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def fmt(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def method_of(model: str) -> str | None:
    for k in METHOD:
        if f"-{k}-s" in model:
            return k
    return None


def seed_of(model: str) -> int:
    return int(model.rsplit("-s", 1)[1])


# ------------------------------------------------------------------ tabel


def table_main(r: pd.DataFrame) -> str:
    cols = [("sf", "SF", 2), ("pct_spasi", "% spasi", 1), ("pct_akhir kata", "% akhir kata", 1),
            ("pct_imbuhan", "% imbuhan", 1), ("pct_dalam kata", "% dalam kata lain", 1),
            ("recall_kata", "recall kata", 3), ("recall_imbuhan", "recall imbuhan", 3),
            ("lift_imbuhan", "lift imbuhan", 2)]
    pct = {c for c, _, _ in cols if c.startswith("pct_")}
    head = "| Segmentasi | " + " | ".join(h for _, h, _ in cols) + " |"
    rows = [head, "|---|" + "---:|" * len(cols)]

    def cell(v, c, d, sd=None):
        k = 100 if c in pct else 1
        s = fmt(v * k, d)
        return s + (f" ± {fmt(sd * k, d)}" if sd is not None else "")

    for name, label in [("acuan: whitespace", "Whitespace (acuan)"), (TOKENIZER, "Tokenizer Unigram (acuan)")]:
        g = r[r.model == name].iloc[0]
        rows.append(f"| {label} | " + " | ".join(cell(g[c], c, d) for c, _, d in cols) + " |")
    r = r.assign(method=r.model.map(method_of))
    for m in ("entropy", "unigram"):
        g = r[r.method == m]
        rows.append(f"| {METHOD[m]} (3 seed) | " + " | ".join(
            cell(g[c].mean(), c, d, g[c].std(ddof=1)) for c, _, d in cols) + " |")
    # Gumbel per seed, karena tiap seed menemukan strategi berbeda.
    for _, g in r[r.method == "gumbel"].sort_values("model").iterrows():
        rows.append(f"| Gumbel seed {seed_of(g.model)} | " + " | ".join(cell(g[c], c, d) for c, _, d in cols) + " |")
    return "\n".join(rows)


def affix_matrix(p: pd.DataFrame) -> pd.DataFrame:
    """Recall per imbuhan: tokenizer, entropy (rata-rata), Gumbel per seed, predictor Unigram (rata-rata)."""
    p = p.assign(method=p.model.map(method_of))
    cols = {"Tokenizer Unigram": p[p.model == TOKENIZER].set_index("imbuhan").recall,
            "Entropy": p[p.method == "entropy"].groupby("imbuhan").recall.mean()}
    for _, g in p[p.method == "gumbel"].groupby("model"):
        cols[f"Gumbel s{seed_of(g.model.iloc[0])}"] = g.set_index("imbuhan").recall
    cols["Predictor Unigram"] = p[p.method == "unigram"].groupby("imbuhan").recall.mean()
    m = pd.DataFrame(cols).reindex(PREFIX + SUFFIX)
    m.insert(0, "n", p[p.model == TOKENIZER].set_index("imbuhan").n.reindex(m.index).astype(int))
    return m


def table_affix(m: pd.DataFrame) -> str:
    cols = [c for c in m.columns if c != "n"]
    rows = ["| Imbuhan | n | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for k, g in m.iterrows():
        rows.append(f"| `{k}` | {int(g.n)} | " + " | ".join(fmt(g[c], 2) for c in cols) + " |")
    return "\n".join(rows)


def zero_shot(z: pd.DataFrame) -> pd.DataFrame:
    """Jumlah segmen tiap bahasa dibagi jumlah segmen bahasa Indonesia (kalimat paralel)."""
    z = z.assign(method=z.model.map(method_of), seg=z.karakter / z.sf, kata=z.karakter / z.sf_whitespace)
    par = z.pivot(index="bahasa", columns="method", values="seg")
    par["kata"] = z.groupby("bahasa").kata.first()
    par = par / par.loc["ind"]
    fa = pd.read_csv(ROOT / "fase_a" / "table_parity_ind.csv", index_col=0).T
    par["tokenizer Gemma 3/4"] = fa["Gemma 3/4"]
    par["tokenizer XLM-R"] = fa["XLM-R"]
    return par.sort_values("tokenizer Gemma 3/4")


def table_zero(par: pd.DataFrame) -> str:
    cols = ["unigram", "gumbel", "entropy", "kata", "tokenizer Gemma 3/4", "tokenizer XLM-R"]
    label = {"unigram": "Predictor Unigram", "gumbel": "Gumbel", "entropy": "Entropy", "kata": "Jumlah kata"}
    rows = ["| Bahasa | " + " | ".join(label.get(c, c[0].upper() + c[1:]) for c in cols) + " |",
            "|---|" + "---:|" * len(cols)]
    for lang, g in par.iterrows():
        rows.append(f"| {lang} | " + " | ".join(fmt(g[c], 2) for c in cols) + " |")
    rows += ["", "Korelasi Spearman dengan premi tokenizer (jumlah token), atas 9 bahasa daerah:", "",
             "| Segmentasi | vs Gemma 3/4 | vs XLM-R |", "|---|---|---|"]
    for c in ("unigram", "gumbel", "entropy", "kata"):
        cells = []
        for t in ("tokenizer Gemma 3/4", "tokenizer XLM-R"):
            s = stats.spearmanr(par.loc[REGIONAL, c], par.loc[REGIONAL, t])
            pv = "p < 0,001" if s.pvalue < 0.001 else f"p = {fmt(s.pvalue, 3)}"
            cells.append(f"ρ = {fmt(s.statistic, 2)}, {pv}")
        rows.append(f"| {label[c]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_zero_norm(z: pd.DataFrame) -> str:
    """Uji ketahanan: kendalikan panjang teks.

    Jumlah segmen dan jumlah token sama-sama naik bila kalimatnya lebih panjang. Di sini
    yang dibandingkan adalah segmen per karakter (relatif terhadap bahasa Indonesia) dengan
    excess premium Fase A (parity token dibagi parity byte).
    """
    z = z.assign(method=z.model.map(method_of), rate=1 / z.sf)
    r = z.pivot(index="bahasa", columns="method", values="rate")
    r = r / r.loc["ind"]
    ex = pd.read_csv(ROOT / "fase_a" / "table_excess_ind.csv", index_col=0).T
    label = {"unigram": "Predictor Unigram", "gumbel": "Gumbel", "entropy": "Entropy"}
    toks = ["Gemma 3/4", "XLM-R", "Llama 3"]
    rows = ["| Segmentasi | " + " | ".join(f"vs excess premium {t}" for t in toks) + " |",
            "|---|" + "---|" * len(toks)]
    for c in ("unigram", "gumbel", "entropy"):
        cells = []
        for tk in toks:
            s = stats.spearmanr(r.loc[REGIONAL, c], ex.loc[REGIONAL, tk])
            pv = "p < 0,001" if s.pvalue < 0.001 else f"p = {fmt(s.pvalue, 3)}"
            cells.append(f"ρ = {fmt(s.statistic, 2)}, {pv}")
        rows.append(f"| {label[c]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_letters(h: pd.DataFrame) -> str:
    base = h[h.model == "semua posisi dalam kata"].set_index("huruf").porsi
    rows = ["| Segmentasi | 3 huruf teratas sebelum batas dalam kata (porsi, rasio thd. acak) |", "|---|---|"]
    for name, g in h.groupby("model", sort=False):
        if name == "semua posisi dalam kata" or name == "acuan: whitespace":
            continue
        top = g.nlargest(3, "porsi")
        cells = ", ".join(f"`{x.huruf}` {fmt(100 * x.porsi, 0)}% ({fmt(x.porsi / base.get(x.huruf, np.nan), 1)}x)"
                          for x in top.itertuples())
        rows.append(f"| {name} | {cells} |")
    return "\n".join(rows)


# ------------------------------------------------------------------ grafik


def _style():
    import matplotlib as mpl

    mpl.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                         "font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})


def plot_affix(m: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    _style()
    cols = [c for c in m.columns if c != "n"]
    data = m[cols].to_numpy(dtype=float)
    cmap = LinearSegmentedColormap.from_list("biru", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(8.6, 6.2), dpi=200)
    ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, fmt(v, 2), ha="center", va="center", fontsize=8.5,
                    color=SURFACE if v >= 0.55 else INK2)
    # Celah permukaan 2px antar sel, garis pemisah awalan dan akhiran.
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(m)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.axhline(len(PREFIX) - 0.5, color=INK2, linewidth=1)
    ax.set_xticks(range(len(cols)), [c.replace(" ", "\n", 1) for c in cols], fontsize=9, color=INK2)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(m)), [f"{k}  (n={n:,})".replace(",", ".") for k, n in m.n.items()],
                  fontsize=9, color=INK2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Recall batas imbuhan per jenis (1 = setiap batas imbuhan ditandai)",
                 loc="left", fontsize=11.5, color=INK, pad=42)
    fig.text(0.01, 0.01, "wiki40b-id validasi, 300.000 karakter. Entropy dan Predictor Unigram: rata-rata "
             "3 seed (selisih antarseed < 0,03). Gumbel per seed.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_zero(par: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _style()
    langs = list(par.index)
    y = np.arange(len(langs))
    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=200)
    ax.axvline(1.0, color=MUTED, linewidth=1, zorder=1)
    ax.scatter(par["tokenizer Gemma 3/4"], y, s=70, facecolor=SURFACE, edgecolor=INK2, linewidth=1.5,
               zorder=2, label="Tokenizer Gemma 3/4 (Fase A)")
    for m in ("unigram", "gumbel", "entropy"):
        color, marker = SERIES[m]
        ax.scatter(par[m], y, s=64, color=color, marker=marker, edgecolor=SURFACE, linewidth=1.5,
                   zorder=3, label=METHOD[m])
    ax.set_yticks(y, langs, fontsize=9.5, color=INK2)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Jumlah segmen dibanding bahasa Indonesia (kalimat paralel, 1 = sama)", fontsize=9)
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=INK2,
                      markersize=8, label="Tokenizer Gemma 3/4 (Fase A)")]
    handles += [Line2D([], [], marker=SERIES[m][1], ls="", color=SERIES[m][0], markersize=7,
                       label=f"{METHOD[m]} (model id, zero-shot)") for m in ("unigram", "gumbel", "entropy")]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, -0.13))
    ax.xaxis.set_major_formatter(lambda v, _: fmt(v, 1))
    ax.set_title("Zero-shot: predictor Unigram mewarisi premi tokenizer, Gumbel dan entropy tidak",
                 loc="left", fontsize=11.5, color=INK, pad=10)
    fig.text(0.01, 0.01, "200 kalimat NusaX-MT per bahasa, model seed 1. Bahasa diurutkan menurut premi "
             "tokenizer Gemma 3/4.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    r = pd.read_csv(OUT / "ringkasan.csv")
    m = affix_matrix(pd.read_csv(OUT / "per-imbuhan.csv"))
    par = zero_shot(pd.read_csv(OUT / "zero-shot.csv"))
    md = ["# Fase C: tabel (dibuat otomatis oleh scripts/analyze_fase_c.py)", "",
          "## 1. Ke mana batas jatuh", "",
          "Persentase dari semua batas. Lift imbuhan = porsi batas dalam kata yang jatuh di batas "
          "imbuhan dibagi peluang acak "
          f"({fmt(r.peluang_acak.iloc[0], 3)}). Lift 1 berarti tidak lebih baik dari acak.", "",
          table_main(r), "", "## 2. Recall per jenis imbuhan", "",
          "Imbuhan dengan n < 50 tidak ditampilkan.", "", table_affix(m), "",
          "## 3. Zero-shot: jumlah segmen dibanding bahasa Indonesia", "", table_zero(par), "",
          "### Uji ketahanan: segmen per karakter vs excess premium Fase A", "",
          "Mengendalikan panjang teks. Excess premium = parity token dibagi parity byte (Fase A).", "",
          table_zero_norm(pd.read_csv(OUT / "zero-shot.csv")), ""]
    if (OUT / "huruf-sebelum-batas.csv").exists():
        md += ["## 4. Huruf sebelum batas dalam kata", "",
               table_letters(pd.read_csv(OUT / "huruf-sebelum-batas.csv")), ""]
    (OUT / "tabel-fase-c.md").write_text("\n".join(md), encoding="utf-8")
    plot_affix(m, OUT / "figures" / "recall-per-imbuhan.png")
    plot_zero(par, OUT / "figures" / "zero-shot-segmen.png")
    print("\n".join(md))


if __name__ == "__main__":
    main()
