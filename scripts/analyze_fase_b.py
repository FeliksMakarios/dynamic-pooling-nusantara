"""Analisis Fase B: tabel rata-rata antar seed, uji-t berpasangan, dan grafik.

Masukan : results/fase_b/runs-wiki40b-id.csv (satu baris per run, dari final.json)
Keluaran: results/fase_b/tabel-wiki40b-id.md
          results/fase_b/figures/kualitas-vs-efisiensi.png

Uji statistik mengikuti makalah (Tabel 1): uji-t Student berpasangan per seed,
p < 0,05. Pasangan dibentuk dari seed yang sama, karena seed menentukan urutan data
dan inisialisasi. Uji hanya dilakukan bila kedua varian punya seed yang sama.

    python scripts/analyze_fase_b.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1] / "results" / "fase_b"
ORDER = ["vanilla", "fixed", "fixed5", "whitespace", "unigram", "entropy", "gumbel"]
LABEL = {"vanilla": "Vanilla", "fixed": "Fixed (SF 2)", "fixed5": "Fixed (SF 5)", "whitespace": "Whitespace",
         "unigram": "Unigram", "entropy": "Entropy", "gumbel": "Gumbel"}
DYNAMIC = {"whitespace", "unigram", "entropy", "gumbel"}


def fmt(x: float, d: int = 3, bahasa: str = "id") -> str:
    """Angka dengan koma desimal (id) atau titik desimal (en)."""
    teks = f"{x:.{d}f}"
    return teks if bahasa == "en" else teks.replace(".", ",")


# Teks grafik dalam dua bahasa: "id" untuk README.id.md, "en" untuk README.md.
TEKS_PLOT = {
    "id": {"cepat": "{x}x lebih cepat", "seed": "seed",
           "xlabel": "Shortening factor (lebih besar = urutan di blok tengah lebih pendek)",
           "ylabel": "BPC uji (lebih kecil = lebih baik)",
           "dinamis": "pooling dinamis", "pembanding": "pembanding",
           "judul": "wiki40b-id, 15.000 langkah: kanan bawah = lebih efisien dan lebih baik",
           "catatan": "Batang galat: simpangan baku antar seed. Kecepatan: ms per langkah di A100 "
                      "dibanding vanilla."},
    "en": {"cepat": "{x}x faster", "seed": "seeds",
           "xlabel": "Shortening factor (higher = shorter sequence in the middle block)",
           "ylabel": "Test BPC (lower = better)",
           "dinamis": "dynamic pooling", "pembanding": "baseline",
           "judul": "wiki40b-id, 15,000 steps: bottom right = more efficient and better",
           "catatan": "Error bars: standard deviation across seeds. Speed: ms per step on an A100 "
                      "relative to vanilla."},
}


def paired(df: pd.DataFrame, a: str, b: str, col: str = "test_bpc"):
    pa = df[df.variant == a].set_index("seed")[col]
    pb = df[df.variant == b].set_index("seed")[col]
    seeds = sorted(set(pa.index) & set(pb.index))
    if len(seeds) < 2:
        return None
    diff = pa[seeds].to_numpy() - pb[seeds].to_numpy()
    return diff.mean(), stats.ttest_rel(pa[seeds], pb[seeds]).pvalue, len(seeds)


def table(df: pd.DataFrame) -> str:
    # Kolom pembanding: vanilla, fixed SF 2, dan fixed SF 5 bila sudah ada datanya.
    refs = [r for r in ("vanilla", "fixed", "fixed5") if (df.variant == r).any()]
    head = " | ".join(f"vs {LABEL[r]}" for r in refs)
    rows = [f"| Varian | Seed | BPC uji | BPC validasi | SF | ms/langkah | Memori (GB) | {head} |",
            "|---|---:|---:|---:|---:|---:|---:|" + "---|" * len(refs)]
    for v in ORDER:
        g = df[df.variant == v]
        if g.empty:
            continue
        n = len(g)

        def ms(col, d=4):
            return fmt(g[col].mean(), d) + (f" ± {fmt(g[col].std(ddof=1), d)}" if n > 1 else "")

        cmp = []
        for ref in refs:
            if v == ref:
                cmp.append("")
                continue
            r = paired(df, v, ref)
            cmp.append("butuh ≥ 2 seed" if r is None else
                       f"{fmt(r[0], 4)}, {'p < 0,001' if r[1] < 0.001 else 'p = ' + fmt(r[1], 3)}"
                       f"{' ⋆' if r[1] < 0.05 and r[0] < 0 else ''}")
        rows.append(f"| {LABEL[v]} | {n} | {ms('test_bpc')} | {ms('valid_bpc')} | "
                    f"{fmt(g.test_sf.mean(), 2)}x | {g.step_ms.mean():.0f} | "
                    f"{fmt(g.peak_mem_gb.mean(), 1)} | " + " | ".join(cmp) + " |")
    return "\n".join(rows)


def plot(df: pd.DataFrame, path: Path, bahasa: str = "id") -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    T = TEKS_PLOT[bahasa]
    surface, ink, ink2, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    blue, orange = "#2a78d6", "#eb6834"      # slot 1 dan 2 palet dataviz
    mpl.rcParams.update({"figure.facecolor": surface, "axes.facecolor": surface,
                         "savefig.facecolor": surface, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": ink2, "xtick.color": muted, "ytick.color": muted,
                         "font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    agg = df.groupby("variant").agg(bpc=("test_bpc", "mean"), sd=("test_bpc", "std"),
                                    sf=("test_sf", "mean"), ms=("step_ms", "mean"),
                                    n=("seed", "count")).reindex(ORDER).dropna(subset=["bpc"])
    vanilla_ms = agg.loc["vanilla", "ms"] if "vanilla" in agg.index else np.nan
    # Posisi label diatur per varian agar tidak bertumpuk.
    # Label di samping titik, bukan di atas atau bawah, karena batang galat 3 seed tinggi.
    offset = {"vanilla": (9, -10, "left"), "fixed": (0, -30, "center"),
              "fixed5": (10, -8, "left"), "entropy": (-10, -8, "right"),
              "whitespace": (10, -8, "left"), "unigram": (0, -34, "center"), "gumbel": (-10, -8, "right")}
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    for v, r in agg.iterrows():
        color = blue if v in DYNAMIC else orange
        ax.errorbar(r.sf, r.bpc, yerr=0 if np.isnan(r.sd) else r.sd, fmt="o", ms=8,
                    color=color, ecolor=color, elinewidth=1.5, capsize=3,
                    markeredgecolor=surface, markeredgewidth=1.5, zorder=3)
        speed = "" if v == "vanilla" else T["cepat"].format(x=fmt(vanilla_ms / r.ms, 1, bahasa))
        seeds = "1 seed" if r.n == 1 else f"{int(r.n)} {T['seed']}"
        dx, dy, ha = offset.get(v, (8, 4, "left"))
        detail = seeds + (f", {speed}" if speed else "")
        ax.annotate(f"{LABEL[v]}\n{detail}", (r.sf, r.bpc), xytext=(dx, dy), ha=ha,
                    textcoords="offset points", fontsize=8.5, color=ink2)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_xlabel(T["xlabel"], fontsize=9)
    ax.set_ylabel(T["ylabel"])
    ax.set_xlim(0.5, 8.7)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.08 * (hi - lo), hi)
    ax.yaxis.set_major_formatter(lambda v, _: fmt(v, 3, bahasa))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=blue, label=T["dinamis"]),
                       Line2D([], [], marker="o", ls="", color=orange, label=T["pembanding"])],
              frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title(T["judul"], loc="left", fontsize=11.5, color=ink, pad=10)
    fig.text(0.01, 0.01, T["catatan"], fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(ROOT / "runs-wiki40b-id.csv")
    md = ["# Fase B: tabel wiki40b-id (dibuat otomatis oleh scripts/analyze_fase_b.py)", "",
          "Rata-rata ± simpangan baku antar seed. Kolom 'vs' berisi selisih BPC uji rata-rata "
          "(negatif = lebih baik) dan p uji-t berpasangan per seed. Tanda ⋆ berarti lebih baik "
          "dengan p < 0,05.", "", table(df), ""]
    (ROOT / "tabel-wiki40b-id.md").write_text("\n".join(md))
    plot(df, ROOT / "figures" / "kualitas-vs-efisiensi.png")
    plot(df, ROOT / "figures" / "kualitas-vs-efisiensi_en.png", bahasa="en")
    print("\n".join(md))


if __name__ == "__main__":
    main()
