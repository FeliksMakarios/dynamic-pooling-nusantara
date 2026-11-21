"""Analisis Fase D: model per bahasa (Jawa, Sunda) dan run kontrol bahasa Indonesia.

Ketiga dataset dilatih dengan jadwal yang sama persis (5.000 langkah, warmup 500,
batch 8 x 2.048 karakter = 82 juta karakter), seed 1.

Masukan : results/fase_d/runs-fase-d.csv          (dari final.json setiap run)
          results/kurva-latih/latih.csv.gz, evaluasi.csv
Keluaran: results/fase_d/tabel-fase-d.md
          results/fase_d/figures/selisih-vs-vanilla.png

    python scripts/analyze_fase_d.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "fase_d"
STEP_CHARS = 5000 * 8 * 2048
# Ukuran data latih (karakter) dan acuan SF dari data (docs/fase-d-panduan.md).
META = {
    "wiki40b-id-5k": {"label": "Indonesia (kontrol)", "train_chars": 295e6, "sf_ws": 6.87, "sf_tok": 4.91},
    "wiki-jv": {"label": "Jawa", "train_chars": 62.6e6, "sf_ws": 6.65, "sf_tok": 4.44},
    "wiki-su": {"label": "Sunda", "train_chars": 38.7e6, "sf_ws": 6.61, "sf_tok": 4.86},
}
# text8 Tahap 1 (5.000 langkah, jadwal yang sama, BPC uji 3 desimal dari tahap1-text8.md).
TEXT8 = {"label": "text8 (Inggris)", "train_chars": 90e6, "vanilla": 1.473, "gumbel": 1.478, "whitespace": 1.485}
ORDER = ["vanilla", "fixed", "whitespace", "unigram", "entropy", "gumbel"]
DYN = ["whitespace", "unigram", "entropy", "gumbel"]
LABEL = {"vanilla": "Vanilla", "fixed": "Fixed (SF 2)", "whitespace": "Whitespace", "unigram": "Unigram",
         "entropy": "Entropy", "gumbel": "Gumbel"}
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLOR = {"unigram": "#2a78d6", "gumbel": "#eb6834", "entropy": "#1baf7a", "whitespace": "#eda100",
         "fixed": INK2}
MARK = {"unigram": "o", "gumbel": "s", "entropy": "D", "whitespace": "^", "fixed": "x"}


def num(x: float, d: int = 4, sign: bool = False) -> str:
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace(".", ",")


def epochs(ds: str) -> float:
    return STEP_CHARS / META[ds]["train_chars"]


def table_results(r: pd.DataFrame) -> str:
    rows = ["| Bahasa | Varian | BPC uji | vs Vanilla | vs Fixed | SF uji | ms/langkah |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for ds in META:
        g = r[r.dataset == ds].set_index("variant")
        for v in ORDER:
            x = g.loc[v]
            rows.append(f"| {META[ds]['label']} | {LABEL[v]} | {num(x.test_bpc)} | "
                        f"{'' if v == 'vanilla' else num(x.test_bpc - g.loc['vanilla', 'test_bpc'], sign=True)} | "
                        f"{'' if v == 'fixed' else num(x.test_bpc - g.loc['fixed', 'test_bpc'], sign=True)} | "
                        f"{num(x.test_sf, 2)} | {x.step_ms:.0f} |")
    return "\n".join(rows)


def penalty(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds in META:
        g = r[r.dataset == ds].set_index("variant").test_bpc
        d = g[DYN] - g["vanilla"]
        rows.append({"dataset": META[ds]["label"], "epoch": epochs(ds), "min": d.min(), "mean": d.mean(),
                     "max": d.max(), "fixed": g["fixed"] - g["vanilla"]})
    d = [TEXT8[v] - TEXT8["vanilla"] for v in ("gumbel", "whitespace")]
    rows.append({"dataset": TEXT8["label"], "epoch": STEP_CHARS / TEXT8["train_chars"], "min": min(d),
                 "mean": sum(d) / len(d), "max": max(d), "fixed": float("nan")})
    return pd.DataFrame(rows).sort_values("epoch")


def table_penalty(p: pd.DataFrame) -> str:
    rows = ["| Dataset | Epoch dalam 5.000 langkah | Varian dinamis vs Vanilla (min sampai maks) | Rata-rata | Fixed vs Vanilla |",
            "|---|---:|---|---:|---:|"]
    for x in p.itertuples():
        fx = "" if x.fixed != x.fixed else num(x.fixed, sign=True)
        rows.append(f"| {x.dataset} | {num(x.epoch, 2)} | {num(x.min, sign=True)} sampai {num(x.max, sign=True)} | "
                    f"{num(x.mean, sign=True)} | {fx} |")
    rows.append("")
    rows.append("text8 hanya punya Gumbel dan whitespace, dengan BPC 3 desimal.")
    return "\n".join(rows)


def table_fit(t: pd.DataFrame, e: pd.DataFrame) -> str:
    """BPC latih di akhir (rata-rata langkah 4.600 sampai 5.000) vs BPC validasi tengah latih."""
    rows = ["| Bahasa | Varian | BPC latih akhir | BPC validasi | Latih - validasi | Latih vs Vanilla | Validasi vs Vanilla |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for ds in META:
        tr = t[(t.dataset == ds) & (t.step > 4500)].groupby("varian").bpc.mean()
        va = e[(e.dataset == ds) & (e.step == 5000)].set_index("varian").val_bpc
        for v in ORDER:
            rows.append(f"| {META[ds]['label']} | {LABEL[v]} | {num(tr[v])} | {num(va[v])} | "
                        f"{num(tr[v] - va[v], sign=True)} | "
                        f"{'' if v == 'vanilla' else num(tr[v] - tr['vanilla'], sign=True)} | "
                        f"{'' if v == 'vanilla' else num(va[v] - va['vanilla'], sign=True)} |")
    return "\n".join(rows)


def table_sf(r: pd.DataFrame) -> str:
    rows = ["| Bahasa | SF whitespace (data) | SF tokenizer Unigram (data) | Predictor Unigram | Batas tokenizer yang terlewat | Gumbel | Entropy |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for ds, m in META.items():
        g = r[r.dataset == ds].set_index("variant").test_sf
        miss = 1 - m["sf_tok"] / g["unigram"]
        rows.append(f"| {m['label']} | {num(m['sf_ws'], 2)} | {num(m['sf_tok'], 2)} | {num(g['unigram'], 2)} | "
                    f"{num(100 * miss, 0)}% | {num(g['gumbel'], 2)} | {num(g['entropy'], 2)} |")
    return "\n".join(rows)


def plot(r: pd.DataFrame, path: Path) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=200)
    ax.axhline(0, color=MUTED, linewidth=1)
    ds_sorted = sorted(META, key=epochs)
    xs = [epochs(ds) for ds in ds_sorted]
    for v in DYN + ["fixed"]:
        ys = [r[(r.dataset == ds) & (r.variant == v)].test_bpc.iloc[0]
              - r[(r.dataset == ds) & (r.variant == "vanilla")].test_bpc.iloc[0] for ds in ds_sorted]
        ax.plot(xs, ys, color=COLOR[v], marker=MARK[v], markersize=7, linewidth=1.8 if v != "fixed" else 1.2,
                linestyle="-" if v != "fixed" else (0, (4, 3)), markeredgecolor=SURFACE if v != "fixed" else COLOR[v],
                markeredgewidth=1.5 if v != "fixed" else 1.5, zorder=3)
    # text8 sebagai titik terpisah (hanya Gumbel dan whitespace).
    x8 = STEP_CHARS / TEXT8["train_chars"]
    for v in ("gumbel", "whitespace"):
        ax.scatter([x8], [TEXT8[v] - TEXT8["vanilla"]], color=COLOR[v], marker=MARK[v], s=40,
                   edgecolor=SURFACE, linewidth=1.2, zorder=3, alpha=0.75)
    # Nama dataset dan epoch-nya sebagai label sumbu x, agar tidak menimpa garis.
    ticks = sorted([(x, META[ds]["label"]) for ds, x in zip(ds_sorted, xs)] + [(x8, TEXT8["label"])])
    ax.set_xticks([x for x, _ in ticks], [f"{lab}\n{num(x, 2)} epoch" for x, lab in ticks], fontsize=8.5)
    for lab in ax.get_xticklabels():
        lab.set_color(MUTED if "text8" in lab.get_text() else INK2)
    ax.set_xlabel("Epoch yang dilalui dalam 5.000 langkah (82 juta karakter / ukuran data latih)")
    ax.set_ylabel("BPC uji dikurangi Vanilla (di atas 0 = lebih buruk)")
    ax.yaxis.set_major_formatter(lambda v, _: num(v, 2, sign=True))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlim(0, 2.45)
    handles = [Line2D([], [], color=COLOR[v], marker=MARK[v], linestyle="-" if v != "fixed" else (0, (4, 3)),
                      markersize=6, label=LABEL[v]) for v in DYN + ["fixed"]]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    ax.set_title("Jadwal 5.000 langkah: kerugian pooling dinamis makin besar pada korpus yang makin kecil",
                 loc="left", fontsize=10.5, color=INK, pad=10)
    fig.text(0.01, 0.01, "Seed 1. Titik pudar: text8 Tahap 1 (Gumbel dan whitespace saja). Bahasa dan ukuran "
             "korpus masih tercampur.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    r = pd.read_csv(OUT / "runs-fase-d.csv")
    t = pd.read_csv(ROOT / "kurva-latih" / "latih.csv.gz")
    e = pd.read_csv(ROOT / "kurva-latih" / "evaluasi.csv")
    p = penalty(r)
    md = ["# Fase D: tabel (dibuat otomatis oleh scripts/analyze_fase_d.py)", "",
          "Semua run 5.000 langkah dengan jadwal yang sama, seed 1.", "",
          "## 1. BPC dan SF per bahasa", "", table_results(r), "",
          "## 2. Kerugian varian dinamis terhadap vanilla, diurutkan menurut epoch", "", table_penalty(p), "",
          "## 3. BPC latih vs BPC validasi", "",
          "BPC latih = rata-rata langkah 4.600 sampai 5.000 (dengan dropout). BPC validasi = 500 jendela "
          "pertama di langkah 5.000.", "", table_fit(t, e), "",
          "## 4. Segmentasi yang dipelajari", "", table_sf(r), ""]
    (OUT / "tabel-fase-d.md").write_text("\n".join(md), encoding="utf-8")
    plot(r, OUT / "figures" / "selisih-vs-vanilla.png")
    print("\n".join(md))


if __name__ == "__main__":
    main()
