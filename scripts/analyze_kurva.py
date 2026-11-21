"""Analisis kurva latih dari log.jsonl semua run (Fase B dan D).

Masukan : results/kurva-latih/latih.csv.gz   (satu baris per 100 langkah per run)
          results/kurva-latih/evaluasi.csv   (BPC validasi di tengah pelatihan)
Keluaran: results/kurva-latih/tabel-kurva.md
          results/kurva-latih/figures/kurva-latih.png

Catatan: BPC validasi di tengah pelatihan dihitung pada 500 jendela pertama data validasi
(train.eval_max_windows), bukan seluruh data validasi seperti final.json. Angkanya
sebanding antarrun dan antarlangkah, tetapi tidak sama dengan BPC akhir.

Kedua CSV dibuat dari log.jsonl di MyDrive/dtp-nusantara/runs/<run>/ dengan
    python scripts/analyze_kurva.py --from-logs <folder berisi <run>.jsonl>

    python scripts/analyze_kurva.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parents[1] / "results" / "kurva-latih"
DYN = ["unigram", "whitespace", "gumbel", "entropy"]
LABEL = {"unigram": "Unigram", "whitespace": "Whitespace", "gumbel": "Gumbel", "entropy": "Entropy",
         "fixed": "Fixed (SF 2)", "vanilla": "Vanilla"}
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
# Warna mengikuti entitas, sama dengan grafik Fase C: Unigram biru, Gumbel oranye, entropy aqua.
COLOR = {"unigram": "#2a78d6", "gumbel": "#eb6834", "entropy": "#1baf7a", "whitespace": "#eda100"}
MARK = {"unigram": "o", "gumbel": "s", "entropy": "D", "whitespace": "^"}


def num(x: float, d: int = 4, sign: bool = False) -> str:
    """Angka dengan koma desimal, mis. 1,1542 atau -0,0049."""
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace(".", ",")


def step_label(s: int) -> str:
    return f"{s:,}".replace(",", ".")


def from_logs(folder: Path) -> None:
    rows, ev = [], []
    for f in sorted(folder.glob("*.jsonl")):
        ds, var, seed = f.stem.rsplit("-", 2)
        # Log lama bisa memuat langkah ganda bila sesi putus sebelum checkpoint pertama
        # (sebelum open_log di train.py). Yang dipakai adalah catatan terakhir per langkah.
        last = {}
        for line in f.read_text().splitlines():
            r = json.loads(line)
            last[(r["type"], r["step"])] = r
        for r in last.values():
            r.update(dataset=ds, varian=var, seed=int(seed[1:]))
            (rows if r["type"] == "train" else ev).append(r)
    cols = ["dataset", "varian", "seed", "step", "epoch", "lr", "gpu", "bpc", "lm_loss", "b_loss", "sf",
            "p_boundary", "ws_precision", "ws_recall", "ws_f1", "step_ms", "peak_mem_gb"]
    pd.DataFrame(rows).reindex(columns=cols).sort_values(cols[:4]).to_csv(
        OUT / "latih.csv.gz", index=False, float_format="%.5g",
        compression={"method": "gzip", "mtime": 0})          # isi sama, berkas sama persis
    pd.DataFrame(ev)[["dataset", "varian", "seed", "step", "val_bpc", "val_sf"]].sort_values(
        ["dataset", "varian", "seed", "step"]).to_csv(OUT / "evaluasi.csv", index=False, float_format="%.5g")


def table_checkpoints(e: pd.DataFrame) -> str:
    """Selisih BPC validasi terhadap fixed dan vanilla di setiap titik evaluasi wiki40b-id."""
    w = e[e.dataset == "wiki40b-id"].pivot_table(index=["step", "seed"], columns="varian", values="val_bpc")
    rows = ["| Langkah | Varian | BPC validasi | vs Fixed (SF 2) | vs Vanilla |", "|---:|---|---:|---|---|"]
    for s in sorted(w.index.get_level_values(0).unique()):
        q = w.loc[s]
        for v in DYN + ["fixed", "vanilla"]:
            cells = []
            for ref in ("fixed", "vanilla"):
                if v == ref:
                    cells.append("")
                    continue
                d = q[v] - q[ref]
                p = stats.ttest_rel(q[v], q[ref]).pvalue
                star = " ⋆" if p < 0.05 and d.mean() < 0 else ""
                pv = "p < 0,001" if p < 0.001 else f"p = {num(p, 3)}"
                cells.append(f"{num(d.mean(), sign=True)}, {pv}{star}")
            rows.append(f"| {step_label(s)} | {LABEL[v]} | {num(q[v].mean())} | {cells[0]} | {cells[1]} |")
    return "\n".join(rows)


def table_jv(e: pd.DataFrame) -> str:
    j = e[(e.dataset == "wiki-jv") & (e.step == e[e.dataset == "wiki-jv"].step.max())]
    j = j.set_index("varian").val_bpc.sort_values()
    rows = ["| Varian | BPC validasi (langkah 5.000) | vs Vanilla |", "|---|---:|---:|"]
    for v, b in j.items():
        rows.append(f"| {LABEL[v]} | {num(b)} | {num(b - j['vanilla'], sign=True)} |")
    return "\n".join(rows)


def table_boundary(t: pd.DataFrame) -> str:
    w = t[(t.dataset == "wiki40b-id") & t.varian.isin(["gumbel", "entropy", "unigram"])]
    steps = [100, 500, 1000, 3000, 5000, 10000, 15000]
    rows = ["| Varian | Besaran | " + " | ".join(step_label(s) for s in steps) + " |",
            "|---|---|" + "---:|" * len(steps)]
    for v in ("gumbel", "entropy", "unigram"):
        g = w[w.varian == v].groupby("step")[["sf", "ws_precision", "b_loss"]].mean()
        for c, lab in (("sf", "SF"), ("ws_precision", "presisi spasi"), ("b_loss", "loss batas")):
            rows.append(f"| {LABEL[v]} | {lab} | " + " | ".join(num(g.loc[s, c], 3) for s in steps) + " |")
    return "\n".join(rows)


def plot(t: pd.DataFrame, e: pd.DataFrame, path: Path) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=200)

    # Panel kiri: selisih BPC validasi terhadap fixed, rata-rata 3 seed.
    w = e[e.dataset == "wiki40b-id"].pivot_table(index=["step", "seed"], columns="varian", values="val_bpc")
    steps = sorted(w.index.get_level_values(0).unique())
    a1.axhline(0, color=MUTED, linewidth=1)
    for v in DYN:
        d = [(w.loc[s][v] - w.loc[s]["fixed"]).mean() for s in steps]
        a1.plot(steps, d, color=COLOR[v], marker=MARK[v], linewidth=2, markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        a1.annotate(LABEL[v], (steps[-1], d[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)
    a1.set_xticks(steps, [step_label(s) for s in steps])
    a1.set_xlim(steps[0] - 1500, steps[-1] + 4200)
    a1.set_xlabel("Langkah latih")
    a1.set_ylabel("BPC validasi dikurangi Fixed SF 2")
    a1.yaxis.set_major_formatter(lambda v, _: f"{v:+.3f}".replace(".", ","))
    a1.grid(axis="y", color=GRID, linewidth=0.8)
    a1.text(0.99, 0.98, "di atas 0: lebih buruk dari Fixed", transform=a1.transAxes, ha="right",
             va="top", fontsize=7.5, color=MUTED)
    a1.text(0.01, 0.02, "di bawah 0: lebih baik dari Fixed", transform=a1.transAxes, ha="left",
             va="bottom", fontsize=7.5, color=MUTED)
    a1.set_title("Keunggulan atas Fixed muncul setelah 5.000 langkah", loc="left", fontsize=10.5, color=INK)

    # Panel kanan: SF selama pelatihan.
    tw = t[t.dataset == "wiki40b-id"]
    for v in ("unigram", "gumbel", "entropy"):
        g = tw[tw.varian == v].groupby("step").sf.mean()
        a2.plot(g.index, g.values, color=COLOR[v], linewidth=2)
        a2.annotate(LABEL[v], (g.index[-1], g.values[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)
    a2.axvline(500, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    a2.text(650, 6.95, "langkah 500", fontsize=7.5, color=MUTED, va="top")
    a2.set_xlim(0, 17800)
    a2.set_xlabel("Langkah latih")
    a2.set_ylabel("Shortening factor (rata-rata 3 seed)")
    a2.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    a2.set_xticks([0, 5000, 10000, 15000])
    a2.xaxis.set_major_formatter(lambda v, _: step_label(int(v)))
    a2.grid(axis="y", color=GRID, linewidth=0.8)
    a2.set_title("Gumbel menetapkan segmentasinya di awal", loc="left", fontsize=10.5, color=INK)

    fig.text(0.01, 0.01, "wiki40b-id, 3 seed. BPC validasi tengah latih dihitung pada 500 jendela pertama, "
             "bukan seluruh data validasi.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-logs", type=Path, help="folder berisi <run>.jsonl untuk membuat ulang CSV")
    args = ap.parse_args()
    if args.from_logs:
        from_logs(args.from_logs)
    # Run yang belum selesai (mis. Fase D yang masih berjalan) tidak ikut dianalisis.
    t = pd.read_csv(OUT / "latih.csv.gz")
    e = pd.read_csv(OUT / "evaluasi.csv")
    done = e.groupby(["dataset", "varian", "seed"]).step.max().reset_index()
    t = t.merge(done[["dataset", "varian", "seed"]], on=["dataset", "varian", "seed"])
    md = ["# Kurva latih (dibuat otomatis oleh scripts/analyze_kurva.py)", "",
          "BPC validasi tengah latih dihitung pada 500 jendela pertama data validasi, jadi tidak sama "
          "dengan BPC akhir di final.json. Selisih rata-rata atas 3 seed, p dari uji-t berpasangan. "
          "⋆ berarti lebih baik dengan p < 0,05.", "",
          "## 1. wiki40b-id: selisih terhadap Fixed dan Vanilla di setiap titik evaluasi", "",
          table_checkpoints(e), "",
          "## 2. wiki40b-id: statistik batas selama pelatihan (rata-rata 3 seed)", "",
          "Presisi spasi = porsi batas yang jatuh di spasi. Loss batas = BCE (Unigram, entropy) atau "
          "loss prior Binomial (Gumbel).", "", table_boundary(t), "",
          "## 3. wiki-jv: BPC validasi di akhir pelatihan (5.000 langkah, 1 seed)", "", table_jv(e), ""]
    (OUT / "tabel-kurva.md").write_text("\n".join(md), encoding="utf-8")
    plot(t, e, OUT / "figures" / "kurva-latih.png")
    print("\n".join(md))


if __name__ == "__main__":
    main()
