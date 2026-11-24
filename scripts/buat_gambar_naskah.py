"""Membuat gambar berbahasa Inggris untuk naskah TMLR dari berkas hasil di results/.

Gambar di results/*/figures/ tetap berbahasa Indonesia untuk laporan repo. Skrip ini membuat
versi naskah dengan gaya makalah:
- label bahasa Inggris dan titik desimal,
- tanpa judul dan catatan di dalam gambar (penjelasan masuk ke caption LaTeX),
- PDF vektor selebar teks TMLR (6,5 inci), latar putih.

Data diambil dengan fungsi yang sama dengan skrip analisis, jadi angkanya identik.

Pemakaian:
    python scripts/buat_gambar_naskah.py

Keluaran (naskah/tmlr/figures/):
    overview.pdf             Gambar 1, Bagian 2.2   (results/fase_c/contoh.md)
    quality-efficiency.pdf   Gambar 2, Bagian 5.2   (results/fase_b/runs-wiki40b-id.csv)
    training-curves.pdf      Gambar 3, Bagian 6.1   (results/kurva-latih/)
    affix-recall.pdf         Gambar 4, Bagian 6.2   (results/fase_c/per-imbuhan.csv)
    zero-shot.pdf            Gambar 5, Bagian 6.3   (results/fase_c/zero-shot.csv, results/fase_a/)
    penalty-epochs.pdf       Gambar 6, Bagian 6.4   (results/fase_d/runs-fase-d.csv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "naskah" / "tmlr" / "figures"

sys.path.insert(0, str(ROOT / "scripts"))
import analyze_fase_b as fb  # noqa: E402
import analyze_fase_c as fc  # noqa: E402
import analyze_fase_d as fd  # noqa: E402

WIDTH = 6.5  # lebar teks TMLR dalam inci
WHITE, INK, INK2, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLOR = {"unigram": "#2a78d6", "gumbel": "#eb6834", "entropy": "#1baf7a", "whitespace": "#eda100",
         "fixed": INK2, "fixed5": INK2, "vanilla": INK2}
MARK = {"unigram": "o", "gumbel": "s", "entropy": "D", "whitespace": "^", "fixed": "x", "fixed5": "x",
        "vanilla": "o"}
LABEL = {"vanilla": "Vanilla", "fixed": "Fixed (SF 2)", "fixed5": "Fixed (SF 5)", "whitespace": "Whitespace",
         "unigram": "Unigram", "entropy": "Entropy", "gumbel": "Gumbel"}
LANG = {"eng": "English", "ind": "Indonesian", "jav": "Javanese", "sun": "Sundanese", "min": "Minangkabau",
        "bjn": "Banjarese", "mad": "Madurese", "ban": "Balinese", "ace": "Acehnese", "bug": "Buginese",
        "nij": "Ngaju", "bbc": "Batak Toba"}


def minus(text: str) -> str:
    """Tanda minus tipografis (U+2212) untuk label sumbu."""
    return text.replace("-", "\u2212")


def style() -> None:
    matplotlib.rcParams.update({
        "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
        "axes.edgecolor": "#b9b8ae", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.hashsalt": "dtp",
    })


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    # Tanpa tanggal pembuatan, sehingga PDF yang sama menghasilkan berkas yang sama.
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None}, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ gambar


def quality_efficiency() -> Path:
    df = pd.read_csv(RES / "fase_b" / "runs-wiki40b-id.csv")
    agg = df.groupby("variant").agg(bpc=("test_bpc", "mean"), sd=("test_bpc", "std"), sf=("test_sf", "mean"),
                                    ms=("step_ms", "mean")).reindex(fb.ORDER)
    van_ms = agg.loc["vanilla", "ms"]
    offset = {"vanilla": (7, -3, "left"), "fixed": (0, -22, "center"), "fixed5": (7, -3, "left"),
              "entropy": (-7, -3, "right"), "whitespace": (7, -3, "left"), "unigram": (0, -26, "center"),
              "gumbel": (-7, -3, "right")}
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    for v, r in agg.iterrows():
        c = "#2a78d6" if v in fb.DYNAMIC else "#c0561f"
        ax.errorbar(r.sf, r.bpc, yerr=r.sd, fmt="o", ms=6, color=c, ecolor=c, elinewidth=1.2, capsize=2.5,
                    markeredgecolor=WHITE, markeredgewidth=1, zorder=3)
        speed = "" if v == "vanilla" else f"\n{van_ms / r.ms:.1f}$\\times$ faster"
        dx, dy, ha = offset[v]
        ax.annotate(f"{LABEL[v]}{speed}", (r.sf, r.bpc), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=7.5, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlabel("Shortening factor (higher = shorter sequence in the middle block)")
    ax.set_ylabel("Test BPC (lower is better)")
    ax.set_xlim(0.5, 8.3)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.10 * (hi - lo), hi)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.3f}")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#2a78d6", label="dynamic pooling"),
                       Line2D([], [], marker="o", ls="", color="#c0561f", label="baselines")],
              frameon=False, loc="upper right")
    return save(fig, "quality-efficiency.pdf")


def training_curves() -> Path:
    t = pd.read_csv(RES / "kurva-latih" / "latih.csv.gz")
    e = pd.read_csv(RES / "kurva-latih" / "evaluasi.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    w = e[e.dataset == "wiki40b-id"].pivot_table(index=["step", "seed"], columns="varian", values="val_bpc")
    steps = sorted(w.index.get_level_values(0).unique())
    a1.axhline(0, color=MUTED, linewidth=0.8)
    for v in ("unigram", "whitespace", "gumbel", "entropy"):
        d = [(w.loc[s][v] - w.loc[s]["fixed"]).mean() for s in steps]
        a1.plot(steps, d, color=COLOR[v], marker=MARK[v], linewidth=1.5, markersize=5, markeredgecolor=WHITE,
                markeredgewidth=1, label=LABEL[v])
    a1.set_xticks(steps, [f"{s // 1000}k" for s in steps])
    a1.set_xlabel("Training step")
    a1.set_ylabel("Valid BPC minus Fixed (SF 2)")
    a1.yaxis.set_major_formatter(lambda v, _: minus(f"{v:+.3f}"))
    a1.grid(axis="y", color=GRID, linewidth=0.6)
    a1.legend(frameon=False, loc="lower left", fontsize=7)
    a1.set_title("(a) Gap to fixed pooling", loc="left", fontsize=8.5, color=INK)

    tw = t[t.dataset == "wiki40b-id"]
    for v in ("unigram", "gumbel", "entropy"):
        g = tw[tw.varian == v].groupby("step").sf.mean()
        a2.plot(g.index, g.values, color=COLOR[v], linewidth=1.5, label=LABEL[v])
    a2.axvline(500, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    a2.set_xticks([0, 5000, 10000, 15000], ["0", "5k", "10k", "15k"])
    a2.set_xlabel("Training step")
    a2.set_ylabel("Shortening factor")
    a2.grid(axis="y", color=GRID, linewidth=0.6)
    a2.legend(frameon=False, loc="upper right", fontsize=7)
    a2.set_title("(b) Shortening factor during training", loc="left", fontsize=8.5, color=INK)
    fig.tight_layout(w_pad=2.0)
    return save(fig, "training-curves.pdf")


def affix_recall() -> Path:
    m = fc.affix_matrix(pd.read_csv(RES / "fase_c" / "per-imbuhan.csv"))
    cols = [c for c in m.columns if c != "n"]
    names = {"Tokenizer Unigram": "Unigram\ntokenizer", "Entropy": "Entropy\n(3 seeds)",
             "Predictor Unigram": "Unigram pred.\n(3 seeds)"}
    data = m[cols].to_numpy(dtype=float)
    cmap = LinearSegmentedColormap.from_list("blue", fc.BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color=WHITE if v >= 0.55 else INK2)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(m)), minor=True)
    ax.grid(which="minor", color=WHITE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.axhline(len(fc.PREFIX) - 0.5, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(cols)), [names.get(c, c.replace(" s", "\nseed ")) for c in cols], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(m)), [f"{k}  (n={n:,})" for k, n in m.n.items()], fontsize=7.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return save(fig, "affix-recall.pdf")


def zero_shot() -> Path:
    par = fc.zero_shot(pd.read_csv(RES / "fase_c" / "zero-shot.csv"))
    par = par.drop(index="ind")  # acuan: semua nilainya 1 menurut definisi (garis vertikal)
    langs = list(par.index)
    y = np.arange(len(langs))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    ax.axvline(1.0, color=MUTED, linewidth=0.8, zorder=1)
    ax.scatter(par["tokenizer Gemma 3/4"], y, s=40, facecolor=WHITE, edgecolor=INK2, linewidth=1.2, zorder=2)
    for v in ("unigram", "gumbel", "entropy"):
        ax.scatter(par[v], y, s=36, color=COLOR[v], marker=MARK[v], edgecolor=WHITE, linewidth=1, zorder=3)
    ax.set_yticks(y, [LANG.get(c, c) for c in langs])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel("Number of segments relative to Indonesian (parallel sentences, 1 = same)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=WHITE, markeredgecolor=INK2, markersize=6,
                      label="Gemma 3/4 tokenizer (tokens)")]
    handles += [Line2D([], [], marker=MARK[v], ls="", color=COLOR[v], markersize=5.5,
                       label={"unigram": "Unigram predictor", "gumbel": "Gumbel", "entropy": "Entropy"}[v])
                for v in ("unigram", "gumbel", "entropy")]
    ax.legend(handles=handles, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.17))
    return save(fig, "zero-shot.pdf")


def penalty_epochs() -> Path:
    r = pd.read_csv(RES / "fase_d" / "runs-fase-d.csv")
    names = {"wiki40b-id-5k": "Indonesian\n(control)", "wiki-jv": "Javanese", "wiki-su": "Sundanese"}
    ds_sorted = sorted(fd.META, key=fd.epochs)
    xs = [fd.epochs(ds) for ds in ds_sorted]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for v in fd.DYN + ["fixed"]:
        ys = [r[(r.dataset == ds) & (r.variant == v)].test_bpc.iloc[0]
              - r[(r.dataset == ds) & (r.variant == "vanilla")].test_bpc.iloc[0] for ds in ds_sorted]
        dashed = v == "fixed"
        ax.plot(xs, ys, color=COLOR[v], marker=MARK[v], markersize=5, linewidth=1.0 if dashed else 1.5,
                linestyle=(0, (4, 3)) if dashed else "-", markeredgecolor=COLOR[v] if dashed else WHITE,
                markeredgewidth=1.2 if dashed else 1, zorder=3, label=LABEL[v])
    x8 = fd.STEP_CHARS / fd.TEXT8["train_chars"]
    for v in ("gumbel", "whitespace"):
        ax.scatter([x8], [fd.TEXT8[v] - fd.TEXT8["vanilla"]], color=COLOR[v], marker=MARK[v], s=26,
                   edgecolor=WHITE, linewidth=1, zorder=3, alpha=0.6)
    ticks = sorted([(x, names[ds]) for ds, x in zip(ds_sorted, xs)] + [(x8, "text8")])
    ax.set_xticks([x for x, _ in ticks], [f"{lab}\n{x:.2f} epochs" for x, lab in ticks], fontsize=7.5)
    for lab in ax.get_xticklabels():
        lab.set_color(MUTED if "text8" in lab.get_text() else INK2)
    ax.set_xlabel("Passes over the training corpus in 5,000 steps")
    ax.set_ylabel("Test BPC minus Vanilla")
    ax.yaxis.set_major_formatter(lambda v, _: minus(f"{v:+.2f}"))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlim(0, 2.45)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=7.5)
    return save(fig, "penalty-epochs.pdf")


EXAMPLE_PHRASE = "susunan pengurus terdiri dari dua orang perwakilan"
EXAMPLE_BLOCK = "Potongan mulai karakter 120000"
EXAMPLE_ROWS = [  # (nama baris di contoh.md, label di gambar, warna)
    ("morfologi", "Affix reference", MUTED),
    ("acuan: whitespace", "Whitespace", COLOR["whitespace"]),
    ("wiki40b-id-unigram-s1", "Unigram predictor", COLOR["unigram"]),
    ("wiki40b-id-entropy-s1", "Entropy", COLOR["entropy"]),
    ("wiki40b-id-gumbel-s1", "Gumbel (seed 1)", COLOR["gumbel"]),
    ("wiki40b-id-gumbel-s3", "Gumbel (seed 3)", COLOR["gumbel"]),
]


def example_segments() -> dict[str, list[str]]:
    """Segmen frasa contoh per baris, diambil dari results/fase_c/contoh.md.

    contoh.md hanya menandai batas DI DALAM kata dengan |. Batas kata ditaruh di spasi
    (spasi ikut segmen sebelumnya), sesuai recall kata 0,99 sampai 1,00 di semua model.
    """
    text = (RES / "fase_c" / "contoh.md").read_text()
    block = text.split(f"## {EXAMPLE_BLOCK}", 1)[1].split("```text", 1)[1].split("```", 1)[0]
    rows = {}
    for line in block.strip().splitlines():
        name, seq = line[:30].strip(), line[30:].rstrip()
        rows[name] = seq
    out = {}
    for name, _, _ in EXAMPLE_ROWS:
        seq = rows[name]
        plain = seq.replace("|", "")
        start = plain.index(EXAMPLE_PHRASE)
        # Posisi batas (setelah karakter ke-i di plain).
        cuts, i = set(), 0
        for ch in seq:
            if ch == "|":
                cuts.add(i - 1)
            else:
                i += 1
        segs, cur = [], ""
        for k, ch in enumerate(EXAMPLE_PHRASE):
            cur += ch
            if ch == " " or (start + k) in cuts:
                segs.append(cur)
                cur = ""
        if cur:
            segs.append(cur)
        out[name] = segs
    return out


def overview() -> Path:
    from matplotlib.patches import FancyBboxPatch, Polygon

    fig = plt.figure(figsize=(WIDTH, 2.9))
    # ---------------- (a) skema hourglass
    a = fig.add_axes((0.0, 0.0, 0.30, 1.0))
    a.set_xlim(0, 10)
    a.set_ylim(0, 12)
    a.axis("off")
    a.text(0, 11.6, "(a) Hourglass with dynamic pooling", fontsize=8.5, color=INK, va="top")

    def block(y, w, label, color, h=1.15):
        a.add_patch(FancyBboxPatch((5 - w / 2, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                   facecolor=color, edgecolor="none"))
        a.text(5, y + h / 2, label, ha="center", va="center", fontsize=7.5, color=INK)

    light, mid = "#e8f0fb", "#cde2fb"
    a.text(5, 0.35, r"characters  $x_1 \ldots x_T$", ha="center", fontsize=7.5, color=INK2)
    block(1.0, 8.4, "2 layers (full length $T$)", light)
    block(2.75, 8.4, "boundary predictor $b_t$", "#fdeee6")
    a.add_patch(Polygon([(0.8, 4.15), (9.2, 4.15), (7.0, 5.05), (3.0, 5.05)], closed=True,
                        facecolor="#eeeeea", edgecolor="none"))
    a.text(5, 4.6, "pool segments", ha="center", va="center", fontsize=7.5, color=INK)
    block(5.25, 4.0, "8 layers", mid, h=1.6)
    a.text(9.6, 6.05, "length\n" + r"$T/\mathrm{SF}$", ha="right", va="center", fontsize=6.5, color=MUTED)
    a.add_patch(Polygon([(3.0, 7.05), (7.0, 7.05), (9.2, 7.95), (0.8, 7.95)], closed=True,
                        facecolor="#eeeeea", edgecolor="none"))
    a.text(5, 7.5, "upsample", ha="center", va="center", fontsize=7.5, color=INK)
    block(8.15, 8.4, "2 layers (full length $T$)", light)
    a.text(5, 9.85, "next-character prediction", ha="center", fontsize=7.5, color=INK2)
    for y0, y1 in ((0.75, 1.0), (2.15, 2.75), (3.9, 4.15), (5.05, 5.25), (6.85, 7.05), (7.95, 8.15),
                   (9.3, 9.75)):
        a.annotate("", (5, y1), (5, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.6,
                                                          shrinkA=0, shrinkB=0, mutation_scale=6))

    # ---------------- (b) contoh segmentasi
    b = fig.add_axes((0.33, 0.0, 0.67, 1.0))
    segs = example_segments()
    n = len(EXAMPLE_PHRASE)
    label_w = 15.5
    b.set_xlim(-label_w, n + 0.5)
    rows = len(EXAMPLE_ROWS)
    b.set_ylim(-0.6, rows + 0.9)
    b.axis("off")
    b.text(-label_w, rows + 0.75, "(b) Segments of the same Wikipedia phrase", fontsize=8.5, color=INK, va="top")
    for r, (name, label, color) in enumerate(EXAMPLE_ROWS):
        y = rows - 1 - r
        b.text(-label_w, y, label, ha="left", va="center", fontsize=7.5, color=INK2)
        x = 0
        word_start = 0
        parts = segs[name]
        for k, seg in enumerate(parts):
            core = seg.rstrip(" ")
            for j, ch in enumerate(core):
                b.text(x + j, y, ch, ha="center", va="center", fontsize=7, family="DejaVu Sans Mono", color=INK)
            end = x + len(core)
            if seg.endswith(" ") or k == len(parts) - 1:
                # Satu kotak per kata, batas di dalam kata digambar sebagai garis gelap.
                b.add_patch(FancyBboxPatch((word_start - 0.45, y - 0.33), end - word_start - 0.1, 0.66,
                                           boxstyle="round,pad=0.0,rounding_size=0.18",
                                           facecolor=color, alpha=0.28, edgecolor="none"))
                word_start = x + len(seg)
            else:
                for y0, y1 in ((y + 0.16, y + 0.46), (y - 0.46, y - 0.16)):
                    b.plot([end - 0.5, end - 0.5], [y0, y1], color=color, linewidth=1.8, solid_capstyle="round")
            x += len(seg)
    return save(fig, "overview.pdf")


FIGURES = [overview, quality_efficiency, training_curves, affix_recall, zero_shot, penalty_epochs]


def main() -> None:
    style()
    for fn in FIGURES:
        print(fn().relative_to(ROOT))


if __name__ == "__main__":
    main()
