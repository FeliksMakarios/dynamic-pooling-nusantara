"""Fase A, langkah 2: tabel, interval kepercayaan bootstrap, dan grafik.

Masukan : results/fase_a/token_counts.csv.gz (dari tokaudit.audit)
Keluaran: results/fase_a/*.csv, results/fase_a/tables.md, results/fase_a/figures/*.png

Definisi metrik (semua dihitung pada 1000 kalimat paralel yang sama):
- tokens/kalimat   : rata-rata jumlah token per kalimat.
- parity vs X      : sum token bahasa L / sum token bahasa X pada kalimat yang sama.
                     Ini "tokenization premium" ala Petrov et al. (NeurIPS 2023).
                     1,50 artinya teks L butuh 50% token lebih banyak daripada X.
- fertility        : token per kata (kata = dipisah spasi).
- chars/token      : rata-rata karakter per token (makin besar makin hemat).
- excess premium   : parity tokenizer / parity byte. Mengoreksi perbedaan panjang
                     teks asli antarbahasa, sehingga yang tersisa adalah bias tokenizer.

Interval kepercayaan 95% untuk parity memakai bootstrap berpasangan atas kalimat
(kalimat yang sama diambil ulang untuk kedua bahasa), 2000 sampel ulang.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tokaudit.registry import BY_KEY, LANG_NAMES, LANG_NAMES_EN, LANGS

LANG_ORDER = list(LANGS.values())
# Gemma 3 dan Gemma 4 menghasilkan hitungan identik pada seluruh 12.000 kalimat
# (diperiksa di check_duplicates), jadi ditampilkan sebagai satu baris.
TOK_ORDER = ["gpt2", "llama3", "qwen3", "qwen3.5", "gemma4", "mmbert", "xlmr", "bytes"]
TOK_LABEL = {k: BY_KEY[k].label for k in TOK_ORDER} | {"gemma4": "Gemma 3/4"}
N_BOOT = 2000
SEED = 20231109


# ---------------------------------------------------------------- statistik

def matrix(counts: pd.DataFrame, tok: str) -> np.ndarray:
    """Matriks [kalimat x bahasa] jumlah token, urutan bahasa = LANG_ORDER."""
    m = counts[counts.tokenizer == tok].pivot(index="sent_id", columns="lang", values="n_tokens")
    return m[LANG_ORDER].to_numpy(dtype=float)


def parity_with_ci(m: np.ndarray, ref_idx: int, rng: np.random.Generator):
    """Parity setiap bahasa terhadap kolom ref_idx, beserta CI 95% bootstrap berpasangan."""
    n = m.shape[0]
    point = m.sum(0) / m[:, ref_idx].sum()
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_sums = m[idx].sum(1)                     # N_BOOT x n_lang
    boot = boot_sums / boot_sums[:, [ref_idx]]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return point, lo, hi


def check_duplicates(counts: pd.DataFrame) -> None:
    a = counts[counts.tokenizer == "gemma3"].n_tokens.to_numpy()
    b = counts[counts.tokenizer == "gemma4"].n_tokens.to_numpy()
    if len(a) and not np.array_equal(a, b):
        raise SystemExit("Gemma 3 dan Gemma 4 berbeda. Pisahkan lagi di TOK_ORDER.")


def summarize(counts: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    ref = {code: LANG_ORDER.index(code) for code in ("eng", "ind")}
    byte_m = matrix(counts, "bytes")
    byte_par = {r: byte_m.sum(0) / byte_m[:, i].sum() for r, i in ref.items()}
    for tok in TOK_ORDER:
        m = matrix(counts, tok)
        sub = counts[counts.tokenizer == tok].groupby("lang")
        sums = sub[["n_tokens", "n_chars", "n_words"]].sum().loc[LANG_ORDER]
        par = {r: parity_with_ci(m, i, rng) for r, i in ref.items()}
        for j, lang in enumerate(LANG_ORDER):
            rows.append({
                "tokenizer": tok,
                "lang": lang,
                "tokens_per_sent": m[:, j].mean(),
                "tokens_per_sent_sd": m[:, j].std(ddof=1),
                "fertility": sums.n_tokens[lang] / sums.n_words[lang],
                "chars_per_token": sums.n_chars[lang] / sums.n_tokens[lang],
                **{f"parity_{r}": par[r][0][j] for r in ref},
                **{f"parity_{r}_lo": par[r][1][j] for r in ref},
                **{f"parity_{r}_hi": par[r][2][j] for r in ref},
                **{f"excess_{r}": par[r][0][j] / byte_par[r][j] for r in ref},
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tabel

def pivot(summary: pd.DataFrame, col: str) -> pd.DataFrame:
    p = summary.pivot(index="tokenizer", columns="lang", values=col)
    p = p.loc[TOK_ORDER, LANG_ORDER]
    p.index = [TOK_LABEL[k] for k in p.index]
    return p


def to_markdown(df: pd.DataFrame, fmt: str) -> str:
    cols = list(df.columns)
    head = "| tokenizer | " + " | ".join(cols) + " |"
    sep = "|---|" + "|".join(["---:"] * len(cols)) + "|"
    body = ["| " + str(idx) + " | " + " | ".join(fmt.format(v) for v in row) + " |"
            for idx, row in zip(df.index, df.to_numpy())]
    return "\n".join([head, sep, *body])


def write_tables(summary: pd.DataFrame, out: Path) -> None:
    summary.to_csv(out / "summary_long.csv", index=False, float_format="%.4f")
    specs = [
        ("tokens_per_sent", "Rata-rata token per kalimat", "{:.1f}"),
        ("parity_eng", "Parity terhadap bahasa Inggris (1,00 = sama dengan eng)", "{:.2f}"),
        ("parity_ind", "Parity terhadap bahasa Indonesia (1,00 = sama dengan ind)", "{:.2f}"),
        ("excess_ind", "Excess premium terhadap bahasa Indonesia (parity token / parity byte)", "{:.2f}"),
        ("fertility", "Fertility (token per kata)", "{:.2f}"),
        ("chars_per_token", "Karakter per token", "{:.2f}"),
    ]
    parts = ["# Fase A: tabel audit biaya tokenisasi NusaX-MT",
             "",
             "Dibuat otomatis oleh `python -m tokaudit.report`. Jangan disunting manual.",
             "1000 kalimat paralel per bahasa, spasi dinormalisasi, token spesial tidak dihitung.",
             "Gemma 3 dan Gemma 4 identik pada seluruh kalimat, jadi digabung.",
             ""]
    for col, title, fmt in specs:
        p = pivot(summary, col)
        p.to_csv(out / f"table_{col}.csv", float_format="%.4f")
        parts += [f"## {title}", "", to_markdown(p, fmt), ""]

    # Tabel CI untuk dua tokenizer acuan, agar ketidakpastian terlihat.
    parts += ["## Interval kepercayaan 95% parity terhadap bahasa Indonesia (bootstrap)", ""]
    ci = summary[summary.tokenizer.isin(["llama3", "gemma4", "xlmr"])].copy()
    ci["label"] = ci.tokenizer.map(TOK_LABEL)
    ci["ci"] = ci.apply(lambda r: f"{r.parity_ind:.2f} [{r.parity_ind_lo:.2f}, {r.parity_ind_hi:.2f}]",
                        axis=1)
    p = ci.pivot(index="lang", columns="label", values="ci").loc[LANG_ORDER]
    p.index = [f"{c} ({LANG_NAMES[c]})" for c in p.index]
    parts += ["| bahasa | " + " | ".join(p.columns) + " |",
              "|---|" + "|".join(["---:"] * len(p.columns)) + "|"]
    parts += ["| " + i + " | " + " | ".join(r) + " |" for i, r in zip(p.index, p.to_numpy())]
    (out / "tables.md").write_text("\n".join(parts) + "\n")


# ---------------------------------------------------------------- grafik
# Palet: instance referensi skill dataviz. Diverging biru <-> merah dengan
# titik tengah abu-abu netral di parity 1,00. Kategorikal: tiga slot pertama
# (lolos validasi semua pasangan untuk dot plot).

SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
DIV_LOW, DIV_MID, DIV_HIGH = "#2a78d6", "#f0efec", "#e34948"


def _style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": INK2, "font.family": "DejaVu Sans",
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    })


def heatmap(summary: pd.DataFrame, ref: str, path: Path, bahasa: str = "id") -> None:
    """Heatmap parity; bahasa "id" untuk README.id.md, "en" untuk README.md."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    _style()
    nama = LANG_NAMES_EN if bahasa == "en" else LANG_NAMES
    p = pivot(summary, f"parity_{ref}")
    vals = p.to_numpy()
    # Skala log2 simetris: 0,5x dan 2x sama jauhnya dari 1x.
    lim = np.log2(2.0)
    cmap = LinearSegmentedColormap.from_list("div", [DIV_LOW, DIV_MID, DIV_HIGH])
    norm = Normalize(-lim, lim)

    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=200)
    im = ax.imshow(np.log2(vals), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(p.columns)),
                  [f"{c}\n{nama[c]}" for c in p.columns], fontsize=8.5)
    ax.set_yticks(range(len(p.index)), p.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # Garis putih tipis sebagai pemisah sel.
    ax.set_xticks(np.arange(-.5, len(p.columns)), minor=True)
    ax.set_yticks(np.arange(-.5, len(p.index)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            dark = abs(np.log2(v)) > 0.55
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if dark else INK)
    ref_name = nama[ref]
    judul = (f"Token count parity relative to {ref_name} (NusaX-MT, 1,000 parallel sentences)"
             if bahasa == "en" else
             f"Parity jumlah token terhadap bahasa {ref_name} (NusaX-MT, 1000 kalimat paralel)")
    ax.set_title(judul, loc="left", fontsize=11.5, color=INK, pad=12)
    ticks = [0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0]
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, ticks=np.log2(ticks))
    cb.ax.set_yticklabels([f"{t:g}x" for t in ticks], fontsize=8, color=MUTED)
    cb.outline.set_visible(False)
    catatan = (f"Red = more tokens than {ref_name}. The UTF-8 bytes row shows the length of the raw text."
               if bahasa == "en" else
               f"Merah = butuh lebih banyak token daripada bahasa {ref_name}. "
               "Baris UTF-8 bytes menunjukkan panjang teks asli.")
    fig.text(0.01, 0.01, catatan, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def dotplot(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    _style()
    toks = ["gpt2", "llama3", "gemma4"]
    s = summary.set_index(["tokenizer", "lang"])
    langs = sorted(LANG_ORDER, key=lambda l: s.loc[("gemma4", l), "tokens_per_sent"])
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    y = np.arange(len(langs))
    for k, color in zip(toks, SERIES):
        x = [s.loc[(k, l), "tokens_per_sent"] for l in langs]
        ax.scatter(x, y, s=46, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3,
                   label=TOK_LABEL[k])
        ax.text(x[-1], y[-1] + 0.45, TOK_LABEL[k], ha="center", va="bottom", fontsize=8.5,
                color=INK2)
    for yi in y:
        ax.axhline(yi, color=GRID, linewidth=0.8, zorder=1)
    ax.set_yticks(y, [f"{LANG_NAMES[l]} ({l})" for l in langs])
    ax.set_xlabel("Rata-rata token per kalimat")
    ax.set_xlim(30, 70)
    ax.set_ylim(-0.6, len(langs) - 0.1)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Kalimat yang sama, jumlah token berbeda", loc="left", fontsize=11.5, pad=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/fase_a")
    args = ap.parse_args()
    out = Path(args.out)
    counts = pd.read_csv(out / "token_counts.csv.gz")
    check_duplicates(counts)
    summary = summarize(counts)
    write_tables(summary, out)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    heatmap(summary, "eng", fig_dir / "parity_vs_eng.png")
    heatmap(summary, "ind", fig_dir / "parity_vs_ind.png")
    heatmap(summary, "eng", fig_dir / "parity_vs_eng_en.png", bahasa="en")
    heatmap(summary, "ind", fig_dir / "parity_vs_ind_en.png", bahasa="en")
    dotplot(summary, fig_dir / "tokens_per_sentence.png")
    print(f"[report] tabel -> {out / 'tables.md'}, grafik -> {fig_dir}")


if __name__ == "__main__":
    main()
