"""Durasi dan GPU setiap fase dan sub-fase.

Dua sumber waktu:
1. Waktu latih murni per run, dari log.jsonl (jumlah step_ms setiap 100 langkah).
   Tidak termasuk evaluasi, checkpoint, persiapan data, dan jeda saat sesi putus.
2. Waktu dinding per run, dari stempel waktu Google Drive: folder run dibuat (mulai)
   dan final.json ditulis (selesai). Termasuk evaluasi tengah latih dan evaluasi akhir.
   Untuk run yang sesinya sempat putus, waktu dinding tidak bermakna dan ditandai.

Masukan : results/kurva-latih/latih.csv.gz
          results/durasi/waktu-dinding.csv     (disalin dari stempel waktu Drive)
Keluaran: results/durasi/durasi-run.csv
          results/durasi/tabel-durasi.md

Run baru (setelah PR ini) juga mencatat train_seconds, final_eval_seconds, first_log, dan
last_log langsung di final.json.

    python scripts/catat_durasi.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "durasi"
A100_UNIT_PER_HOUR = 6.73        # tarif Colab Pro yang terlihat di panel Resources
WIB = pd.Timedelta(hours=7)

SUBFASE = [
    ("B.1", "Tahap 1: uji kewarasan text8 (5.000 langkah)"),
    ("B.2", "Tahap 2: wiki40b-id, 6 varian, seed 1 (15.000 langkah)"),
    ("B.3", "Tahap 3: Unigram, Gumbel, vanilla, seed 2 dan 3"),
    ("B.4", "Seed lanjutan: entropy, whitespace, fixed, seed 2 dan 3"),
    ("B.5", "Fixed SF 5, 3 seed"),
    ("C", "Analisis batas (CPU), dua kali"),
    ("D.1", "Bahasa Jawa, 6 varian (5.000 langkah)"),
    ("D.2", "Bahasa Sunda, 6 varian (5.000 langkah)"),
    ("D.3", "Kontrol bahasa Indonesia, 6 varian (5.000 langkah)"),
]


def subfase(run: str) -> str:
    if run.startswith("fase_c"):
        return "C"
    if run.startswith("text8"):
        return "B.1"
    if run.startswith("wiki-jv"):
        return "D.1"
    if run.startswith("wiki-su"):
        return "D.2"
    if run.startswith("wiki40b-id-5k"):
        return "D.3"
    if "-fixed5-" in run:
        return "B.5"
    var, seed = run.rsplit("-", 2)[-2:]
    if seed == "s1":
        return "B.2"
    return "B.3" if var in ("unigram", "gumbel", "vanilla") else "B.4"


def gpu_label(gpus: set[str]) -> str:
    names = {"NVIDIA A100-SXM4-40GB": "A100 40 GB", "NVIDIA L4": "L4"}
    known = sorted(names.get(g, g) for g in gpus if isinstance(g, str) and g != "?")
    if not known:
        return "tidak tercatat (kemungkinan L4)"
    return " + ".join(known)


def per_run() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "kurva-latih" / "latih.csv.gz")
    t["run"] = t.dataset + "-" + t.varian + "-s" + t.seed.astype(str)
    # Catatan terakhir per langkah (log lama bisa memuat langkah ganda).
    t = t.drop_duplicates(["run", "step"], keep="last")
    lat = t.groupby("run").agg(langkah=("step", "max"), latih_s=("step_ms", lambda s: s.sum() * 100 / 1000),
                               ms_median=("step_ms", "median"),
                               gpu=("gpu", lambda g: gpu_label(set(g.fillna("?")))))
    w = pd.read_csv(OUT / "waktu-dinding.csv")
    for c in ("mulai_utc", "selesai_utc"):
        w[c] = pd.to_datetime(w[c])
    w["dinding_s"] = (w.selesai_utc - w.mulai_utc).dt.total_seconds()
    putus = w.catatan.fillna("").str.contains("putus")
    w.loc[putus & ~w.run.eq("wiki-su-gumbel-s1"), "dinding_s"] = float("nan")
    df = w.merge(lat, left_on="run", right_index=True, how="left")
    df.loc[df.run.str.startswith("fase_c"), "gpu"] = "CPU (Colab)"
    df["subfase"] = df.run.map(subfase)
    df["mulai_wib"] = (df.mulai_utc + WIB).dt.strftime("%Y-%m-%d %H:%M")
    df["selesai_wib"] = (df.selesai_utc + WIB).dt.strftime("%Y-%m-%d %H:%M")
    return df


def jam(s: float) -> str:
    if s != s:
        return "tidak bermakna"
    h, m = divmod(round(s / 60), 60)
    return f"{h} j {m:02d} m" if h else f"{m} m"


def table(df: pd.DataFrame) -> str:
    rows = ["| Sub-fase | Isi | Run | GPU | Mulai (WIB) | Selesai (WIB) | Waktu latih murni | Waktu dinding (jumlah per run) | Perkiraan unit A100 |",
            "|---|---|---:|---|---|---|---:|---:|---:|"]
    tot_l, tot_d, tot_u = 0.0, 0.0, 0.0
    for kode, isi in SUBFASE:
        g = df[df.subfase == kode]
        gpu = ", ".join(sorted(set(g.gpu.dropna())))
        lat = g.latih_s.sum()
        din = g.dinding_s.sum(min_count=1)
        # Run yang sesinya putus: waktu dindingnya diganti perkiraan dari waktu latih + 5%.
        est = g.dinding_s.fillna(g.latih_s * 1.05)
        a100 = est[g.gpu == "A100 40 GB"].sum()
        tanda = " *" if g.dinding_s.isna().any() else ""
        unit = a100 / 3600 * A100_UNIT_PER_HOUR
        tot_l += lat if lat == lat else 0
        tot_d += din if din == din else 0
        tot_u += unit
        rows.append(f"| {kode} | {isi} | {len(g)} | {gpu} | {g.mulai_wib.min()} | {g.selesai_wib.max()} | "
                    f"{jam(lat) if lat else '-'} | {jam(din)}{tanda} | {unit:.0f} |")
    n_latih = int((df.subfase != "C").sum())
    rows.append(f"| **Total** | | {n_latih} latih + {len(df) - n_latih} analisis | | | | **{jam(tot_l)}** | "
                f"**{jam(tot_d)}** | **{tot_u:.0f}** |")
    rows += ["", "\\* Tanpa run yang sesinya putus semalam (waktu dindingnya tidak bermakna). Untuk perkiraan "
             "unit, run itu dihitung dari waktu latih murni ditambah 5%."]
    return "\n".join(rows)


def table_runs(df: pd.DataFrame) -> str:
    rows = ["| Run | Sub-fase | GPU | Langkah | ms/langkah | Waktu latih murni | Waktu dinding | Mulai (WIB) | Catatan |",
            "|---|---|---|---:|---:|---:|---:|---|---|"]
    for x in df.itertuples():
        langkah = "" if x.langkah != x.langkah else f"{int(x.langkah):,}".replace(",", ".")
        ms = "" if x.ms_median != x.ms_median else f"{x.ms_median:.0f}"
        lat = "" if x.latih_s != x.latih_s else jam(x.latih_s)
        rows.append(f"| `{x.run}` | {x.subfase} | {x.gpu} | {langkah} | {ms} | {lat} | {jam(x.dinding_s)} | "
                    f"{x.mulai_wib} | {'' if x.catatan != x.catatan else x.catatan} |")
    return "\n".join(rows)


def main() -> None:
    df = per_run()
    cols = ["run", "subfase", "gpu", "langkah", "ms_median", "latih_s", "dinding_s", "mulai_utc", "selesai_utc",
            "catatan"]
    df[cols].to_csv(OUT / "durasi-run.csv", index=False, float_format="%.1f")
    md = ["# Durasi dan GPU (dibuat otomatis oleh scripts/catat_durasi.py)", "",
          "Waktu latih murni = jumlah waktu langkah dari log.jsonl, tanpa evaluasi, checkpoint, dan persiapan data. "
          "Waktu dinding = dari folder run dibuat sampai final.json ditulis (stempel waktu Google Drive), "
          "termasuk evaluasi. Perkiraan unit memakai tarif A100 Colab Pro 6,73 unit per jam pada waktu dinding; "
          "run L4 tidak dihitung. WIB = UTC+7.", "",
          "## Per sub-fase", "", table(df), "",
          "## Per run", "", table_runs(df), ""]
    (OUT / "tabel-durasi.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:9]))


if __name__ == "__main__":
    main()
