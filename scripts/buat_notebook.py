"""Buat notebooks/alur-lengkap.ipynb dari daftar sel di bawah.

Notebook ditulis dari skrip agar isinya bisa ditinjau di diff Git. Ubah di sini, lalu:
    python scripts/buat_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "alur-lengkap.ipynb"
EXTRA_15K = "train.grad_accum=2 train.max_step=15000 train.warmup_step=1000"

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


# --------------------------------------------------------------------------- pengantar
md("""
# Alur lengkap: Dynamic Token Pooling untuk bahasa Indonesia dan bahasa daerah

Reproduksi *Efficient Transformers with Dynamic Token Pooling* (Nawrot, Chorowski, Łańcucki,
Ponti, ACL 2023) untuk bahasa Indonesia, lalu analisis batas segmen dan model per bahasa untuk
bahasa Jawa dan Sunda. Repo: https://github.com/FeliksMakarios/dynamic-pooling-nusantara

Notebook ini mencatat **seluruh alur persis seperti yang dijalankan**, termasuk tambahan yang
muncul di tengah jalan (perbaikan bug, seed lanjutan, fixed SF 5, run kontrol). Semua logika
ada di `src/dtp/` dan `scripts/`. Notebook hanya memanggilnya.

## Cara memakai

- **Jangan pakai Run all.** Setiap bagian menulis jenis runtime yang dibutuhkan. Fase A dan C
  cukup CPU. Fase B dan D butuh A100.
- **Jalankan bagian 0 setiap kali runtime baru**, lalu bagian yang ingin dijalankan.
- **Semua sel pelatihan aman diulang.** Run yang sudah punya `final.json` di Drive dilewati.
  Run yang terputus dilanjutkan dari checkpoint terakhir (ditulis setiap 10 menit).
- **Hasil disimpan di Drive**: `MyDrive/dtp-nusantara/runs/<run>/` berisi `config.yaml`,
  `ckpt.pt`, `log.jsonl`, dan `final.json`.
- Setelah runtime tidak dipakai: Runtime, Disconnect and delete runtime.

## Durasi dan GPU yang dipakai (18 sampai 21 November 2026, WIB)

| Bagian | Runtime | Run | Waktu latih murni | Waktu dinding | Perkiraan unit Colab |
|---|---|---:|---:|---:|---:|
| Fase A: audit tokenisasi | CPU | | sekitar 1 menit setelah tokenizer terunduh | | 0 |
| B.1 Tahap 1 text8 | L4 (2 run), A100 40 GB (1 run) | 3 | 4 j 36 m | 5 j 36 m | 3 (A100 saja) |
| B.2 Tahap 2, wiki40b-id seed 1 | A100 40 GB | 6 | 6 j 35 m | 6 j 48 m | 46 |
| B.3 Tahap 3, seed 2 dan 3 | A100 40 GB | 6 | 7 j 24 m | sekitar 7 j 40 m | 52 |
| B.4 Seed lanjutan | A100 40 GB | 6 | 5 j 50 m | 6 j 00 m | 40 |
| B.5 Fixed SF 5 | A100 40 GB | 3 | 2 j 36 m | 2 j 40 m | 18 |
| Fase C: analisis batas (dua kali) | CPU | 2 | | 2 j 40 m | sedikit |
| D.1 Bahasa Jawa | A100 40 GB | 6 | 2 j 13 m | 2 j 24 m | 16 |
| D.2 Bahasa Sunda | A100 40 GB | 6 | 2 j 13 m | 2 j 26 m | 16 |
| D.3 Kontrol bahasa Indonesia | A100 40 GB | 6 | 2 j 12 m | 2 j 24 m | 16 |
| **Total** | | **42 run latih** | **33 j 38 m** | **sekitar 38 j 40 m** | **sekitar 207** |

Tidak termasuk run yang dibuang (misalnya Gumbel sebelum perbaikan gradien). Rincian per run:
`results/durasi/`. Sel terakhir notebook ini menghitung ulang tabel ini dari Drive.
""")

# --------------------------------------------------------------------------- 0. persiapan
md("""
## 0. Persiapan (setiap runtime baru, CPU maupun A100)
""")
code(f"""
DRIVE_ROOT = "/content/drive/MyDrive/dtp-nusantara"
REPO = "https://github.com/FeliksMakarios/dynamic-pooling-nusantara"
BRANCH = "main"
EXTRA_15K = "{EXTRA_15K}"   # jadwal wiki40b-id Fase B

from google.colab import drive
drive.mount("/content/drive")
gpu = !nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
print("GPU:", gpu[0] if gpu and "NVIDIA" in gpu[0] else "tidak ada (runtime CPU)")
""")
code("""
import os
if not os.path.exists("/content/dtp"):
    !git clone -b {BRANCH} {REPO} /content/dtp
else:
    !git -C /content/dtp pull --ff-only
%cd /content/dtp
!git log --oneline -1
!pip install -q -r requirements-train.txt
!PYTHONPATH=src python -m pytest tests/test_dtp.py -q
""")
md("""
### Status run di Drive

Daftar semua run yang sudah selesai, GPU-nya, dan BPC uji. Berguna sebelum memulai bagian
mana pun.
""")
code("""
import glob, json
import pandas as pd
from IPython.display import Image, Markdown, display
rows = []
for f in sorted(glob.glob(f"{DRIVE_ROOT}/runs/*/final.json")):
    fin = json.load(open(f))
    rows.append({"run": os.path.basename(os.path.dirname(f)), "BPC uji": round(fin["test_bpc"], 4),
                 "SF": round(fin["test_sf"], 2), "ms/langkah": round(fin.get("step_ms_median", 0)),
                 "GPU": ", ".join(fin.get("gpus", [])) or "tidak tercatat"})
print(len(rows), "run selesai")
pd.DataFrame(rows)
""")

# --------------------------------------------------------------------------- Fase A
md("""
## Fase A: audit biaya tokenisasi (runtime CPU)

Berapa token yang dibutuhkan 8 tokenizer untuk kalimat paralel NusaX-MT dalam 12 bahasa
(1.000 kalimat per bahasa)? Penjelasan: `docs/fase-a-audit-tokenisasi.md`. Hasil:
`results/fase_a/`. Sekitar 1 menit setelah tokenizer terunduh.
""")
code("""
!pip install -q -r requirements-audit.txt
!python scripts/download_nusax.py
!PYTHONPATH=src python -m tokaudit.audit
!PYTHONPATH=src python -m tokaudit.report
!PYTHONPATH=src python -m tokaudit.examples --ids train-016 train-026 --langs ind bbc jav eng
print(open("results/fase_a/tables.md").read()[:3000])
""")

# --------------------------------------------------------------------------- Fase B
md("""
## Fase B: reproduksi Dynamic Token Pooling (runtime A100)

Model Hourglass `[2, (8,), 2]`, d 512, sekitar 41 juta parameter. Enam cara menentukan batas
segmen: vanilla (tanpa pemendekan), fixed, whitespace, Unigram, entropy, Gumbel. Penjelasan
komponen: `docs/04-komponen-inti.md`. Ringkasan hasil: `results/fase_b/ringkasan-fase-b.md`.

Catatan perjalanan yang memengaruhi urutan sel di bawah:
1. **Tahap 1** (text8) dijalankan dulu sebagai uji kewarasan. Run Gumbel pertama di L4 punya SF
   yang melonjak antara 1,3 dan 2.048. Penyebabnya gradien upsampling (diperbaiki di PR #5).
   Run Gumbel lalu diulang di A100.
2. Dari biaya nyata Tahap 1, Tahap 2 dipangkas dari 30.000 ke **15.000 langkah**.
3. `grad_accum=2` dipakai di semua run agar run yang dilanjutkan di L4 (22,5 GB) tidak
   kehabisan memori. Hasilnya setara dengan batch 8 tanpa pemecahan.
""")
md("""
### B.1 Tahap 1: uji kewarasan text8 (5.000 langkah)

Dijalankan 18 sampai 19 November. Vanilla dan whitespace di L4, Gumbel (setelah perbaikan) di A100.
""")
code("""
RUNS_B1 = "text8:vanilla:1 text8:whitespace:1 text8:gumbel:1"
!PYTHONPATH=src python -u -m dtp.antrean --drive-root {DRIVE_ROOT} --extra "train.grad_accum=2" --runs {RUNS_B1}
""")
md("""
### B.2 Tahap 2: wiki40b-id, enam varian, seed 1 (15.000 langkah)

Dijalankan 19 November, sekitar 6 jam 48 menit di A100. Urutannya sesuai prioritas untuk Fase C.
""")
code("""
RUNS_B2 = " ".join(f"wiki40b-id:{v}:1" for v in ["gumbel", "entropy", "vanilla", "whitespace", "unigram", "fixed"])
!PYTHONPATH=src python -u -m dtp.antrean --drive-root {DRIVE_ROOT} --extra "{EXTRA_15K}" --runs {RUNS_B2}
""")
md("""
### B.3 Tahap 3: konfigurasi terbaik, Gumbel, dan vanilla, seed 2 dan 3

Konfigurasi terbaik dipilih dari **BPC validasi** Tahap 2 (bukan BPC uji). Hasilnya Unigram.
Gumbel ikut diulang karena dipakai di Fase C. Dijalankan 19 sampai 20 November.
""")
code("""
VARIAN = ["fixed", "whitespace", "unigram", "entropy", "gumbel"]
val = {v: json.load(open(f"{DRIVE_ROOT}/runs/wiki40b-id-{v}-s1/final.json"))["valid_bpc"] for v in VARIAN + ["vanilla"]}
for v, b in sorted(val.items(), key=lambda x: x[1]):
    print(f"{v:11s} BPC validasi {b:.4f}")
terbaik = min(VARIAN, key=val.get)
pilihan = [terbaik] + (["gumbel"] if terbaik != "gumbel" else [])
RUNS_B3 = " ".join(f"wiki40b-id:{v}:{s}" for s in (2, 3) for v in pilihan + ["vanilla"])
print("Diulang:", RUNS_B3)
!PYTHONPATH=src python -u -m dtp.antrean --drive-root {DRIVE_ROOT} --extra "{EXTRA_15K}" --runs {RUNS_B3}
""")
md("""
### B.4 Seed lanjutan: entropy, whitespace, fixed, seed 2 dan 3

Melengkapi 3 seed untuk keenam varian, setara Tabel 1 makalah. Dijalankan 20 November.
""")
code("""
RUNS_B4 = " ".join(f"wiki40b-id:{v}:{s}" for s in (2, 3) for v in ["entropy", "whitespace", "fixed"])
!PYTHONPATH=src python -u -m dtp.antrean --drive-root {DRIVE_ROOT} --extra "{EXTRA_15K}" --runs {RUNS_B4}
""")
md("""
### B.5 Fixed SF 5, 3 seed

Ditambahkan setelah hasil Fase B menunjukkan fixed SF 2 adalah pembanding yang kuat. Makalah
(Gambar 3) membandingkan pada SF yang sama, jadi fixed dilatih pada SF 5 (setara Gumbel 4,95).
Dijalankan 21 November.
""")
code("""
RUNS_B5 = "wiki40b-id:fixed5:1 wiki40b-id:fixed5:2 wiki40b-id:fixed5:3"
!PYTHONPATH=src python -u -m dtp.antrean --drive-root {DRIVE_ROOT} --extra "{EXTRA_15K}" --runs {RUNS_B5}
""")
md("""
### B.6 Analisis Fase B

Mengumpulkan `final.json` dan `log.jsonl` dari Drive ke CSV, lalu membuat tabel uji-t
berpasangan, grafik kualitas vs efisiensi, dan analisis kurva latih. Cukup runtime CPU.
""")
code("""
!python scripts/kumpulkan_hasil.py --runs {DRIVE_ROOT}/runs
!python scripts/analyze_fase_b.py
!python scripts/analyze_kurva.py > /dev/null
display(Image("results/fase_b/figures/kualitas-vs-efisiensi.png", width=900))
display(Image("results/kurva-latih/figures/kurva-latih.png", width=900))
""")

# --------------------------------------------------------------------------- Fase C
md("""
## Fase C: di mana batas segmen yang dipelajari jatuh? (runtime CPU)

Batas Gumbel, entropy, dan predictor Unigram (3 seed) dibandingkan dengan batas kata dan batas
imbuhan bahasa Indonesia (stemmer Sastrawi), ditambah uji zero-shot pada 200 kalimat NusaX untuk
11 bahasa. Penjelasan: `docs/05-fase-c-analisis-batas.md`. Ringkasan: `results/fase_c/ringkasan-fase-c.md`.

Langkah manual: 120 sampel segmentasi Sastrawi divalidasi oleh penutur asli (115 benar, kesalahan
4,2%). Hasilnya di `results/fase_c/validasi-imbuhan.md`.

Sekitar 1 jam 20 menit di CPU. Analisis dijalankan dua kali ke folder berbeda, dan hasilnya
identik byte per byte.
""")
code("""
OUT_C = f"{DRIVE_ROOT}/fase_c"
!python scripts/download_nusax.py --out data/nusax_mt
runs = sorted(os.path.dirname(f) for f in glob.glob(f"{DRIVE_ROOT}/runs/wiki40b-id-*-s*/final.json")
              if any(v in f for v in ("-gumbel-", "-unigram-", "-entropy-")) and "-5k-" not in f)
zero = [os.path.basename(r) for r in runs if r.endswith("-s1")]
RUNS_C, ZERO_C = " ".join(runs), " ".join(zero)
DATA = f"{DRIVE_ROOT}/data/wiki40b-id"
print(len(runs), "run, zero-shot:", zero)
!PYTHONPATH=src python -W ignore -u -m dtp.analisis_batas --runs {RUNS_C} \\
    --wiki-valid {DATA}/valid.npy --unigram-model {DATA}/unigram-5000.model \\
    --nusax data/nusax_mt --zero-shot-runs {ZERO_C} --max-chars 300000 --out {OUT_C}
""")
code("""
import shutil
# contoh.md dan meta.json di repo sudah diberi atribusi dan nama run, jadi tidak ditimpa.
for f in ["ringkasan.csv", "per-imbuhan.csv", "zero-shot.csv", "huruf-sebelum-batas.csv"]:
    if os.path.exists(f"{OUT_C}/{f}"):
        shutil.copy(f"{OUT_C}/{f}", f"results/fase_c/{f}")
!python scripts/analyze_fase_c.py > /dev/null
display(Image("results/fase_c/figures/recall-per-imbuhan.png", width=900))
display(Image("results/fase_c/figures/zero-shot-segmen.png", width=900))
""")

# --------------------------------------------------------------------------- Fase D
md("""
## Fase D: model per bahasa untuk bahasa Jawa dan Sunda (runtime A100)

Model terpisah per bahasa, seperti desain makalah. Data Wikipedia 20231101, dipisah per artikel.
Alfabet ditambah `é` dan `è` (Jawa) serta `é` (Sunda). Korpusnya jauh lebih kecil dari wiki40b-id,
jadi jadwalnya 5.000 langkah. Panduan: `docs/fase-d-panduan.md`. Ringkasan:
`results/fase_d/ringkasan-fase-d.md`.
""")
md("""
### D.1 dan D.2 Bahasa Jawa dan Sunda (5.000 langkah, seed 1)

Bahasa Jawa dijalankan 20 November. Bahasa Sunda 21 November, karena sesi pertamanya diputus
sebelum checkpoint pertama.
""")
code("""
RUNS_D = " ".join(f"wiki-{l}:{v}:1" for l in ("jv", "su")
                  for v in ["gumbel", "unigram", "whitespace", "entropy", "vanilla", "fixed"])
!PYTHONPATH=src python -u -m dtp.antrean --drive-root {DRIVE_ROOT} --runs {RUNS_D}
""")
md("""
### D.3 Kontrol: bahasa Indonesia dengan jadwal Fase D

Ditambahkan setelah bahasa Jawa menunjukkan vanilla mengungguli semua varian dinamis, kebalikan
Fase B. Konfigurasinya identik dengan bahasa Jawa dan Sunda (5.000 langkah), tetapi memakai data
wiki40b-id yang sudah ada. Tujuannya memisahkan efek bahasa dari efek panjang latih. Dijalankan
21 November.
""")
code("""
RUNS_D3 = " ".join(f"wiki40b-id-5k:{v}:1" for v in ["vanilla", "fixed", "whitespace", "unigram", "entropy", "gumbel"])
!PYTHONPATH=src python -u -m dtp.antrean --drive-root {DRIVE_ROOT} --runs {RUNS_D3}
""")
md("""
### D.4 Analisis Fase D (cukup CPU)
""")
code("""
!python scripts/kumpulkan_hasil.py --runs {DRIVE_ROOT}/runs
!python scripts/analyze_fase_d.py > /dev/null
display(Markdown(open("results/fase_d/tabel-fase-d.md").read().split("## 3.")[0]))
display(Image("results/fase_d/figures/selisih-vs-vanilla.png", width=900))
""")

# --------------------------------------------------------------------------- Durasi
md("""
## Durasi dan GPU

Waktu latih murni dihitung dari `log.jsonl`. Waktu dinding run lama diambil dari stempel waktu
Drive (`results/durasi/waktu-dinding.csv`). Run baru mencatat `train_seconds`, `first_log`, dan
`last_log` langsung di `final.json`.
""")
code("""
!python scripts/catat_durasi.py > /dev/null
display(Markdown(open("results/durasi/tabel-durasi.md").read().split("## Per run")[0]))
""")

# --------------------------------------------------------------------------- Lanjutan
md("""
## Pekerjaan lanjutan (belum dijalankan)

1. **Potongan data bahasa Indonesia seukuran korpus Sunda** (38,7 juta karakter), 5.000 langkah,
   enam varian. Memisahkan efek ukuran korpus dari efek bahasa pada temuan Fase D. Sekitar
   2,5 jam A100 (17 unit). Ditunda karena compute unit habis.
2. **Seed 2 dan 3 untuk Fase D**, agar selisih antarvarian dinamis di dalam satu bahasa bisa diuji.
3. **Batak Toba**, ditunda sejak awal.
4. **Pelatihan multibahasa** (bahasa Indonesia dan bahasa daerah bersama), untuk menguji apakah
   kerugian pooling dinamis pada korpus kecil hilang bila data tidak perlu diulang.
""")

# --------------------------------------------------------------------------- Simpan
md("""
## Simpan hasil ke Drive

Folder `results/` di runtime ini hilang saat runtime diputus. Sel ini menyalinnya ke Drive.
""")
code("""
!mkdir -p {DRIVE_ROOT}/hasil-repo && cp -r results/. {DRIVE_ROOT}/hasil-repo/
print("disalin ke", f"{DRIVE_ROOT}/hasil-repo")
""")


def main() -> None:
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "toc_visible": True},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"sel-{i:02d}", "metadata": {},
                "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{OUT.name}: {len(CELLS)} sel")


if __name__ == "__main__":
    main()
