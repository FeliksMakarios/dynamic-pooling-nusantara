# Durasi pengerjaan, waktu jalan, dan GPU

Semua waktu dalam WIB (UTC+7). Tabel per run dan per sub-fase dibuat oleh
`python scripts/catat_durasi.py` di [`tabel-durasi.md`](tabel-durasi.md). Data mentahnya ada di
[`durasi-run.csv`](durasi-run.csv) dan [`waktu-dinding.csv`](waktu-dinding.csv).

## 1. Garis waktu proyek

Seluruh proyek berlangsung **18 sampai 21 November 2026**, sekitar 3,3 hari kalender.

| Fase | Pengerjaan (kode, analisis, laporan) | Jalannya eksperimen | Perangkat |
|---|---|---|---|
| A. Audit tokenisasi | 18 Nov, selesai 10.37 | 18 Nov, sekitar 1 menit setelah tokenizer terunduh | CPU kontainer Claude Code |
| B. Reproduksi DTP: kode dan uji | 18 Nov 11.07 sampai 18.35 (implementasi, aliran data uint8, mode antrean, pencatatan GPU, evaluasi tahan OOM) | Uji unit di CPU, sekitar 10 detik | CPU kontainer Claude Code |
| B.1 Tahap 1 text8 | Perbaikan gradien upsample 19 Nov 07.39 | 18 Nov 13.27 sampai 19 Nov 08.11 | L4, lalu A100 40 GB |
| B.2 sampai B.4 wiki40b-id | Ringkasan 3 seed 20 Nov 10.47 dan 18.04 | 19 Nov 08.14 sampai 20 Nov 16.21 | A100 40 GB |
| B.5 Fixed SF 5 | Kode 20 Nov 18.29, hasil 21 Nov 16.04 | 21 Nov 09.55 sampai 12.35 | A100 40 GB |
| C. Analisis batas | Rencana 19 Nov 09.40, kode 20 Nov 11.10, hasil 21.13, statistik huruf 22.47 | 20 Nov 19.30 sampai 22.39 (dua kali, identik) | CPU Colab |
| C. Validasi manual imbuhan | 20 Nov pagi, 120 kata, oleh penutur asli | Tidak dicatat | Manusia |
| Tinjauan lintas fase | 20 Nov 23.06 (kurva latih, uji ketahanan) | Tidak ada pelatihan | CPU kontainer Claude Code |
| D.1 Bahasa Jawa | Kode 20 Nov 10.02 | 20 Nov 16.22 sampai 18.47 | A100 40 GB |
| D.2 Bahasa Sunda | | 21 Nov 07.28 sampai 09.54 | A100 40 GB |
| D.3 Kontrol bahasa Indonesia | Kode 20 Nov 23.11, hasil 21 Nov 16.04 | 21 Nov 12.35 sampai 15.00 | A100 40 GB |

Waktu pengerjaan diambil dari stempel waktu commit Git. Waktu jalan diambil dari stempel
waktu Google Drive (folder run dibuat sampai `final.json` ditulis).

## 2. Ringkasan komputasi

| Sub-fase | Run | GPU | Waktu latih murni | Waktu dinding | Perkiraan unit Colab |
|---|---:|---|---:|---:|---:|
| B.1 Tahap 1 text8 | 3 | L4 (2), A100 40 GB (1) | 4 j 36 m | 5 j 36 m | 3 (A100 saja) |
| B.2 Tahap 2, seed 1 | 6 | A100 40 GB | 6 j 35 m | 6 j 48 m | 46 |
| B.3 Tahap 3, seed 2 dan 3 | 6 | A100 40 GB | 7 j 24 m | sekitar 7 j 40 m | 52 |
| B.4 Seed lanjutan | 6 | A100 40 GB | 5 j 50 m | 6 j 00 m | 40 |
| B.5 Fixed SF 5 | 3 | A100 40 GB | 2 j 36 m | 2 j 40 m | 18 |
| C Analisis batas (dua kali) | 2 | CPU Colab | | 2 j 40 m | sedikit |
| D.1 Bahasa Jawa | 6 | A100 40 GB | 2 j 13 m | 2 j 24 m | 16 |
| D.2 Bahasa Sunda | 6 | A100 40 GB | 2 j 13 m | 2 j 26 m | 16 |
| D.3 Kontrol bahasa Indonesia | 6 | A100 40 GB | 2 j 12 m | 2 j 24 m | 16 |
| **Total hasil yang dilaporkan** | **42 run latih** | | **33 j 38 m** | **sekitar 38 j 40 m** | **sekitar 207** |

- **Waktu latih murni** adalah jumlah waktu langkah dari `log.jsonl`. Tidak termasuk
  evaluasi, checkpoint, dan persiapan data.
- **Waktu dinding** mencakup evaluasi tengah latih dan evaluasi akhir. Untuk run yang
  sesinya diputus semalam (`wiki40b-id-gumbel-s3`), waktunya diperkirakan dari waktu latih.
- **Unit Colab** memakai tarif A100 Colab Pro sebesar 6,73 unit per jam pada waktu dinding.

GPU yang dipakai:
- NVIDIA A100-SXM4-40GB untuk 40 dari 42 run.
- NVIDIA L4 untuk `text8-vanilla-s1` (tercatat) dan kemungkinan besar `text8-whitespace-s1`.
  Run itu dijalankan sebelum pencatatan GPU ditambahkan, tetapi waktunya 828 ms per langkah,
  dibanding sekitar 205 ms di A100.

## 3. Yang tidak termasuk dalam angka di atas

- **Run yang dibuang.** Ini mencakup run Gumbel sebelum perbaikan gradien upsample (PR #5),
  yang SF-nya melonjak dan dihapus, sesi pertama `wiki-su-gumbel-s1` yang putus di sekitar
  langkah 700, dan percobaan awal di L4. Konsumsi compute unit sebenarnya lebih besar dari
  sekitar 207 unit.
- **Pekerjaan di luar GPU**: penulisan kode, analisis, dan laporan di kontainer Claude Code,
  serta uji unit di CPU.
- **Waktu manusia**: validasi 120 kata, memantau Colab, dan menyambung ulang sesi.

## 4. Pencatatan otomatis untuk run berikutnya

Mulai PR ini, `dtp.train` menambahkan stempel waktu UTC (`time`) di setiap baris
`log.jsonl`. `final.json` juga mencatat:
- `train_seconds`: waktu latih murni,
- `final_eval_seconds`: waktu evaluasi akhir,
- `first_log` dan `last_log`: waktu dinding catatan latih pertama dan terakhir.

Durasi tidak perlu lagi direkonstruksi dari Drive.
