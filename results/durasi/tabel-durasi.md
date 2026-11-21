# Durasi dan GPU (dibuat otomatis oleh scripts/catat_durasi.py)

Waktu latih murni = jumlah waktu langkah dari log.jsonl, tanpa evaluasi, checkpoint, dan persiapan data. Waktu dinding = dari folder run dibuat sampai final.json ditulis (stempel waktu Google Drive), termasuk evaluasi. Perkiraan unit memakai tarif A100 Colab Pro 6,73 unit per jam pada waktu dinding; run L4 tidak dihitung. WIB = UTC+7.

## Per sub-fase

| Sub-fase | Isi | Run | GPU | Mulai (WIB) | Selesai (WIB) | Waktu latih murni | Waktu dinding (jumlah per run) | Perkiraan unit A100 |
|---|---|---:|---|---|---|---:|---:|---:|
| B.1 | Tahap 1: uji kewarasan text8 (5.000 langkah) | 3 | A100 40 GB, L4, tidak tercatat (kemungkinan L4) | 2026-11-18 13:27 | 2026-11-19 08:11 | 4 j 36 m | 5 j 36 m | 3 |
| B.2 | Tahap 2: wiki40b-id, 6 varian, seed 1 (15.000 langkah) | 6 | A100 40 GB | 2026-11-19 08:14 | 2026-11-19 15:04 | 6 j 35 m | 6 j 48 m | 46 |
| B.3 | Tahap 3: Unigram, Gumbel, vanilla, seed 2 dan 3 | 6 | A100 40 GB | 2026-11-19 15:04 | 2026-11-20 10:20 | 7 j 24 m | 6 j 42 m * | 52 |
| B.4 | Seed lanjutan: entropy, whitespace, fixed, seed 2 dan 3 | 6 | A100 40 GB | 2026-11-20 10:21 | 2026-11-20 16:21 | 5 j 50 m | 6 j 00 m | 40 |
| B.5 | Fixed SF 5, 3 seed | 3 | A100 40 GB | 2026-11-21 09:55 | 2026-11-21 12:35 | 2 j 36 m | 2 j 40 m | 18 |
| C | Analisis batas (CPU), dua kali | 2 | CPU (Colab) | 2026-11-20 19:30 | 2026-11-20 22:39 | - | 2 j 40 m | 0 |
| D.1 | Bahasa Jawa, 6 varian (5.000 langkah) | 6 | A100 40 GB | 2026-11-20 16:22 | 2026-11-20 18:47 | 2 j 13 m | 2 j 24 m | 16 |
| D.2 | Bahasa Sunda, 6 varian (5.000 langkah) | 6 | A100 40 GB | 2026-11-21 07:28 | 2026-11-21 09:54 | 2 j 13 m | 2 j 26 m | 16 |
| D.3 | Kontrol bahasa Indonesia, 6 varian (5.000 langkah) | 6 | A100 40 GB | 2026-11-21 12:35 | 2026-11-21 15:00 | 2 j 12 m | 2 j 24 m | 16 |
| **Total** | | 42 latih + 2 analisis | | | | **33 j 38 m** | **37 j 42 m** | **207** |

\* Tanpa run yang sesinya putus semalam (waktu dindingnya tidak bermakna). Untuk perkiraan unit, run itu dihitung dari waktu latih murni ditambah 5%.

## Per run

| Run | Sub-fase | GPU | Langkah | ms/langkah | Waktu latih murni | Waktu dinding | Mulai (WIB) | Catatan |
|---|---|---|---:|---:|---:|---:|---|---|
| `text8-whitespace-s1` | B.1 | tidak tercatat (kemungkinan L4) | 5.000 | 828 | 1 j 09 m | 1 j 24 m | 2026-11-18 13:27 |  |
| `text8-vanilla-s1` | B.1 | L4 | 5.000 | 2262 | 3 j 08 m | 3 j 49 m | 2026-11-18 15:01 |  |
| `text8-gumbel-s1` | B.1 | A100 40 GB | 5.000 | 216 | 18 m | 24 m | 2026-11-19 07:47 | diulang setelah perbaikan gradien upsample (PR #5) |
| `wiki40b-id-gumbel-s1` | B.2 | A100 40 GB | 15.000 | 216 | 54 m | 57 m | 2026-11-19 08:14 |  |
| `wiki40b-id-entropy-s1` | B.2 | A100 40 GB | 15.000 | 220 | 55 m | 56 m | 2026-11-19 09:10 |  |
| `wiki40b-id-vanilla-s1` | B.2 | A100 40 GB | 15.000 | 459 | 1 j 55 m | 1 j 58 m | 2026-11-19 10:07 |  |
| `wiki40b-id-whitespace-s1` | B.2 | A100 40 GB | 15.000 | 202 | 51 m | 52 m | 2026-11-19 12:05 |  |
| `wiki40b-id-unigram-s1` | B.2 | A100 40 GB | 15.000 | 211 | 53 m | 54 m | 2026-11-19 12:59 | termasuk melatih tokenizer Unigram |
| `wiki40b-id-fixed-s1` | B.2 | A100 40 GB | 15.000 | 274 | 1 j 08 m | 1 j 11 m | 2026-11-19 13:53 |  |
| `wiki40b-id-unigram-s2` | B.3 | A100 40 GB | 15.000 | 211 | 53 m | 54 m | 2026-11-19 15:04 |  |
| `wiki40b-id-gumbel-s2` | B.3 | A100 40 GB | 15.000 | 215 | 54 m | 57 m | 2026-11-19 15:58 |  |
| `wiki40b-id-vanilla-s2` | B.3 | A100 40 GB | 15.000 | 460 | 1 j 55 m | 1 j 58 m | 2026-11-19 16:55 |  |
| `wiki40b-id-unigram-s3` | B.3 | A100 40 GB | 15.000 | 211 | 53 m | 54 m | 2026-11-19 18:53 |  |
| `wiki40b-id-gumbel-s3` | B.3 | A100 40 GB | 15.000 | 219 | 55 m | tidak bermakna | 2026-11-19 19:48 | sesi diputus semalam lalu dilanjutkan dari checkpoint |
| `wiki40b-id-vanilla-s3` | B.3 | A100 40 GB | 15.000 | 460 | 1 j 55 m | 1 j 59 m | 2026-11-20 08:22 |  |
| `wiki40b-id-entropy-s2` | B.4 | A100 40 GB | 15.000 | 222 | 55 m | 57 m | 2026-11-20 10:21 |  |
| `wiki40b-id-whitespace-s2` | B.4 | A100 40 GB | 15.000 | 204 | 51 m | 53 m | 2026-11-20 11:18 |  |
| `wiki40b-id-fixed-s2` | B.4 | A100 40 GB | 15.000 | 275 | 1 j 09 m | 1 j 11 m | 2026-11-20 12:10 |  |
| `wiki40b-id-entropy-s3` | B.4 | A100 40 GB | 15.000 | 221 | 55 m | 57 m | 2026-11-20 13:21 |  |
| `wiki40b-id-whitespace-s3` | B.4 | A100 40 GB | 15.000 | 203 | 51 m | 52 m | 2026-11-20 14:18 |  |
| `wiki40b-id-fixed-s3` | B.4 | A100 40 GB | 15.000 | 274 | 1 j 09 m | 1 j 11 m | 2026-11-20 15:11 |  |
| `wiki-jv-gumbel-s1` | D.1 | A100 40 GB | 5.000 | 218 | 18 m | 21 m | 2026-11-20 16:22 |  |
| `wiki-jv-unigram-s1` | D.1 | A100 40 GB | 5.000 | 213 | 18 m | 19 m | 2026-11-20 16:43 | termasuk melatih tokenizer Unigram |
| `wiki-jv-whitespace-s1` | D.1 | A100 40 GB | 5.000 | 205 | 17 m | 18 m | 2026-11-20 17:03 |  |
| `wiki-jv-entropy-s1` | D.1 | A100 40 GB | 5.000 | 220 | 18 m | 20 m | 2026-11-20 17:21 |  |
| `wiki-jv-vanilla-s1` | D.1 | A100 40 GB | 5.000 | 460 | 38 m | 42 m | 2026-11-20 17:41 |  |
| `wiki-jv-fixed-s1` | D.1 | A100 40 GB | 5.000 | 275 | 23 m | 25 m | 2026-11-20 18:22 |  |
| `wiki-su-gumbel-s1` | D.2 | A100 40 GB | 5.000 | 218 | 18 m | 23 m | 2026-11-21 07:28 | sesi pertama 2026-11-20T11:48 putus sebelum checkpoint; mulai ulang dari awal (waktu mulai perkiraan) |
| `wiki-su-unigram-s1` | D.2 | A100 40 GB | 5.000 | 212 | 18 m | 19 m | 2026-11-21 07:51 | termasuk melatih tokenizer Unigram |
| `wiki-su-whitespace-s1` | D.2 | A100 40 GB | 5.000 | 204 | 17 m | 18 m | 2026-11-21 08:10 |  |
| `wiki-su-entropy-s1` | D.2 | A100 40 GB | 5.000 | 219 | 18 m | 20 m | 2026-11-21 08:28 |  |
| `wiki-su-vanilla-s1` | D.2 | A100 40 GB | 5.000 | 460 | 38 m | 42 m | 2026-11-21 08:48 |  |
| `wiki-su-fixed-s1` | D.2 | A100 40 GB | 5.000 | 274 | 23 m | 25 m | 2026-11-21 09:30 |  |
| `wiki40b-id-fixed5-s1` | B.5 | A100 40 GB | 15.000 | 207 | 52 m | 53 m | 2026-11-21 09:55 |  |
| `wiki40b-id-fixed5-s2` | B.5 | A100 40 GB | 15.000 | 208 | 52 m | 53 m | 2026-11-21 10:48 |  |
| `wiki40b-id-fixed5-s3` | B.5 | A100 40 GB | 15.000 | 208 | 52 m | 54 m | 2026-11-21 11:42 |  |
| `wiki40b-id-5k-vanilla-s1` | D.3 | A100 40 GB | 5.000 | 460 | 38 m | 42 m | 2026-11-21 12:35 |  |
| `wiki40b-id-5k-fixed-s1` | D.3 | A100 40 GB | 5.000 | 275 | 23 m | 25 m | 2026-11-21 13:17 |  |
| `wiki40b-id-5k-whitespace-s1` | D.3 | A100 40 GB | 5.000 | 204 | 17 m | 18 m | 2026-11-21 13:42 |  |
| `wiki40b-id-5k-unigram-s1` | D.3 | A100 40 GB | 5.000 | 212 | 18 m | 19 m | 2026-11-21 14:00 |  |
| `wiki40b-id-5k-entropy-s1` | D.3 | A100 40 GB | 5.000 | 221 | 18 m | 20 m | 2026-11-21 14:19 |  |
| `wiki40b-id-5k-gumbel-s1` | D.3 | A100 40 GB | 5.000 | 217 | 18 m | 21 m | 2026-11-21 14:39 |  |
| `fase_c` | C | CPU (Colab) |  |  |  | 1 j 20 m | 2026-11-20 19:30 | Colab CPU: 9 model + zero-shot |
| `fase_c_ulang` | C | CPU (Colab) |  |  |  | 1 j 20 m | 2026-11-20 21:19 | Colab CPU: uji ulang reproduktibilitas |
