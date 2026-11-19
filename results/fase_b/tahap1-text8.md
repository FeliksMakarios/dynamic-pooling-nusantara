# Fase B, Tahap 1: uji kewarasan di text8

Tujuan tahap ini: memastikan implementasi berjalan benar di GPU dan mengukur
biaya nyata sebelum eksperimen bahasa Indonesia. Ini **bukan** reproduksi angka
makalah. Makalah melatih 200.000 langkah, di sini hanya 5.000 langkah (2,5%).

## Hasil (5.000 langkah, seed 1)

| Run | BPC valid | BPC uji | SF uji | ms/langkah | Memori puncak | GPU | grad_accum |
|---|---:|---:|---:|---:|---:|---|---:|
| vanilla | 1,432 | 1,473 | 1,00x | 2.262 | 14,5 GB | L4 | 2 |
| gumbel (α = 0,2) | 1,434 | 1,478 | 4,91x | 216 | 8,6 GB | A100 40 GB | 2 |
| whitespace | 1,441 | 1,485 | 5,83x | 828 | 13,0 GB | L4 | 1 |

Gumbel dievaluasi dua cara: batas dibulatkan dengan ambang (makalah) dan batas
diambil sebagai sampel (kode resmi). Hasilnya hampir identik (BPC uji 1,4784
vs 1,4785, SF 4,91 vs 4,90). Artinya predictor sudah yakin dengan keputusannya,
dan pilihan cara evaluasi tidak berpengaruh di sini.

## Kriteria kewarasan

| Kriteria | Hasil |
|---|---|
| Uji kebocoran autoregresif di GPU | Lulus, selisih maksimum 0 sampai 6e-7 (ambang 1e-4) |
| SF whitespace sesuai data | 5,83x, makalah 5,7x |
| SF Gumbel mengikuti prior α = 0,2 | 4,91x (sasaran sekitar 5), makalah 4,6x |
| BPC turun tanpa `nan` | Ya, ketiga run |
| Resume setelah sesi terputus | Dipakai sungguhan: gumbel dan vanilla dilanjutkan lintas sesi |

## Yang bisa dan tidak bisa disimpulkan

- **Per langkah, ketiga model hampir setara** (selisih 0,005 sampai 0,012 BPC)
  dengan vanilla sedikit di depan. Ini 1 seed dan pelatihan sangat pendek,
  jadi tidak bisa dibilang ada perbedaan. Makalah melaporkan Gumbel (1,136) dan
  whitespace (1,133) mengungguli vanilla (1,143) setelah 200.000 langkah.
- **Kecepatan, perbandingan bersih di GPU yang sama (L4):** whitespace
  828 ms per langkah vs vanilla 2.262 ms, jadi 2,7 kali lebih cepat.
  Makalah melaporkan sekitar 2,5 kali untuk SF di atas 4. Catatan: vanilla
  memakai grad_accum 2 yang menambah sedikit overhead, jadi angka 2,7 sedikit
  melebih-lebihkan.
- **Memori tidak bisa dibandingkan langsung,** karena grad_accum berbeda antar run
  dan Gumbel berjalan di GPU lain.

## Bug yang ditemukan tahap ini

1. **Gradien upsampling (PR #5).** Run Gumbel pertama di L4 memiliki SF yang
   melonjak antara 1,3 dan 2048. Penyebabnya: upsampling mengirim gradien ke
   batas, dijumlahkan atas semua posisi sesudahnya. Kode resmi meniadakan gradien
   ini lewat normalisasi per baris. Setelah diperbaiki, SF stabil di 4,85 sampai
   4,99 sejak langkah 200. Penjelasan lengkap di `docs/04-komponen-inti.md`.
2. **Memori evaluasi di L4 (PR #3).** Batch evaluasi 16 memesan 2 GB untuk matriks
   atensi vanilla. Evaluasi kini memperkecil batch otomatis bila kehabisan memori.

## Biaya nyata dan keputusan untuk Tahap 2

| GPU | ms/langkah (hourglass) | Tarif Colab | Unit per 1.000 langkah |
|---|---:|---:|---:|
| L4 | 816 | 1,94 per jam | 0,44 |
| A100 40 GB | 216 | 6,73 per jam | 0,40 |

Dengan 30.000 langkah, Tahap 2 dan 3 butuh sekitar 190 compute unit, hampir
seluruh kuota. Keputusan: **15.000 langkah, warmup 1.000** untuk semua run
wiki40b-id (sekitar 100 unit untuk Tahap 2 dan 3).
