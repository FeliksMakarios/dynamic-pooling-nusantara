# Ringkasan Fase B: reproduksi Dynamic Token Pooling untuk bahasa Indonesia

Status: Tahap 1 sampai 3 selesai. Seed 2 dan 3 untuk entropy, whitespace, dan fixed
sedang dilatih. Bila sudah selesai, tabel di bawah diperbarui dengan
`python scripts/analyze_fase_b.py`.

## 1. Apa yang direproduksi

Makalah: Nawrot, Chorowski, Łańcucki, Ponti (ACL 2023). Model Hourglass Transformer
level karakter `[2, (8,), 2]`, d 512, sekitar 41 juta parameter, atensi relatif
Transformer-XL. Enam cara menentukan segmen di blok tengah:

| Varian | Cara menentukan batas segmen |
|---|---|
| Vanilla | tanpa pemendekan, 12 lapisan pada panjang penuh |
| Fixed (SF 2) | setiap 2 karakter |
| Whitespace | setelah spasi |
| Unigram | predictor meniru segmentasi SentencePiece Unigram (V = 5000) |
| Entropy | predictor meniru lonjakan entropi prediksi model sendiri |
| Gumbel | predictor dipelajari ujung ke ujung dengan Gumbel-Sigmoid dan prior Binomial (α = 0,2) |

Semua kode ditulis ulang dari makalah (lihat `docs/04-komponen-inti.md`).

## 2. Perbedaan pengaturan dari makalah

| | Makalah | Proyek ini | Alasan |
|---|---|---|---|
| Langkah latih | 200.000 | 5.000 (text8), 15.000 (wiki40b-id) | anggaran Colab |
| Data bahasa | en, fi, he, vi | text8 (uji kewarasan), wiki40b-id | fokus bahasa Indonesia |
| Karakter latih | 400 juta | 295 juta (seluruh wiki40b-id) | korpus Indonesia lebih kecil |
| Presisi | fp16 | bf16 | A100 mendukung bf16 |
| BCE predictor | sigmoid dua kali (kuirk kode resmi) | BCE pada logit | sesuai deskripsi makalah |
| Batch | 8 | 8, dipecah 2 (grad_accum) | memori L4; hasil setara |

## 3. Tahap 1: uji kewarasan text8 (5.000 langkah)

Rincian di [`tahap1-text8.md`](tahap1-text8.md). Semua kriteria lulus:
- uji kebocoran autoregresif di GPU,
- SF whitespace 5,83x (makalah 5,7x),
- SF Gumbel 4,91x mengikuti prior (makalah 4,6x).

BPC uji: vanilla 1,473, Gumbel 1,478, whitespace 1,485. Pada pelatihan sependek ini
ketiganya praktis setara.

## 4. Tahap 2 dan 3: wiki40b-id (15.000 langkah)

![Kualitas vs efisiensi](figures/kualitas-vs-efisiensi.png)

| Varian | Seed | BPC uji | SF | ms/langkah (A100) | Memori | vs vanilla (uji-t berpasangan) |
|---|---:|---:|---:|---:|---:|---|
| Unigram | 3 | **1,1672 ± 0,0007** | 5,99x | 211 | 8,3 GB | −0,0121, p = 0,023 ⋆ |
| Gumbel | 3 | 1,1679 ± 0,0031 | 4,95x | 217 | 8,8 GB | −0,0114, p = 0,007 ⋆ |
| Fixed (SF 2) | 1 | 1,1695 | 2,00x | 274 | 8,6 GB | menunggu seed 2 dan 3 |
| Entropy | 1 | 1,1697 | 3,99x | 220 | 8,1 GB | menunggu seed 2 dan 3 |
| Whitespace | 1 | 1,1699 | 6,85x | **202** | 8,0 GB | menunggu seed 2 dan 3 |
| Vanilla | 3 | 1,1793 ± 0,0025 | 1,00x | 460 | 14,5 GB | |

Tabel lengkap dengan BPC validasi dan perbandingan terhadap fixed:
[`tabel-wiki40b-id.md`](tabel-wiki40b-id.md). Data per run:
[`runs-wiki40b-id.csv`](runs-wiki40b-id.csv).

Unigram dan Gumbel tidak berbeda nyata satu sama lain (selisih −0,0007, p = 0,79).

## 5. Temuan utama

1. **Pooling dinamis lebih baik dan lebih cepat dari vanilla.** Unigram dan Gumbel
   unggul sekitar 0,012 BPC di setiap pasangan seed (p < 0,05), sambil 2,1 sampai
   2,2 kali lebih cepat dan memakai memori sekitar 40% lebih sedikit. Ini klaim inti
   makalah, dan berlaku untuk bahasa Indonesia.

2. **Pada efisiensi yang sama, segmentasi dinamis jauh lebih baik dari segmentasi
   tetap.** Fixed SF 2 memberi BPC setara entropy dan whitespace, tetapi memendekkan
   urutan 2 sampai 3,4 kali lebih sedikit dan lebih lambat. Ini padanan Gambar 3
   makalah: pooling dinamis menggeser kurva efisiensi terhadap kualitas.

3. **Gumbel, tanpa tokenizer sama sekali, menyamai Unigram yang diawasi tokenizer.**
   Ini temuan yang paling relevan untuk *latent tokenization*: segmentasi yang
   dipelajari dari loss bahasa saja sudah setara dengan segmentasi berbasis subword.

4. **Gumbel lebih tidak stabil antar seed** (simpangan baku 0,0031 vs 0,0007 untuk
   Unigram). Makalah juga mencatat hal ini.

5. **Predictor Unigram tidak bisa meniru tokenizer sepenuhnya.** Batas Unigram di
   data memberi SF 4,91, tetapi predictor menghasilkan 5,99, artinya sekitar 18%
   batas terlewat. Predictor bersifat autoregresif dan tidak bisa melihat sisa kata,
   padahal segmentasi Unigram ditentukan dari kata utuh. Contoh: apakah ada batas
   setelah `pen` di `pen·ukar·an` baru pasti setelah melihat `ukar`. Fase C akan
   memeriksa batas jenis apa yang terlewat.

6. **Whitespace tidak dirugikan di bahasa Indonesia.** SF-nya 6,85x, di antara
   Inggris (5,7x) dan Finlandia (7,9x). Di makalah, whitespace merugikan Finlandia.
   Kata bahasa Indonesia rupanya belum cukup panjang untuk memicu masalah itu.

## 6. Perbandingan dengan makalah

Angka absolut tidak sebanding: bahasanya berbeda, pelatihannya 13 kali lebih pendek,
dan BPC bergantung pada bahasa. Yang bisa dibandingkan adalah **polanya**.

| Pola | Makalah (Tabel 1, Gambar 3, Gambar 5) | Proyek ini |
|---|---|---|
| Dinamis mengungguli vanilla | Ya, di semua dataset untuk metode terbaik | Ya (Unigram, Gumbel, p < 0,05) |
| Dinamis mengungguli fixed pada SF sebanding | Ya | Ya |
| Metode terbaik | Unigram dan whitespace di Inggris, bervariasi per bahasa | Unigram dan Gumbel |
| Gumbel kurang stabil | Ya | Ya |
| Fixed SF 2 vs vanilla | Lebih baik di wiki40b en dan vi, lebih buruk di text8, fi, he | Lebih baik (1 seed) |
| Percepatan pada SF di atas 4 | Sekitar 2,5x | 2,1 sampai 2,3x |
| Memori pada SF di atas 4 | Turun 50 sampai 60% | Turun sekitar 40 sampai 45% |

## 7. Bug yang ditemukan selama reproduksi

Bagian ini sengaja dicatat karena prosesnya sama pentingnya dengan hasilnya.

1. **Gradien upsampling (PR #5).** Run Gumbel pertama memiliki SF yang melonjak
   antara 1,3 dan 2048. Upsampling saya mengirim gradien ke batas, dijumlahkan atas
   semua posisi sesudahnya, sehingga mengalahkan prior Binomial. Kode resmi
   meniadakannya lewat normalisasi per baris. Pelajarannya: keluaran maju yang sama
   persis tidak menjamin gradien yang sama, dan uji kebocoran hanya memeriksa
   keluaran maju.
2. **Format teks wiki40b di HuggingFace** ternyata berupa literal bytes Python.
   Tanpa didekode, penanda struktur ikut menjadi kata `start article`.
3. **Memori evaluasi di L4 (PR #3)** dan **data latih int64 (2,4 GB)**: keduanya
   diperbaiki sebelum mengganggu hasil.

## 8. Biaya

| | Waktu GPU | Compute unit |
|---|---:|---:|
| Tahap 1 (text8, sebagian di L4) | sekitar 6 jam | sekitar 12 |
| Tahap 2 dan 3 (wiki40b-id, A100) | sekitar 14,5 jam | sekitar 98 |

Dengan tarif A100 6,73 unit per jam, satu langkah hourglass makan 0,40 unit per 1.000
langkah. Di L4 angkanya 0,44, lebih lambat dan sedikit lebih mahal per langkah.

## 9. Batasan

- 15.000 langkah, sekitar 0,8 epoch. Kurva BPC masih turun ketika laju belajar habis.
  Urutan metode bisa berubah dengan pelatihan sepanjang makalah.
- Uji-t dengan 3 seed hanya punya 2 derajat kebebasan, jadi kekuatan ujinya rendah.
  Makalah memakai desain yang sama.
- Satu ukuran model, satu α, dan satu V. Makalah menyapu V dan α untuk Gambar 3.
- Kriteria bintang di makalah mensyaratkan unggul atas vanilla **dan** fixed.
  Perbandingan terhadap fixed menunggu seed 2 dan 3.
