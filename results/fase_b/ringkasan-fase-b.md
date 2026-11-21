# Ringkasan Fase B: reproduksi Dynamic Token Pooling untuk bahasa Indonesia

Status: **selesai**. Keenam varian wiki40b-id, ditambah fixed SF 5, sudah dilatih dengan 3 seed. Tabel dan
grafik dibuat ulang dengan `python scripts/analyze_fase_b.py`.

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
| Batch | 8 | 8, dipecah 2 (grad_accum) | memori L4, hasil setara |

## 3. Tahap 1: uji kewarasan text8 (5.000 langkah)

Rincian di [`tahap1-text8.md`](tahap1-text8.md). Semua kriteria lulus:
- uji kebocoran autoregresif di GPU,
- SF whitespace 5,83x (makalah 5,7x),
- SF Gumbel 4,91x mengikuti prior (makalah 4,6x).

BPC uji: vanilla 1,473, Gumbel 1,478, whitespace 1,485. Pada pelatihan sependek ini
ketiganya praktis setara.

## 4. Tahap 2 dan 3: wiki40b-id (15.000 langkah)

![Kualitas vs efisiensi](figures/kualitas-vs-efisiensi.png)

Semua baris 3 seed. Kolom "vs" berisi selisih BPC uji rata-rata (negatif = lebih baik)
dan p uji-t berpasangan per seed. ⋆ berarti lebih baik dengan p < 0,05.

| Varian | BPC uji | SF | ms/langkah (A100) | Memori | vs vanilla | vs fixed SF 2 | vs fixed SF 5 |
|---|---:|---:|---:|---:|---|---|---|
| Unigram | **1,1672 ± 0,0007** | 5,99x | 211 | 8,3 GB | −0,0121, p = 0,023 ⋆ | −0,0018, p = 0,037 ⋆ | −0,0279, p = 0,006 ⋆ |
| Whitespace | 1,1676 ± 0,0028 | 6,85x | **203** | 8,0 GB | −0,0117, p = 0,033 ⋆ | −0,0015, p = 0,41 | −0,0276, p = 0,004 ⋆ |
| Gumbel | 1,1679 ± 0,0031 | 4,95x | 217 | 8,8 GB | −0,0114, p = 0,007 ⋆ | −0,0012, p = 0,59 | −0,0272, p < 0,001 ⋆ |
| Fixed (SF 2) | 1,1691 ± 0,0004 | 2,00x | 274 | 8,6 GB | −0,0102, p = 0,025 ⋆ | | −0,0261, p = 0,005 ⋆ |
| Entropy | 1,1705 ± 0,0010 | 3,98x | 221 | 8,3 GB | −0,0088, p = 0,010 ⋆ | +0,0014, p = 0,20 | −0,0246, p = 0,002 ⋆ |
| Vanilla | 1,1793 ± 0,0025 | 1,00x | 460 | 14,5 GB | | | −0,0158, p = 0,003 ⋆ |
| Fixed (SF 5) | 1,1951 ± 0,0029 | 4,98x | 208 | 8,0 GB | +0,0158 | +0,0261 | |

Tabel lengkap dengan BPC validasi dan perbandingan terhadap fixed:
[`tabel-wiki40b-id.md`](tabel-wiki40b-id.md). Data per run:
[`runs-wiki40b-id.csv`](runs-wiki40b-id.csv).

Antar varian dinamis tidak ada beda nyata: Unigram vs Gumbel −0,0007 (p = 0,79),
Unigram vs whitespace −0,0003 (p = 0,87), Gumbel vs whitespace +0,0003 (p = 0,86).
Entropy paling lemah di antara keempatnya, tetapi juga tidak berbeda nyata
(vs Unigram +0,0033, p = 0,08).

## 5. Temuan utama

1. **Pooling dinamis dan fixed SF 2 lebih baik dan lebih cepat dari vanilla.** Kelima
   varian ini unggul 0,009 sampai 0,012 BPC di setiap pasangan seed (p < 0,05), sambil
   1,7 sampai 2,3 kali lebih cepat dan memakai memori 39 sampai 45% lebih sedikit. Ini
   klaim inti makalah, dan berlaku untuk bahasa Indonesia. Pengecualiannya fixed SF 5,
   yang lebih cepat tetapi lebih buruk dari vanilla (lihat temuan 2).

2. **Pada SF yang sama, pooling dinamis jauh lebih baik dari pooling tetap.** Fixed SF 5
   (SF 4,98, sama dengan Gumbel 4,95) mendapat BPC 1,1951, sedangkan keempat varian
   dinamis 1,1672 sampai 1,1705. Selisihnya 0,025 sampai 0,028 BPC, nyata di setiap
   pasangan seed (p ≤ 0,006). Fixed SF 5 bahkan **lebih buruk dari vanilla** (+0,016),
   padahal pooling dinamis pada SF yang sama lebih baik dari vanilla. Ini padanan
   langsung Gambar 3 makalah: memendekkan urutan secara buta merusak kualitas, sedangkan
   memendekkan di batas yang dipilih dengan baik justru memperbaikinya. Dengan
   pembanding ini, keempat varian dinamis memenuhi kriteria bintang makalah (unggul
   nyata atas vanilla dan fixed pada SF sebanding). Terhadap fixed SF 2, yang memendekkan
   urutan jauh lebih sedikit, hanya Unigram yang unggul nyata.

3. **Fixed SF 2 adalah pembanding yang kuat pada pelatihan sependek ini.** Kualitasnya
   hanya 0,0018 BPC di bawah varian terbaik. Keunggulan pooling dinamis ada di
   efisiensi: kualitas yang sama atau sedikit lebih baik dicapai dengan urutan 2,5
   sampai 3,4 kali lebih pendek (SF 4,95 sampai 6,85 vs 2), sehingga 1,3 kali lebih
   cepat dari fixed SF 2. Perbandingan pada SF yang sama ada di temuan 2. Kurva latih menunjukkan selisihnya **makin
   lebar seiring pelatihan**: di langkah 5.000 semua varian dinamis masih sedikit di
   bawah fixed, di langkah 10.000 sudah menyusul, dan di langkah 15.000 unggul 0,003
   sampai 0,005 BPC (validasi tengah latih). Dengan pelatihan sepanjang makalah,
   keunggulan atas fixed kemungkinan lebih besar. Rincian di
   [`../kurva-latih/ringkasan-kurva-latih.md`](../kurva-latih/ringkasan-kurva-latih.md).

4. **Gumbel, tanpa tokenizer sama sekali, menyamai Unigram yang diawasi tokenizer**
   (selisih 0,0007, p = 0,79). Ini temuan yang paling relevan untuk *latent
   tokenization*: segmentasi yang dipelajari dari loss bahasa saja sudah setara dengan
   segmentasi berbasis subword.

5. **Belum ada bukti Gumbel kurang stabil.** Simpangan baku Gumbel (0,0031) memang
   paling besar, tetapi whitespace (0,0028) dan vanilla (0,0025) hampir sama, padahal
   batas keduanya tidak dipelajari. Unigram, entropy, dan fixed jauh lebih stabil
   (0,0004 sampai 0,0010). Dengan 3 seed, simpangan baku sendiri masih sangat kasar.

6. **Predictor Unigram tidak bisa meniru tokenizer sepenuhnya.** Batas Unigram di
   data memberi SF 4,91, tetapi predictor menghasilkan 5,99, artinya sekitar 18%
   batas terlewat. Predictor bersifat autoregresif dan tidak bisa melihat sisa kata,
   padahal segmentasi Unigram ditentukan dari kata utuh. Contoh: apakah ada batas
   setelah `pen` di `pen·ukar·an` baru pasti setelah melihat `ukar`. Fase C memeriksa
   batas jenis apa yang terlewat. Sebagian selisih ini juga karena pelatihan pendek:
   SF predictor masih turun dari 6,84 (langkah 500) ke 6,09 (langkah 15.000), dan loss
   BCE-nya baru mendatar ketika laju belajar mendekati nol.

7. **Whitespace tidak dirugikan di bahasa Indonesia.** SF-nya 6,85x, di antara
   Inggris (5,7x) dan Finlandia (7,9x), dan BPC-nya setara Unigram. Di makalah,
   whitespace merugikan Finlandia. Kata bahasa Indonesia rupanya belum cukup panjang
   untuk memicu masalah itu.

## 6. Perbandingan dengan makalah

Angka absolut tidak sebanding: bahasanya berbeda, pelatihannya 13 kali lebih pendek,
dan BPC bergantung pada bahasa. Yang bisa dibandingkan adalah **polanya**.

| Pola | Makalah (Tabel 1, Gambar 3, Gambar 5) | Proyek ini |
|---|---|---|
| Dinamis mengungguli vanilla | Ya, di semua dataset untuk metode terbaik | Ya (Unigram, Gumbel, p < 0,05) |
| Dinamis mengungguli fixed pada SF sebanding | Ya | Ya, 0,025 sampai 0,028 BPC atas fixed SF 5 (p ≤ 0,006) |
| Metode terbaik | Unigram dan whitespace di Inggris, bervariasi per bahasa | Unigram, whitespace, dan Gumbel setara |
| Gumbel kurang stabil | Ya | Belum terlihat (simpangan baku setara whitespace dan vanilla) |
| Fixed SF 2 vs vanilla | Lebih baik di wiki40b en dan vi, lebih buruk di text8, fi, he | Lebih baik (p = 0,025), seperti wiki40b en dan vi |
| Percepatan pada SF di atas 4 | Sekitar 2,5x | 2,1 sampai 2,3x |
| Memori pada SF di atas 4 | Turun 50 sampai 60% | Turun 39 sampai 45% |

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
| Seed 2 dan 3 entropy, whitespace, fixed (A100) | sekitar 6 jam | sekitar 41 |
| Fixed SF 5, 3 seed (A100) | sekitar 2,7 jam | sekitar 18 |

Angka per run dan per sub-fase dihitung dari log dan stempel waktu Drive di
[`../durasi/ringkasan-durasi.md`](../durasi/ringkasan-durasi.md).

Dengan tarif A100 6,73 unit per jam, satu langkah hourglass makan 0,40 unit per 1.000
langkah. Di L4 angkanya 0,44, lebih lambat dan sedikit lebih mahal per langkah.

## 9. Batasan

- 15.000 langkah, sekitar 0,8 epoch. Kurva BPC masih turun ketika laju belajar habis.
  Urutan metode bisa berubah dengan pelatihan sepanjang makalah.
- Uji-t dengan 3 seed hanya punya 2 derajat kebebasan, jadi kekuatan ujinya rendah.
  Makalah memakai desain yang sama.
- Satu ukuran model, satu α, dan satu V. Makalah menyapu V dan α untuk Gambar 3.
- Fixed dilatih pada SF 2 dan 5, tidak pada SF lain. Makalah menyapu SF fixed lebih luas.
