# Kurva latih: apa yang terlihat dari log pelatihan

Sumber: `log.jsonl` dari 27 run yang sudah selesai di `MyDrive/dtp-nusantara/runs/`
(text8 3 run, wiki40b-id 18 run, wiki-jv 6 run), dirangkum ke [`latih.csv.gz`](latih.csv.gz)
(setiap 100 langkah) dan [`evaluasi.csv`](evaluasi.csv) (BPC validasi tengah latih). Tabel
lengkap dibuat oleh `python scripts/analyze_kurva.py` di [`tabel-kurva.md`](tabel-kurva.md).

BPC validasi tengah latih dihitung pada 500 jendela pertama data validasi, bukan seluruhnya.
Angkanya sebanding antarrun dan antarlangkah, tetapi tidak sama dengan BPC di `final.json`.

![Kurva latih](figures/kurva-latih.png)

## Temuan

1. **Keunggulan pooling dinamis atas fixed baru muncul setelah 5.000 langkah, lalu makin
   lebar.** Selisih BPC validasi terhadap fixed SF 2 (rata-rata 3 seed):

   | Langkah | Unigram | Whitespace | Gumbel | Entropy |
   |---:|---:|---:|---:|---:|
   | 5.000 | +0,0013 | +0,0046 | +0,0045 | +0,0040 |
   | 10.000 | −0,0034 | −0,0020 | −0,0017 | +0,0011 |
   | 15.000 | **−0,0049** ⋆ | −0,0037 | −0,0032 | −0,0004 |

   ⋆ p < 0,05, uji-t berpasangan. Di langkah 5.000, fixed justru terbaik dari semua varian.
   Di langkah 15.000, BPC masih turun sekitar 0,026 per 5.000 langkah terakhir, dan
   penurunan itu hanya berhenti karena laju belajar cosine habis. Artinya perbandingan
   Fase B diambil ketika model belum jenuh, dan arahnya menguntungkan pooling dinamis.
   Makalah melatih 200.000 langkah.

2. **Pada jadwal latih pendek yang sudah selesai (laju belajar habis di langkah 5.000),
   vanilla menang.** Di text8 (Tahap 1), vanilla 1,484, Gumbel 1,491, whitespace 1,497. Di
   bahasa Jawa (Fase D), vanilla 1,304, fixed 1,310, lalu keempat varian dinamis 1,321
   sampai 1,328. Polanya sama dengan temuan 1. Ini penting untuk membaca Fase D (lihat
   [`../fase_d/catatan-awal.md`](../fase_d/catatan-awal.md)).

3. **Gumbel menetapkan segmentasinya di langkah 500 dan tidak mengubahnya lagi.** Di
   langkah 500, SF Gumbel sudah 4,99, semua spasi sudah menjadi batas (recall spasi 1,0),
   dan presisi spasinya 0,70. Tiga angka ini nyaris tidak berubah sampai langkah 15.000,
   di ketiga seed, dan juga di bahasa Jawa. Loss prior Binomial sudah 0,002 sejak langkah
   500, jadi tidak ada tekanan untuk memindahkan batas. Saat itu BPC model masih sekitar
   2,6. Ini menjelaskan temuan Fase C: aturan huruf `s` atau `t` dipilih sangat awal,
   sebelum model punya pengetahuan morfologi apa pun, dan pilihan itu bergantung pada seed.

4. **Batas entropy dan Unigram terus berkembang.** SF entropy turun dari sekitar 5,0 ke
   4,1, dan presisi spasinya turun dari 0,71 ke 0,58. Model menambah batas di dalam kata
   seiring ia belajar. SF predictor Unigram turun dari 6,84 ke 6,09, mendekati tokenizer
   (4,91) secara perlahan, dan loss BCE-nya baru mendatar ketika laju belajar mendekati
   nol. Sebagian batas Unigram yang terlewat (Fase B temuan 6) kemungkinan karena
   pelatihan pendek, bukan hanya karena predictor tidak bisa melihat sisa kata.

5. **Tidak ada tanda overfitting.** wiki40b-id dilatih 0,8 epoch. BPC latih (sekitar 1,27
   di akhir) lebih tinggi dari BPC validasi karena dropout 0,1 dan karena evaluasi memakai
   konteks lebih panjang. Tidak ada run yang dilanjutkan dari checkpoint secara tidak
   wajar: langkah di setiap log naik terus tanpa duplikat.

6. **Kecepatan ditentukan oleh SF, bukan oleh predictor.** Median ms per langkah di A100:
   whitespace 203 (SF 6,85), Unigram 211 (6,0), Gumbel 216 (4,95), entropy 221 (4,0),
   fixed 274 (2,0), vanilla 460. Angkanya hampir sama di bahasa Jawa (selisih paling banyak 2 ms).

## Catatan data

- `text8-whitespace-s1` tidak mencatat GPU (dijalankan sebelum pencatatan GPU
  ditambahkan). Dari waktunya (828 ms per langkah) hampir pasti L4.
- `text8-vanilla-s1` dijalankan di L4, sehingga kecepatan text8 tidak sebanding antarvarian.
- Run Fase D bahasa Sunda belum selesai saat data diambil, jadi tidak ikut dianalisis.
