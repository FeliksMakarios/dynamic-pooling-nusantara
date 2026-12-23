# Ringkasan Fase D: model per bahasa untuk bahasa Jawa dan Sunda

Status: **selesai**. Model terpisah dilatih untuk bahasa Jawa dan Sunda (Wikipedia
20231101), ditambah run kontrol bahasa Indonesia dengan jadwal yang sama persis. Tabel
lengkap dibuat oleh `python scripts/analyze_fase_d.py` di [`tabel-fase-d.md`](tabel-fase-d.md).
Data per run: [`runs-fase-d.csv`](runs-fase-d.csv). Panduan: [`../../docs/fase-d-panduan.md`](../../docs/fase-d-panduan.md).

## 1. Desain

| | Indonesia (kontrol) | Jawa | Sunda |
|---|---|---|---|
| Data latih | wiki40b-id, 295 juta karakter | Wikipedia, 62,6 juta | Wikipedia, 38,7 juta |
| Jadwal | 5.000 langkah, warmup 500, laju belajar cosine habis di langkah 5.000 | sama | sama |
| Karakter yang dilihat | 82 juta (0,28 epoch) | 82 juta (1,31 epoch) | 82 juta (2,12 epoch) |
| Varian | enam varian Fase B, seed 1 | sama | sama |

Unigram V = 5.000 dan Gumbel α = 0,2 untuk semua bahasa, agar SF antarbahasa sebanding.
Run kontrol ditambahkan setelah hasil bahasa Jawa menunjukkan urutan yang terbalik dari
Fase B, untuk memisahkan efek bahasa dari efek panjang latih.

## 2. Hasil

| Varian | Indonesia: BPC uji | Jawa: BPC uji | Sunda: BPC uji |
|---|---:|---:|---:|
| Vanilla | 1,3277 | **1,3704** | **1,1029** |
| Fixed (SF 2) | **1,3206** | 1,3751 | 1,1108 |
| Whitespace | 1,3311 | 1,3890 | 1,1341 |
| Unigram | 1,3260 | 1,3876 | 1,1417 |
| Entropy | 1,3259 | 1,3929 | 1,1454 |
| Gumbel | 1,3323 | 1,3890 | 1,1434 |

BPC antarbahasa tidak bisa dibandingkan langsung. Yang bisa dibandingkan adalah selisih di
dalam satu bahasa.

![Selisih terhadap vanilla](figures/selisih-vs-vanilla.png)

## 3. Temuan

1. **Dengan jadwal 5.000 langkah, pooling dinamis tidak unggul atas vanilla, bahkan di
   bahasa Indonesia.** Di run kontrol, keempat varian dinamis berada antara −0,0018 dan
   +0,0046 BPC dari vanilla, dan fixed SF 2 terbaik. Bandingkan dengan Fase B (15.000
   langkah), di mana semua varian dinamis unggul sekitar 0,012 atas vanilla. Jadi
   sebagian perbedaan Fase B dan Fase D memang karena panjang latih, sesuai kurva latih
   ([`../kurva-latih/ringkasan-kurva-latih.md`](../kurva-latih/ringkasan-kurva-latih.md)).

2. **Tetapi kerugian di bahasa Jawa dan Sunda jauh lebih besar dari bahasa Indonesia.**
   Pada jadwal yang sama, varian dinamis kalah dari vanilla rata-rata 0,0011 BPC di bahasa
   Indonesia, 0,019 di bahasa Jawa, dan 0,038 di bahasa Sunda. Jadi panjang latih bukan
   satu-satunya penyebab. Ada faktor kedua.

3. **Faktor kedua itu tumbuh seiring jumlah lintasan atas korpus.** Kalau keempat
   dataset diurutkan menurut berapa epoch yang dilalui dalam 5.000 langkah, kerugian
   rata-rata varian dinamis naik terus: Indonesia 0,28 epoch (+0,001), text8 0,91 epoch
   (+0,009, dari Tahap 1), Jawa 1,31 epoch (+0,019), Sunda 2,12 epoch (+0,038). Fixed SF 2
   mengikuti pola yang sama, tetapi jauh lebih landai (−0,007, +0,005, +0,008).

4. **Ini bukan overfitting pada model dinamis.** Di bahasa Sunda, BPC latih semua model
   sudah lebih rendah dari BPC validasi, tanda korpus mulai terhafal. Varian dinamis
   tertinggal dari vanilla **di data latih juga** (+0,050 sampai +0,062), bahkan lebih
   jauh daripada di data validasi (+0,033 sampai +0,041). Jadi vanilla lebih mampu
   memanfaatkan data yang diulang, bukan varian dinamis yang gagal menggeneralisasi.
   Penjelasan yang masuk akal: vanilla menjalankan 12 lapisan pada resolusi karakter
   penuh, sedangkan model hourglass hanya 4 lapisan pada resolusi penuh. Bila korpus
   kecil dan diulang, kapasitas untuk menghafal pola tingkat karakter lebih menentukan
   daripada efisiensi pemendekan.

5. **Bahasa dan ukuran korpus masih tercampur.** Bahasa Jawa dan Sunda sekaligus juga
   korpus yang lebih kecil. Dengan desain ini, temuan 3 tidak bisa membedakan "bahasa
   daerah lebih sulit untuk pooling dinamis" dari "korpus kecil merugikan pooling
   dinamis". Uji pembedanya murah: bahasa Indonesia dengan potongan data seukuran korpus
   Sunda (38,7 juta karakter), 5.000 langkah, enam varian, sekitar 2,5 jam A100. Kalau
   kerugiannya mendekati bahasa Sunda, penyebabnya ukuran korpus.

6. **Segmentasi yang dipelajari konsisten di ketiga bahasa.**

   | Bahasa | SF whitespace (data) | SF tokenizer Unigram (data) | Predictor Unigram | Batas tokenizer terlewat | Gumbel | Entropy |
   |---|---:|---:|---:|---:|---:|---:|
   | Indonesia | 6,87 | 4,91 | 6,44 | 24% | 5,05 | 4,14 |
   | Jawa | 6,65 | 4,44 | 6,14 | 28% | 5,18 | 4,45 |
   | Sunda | 6,61 | 4,86 | 6,38 | 24% | 5,13 | 4,47 |

   - Predictor Unigram melewatkan sekitar seperempat batas tokenizer di ketiga bahasa.
     Jadi ini bukan masalah khusus bahasa daerah, melainkan keterbatasan predictor pada
     jadwal pendek (18% pada 15.000 langkah di Fase B).
   - Statistik batas Gumbel kembali stabil sejak langkah 500 di ketiga bahasa, dengan SF
     sekitar 5 sesuai prior.
   - Entropy memberi batas sedikit lebih jarang di bahasa Jawa dan Sunda (SF 4,45 dan
     4,47 vs 4,14).

## 4. Arti untuk pertanyaan penelitian

- Keunggulan pooling dinamis dalam makalah bukan sifat bawaan arsitekturnya, melainkan
  muncul dalam rezim data yang cukup dan pelatihan yang cukup panjang. Untuk bahasa
  berdaya rendah, dengan korpus Wikipedia hanya puluhan juta karakter, rezim itu belum
  tentu tercapai.
- Ini mengubah pertanyaan untuk bahasa daerah: bukan hanya "segmentasi apa yang cocok",
  tetapi juga "bagaimana pooling dinamis berperilaku saat data harus diulang". Pilihan
  yang layak diuji: pelatihan multibahasa (bahasa Indonesia ditambah bahasa daerah,
  sehingga korpus tidak diulang) atau memindahkan model bahasa Indonesia ke bahasa daerah.

## 5. Batasan

- Satu seed per varian per bahasa. Selisih antarvarian dinamis di dalam satu bahasa
  (sekitar 0,005 sampai 0,01) belum bisa disebut nyata.
- text8 memakai GPU berbeda dan hanya punya tiga varian. Titiknya hanya pendukung.
- Data Wikipedia bahasa daerah berbeda domain dengan wiki40b-id (wiki40b sudah disaring).
- Batak Toba ditunda sesuai rencana.

## 6. Pekerjaan lanjutan

Belum dijalankan karena compute unit habis. Dicatat juga di notebook alur lengkap.

1. **Potongan data bahasa Indonesia seukuran korpus Sunda** (38,7 juta karakter), 5.000
   langkah, enam varian, seed 1. Ini uji pembeda untuk temuan 5: kalau kerugian varian dinamis
   mendekati bahasa Sunda, penyebabnya ukuran korpus, bukan bahasa. Sekitar 2,5 jam A100,
   17 unit. Implementasinya cukup satu opsi baru di `prepare_wiki40b_id.py` untuk memotong data
   latih dan satu dataset baru di `antrean.py`, seperti `wiki40b-id-5k`.
2. **Seed 2 dan 3 untuk Fase D**, agar selisih antarvarian dinamis di dalam satu bahasa bisa
   diuji. Sekitar 9 jam A100 untuk ketiga dataset.
3. **Pelatihan multibahasa** (bahasa Indonesia ditambah bahasa daerah), untuk menguji apakah
   kerugian pooling dinamis hilang bila korpus bahasa daerah tidak perlu diulang.
4. **Batak Toba**, ditunda sejak awal.

## 7. Biaya

| | Waktu A100 | Compute unit |
|---|---:|---:|
| Bahasa Jawa, 6 run | sekitar 2,3 jam | sekitar 15 |
| Bahasa Sunda, 6 run | sekitar 2,3 jam | sekitar 15 |
| Kontrol bahasa Indonesia, 6 run | sekitar 2,3 jam | sekitar 15 |

Angka per run (waktu latih murni, waktu dinding, GPU): [`../durasi/tabel-durasi.md`](../durasi/tabel-durasi.md).
