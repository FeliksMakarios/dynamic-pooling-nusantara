# Rencana proyek dan anggaran compute

## Struktur repo

```
dynamic-pooling-nusantara/
├── README.md
├── LICENSE                       Apache-2.0
├── requirements-audit.txt        Fase A (CPU saja)
├── requirements-train.txt        Fase B ke atas (Colab A100)  [menyusul]
├── docs/
│   ├── 01-ringkasan-makalah.md
│   ├── 02-rencana-dan-anggaran-compute.md
│   ├── 03-lisensi-data-dan-kode.md
│   └── fase-a-audit-tokenisasi.md
├── scripts/                      skrip unduh data (data mentah TIDAK di-commit)
│   ├── download_nusax.py
│   ├── download_text8.py         [Fase B]
│   └── prepare_wiki40b_id.py     [Fase B] unduh + cleaner text8 versi Indonesia
├── src/
│   ├── tokaudit/                 Fase A: audit biaya tokenisasi
│   │   ├── registry.py           daftar tokenizer, revision dipatok
│   │   ├── audit.py              hitung token per kalimat
│   │   ├── report.py             tabel, CI bootstrap, grafik
│   │   └── examples.py           contoh segmentasi kualitatif
│   └── dtp/                      Fase B: Dynamic Token Pooling   [menyusul]
│       ├── pooling.py            downsample dan upsample (dijelaskan dulu sebelum ditulis)
│       ├── boundary.py           predictor, Gumbel-Sigmoid, prior Binomial, entropy spikes
│       ├── model.py              Hourglass Transformer dengan atensi relatif
│       ├── data.py               aliran karakter, batas whitespace dan Unigram
│       ├── train.py              loop latih, checkpoint ke Google Drive, resume
│       └── evaluate.py           BPC jendela geser, SF, waktu, memori
├── configs/                      satu YAML per varian x dataset
├── notebooks/
│   └── colab_train.ipynb         clone repo, mount Drive, jalankan train.py
├── analysis/                     Fase C: batas segmen vs kata dan imbuhan [menyusul]
├── results/                      angka dan grafik yang dirujuk di README
└── tests/                        uji unit, termasuk uji kebocoran autoregresif
```

Prinsip yang dipegang:

1. Notebook Colab hanya "kulit tipis". Semua logika ada di `src/` agar bisa diuji
   di CPU dan ditinjau di GitHub.
2. Setiap run menulis checkpoint ke Google Drive setiap N langkah (model,
   optimizer, scheduler, GradScaler, status RNG, posisi data). Run yang terputus
   dilanjutkan dari checkpoint terakhir dengan hasil yang sama.
3. Uji autoregresif wajib lulus sebelum pelatihan: mengubah karakter ke-t tidak
   boleh mengubah prediksi untuk posisi sebelum t. Ini menangkap kebocoran di
   upsampling, kesalahan paling umum pada arsitektur ini.

## Perkiraan waktu per run di satu A100

Perkiraan ini dihitung dari jumlah FLOP dan perlu dikalibrasi. Angka sebenarnya
akan diukur pada uji kewarasan text8 pertama, lalu tabel ini diperbarui.

Dasar hitungan untuk model makalah (d 512, 12 lapisan, konteks 2048, batch 8,
jadi 16.384 karakter per langkah):

- Satu lapisan pada panjang penuh memerlukan sekitar 39 MFLOP per karakter untuk
  maju dan mundur (sekitar 20 dari bobot, 19 dari atensi relatif pada L = 2048).
- Vanilla 12 lapisan: sekitar 470 MFLOP per karakter, 7,7 TFLOP per langkah.
- Hourglass SF = 4: 4 lapisan penuh plus 8 lapisan pada 1/4 panjang, sekitar
  205 MFLOP per karakter, 3,4 TFLOP per langkah.
- A100 bf16 puncaknya 312 TFLOPS. Kode atensi relatif dengan `einsum` dan
  matriks atensi eksplisit realistisnya mencapai 25 sampai 35% dari puncak.

| Run | Langkah | Vanilla | Dinamis (SF sekitar 4) |
|---|---:|---:|---:|
| Uji kewarasan text8 | 5.000 | 10 sampai 15 menit | 5 sampai 10 menit |
| Eksplorasi (Fase B) | 30.000 | 50 sampai 90 menit | 25 sampai 50 menit |
| Penuh seperti makalah | 200.000 | 5 sampai 10 jam | 2,5 sampai 5 jam |

Pembanding: makalah butuh 12 sampai 30 jam di 2x RTX 3080. Satu A100 kira-kira
2 sampai 3 kali lebih cepat dari pasangan itu, yang konsisten dengan baris
terakhir tabel.

## Kendala yang perlu Anda cek: kuota compute unit Colab

Ini batas yang lebih ketat daripada waktu per run. Colab Pro memberi kuota
compute unit bulanan, dan A100 menghabiskan unit paling cepat. Angka pastinya
berubah dari waktu ke waktu, jadi mohon cek di panel Resources Colab Anda.
Sebagai gambaran kasar, kuota Pro biasanya cukup untuk sekitar 7 sampai 9 jam
A100 per bulan.

Konsekuensinya, enam konfigurasi dengan 200.000 langkah (sekitar 25 sampai 45 jam
A100) tidak realistis. Usulan anggaran:

| Tahap | Run | Perkiraan jam A100 |
|---|---|---:|
| Uji kewarasan text8 (vanilla, whitespace, Gumbel) | 3 x 5k langkah | 0,5 |
| Eksplorasi wiki40b-id, 6 konfigurasi, 1 seed | 6 x 30k langkah | 4 sampai 6 |
| Konfigurasi terbaik + vanilla, 3 seed | 6 x 30k langkah | 4 sampai 6 |
| Cadangan untuk run gagal atau terputus | | 1 sampai 2 |
| **Total** | | **sekitar 10 sampai 15** |

Total ini kira-kira 1,5 sampai 2 bulan kuota Pro. Ada dua pengungkit bila perlu
dihemat lagi:

1. Konteks 1024 alih-alih 2048. Atensi menjadi 4 kali lebih murah, tetapi BPC
   tidak lagi sebanding langsung dengan makalah.
2. Model lebih kecil, misalnya d 384. Reproduksi menjadi "kualitatif" (urutan
   peringkat metode), bukan angka absolut.

Keputusan ini sebaiknya diambil setelah uji kewarasan text8 memberi angka
detik per langkah yang nyata.

## Data Fase B (sudah dicek)

- **wiki40b/id** (`google/wiki40b`, config `id`, parquet). Sudah diunduh dan
  dibersihkan di sesi pengembangan: 156.255 artikel menjadi **295,4 juta karakter
  latih** bersih (di bawah batas 400 juta makalah, jadi dipakai seluruhnya),
  ditambah 2 juta karakter validasi dan 2 juta uji. Catatan teknis: kolom teks
  versi parquet berisi literal bytes Python (`b'\n_START_ARTICLE_...'`) yang harus
  didekode dulu. Tanpa itu, penanda struktur ikut menjadi kata `start article`.
- **Angka acuan dari data:** SF whitespace bahasa Indonesia **6,87** (Inggris
  text8 5,7, Finlandia 7,9 di makalah). Unigram: V=1000 SF 3,44, V=3000 SF 4,45,
  **V=5000 SF 4,91** (dipilih, sebanding dengan text8 di makalah), V=10000 SF 5,49.
  30.000 langkah x 16.384 karakter = 491 juta karakter, kira-kira 1,7 epoch.
- **Wikipedia id** (`wikimedia/wikipedia`, snapshot `20231101.id`, CC-BY-SA 3.0
  dan GFDL) lebih besar (sekitar 580 MB parquet) dan menjadi cadangan.
- Untuk Fase D: snapshot yang sama punya `jv`, `su`, `min`, juga `ace`, `ban`,
  `bjn`, `bug`, `mad`, `nia`. **Batak Toba (`bbc`) tidak ada** di snapshot itu,
  jadi korpus Batak Toba harus dari sumber lain, misalnya korpus Anda sendiri,
  dengan lisensi yang jelas.
