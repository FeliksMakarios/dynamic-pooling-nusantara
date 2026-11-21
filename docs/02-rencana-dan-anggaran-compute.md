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
│   ├── alur-lengkap.ipynb        seluruh alur Fase A sampai D (dibuat oleh scripts/buat_notebook.py)
│   └── arsip/                    notebook yang dipakai selama proyek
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

## Biaya nyata (diukur di Tahap 1)

Perkiraan awal di dokumen ini dihitung dari FLOP dan meleset jauh. Saya lupa
bahwa atensi relatif dengan matriks atensi eksplisit dibatasi bandwidth memori,
bukan oleh FLOP. Angka di bawah ini hasil pengukuran sebenarnya (model makalah:
d 512, 12 lapisan, konteks 2048, batch 8).

| GPU | Hourglass, SF sekitar 5 | Vanilla | Tarif Colab Pro | Unit per 1.000 langkah (hourglass) |
|---|---:|---:|---:|---:|
| L4 (22,5 GB) | 816 sampai 828 ms/langkah | 2.262 ms/langkah | 1,94 per jam | 0,44 |
| A100 40 GB | 216 ms/langkah | sekitar 590 ms/langkah (perkiraan dari rasio L4) | 6,73 per jam | 0,40 |

Perkiraan awal saya untuk A100 adalah 60 sampai 120 ms per langkah. Angka
nyatanya 216 ms. A100 3,8 kali lebih cepat dari L4 dan sedikit lebih murah per
langkah, jadi A100 adalah pilihan utama bila tersedia.

## Anggaran yang dipakai

Kuota saat Tahap 2 dimulai: sekitar 210 compute unit.

| Tahap | Run | Waktu A100 | Biaya |
|---|---|---:|---:|
| 1. Uji kewarasan text8 (selesai) | 3 x 5.000 langkah | | sekitar 10 unit (sebagian di L4) |
| 2. Eksplorasi wiki40b-id, 1 seed | 6 x 15.000 langkah | sekitar 7,5 jam | sekitar 50 unit |
| 3. Terbaik + vanilla, seed 2 dan 3 | 4 x 15.000 langkah | sekitar 7,5 jam | sekitar 50 unit |
| Sisa untuk Fase D atau ablasi | | | sekitar 110 unit |

Dengan 30.000 langkah, Tahap 2 dan 3 butuh sekitar 190 unit, hampir seluruh
kuota tanpa cadangan. Karena itu semua run wiki40b-id memakai **15.000 langkah,
warmup 1.000, grad_accum 2** (sudah tertulis di `configs/wiki40b-id/`).
15.000 langkah x 16.384 karakter = 246 juta karakter, kira-kira 0,8 epoch.

Pengungkit penghematan lain bila diperlukan: konteks 1024 (atensi 4 kali lebih
murah, BPC tidak sebanding langsung dengan makalah), atau `model.attn=rope`
(flash attention, bukan reproduksi persis).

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
- **Wikipedia id** (`wikimedia/wikipedia`, snapshot `20231101.id`, CC-BY-SA 3.0
  dan GFDL) lebih besar (sekitar 580 MB parquet) dan menjadi cadangan.
- Untuk Fase D: snapshot yang sama punya `jv`, `su`, `min`, juga `ace`, `ban`,
  `bjn`, `bug`, `mad`, `nia`. **Batak Toba (`bbc`) tidak ada** di snapshot itu,
  jadi korpus Batak Toba harus dari sumber lain, misalnya korpus Anda sendiri,
  dengan lisensi yang jelas.

## Rencana Fase C dan D (disepakati setelah Tahap 2 dimulai)

Prinsip: ikuti desain makalah sedekat mungkin. Di makalah, keragaman bahasa
(Finlandia aglutinatif, Ibrani introfleksif, Vietnam isolatif) datang dari
**melatih model terpisah per bahasa**, bukan dari menganalisis satu model pada
banyak bahasa. Batak Toba ditunda dulu.

| Fase | Isi | Biaya | Kapan |
|---|---|---|---|
| C inti | Batas Gumbel dan entropy (model wiki40b-id) vs batas kata dan batas imbuhan bahasa Indonesia | CPU | Setelah Tahap 2 dan 3 |
| C tambahan | Model bahasa Indonesia yang sama pada kalimat paralel NusaX bahasa daerah (zero-shot): SF dan kecocokan batas dengan batas kata per bahasa, disandingkan dengan premi tokenizer Fase A | CPU | Bersama C inti |
| D | Model terpisah per bahasa daerah, seperti makalah, dengan varian inti (vanilla, whitespace, unigram, gumbel) | GPU | Setelah Fase C, sesuai sisa kuota |

### Ukuran korpus Wikipedia bahasa daerah (diukur)

Snapshot `wikimedia/wikipedia` `20231101`, revision `b04c8d1`, setelah cleaner text8.

| Bahasa | Artikel | Karakter bersih | Catatan |
|---|---:|---:|---|
| Jawa (jv) | 73.380 | 67,3 juta | Kandidat utama |
| Sunda (su) | 61.555 | 42,8 juta | Kandidat utama, 9% artikel berpola desa |
| Minang (min) | 227.143 | 101,2 juta | 24% artikel hasil bot berpola sama ("adolah langau dari famili ..."), perlu disaring dulu |
| Bali (ban) | 20.986 | 15,4 juta | Kecil |
| Banjar (bjn) | 10.519 | 5,8 juta | Kecil, 22% hasil bot |
| Aceh (ace) | 13.003 | 3,7 juta | Terlalu kecil |

Makalah memakai 400 juta karakter per bahasa. Korpus bahasa daerah jauh lebih
kecil, jadi Fase D memakai langkah lebih sedikit agar tidak berulang terlalu
banyak epoch. Contohnya 5.000 langkah = 82 juta karakter, sekitar 1,2 epoch untuk
Jawa dan 1,9 epoch untuk Sunda. Perkiraan biaya di A100 per bahasa untuk empat
varian inti: sekitar 12 sampai 15 compute unit (sekitar 2 jam).

### Status persiapan Fase D

Sudah dibereskan (lihat [panduan Fase D](fase-d-panduan.md)):

- **Alfabet per bahasa.** Cleaner kini mempertahankan huruf khas yang dipilih dari
  frekuensi korpus: Jawa `é`, `è`, Sunda `é`. Huruf tambahan diletakkan setelah baris
  baru, sehingga id karakter bahasa Indonesia tidak berubah. Ukuran kosakata model
  mengikuti `alphabet.txt` di folder data.
- **Pembagian latih, validasi, dan uji per artikel** dengan seed tetap, karena
  Wikipedia tidak punya pembagian resmi.
- **Minang dan Banjar tidak dipakai dulu** karena banyak artikel bot. Penyaringannya
  belum dibuat.
