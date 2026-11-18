# Ringkasan makalah: Efficient Transformers with Dynamic Token Pooling

Nawrot, Chorowski, Łańcucki, Ponti. ACL 2023. arXiv:2211.09761.
Kode resmi: https://github.com/PiotrNawrot/dynamic-pooling (dibaca pada commit `1e6f360`).

Dokumen ini ditulis sebagai catatan belajar. Setiap klaim angka dirujuk ke tabel
atau bagian makalah. Hal yang berasal dari membaca kode, bukan dari makalah,
ditandai **[kode]**.

## 1. Masalah yang ingin diselesaikan

Model bahasa level karakter tidak butuh tokenizer, tetapi urutannya panjang.
Kalimat 150 karakter menjadi 150 posisi, bukan 35 token. Biaya self-attention
tumbuh kuadratik terhadap panjang urutan, jadi model karakter mahal.

Hourglass Transformer (Nawrot et al., 2022) sudah menawarkan solusi: lapisan
tengah bekerja pada urutan yang dipendekkan dengan menggabungkan setiap *k*
karakter berurutan menjadi satu vektor. Kelemahannya, *k* tetap. Kata dan
morfem panjangnya bervariasi, jadi potongan tetap sering memotong di tengah
satuan bermakna.

Ide makalah ini: biarkan model **memutuskan sendiri di mana batas segmen**,
secara autoregresif, lalu lakukan pooling per segmen yang panjangnya bervariasi.
Inilah yang disebut *latent tokenization*: tokenisasi menjadi variabel laten
yang dipelajari bersama model, bukan langkah praproses yang dibekukan.

## 2. Arsitektur dalam bahasa sederhana

Bayangkan jam pasir dengan tiga bagian.

```
karakter x_1..x_l
   │
   ▼
[Blok 1: 2 lapisan Transformer, panjang penuh l]  ──────────────┐ (jalur residual)
   │ h_1..h_l                                                    │
   ▼                                                             │
[Boundary predictor: MLP 2 lapis → p(b_t = 1)]                   │
   │ b_1..b_l ∈ {0,1}                                            │
   ▼                                                             │
[Pooling: rata-rata h dalam setiap segmen, + 1 "null group"]     │
   │ s_0..s_k   (k = jumlah batas, jauh lebih kecil dari l)      │
   ▼                                                             │
[Blok 2: 8 lapisan Transformer, panjang pendek k+1]              │
   │ s'_0..s'_k                                                  │
   ▼                                                             │
[Upsampling: setiap karakter mengambil s' dari segmen            │
 yang SUDAH SELESAI sebelum dirinya]                              │
   │ u_1..u_l                                                    │
   ▼                                                             │
 u_t + h_t  ◄────────────────────────────────────────────────────┘
   │
   ▼
[Blok 3: 2 lapisan Transformer, panjang penuh l] → prediksi karakter berikutnya
```

Konfigurasi makalah: `[2, (8,), 2]`, d_model 512, FFN 2048, 8 head, post-norm,
GELU, atensi relatif gaya Transformer-XL, sekitar 41M parameter. Boundary
predictor menambah sekitar 1M parameter (Bagian 4.2).

Tiga detail yang mudah terlewat:

1. **Arti b_t = 1.** Batas diletakkan *setelah* x_t. Karakter x_t adalah anggota
   terakhir segmennya.
2. **Null group.** Di depan urutan pendek ditambahkan satu vektor yang dipelajari
   (s_0). Karakter di segmen pertama belum punya segmen selesai untuk dilihat,
   jadi mereka mengambil s_0.
3. **Menjaga sifat autoregresif saat upsampling.** Vektor segmen s'_m merangkum
   seluruh isi segmen m, termasuk karakter di masa depan relatif terhadap
   karakter awal segmen itu. Maka karakter x_t hanya boleh menerima s'_m dengan
   m = jumlah batas sampai t (Bagian 3.2). Dalam praktiknya, setiap karakter
   menerima ringkasan segmen sebelumnya, kecuali karakter penutup segmen yang
   menerima ringkasan segmennya sendiri. **[kode]** `shortening.py` mewujudkan
   ini dengan matriks B x L x S yang dinormalisasi per kolom (downsample) atau
   per baris (upsample), lalu `einsum`.

Pooling memakai rata-rata, bukan mengambil karakter terakhir. Tabel 2 menunjukkan
rata-rata selalu lebih baik (misalnya whitespace 1,133 vs 1,144 BPC di text8).

## 3. Empat varian boundary predictor

Semua varian dibandingkan dengan dua baseline: **vanilla** (12 lapisan tanpa
pemendekan) dan **fixed pooling** (Hourglass dengan *k* tetap 2, 3, 4).

### 3.1 Gumbel-Sigmoid (end-to-end)

- **Apa:** MLP menghasilkan probabilitas batas p_t. Saat pelatihan diambil sampel
  dari distribusi Bernoulli yang "dilunakkan" (relaxed Bernoulli, temperatur
  τ = 0,5), lalu dibulatkan ke 0 atau 1 dengan ambang 0,5. Gradien melewati
  pembulatan dengan trik *straight-through*: maju memakai nilai keras, mundur
  memakai gradien nilai lunak.
- **Kenapa:** batas segmen bersifat diskret, jadi tidak bisa diturunkan langsung.
  Reparametrisasi membuat sinyal dari loss bahasa (perplexity) bisa mengalir ke
  MLP. Model belajar segmentasi yang paling membantu prediksi.
- **Masalah:** tanpa rem, model bisa memilih batas di setiap posisi (tidak ada
  pemendekan) karena itu paling mudah. Remnya adalah **prior Binomial**: jumlah
  batas k dalam urutan sepanjang l didorong mengikuti Binomial(l, α). Loss-nya
  −log Binomial(k; l, α) / l. Nilai α mengatur pemendekan yang diharapkan
  (shortening factor sekitar 1/α). Makalah memakai α = 0,2 untuk Inggris,
  Vietnam, Ibrani dan 0,37 untuk Finlandia.
- **[kode]** Prior dihitung dari batas keras (setelah straight-through), dan
  **sampling tetap aktif saat evaluasi** karena `BoundaryPredictor.forward` tidak
  memeriksa `self.training`. Makalah (Bagian 3.1) menyebut batas dibulatkan secara
  deterministik saat evaluasi. Di Fase B kita laporkan keduanya.

### 3.2 Supervisi Unigram

- **Apa:** latih tokenizer SentencePiece Unigram pada data latih (teks dipecah di
  spasi dulu agar subword tidak melintasi kata). Hasil segmentasi data latih
  dijadikan label 0/1, dan MLP dilatih dengan binary cross-entropy (BCE) untuk
  menirunya.
- **Kenapa tidak memakai tokenizer langsung:** tokenizer melihat seluruh kata,
  sedangkan model harus memutuskan batas karakter demi karakter. Contoh makalah:
  awalan `civil aviatio` disegmentasi berbeda sebelum dan sesudah huruf `n`
  terlihat. MLP yang dilatih menirukan Unigram hanya melihat masa lalu, jadi
  tetap autoregresif.
- **Kenop:** ukuran kosakata. Makalah memakai 10.000 untuk Inggris dan Vietnam,
  200 untuk Finlandia dan Ibrani.

### 3.3 Supervisi entropy spikes

- **Apa:** hitung entropi distribusi prediksi model sendiri untuk karakter
  berikutnya, H_t. Tandai t sebagai batas jika H_t lebih besar daripada semua
  H dalam jendela kiri sepanjang k (makalah memilih k = 2 dari 1 sampai 4).
  Label ini dipakai untuk melatih MLP dengan BCE.
- **Kenapa:** ketidakpastian model melonjak di awal satuan baru. Setelah spasi,
  kata berikutnya sulit ditebak. Setelah `great`, sufiks `-est` atau `-ly` belum
  pasti. Metode ini tidak butuh spasi maupun tokenizer eksternal, sehingga cocok
  untuk ucapan atau bahasa tanpa spasi.
- **[kode]** Entropi diambil dari logit akhir model, dan label dibandingkan
  tanpa gradien. Jadi model mengawasi dirinya sendiri (*self-supervised*).

### 3.4 Whitespace (berbasis linguistik)

- **Apa:** batas diletakkan tepat setelah karakter spasi.
- **Kenapa tidak butuh predictor:** saat menghasilkan teks, begitu model
  memprediksi spasi, ia otomatis tahu segmen harus ditutup. Ini hanya bisa
  bekerja karena batas diletakkan *setelah* spasi, bukan sebelumnya.
- **Kelemahan:** pemendekan tidak bisa diatur. Finlandia (aglutinatif) memberi
  SF 7,9x dan BPC justru lebih buruk dari vanilla (0,955 vs 0,945, Tabel 1).
  Relevan untuk bahasa Indonesia dan Batak Toba yang kaya imbuhan.

## 4. Hasil utama (Tabel 1, test BPC dan shortening factor)

| Metode | text8 | wiki40b fi | wiki40b he | wiki40b vi |
|---|---:|---:|---:|---:|
| Vanilla | 1,143 (1,0x) | 0,945 (1,0x) | 1,274 (1,0x) | 1,065 (1,0x) |
| Fixed SF=2 | 1,149 (2,0x) | 0,946 (2,0x) | 1,279 (2,0x) | 1,060 (2,0x) |
| Gumbel | 1,136 (4,6x) | 0,941 (2,6x) | 1,281 (4,7x) | 1,061 (4,3x) |
| Entropy | 1,138 (4,1x) | 0,949 (4,1x) | 1,276 (3,6x) | 1,072 (4,2x) |
| Unigram | 1,134 (5,0x) | 0,937 (2,1x) | 1,270 (1,9x) | 1,058 (4,0x) |
| Whitespace | 1,133 (5,7x) | 0,955 (7,9x) | 1,284 (3,8x) | 1,057 (4,4x) |

Pesan utamanya: pooling dinamis memberi BPC yang sama atau lebih baik dengan
urutan tengah 4 sampai 5 kali lebih pendek. Pada SF = 4 pelatihan 2,5x lebih cepat
dan memori turun 50 sampai 60% (Bagian 5, Gambar 5). Metode terbaik berbeda per
bahasa. Selisih BPC antarmetode kecil (orde 0,005), jadi butuh beberapa seed dan
uji statistik. Makalah memakai 3 seed dan paired t-test.

## 5. Pengaturan pelatihan (Lampiran B)

- 200.000 langkah, batch 8, panjang konteks 2048 karakter.
- Adam (β1 0,9, β2 0,999, ε 1e-8), lr 2,5e-4, warmup linear 4.000 langkah, lalu
  cosine. Gradient clipping 0,25. Dropout 0,1.
- Setiap epoch, aliran teks digeser siklis, dipotong per 2048, lalu diacak.
- Evaluasi: jendela 2048 dengan langkah 512, BPC dihitung hanya pada 512 karakter
  terakhir setiap jendela agar setiap karakter punya konteks panjang.
- Perangkat: 2x RTX 3080, 12 sampai 30 jam per run.
- Praproses ala text8: huruf kecil, hanya huruf dalam aksara bahasa itu plus
  spasi, angka dieja per digit dalam bahasa target. wiki40b dan CC-100 dibatasi
  400M karakter latih dan 2M karakter validasi.
- **[kode]** Cleaner resmi hanya punya alfabet dan ejaan angka untuk en, fi, vi,
  tr, he. Untuk bahasa Indonesia kita tulis aturan sendiri.

## 6. Status lisensi kode resmi

- Repo tidak punya file LICENSE dan README tidak menyebut lisensi.
- File turunan NVIDIA Transformer-XL (`hourglass.py`, `data_utils.py`,
  `train.py`, `utils/`) membawa header Apache-2.0 milik NVIDIA.
- Lampiran A.4 makalah menyatakan kode dirilis di bawah Apache-2.0.
- File karya penulis sendiri (`shortening.py`, `boundary_creator.py`,
  `cleaners/`) tidak berheader.

Keputusan proyek ini: **tidak menyalin kode resmi**. Semua komponen ditulis ulang
dari makalah, dengan kode resmi sebagai rujukan untuk memeriksa detail. Alasannya
dua. Status lisensi file tanpa header ambigu, dan menulis ulang adalah cara
belajar yang lebih baik. Repo ini memakai Apache-2.0 sehingga tetap kompatibel
bila kelak ada bagian kode resmi yang perlu diadaptasi dengan atribusi.
