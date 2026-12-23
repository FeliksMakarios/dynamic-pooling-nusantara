# Ringkasan Fase C: di mana batas segmen yang dipelajari jatuh?

Status: **selesai** untuk bahasa Indonesia dan uji zero-shot. Metode dijelaskan di
[`docs/05-fase-c-analisis-batas.md`](../../docs/05-fase-c-analisis-batas.md). Tabel lengkap
dibuat oleh `python scripts/analyze_fase_c.py` di [`tabel-fase-c.md`](tabel-fase-c.md).

## 1. Data

| | |
|---|---|
| Teks | 300.000 karakter pertama wiki40b-id validasi: 43.182 kata, 99,6% berhasil disegmentasi |
| Acuan imbuhan | Sastrawi, 13.733 batas imbuhan. Divalidasi manual: 115 dari 120 benar, kesalahan 4,2% ([`validasi-imbuhan.md`](validasi-imbuhan.md)) |
| Model | Entropy, Gumbel, predictor Unigram, masing-masing 3 seed dari Fase B |
| Zero-shot | 200 kalimat paralel NusaX-MT untuk 11 bahasa, model seed 1 |
| Reproduktibilitas | Analisis dijalankan dua kali di runtime CPU terpisah. Semua CSV dan contoh identik byte per byte |

Pembanding acak: 6,8% posisi di dalam kata adalah batas imbuhan. Model yang menaruh batas
dalam kata secara acak akan mengenai imbuhan 6,8% dari waktu itu, yaitu **lift 1**.

## 2. Hasil utama

| Segmentasi | SF | % batas di spasi | % batas di imbuhan | Recall imbuhan | Lift imbuhan | BPC uji (Fase B) |
|---|---:|---:|---:|---:|---:|---:|
| Tokenizer Unigram (acuan) | 5,04 | 72,6 | 4,0 | 0,17 | 2,1 | |
| **Entropy** (3 seed) | 3,99 | 56,7 | **8,3** | **0,45** | **7,1 ± 0,05** | 1,1705 |
| Gumbel seed 1 | 4,94 | 71,1 | 5,2 | 0,23 | 2,9 | 1,1671 |
| Gumbel seed 2 | 5,04 | 72,6 | 4,1 | 0,18 | 2,4 | 1,1713 |
| Gumbel seed 3 | 5,01 | 72,2 | 1,7 | 0,07 | 1,0 | 1,1653 |
| Predictor Unigram (3 seed) | 6,10 | 87,7 | 0,8 | 0,03 | 1,1 ± 0,02 | 1,1672 |

Semua model menandai ujung hampir setiap kata (recall kata 0,99 sampai 1,00). Perbedaannya
ada di batas **di dalam** kata.

![Recall per imbuhan](figures/recall-per-imbuhan.png)

## 3. Temuan

1. **Batas entropy paling mirip morfologi.** Batas di dalam kata jatuh di batas imbuhan
   7,1 kali lebih sering dari acak, hampir sama di ketiga seed. Awalan `ter-`, `per-`, dan
   `ber-` tertangkap 92 sampai 100%, `di-` 70%, `meN-` 46%, `-nya` 63%. Penjelasannya
   sederhana: setelah `ter` atau `di`, banyak kata dasar bisa menyusul, sehingga
   ketidakpastian model naik tepat di batas morfem. Ini gagasan lama *successor variety*
   (Harris, 1955), yang di sini muncul sendiri dari model bahasa level karakter. `ke-`
   (8%) dan `se-` (6%) jarang tertangkap. Dugaan saya, kata seperti `sebagai`, `sebuah`,
   dan `kepada` sangat sering muncul, sehingga kelanjutannya mudah ditebak.

2. **Gumbel menemukan aturan huruf yang berbeda di setiap seed, bukan morfologi.** Pada
   seluruh teks, 65% batas dalam kata Gumbel seed 1 jatuh setelah huruf `s` (12,8 kali
   lebih sering dari sebaran huruf di dalam kata), dan 77% batas seed 3 jatuh setelah
   huruf `t` (14,6 kali). Contohnya `s|eribu`, `mas|ing`, `bis|nis` untuk seed 1 dan
   `sat|u`, `mat|ahari`, `t|erbentuk` untuk seed 3. Seed 2 lebih campuran: `r` 28%,
   `t` 20%, `s` 19%. Prior Binomial meminta sekitar 20% posisi menjadi batas, sedangkan
   spasi hanya menyumbang sekitar 14%. Sisanya diisi batas "murah" yang bisa diputuskan
   dari huruf saat ini saja. Batas imbuhan yang tertangkap hanyalah efek samping. Seed 1
   dan 2 juga sering memotong setelah `r` (24 dan 28%), jadi `ber-`, `ter-`, dan `per-`
   tertangkap hampir sempurna, tetapi `di-`, `ke-`, dan `se-` sama sekali tidak (0%).
   Seed 3 memotong setelah `t`, sehingga lift-nya turun ke 1,0, sama dengan acak.
   Sebagai pembanding, batas entropy juga paling sering jatuh setelah `r` (25%) dan `n`
   (19%). Bedanya, `r` dijelaskan oleh morfologi karena `ber-`, `ter-`, dan `per-`
   berakhir dengan `r`, dan `n` sebagian oleh bentuk `men-` dan `pen-`. Rinciannya di bagian 4
   [`tabel-fase-c.md`](tabel-fase-c.md).

   **Kapan aturan ini terbentuk?** Log pelatihan menunjukkan SF Gumbel sudah 4,99 dan
   presisi spasinya 0,70 di langkah 500, lalu nyaris tidak berubah sampai langkah 15.000.
   Saat itu laju belajar masih dalam pemanasan dan BPC model masih sekitar 2,6. Jadi
   statistik batas Gumbel sudah stabil sebelum model mengenal bahasanya, dan setelah itu
   loss prior sudah nol (0,002) sehingga tidak ada tekanan untuk mengubah batas. Aturan
   huruf di atas hanya diukur pada model akhir. Bahwa aturan itu sudah ada di langkah 500
   adalah kesimpulan dari statistik tersebut, bukan hasil pengukuran langsung. Sebaliknya, SF
   entropy terus turun dari 5,0 ke 4,1 seiring model belajar, sehingga batasnya ikut
   berkembang bersama pengetahuan model. Ini penjelasan yang masuk akal mengapa batas
   entropy morfologis dan batas Gumbel tidak. Rincian di
   [`../kurva-latih/ringkasan-kurva-latih.md`](../kurva-latih/ringkasan-kurva-latih.md).

3. **Predictor Unigram runtuh ke segmentasi spasi.** 88% batasnya di spasi, dan batas
   dalam katanya tidak lebih dekat ke imbuhan daripada acak (lift 1,1). Batas dalam
   katanya hampir hanya muncul di nama dan kata asing (`gulfstre|am`, `aero|s|pa|ce`,
   `konsol|ida|si`), meniru cara tokenizer memecah kata langka. Ini menjawab temuan 6
   Fase B: batas Unigram yang terlewat adalah pemecahan di dalam kata umum, yang memang
   tidak bisa ditebak dari konteks kiri. Tokenizer Unigram sendiri juga lemah secara
   morfologis (lift 2,1). Ia hanya bagus untuk klitik `-nya` (61%).

4. **Keselarasan dengan morfologi tidak membuat model bahasa lebih baik.** Entropy paling
   morfologis tetapi BPC-nya terburuk di antara varian dinamis. Di antara ketiga seed
   Gumbel, seed 3 yang lift-nya 1,0 justru punya BPC terbaik (1,1653), dan seed 2 yang
   lift-nya 2,4 punya BPC terburuk (1,1713). Ini hanya tiga titik, jadi belum bisa disebut
   hubungan. Namun cukup untuk mengatakan bahwa pada skala ini kualitas model tidak
   bergantung pada di mana batas dalam kata jatuh, selama batas kata terjaga dan SF-nya
   sama. Ada juga nuansa terhadap Fase B: BPC Gumbel stabil antarseed, tetapi
   **segmentasinya tidak**.

5. **Zero-shot: predictor Unigram mewarisi premi tokenizer, Gumbel dan entropy tidak.**

   ![Zero-shot](figures/zero-shot-segmen.png)

   Pada kalimat paralel, model bahasa Indonesia dengan predictor Unigram memecah bahasa
   daerah 8 sampai 30% lebih banyak dari bahasa Indonesia. Urutan bahasanya hampir sama
   persis dengan premi tokenizer Gemma 3/4 dari Fase A (Spearman ρ = 0,97, p < 0,001,
   9 bahasa daerah). Bugis, Madura, dan Aceh paling mahal, Banjar paling murah.
   Hubungan ini bertahan setelah panjang teks dikendalikan, yaitu segmen per karakter
   dibanding *excess premium* Fase A: ρ = 0,78 (p = 0,013) untuk Gemma 3/4, 0,72 untuk
   XLM-R, dan 0,73 untuk Llama 3. Untuk Gumbel dan entropy korelasinya nol (|ρ| ≤ 0,18).
   Korelasi entropy dengan XLM-R pada jumlah segmen mentah (ρ = 0,82) ternyata hanya
   efek panjang kalimat, karena hilang setelah dikendalikan. Gumbel
   memberi jumlah segmen yang hampir sama untuk semua bahasa (0,92 sampai 0,97, tanpa
   korelasi dengan premi), karena aturan hurufnya berlaku untuk teks Latin apa pun.
   Entropy justru memberi segmen 9 sampai 15% **lebih sedikit**. Pada bahasa yang asing,
   ketidakpastian model tinggi di mana-mana, sehingga jarang ada lonjakan. Jadi entropy
   gagal ke arah sebaliknya dari tokenizer: memecah terlalu sedikit, bukan terlalu banyak.
   Bahasa Inggris paling ekstrem untuk predictor Unigram (1,68).

## 4. Arti untuk *latent tokenization*

- Pengawasan dari tokenizer (Unigram) membawa bias tokenizer, termasuk premi untuk
  bahasa daerah, ke dalam model yang tidak lagi memakai tokenizer.
- Segmentasi yang dipelajari ujung ke ujung (Gumbel) menyamai Unigram dalam BPC, tetapi
  batasnya ditentukan seed dan tidak bermakna linguistik. Kalau segmentasi laten
  diharapkan dapat ditafsirkan atau dipindahkan antarbahasa, dibutuhkan bias induktif
  tambahan, bukan hanya prior tentang berapa banyak batas.
- Sinyal ketidakpastian model sendiri (entropy) menghasilkan satuan yang paling mirip
  morfem tanpa anotasi apa pun, tetapi hanya untuk bahasa yang sudah dikenal model.
  Fase D menguji apakah model yang dilatih langsung di bahasa Jawa dan Sunda menemukan
  hal yang sama.

## 5. Batasan

- Acuan imbuhan otomatis dengan kesalahan 4,2%, semuanya berupa imbuhan palsu. Sastrawi
  tidak menangani reduplikasi, kata majemuk, dan sisipan.
- Satu potongan teks 300.000 karakter. Kategori `% akhir kata` (batas di huruf terakhir)
  dipisah dari `% spasi` karena keduanya sama-sama batas kata dengan cara berbeda.
- Zero-shot hanya memakai seed 1. Untuk Gumbel, perilakunya kemungkinan berbeda per seed
  (lihat temuan 2).
- Hubungan morfologi dan BPC (temuan 4) hanya berdasarkan 3 seed Gumbel.

## Rujukan

- Harris, Z. S. (1955). From phoneme to morpheme. *Language*, 31(2), 190–222.
- Nawrot, P., Chorowski, J., Łańcucki, A., & Ponti, E. M. (2023). Efficient Transformers
  with Dynamic Token Pooling. *ACL 2023*.
