# Kerangka naskah TMLR

**Judul:** *Dynamic Token Pooling Revisited: Reproducibility, Boundary Analysis, and Data Regimes in Indonesian, Javanese, and Sundanese*

**Sasaran:** Transactions on Machine Learning Research (TMLR), jalur biasa, dengan harapan
mendapat sertifikasi **Reproducibility**.

Berkas ini adalah peta naskah. Setiap bagian berisi:
- apa tujuan bagian itu, dalam bahasa sederhana,
- poin yang harus masuk, beserta angka dan sumbernya di repo,
- contoh kalimat bahasa Inggris dalam gaya yang akan dipakai.

Naskahnya sendiri ditulis dalam bahasa Inggris dengan templat LaTeX TMLR di
[`tmlr/`](tmlr/). Di sana sudah ada subbab, sub-subbab, dan panduan apa yang harus ditulis
di setiap bagian (lihat [`tmlr/README.md`](tmlr/README.md)).

---

## 0. Aturan TMLR yang memengaruhi penulisan

| Aturan | Artinya untuk kita |
|---|---|
| Templat LaTeX TMLR wajib dan tidak boleh diubah | Pakai berkas gaya resmi dari Author Guide TMLR atau templat Overleaf "TMLR Journal Submission". Naskah yang mengubah format atau tidak anonim bisa langsung ditolak tanpa review |
| Studi replikasi diterima secara resmi (FAQ: *Are replications of previous research welcome? Yes.*) | Tidak perlu membela jenis makalahnya. Fokus pada kebenaran klaim dan nilai tambah |
| Kriteria penerimaan: kebenaran teknis klaim, bukan penilaian editorial yang subjektif, dan menarik bagi sebagian pembaca TMLR | Setiap klaim di naskah harus menunjuk ke tabel, gambar, atau uji statistik |
| Review double blind. Hanya action editor dan editor-in-chief yang melihat nama penulis | Nama, afiliasi, ucapan terima kasih, dan tautan GitHub dihapus saat submit. Kode diberikan lewat berkas zip tambahan (supplementary) yang sudah dianonimkan, atau lewat repo anonim (misalnya anonymous.4open.science). Tautan Colab dan Drive juga harus anonim |
| Tidak ada batas halaman. Reviewer diberi 2 minggu untuk naskah utama sampai 12 halaman (sebelum rujukan), dan 4 minggu bila lebih | Targetkan **naskah utama paling banyak 12 halaman** |
| Lampiran boleh masuk PDF utama, sehingga tautan di dalam PDF tetap berfungsi. Reviewer tidak wajib membaca lampiran | Tabel lengkap dan rincian masuk lampiran di PDF yang sama. Semua yang dibutuhkan untuk menilai klaim utama harus ada di naskah utama |
| LLM boleh dipakai, tetapi **wajib disebut dalam catatan kaki di halaman pertama**. Gagasan, klaim, dan hasil diharapkan berasal dari manusia, dan penulis menanggung semua akibatnya | Lihat bagian 13 |
| Semua naskah yang dikirim, termasuk yang ditolak, tampil publik di OpenReview tanpa batas waktu (kecuali yang ditolak tanpa review). Pengguna OpenReview yang tidak anonim bisa berkomentar selama review | Kirim hanya bila naskah sudah benar-benar siap, karena penolakan juga terlihat publik. Ini alasan kuat menjalankan eksperimen tambahan (bagian 14) sebelum submit |
| Preprint di arXiv boleh, asalkan belum terbit di prosiding venue lain. Templat TMLR boleh dipakai di arXiv dengan opsi `preprint` | arXiv bisa dipakai sebelum atau saat submit. FAQ TMLR juga menyarankannya agar Google Scholar mengindeks makalah dengan benar |
| Versi camera-ready bersifat final dan pada umumnya tidak bisa diubah | Periksa ulang semua angka sebelum camera-ready. Kode bisa dilampirkan resmi pada versi camera-ready |

---

## 1. Judul dan abstrak

**Tujuan:** dalam sekitar 200 kata, pembaca tahu apa yang direproduksi, apakah berhasil,
dan apa nilai tambahnya.

**Draf abstrak (gaya yang disarankan):**

> Dynamic Token Pooling (DTP) makes character-level Transformers faster by merging
> characters into variable-length segments in the middle of the network. The original
> study reports that this makes models both faster and better than a vanilla Transformer
> and than pooling with a fixed segment length. We reproduce DTP for Indonesian, a
> language the original study did not cover, with about 34 hours of training on Colab
> GPUs (mostly one A100). The main claims hold. On wiki40b-id, all four dynamic variants
> beat the vanilla model by 0.009 to 0.012 bits per character (BPC) while running about
> twice as fast, and they beat fixed pooling at the same shortening factor by 0.025 to
> 0.028 BPC. We then go beyond the original study in three ways. First, we check where
> learned boundaries fall. Boundaries placed by the model's own entropy land on
> Indonesian affix boundaries seven times more often than chance, while end-to-end
> Gumbel boundaries follow simple letter rules that change with the random seed.
> Second, in a zero-shot test on nine regional languages, a predictor trained to imitate
> a tokenizer inherits that tokenizer's extra cost for regional languages, while learned
> boundaries do not. Third, we train separate models for Javanese and Sundanese. Under a
> short schedule, dynamic pooling no longer beats the vanilla model, and its deficit
> grows as the corpus is repeated more often. We release code, logs, and one notebook
> that reruns every experiment.

Catatan:
- Angka "about 34 hours" berasal dari 33 j 38 m waktu latih murni
  ([`../results/durasi/ringkasan-durasi.md`](../results/durasi/ringkasan-durasi.md)).
- Kalimat terakhir Fase D diperbarui setelah uji potongan data (bagian 14), karena hasilnya
  menentukan apakah kita boleh menyebut "corpus size" sebagai penyebab.

---

## 2. Introduction (sekitar 1 halaman)

**Tujuan:** menjelaskan mengapa topik ini penting, apa yang kita lakukan, dan apa
kontribusinya.

Alur paragraf:
1. **Masalah.** Model level karakter atau byte tidak butuh tokenizer, tetapi urutannya
   panjang dan mahal. Tokenizer sendiri tidak adil antarbahasa: bahasa daerah Indonesia
   membayar 1,2 sampai 1,7 kali lebih banyak token daripada bahasa Indonesia untuk isi
   yang sama pada tokenizer modern berkosakata besar (Fase A).
2. **DTP sebagai jalan tengah.** Model belajar sendiri di mana memotong segmen. Makalah
   asli menguji bahasa Inggris, Finlandia, Ibrani, dan Vietnam.
3. **Celah.** Belum ada bukti untuk bahasa aglutinatif dengan imbuhan yang produktif
   seperti bahasa Indonesia, apalagi untuk bahasa daerah berdaya rendah. Belum jelas juga
   apakah batas yang dipelajari bermakna secara linguistik.
4. **Yang kita lakukan.** Reproduksi dengan anggaran satu GPU, lalu tiga analisis
   tambahan.
5. **Daftar kontribusi** (poin bernomor, 4 butir):
   - reproduksi independen dengan kode yang ditulis ulang dari makalah,
   - analisis letak batas terhadap batas kata dan imbuhan, dengan acuan yang divalidasi
     penutur asli,
   - uji zero-shot yang menghubungkan segmentasi dengan bias tokenizer,
   - model per bahasa untuk bahasa Jawa dan Sunda yang menunjukkan ketergantungan pada
     rezim data.

**Contoh kalimat:**

> Tokenizers are not neutral. For the same sentence, a modern tokenizer such as Gemma 3
> needs about 1.4 times more tokens for Batak Toba or Madurese than for Indonesian.

---

## 3. Background: Dynamic Token Pooling (sekitar 1 halaman)

**Tujuan:** pembaca yang belum membaca makalah asli tetap bisa mengikuti.

Poin:
- Hourglass Transformer `[2, (8,), 2]`: 2 lapisan pada resolusi karakter, 8 lapisan pada
  urutan yang dipendekkan, 2 lapisan lagi setelah diperpanjang kembali.
- Shortening factor (SF): panjang urutan asli dibagi panjang urutan yang dipendekkan.
- Enam cara menentukan batas, dalam satu tabel kecil: vanilla, fixed, whitespace,
  Unigram, entropy, Gumbel. Ambil dari tabel di
  [`../results/fase_b/ringkasan-fase-b.md`](../results/fase_b/ringkasan-fase-b.md) bagian 1.
- **Gambar 1 (baru):** diagram hourglass dengan contoh kalimat bahasa Indonesia yang
  dipotong menurut tiap varian. Contoh: `dikembalikan` dipotong oleh whitespace, Unigram,
  entropy, dan Gumbel. Contoh nyata ada di [`../results/fase_c/contoh.md`](../results/fase_c/contoh.md).

**Contoh kalimat:**

> The shortening factor (SF) tells us how much shorter the middle sequence is. An SF of
> 5 means that, on average, five characters are merged into one vector.

---

## 4. Scope of reproducibility (sekitar setengah halaman)

**Tujuan:** menyebut dengan tegas klaim makalah asli yang kita uji. Bagian ini lazim di
makalah reproduksi dan sangat membantu reviewer.

| Klaim makalah asli | Bentuk uji kita |
|---|---|
| C1. Pooling dinamis memberi BPC lebih baik dari vanilla | 4 varian dinamis vs vanilla, 3 seed, uji-t berpasangan |
| C2. Pooling dinamis lebih baik dari pooling tetap pada SF sebanding | vs fixed SF 5 (SF sama dengan Gumbel) dan fixed SF 2 |
| C3. Pooling dinamis jauh lebih cepat dan hemat memori (sekitar 2,5x, memori turun 50 sampai 60% pada SF di atas 4) | ms per langkah dan memori puncak di A100 |
| C4. Unigram dan whitespace termasuk yang terbaik, Gumbel bersaing tetapi kurang stabil | Peringkat BPC dan simpangan baku antarseed |

**Contoh kalimat:**

> We test four claims from the original paper. We state each claim in our own words and
> list the experiment that tests it.

---

## 5. Methodology (sekitar 2 halaman)

### 5.1 Implementation
- Kode ditulis ulang dari makalah. Kode resmi tidak punya berkas LICENSE, jadi hanya
  dibaca sebagai rujukan, tidak disalin ([`../docs/03-lisensi-data-dan-kode.md`](../docs/03-lisensi-data-dan-kode.md)).
- Satu perbedaan sengaja: BCE predictor dihitung pada logit, sesuai deskripsi makalah,
  bukan sigmoid dua kali seperti di kode resmi.
- 43 uji unit, termasuk uji kebocoran autoregresif.

### 5.2 Data
Satu tabel: text8, wiki40b-id (295 juta karakter latih), Wikipedia jv (62,6 juta) dan
su (38,7 juta), NusaX-MT (1.000 kalimat paralel, 12 bahasa). Kolom lisensi diambil dari
docs/03.

### 5.3 Training setup and deviations
Tabel "Paper vs ours" dari ringkasan Fase B bagian 2: langkah latih (200.000 vs 15.000),
presisi (fp16 vs bf16), batch dan grad_accum, dan lain-lain. Jelaskan alasan tiap
perbedaan dengan satu kalimat.

### 5.4 Evaluation
- BPC dengan jendela geser 2048, langkah 512.
- 3 seed untuk wiki40b-id, uji-t berpasangan. Sebutkan terus terang bahwa 3 seed hanya
  memberi 2 derajat kebebasan, sama dengan desain makalah asli.

### 5.5 Compute budget
Tabel ringkas dari [`../results/durasi/ringkasan-durasi.md`](../results/durasi/ringkasan-durasi.md):
42 run, 40 di A100-SXM4-40GB, 2 di L4, waktu latih murni 33 j 38 m, sekitar 207 unit
Colab. Ini menunjukkan studi ini bisa diulang dengan anggaran kecil, dan reviewer
reproduksi menghargai informasi ini.

**Contoh kalimat:**

> We wrote the code from the paper's description. The official repository has no license
> file, so we used it only to check details, not as a source to copy from.

---

## 6. Reproduction results (sekitar 2 halaman)

**Tujuan:** menjawab C1 sampai C4 satu per satu.

- **Tabel 1:** tabel utama wiki40b-id (7 varian, BPC uji, SF, ms per langkah, memori,
  selisih vs vanilla, vs fixed SF 2, vs fixed SF 5). Sumber:
  [`../results/fase_b/tabel-wiki40b-id.md`](../results/fase_b/tabel-wiki40b-id.md).
- **Gambar 2:** kualitas vs efisiensi
  ([`../results/fase_b/figures/kualitas-vs-efisiensi.png`](../results/fase_b/figures/kualitas-vs-efisiensi.png)).
- **Tabel 2: ringkasan putusan per klaim.**

| Klaim | Putusan | Bukti singkat |
|---|---|---|
| C1 | Terreproduksi | Keempat varian dinamis unggul 0,009 sampai 0,012 BPC atas vanilla (p < 0,05) |
| C2 | Terreproduksi | Unggul 0,025 sampai 0,028 BPC atas fixed SF 5 (p ≤ 0,006). Fixed SF 5 bahkan kalah dari vanilla. Atas fixed SF 2, hanya Unigram yang unggul nyata |
| C3 | Sebagian | 2,1 sampai 2,3x lebih cepat (makalah sekitar 2,5x). Memori turun 39 sampai 45% (makalah 50 sampai 60%) |
| C4 | Sebagian | Unigram, whitespace, dan Gumbel setara. BPC Gumbel tidak lebih bervariasi dari whitespace dan vanilla. Tetapi segmentasi Gumbel berbeda di setiap seed (bagian 7.2) |

- Uji kewarasan text8 cukup satu paragraf, rinciannya di lampiran.
- Sebutkan bahwa angka absolut tidak sebanding dengan makalah (bahasa berbeda, pelatihan
  13 kali lebih pendek). Yang dibandingkan adalah pola.

**Contoh kalimat:**

> Blindly shortening the sequence hurts. Fixed pooling with SF 5 is worse than the
> vanilla model, while dynamic pooling at the same SF is better than it.

---

## 7. Beyond reproduction (sekitar 4 halaman)

Ini bagian nilai tambah. Setiap subbagian dibuka dengan satu pertanyaan sederhana.

### 7.1 When does dynamic pooling pull ahead? (dinamika latih)
- Di langkah 5.000, fixed SF 2 masih terbaik. Di langkah 10.000 varian dinamis menyusul.
  Di langkah 15.000 unggul 0,003 sampai 0,005 BPC.
- BPC masih turun saat laju belajar habis, jadi perbandingan diambil sebelum jenuh.
- **Gambar 3:** kurva latih ([`../results/kurva-latih/figures/kurva-latih.png`](../results/kurva-latih/figures/kurva-latih.png)).
- Sumber: [`../results/kurva-latih/ringkasan-kurva-latih.md`](../results/kurva-latih/ringkasan-kurva-latih.md).

### 7.2 Where do learned boundaries fall? (Fase C)
- Acuan imbuhan dari Sastrawi, divalidasi penutur asli: 115 dari 120 benar.
- Metrik utama **lift**: seberapa sering batas di dalam kata jatuh di batas imbuhan
  dibanding acak (peluang acak 6,8%).
- Entropy: lift 7,1, stabil di 3 seed. `ber-`, `ter-`, `per-` tertangkap 92 sampai 100%.
  Kaitkan dengan *successor variety* (Harris, 1955).
- Gumbel: aturan huruf yang berbeda per seed (65% setelah `s` di seed 1, 77% setelah `t`
  di seed 3). Lift 1,0 sampai 2,9. Statistik batasnya (SF dan presisi spasi) sudah stabil
  sejak langkah 500. Aturan hurufnya hanya diukur pada model akhir.
- Predictor Unigram: 88% batas di spasi, lift 1,1.
- Morfologi tidak memprediksi BPC (seed Gumbel dengan lift 1,0 justru BPC terbaik).
- **Tabel 3:** tabel hasil utama Fase C. **Gambar 4:** recall per imbuhan.
- Sumber: [`../results/fase_c/ringkasan-fase-c.md`](../results/fase_c/ringkasan-fase-c.md).

### 7.3 Do boundaries carry tokenizer bias? (zero-shot, Fase A dan C)
- Model bahasa Indonesia dijalankan pada kalimat paralel NusaX untuk bahasa daerah.
- Predictor Unigram memecah bahasa daerah 8 sampai 30% lebih banyak, dengan urutan yang
  mengikuti premi tokenizer Gemma 3/4 (ρ = 0,97). Bertahan setelah panjang teks
  dikendalikan (ρ = 0,78).
- Gumbel dan entropy tidak berkorelasi dengan premi (|ρ| ≤ 0,18). Entropy malah memecah
  terlalu sedikit.
- **Gambar 5:** zero-shot ([`../results/fase_c/figures/zero-shot-segmen.png`](../results/fase_c/figures/zero-shot-segmen.png)).

### 7.4 Does it work for Javanese and Sundanese? (Fase D)
- Desain: model terpisah, 5.000 langkah, ditambah run kontrol bahasa Indonesia dengan
  jadwal yang sama.
- Hasil: pada jadwal ini pooling dinamis tidak unggul atas vanilla, bahkan di bahasa
  Indonesia. Tetapi kerugiannya naik seiring jumlah epoch: Indonesia 0,28 epoch
  (+0,001), text8 0,91 (+0,009), Jawa 1,31 (+0,019), Sunda 2,12 (+0,038).
- Bukan overfitting model dinamis: vanilla juga lebih baik di data latih.
- Segmentasi konsisten di ketiga bahasa.
- **Gambar 6:** selisih terhadap vanilla vs epoch ([`../results/fase_d/figures/selisih-vs-vanilla.png`](../results/fase_d/figures/selisih-vs-vanilla.png)).
- Sumber: [`../results/fase_d/ringkasan-fase-d.md`](../results/fase_d/ringkasan-fase-d.md).
- **Penting:** bahasa dan ukuran korpus masih tercampur. Klaim di bagian ini harus
  berhati-hati sampai uji potongan data dijalankan (bagian 14).

**Contoh kalimat:**

> Entropy boundaries look the most like morphology. Inside words, they land on an affix
> boundary 7.1 times more often than random placement would.

> Gumbel boundaries do not. Different seeds end up with different letter rules, and their
> boundary statistics are already stable within the first 500 steps.

---

## 8. Discussion (sekitar 1 halaman)

Tiga pesan utama, masing-masing satu paragraf:
1. Klaim inti DTP berlaku untuk bahasa Indonesia, tetapi keunggulannya bergantung pada
   panjang latih dan jumlah data.
2. Kemiripan dengan morfologi dan kualitas model bahasa adalah dua hal yang berbeda.
3. Pengawasan dari tokenizer membawa bias tokenizer ke model yang tidak lagi memakai
   tokenizer.

### What was easy and what was hard
Bagian ini lazim di laporan reproduksi. Isinya:
- **Mudah:** makalah cukup rinci untuk menulis ulang arsitekturnya.
- **Sulit:**
  - bug gradien upsampling yang membuat SF Gumbel melonjak (keluaran maju sama, gradien
    berbeda),
  - format teks wiki40b di HuggingFace yang berupa literal bytes Python,
  - perbedaan BCE di kode resmi.

Sumber: ringkasan Fase B bagian 7.

---

## 9. Limitations (sekitar setengah halaman)

Tulis terus terang, dalam poin:
- Pelatihan 15.000 langkah (sekitar 0,8 epoch), jauh lebih pendek dari 200.000 langkah.
- 3 seed untuk Fase B, 1 seed untuk Fase D.
- Satu ukuran model, satu α, satu V, dua titik SF untuk fixed.
- Acuan imbuhan otomatis dengan kesalahan 4,2%, tidak menangani reduplikasi dan sisipan.
- Bahasa dan ukuran korpus tercampur di Fase D.
- Data Wikipedia bahasa daerah berbeda domain dengan wiki40b-id.

---

## 10. Conclusion (sekitar 1 paragraf)

Ulangi jawaban untuk setiap klaim dalam satu atau dua kalimat, lalu satu kalimat tentang
arah lanjutan (pelatihan multibahasa, Batak Toba).

---

## 11. Broader impact statement

Pendek saja. Poin:
- Hasilnya berguna untuk bahasa berdaya rendah dan menunjukkan biaya tokenisasi yang
  tidak adil.
- Data dari Wikipedia dan NusaX yang terbuka. Tidak ada data pribadi.
- Model kecil, tidak ada risiko penyalahgunaan yang berarti.

---

## 12. Lampiran

| Lampiran | Isi | Sumber di repo |
|---|---|---|
| A | Hiperparameter lengkap | `configs/` |
| B | Uji kewarasan text8 | `results/fase_b/tahap1-text8.md` |
| C | Tabel lengkap wiki40b-id, termasuk BPC validasi | `results/fase_b/tabel-wiki40b-id.md` |
| D | Audit tokenisasi Fase A (parity dan excess premium) | `results/fase_a/tables.md` |
| E | Acuan imbuhan dan validasi manual | `docs/05-fase-c-analisis-batas.md`, `results/fase_c/validasi-imbuhan.md` |
| F | Recall per imbuhan, statistik huruf sebelum batas, contoh segmentasi | `results/fase_c/` |
| G | Tabel lengkap Fase D (latih vs validasi, segmentasi) | `results/fase_d/tabel-fase-d.md` |
| H | Durasi per run dan GPU | `results/durasi/tabel-durasi.md` |
| I | Lisensi data dan kode | `docs/03-lisensi-data-dan-kode.md` |

---

## 13. Gaya bahasa naskah

Gaya yang mudah dipahami **boleh, bahkan dianjurkan**. TMLR menilai naskah dari kebenaran
klaim dan kejelasannya, bukan dari seberapa formal bahasanya. Banyak makalah ML yang
dikutip luas justru ditulis dengan kalimat pendek dan sederhana.

Yang perlu dijaga: **sederhana, tetapi tidak santai**.

| Lakukan | Hindari |
|---|---|
| Pakai "we" dan kalimat aktif: *We train six models.* | Kalimat pasif bertumpuk: *Six models were trained by us in order to...* |
| Satu gagasan per kalimat, sekitar 15 sampai 25 kata | Kalimat panjang dengan banyak anak kalimat |
| Definisikan istilah saat pertama muncul (BPC, SF, lift) | Singkatan tanpa penjelasan |
| Pakai "significant" hanya untuk hasil uji statistik | Kata promosi: *novel, groundbreaking, remarkably, superior* |
| Tulis ragu bila memang ragu: *This suggests that...*, *One possible reason is...* | Klaim pasti tanpa bukti |
| Tulis kata lengkap: *do not*, *it is* | Singkatan percakapan: *don't, it's*, dan kata santai seperti *a lot, pretty good, huge* |
| Angka dengan titik desimal: 1.1672 | Koma desimal (gambar kita perlu diubah, lihat bagian 14) |

**Contoh: kaku vs mudah dipahami**

> Kaku: *It is demonstrated that the utilization of entropy-based boundary prediction
> results in segmentations exhibiting a substantially higher degree of correspondence
> with morphological structure.*

> Mudah dipahami: *Entropy boundaries match morphology much better. Inside words, they
> land on affix boundaries 7.1 times more often than chance.*

> Kaku: *Notwithstanding the aforementioned limitations, the obtained results provide
> evidence in support of the hypothesis that...*

> Mudah dipahami: *Despite these limitations, the results support the idea that...*

**Pengungkapan bantuan AI.** Menurut FAQ TMLR:
- LLM boleh dipakai untuk membantu menulis naskah.
- Penggunaannya **wajib disebut dalam catatan kaki di halaman pertama**.
- Gagasan, klaim, dan hasil diharapkan berasal dari manusia, bukan dihasilkan alat itu.
- Penulis bertanggung jawab atas akibat yang tidak terduga, misalnya bila belakangan
  ternyata ada bagian yang menjiplak. Dalam kasus itu naskah ditolak.

Artinya untuk proyek ini:
1. **Catatan kakinya harus jujur tentang cakupan bantuan.** Asisten AI tidak hanya
   menyunting bahasa, tetapi juga menulis sebagian besar kode latih, skrip analisis, dan
   laporan di repo. Catatan kaki yang hanya menyebut "penyuntingan" tidak akurat.
2. **Klaim dan tafsiran harus menjadi milik Anda.** Sebelum menulis setiap klaim,
   pastikan Anda memahaminya, setuju, dan sanggup membelanya di depan reviewer tanpa
   bantuan. Klaim yang tidak Anda yakini sebaiknya dibuang atau dilunakkan.
3. **Hasil berasal dari eksperimen yang Anda jalankan sendiri.** Setiap angka di naskah
   dicocokkan ulang dengan berkas di `results/`, dan dari sana dengan `final.json` dan
   `log.jsonl` di Drive.
4. **Tulis naskah dengan kata-kata Anda sendiri.** Kerangka dan contoh kalimat di berkas
   ini hanya titik awal. Asisten AI paling aman dipakai untuk merapikan bahasa dan
   memeriksa konsistensi.

Draf catatan kaki (sesuaikan dengan kenyataan, terutama kalimat ketiga):

> We used an AI coding assistant (Claude Code) to help write the training and analysis
> code and to edit the text of this paper. All experiments were run by the authors, the
> code was checked with unit tests, and every reported number was checked against the
> training logs. The research questions, claims, and interpretation of the results are
> the authors' own, and the authors take full responsibility for the content.

Catatan kaki ini tidak membuka identitas, jadi bisa dipakai sejak versi review.

---

## 14. Yang perlu disiapkan sebelum menulis

Urutan yang disarankan:

1. **Gambar berbahasa Inggris dengan titik desimal.** Semua gambar saat ini berlabel
   bahasa Indonesia dan memakai koma desimal. Skrip `analyze_*.py` perlu opsi bahasa
   Inggris.
2. **Gambar 1 (diagram hourglass dengan contoh segmentasi)** dibuat baru.
3. **Kode anonim** untuk review: berkas zip tambahan atau repo anonim, termasuk notebook tanpa nama dan tanpa path Drive
   pribadi.
4. **Unduh templat LaTeX TMLR** dan siapkan berkas `.bib` (Nawrot dkk. 2023, Petrov dkk.
   2023, Winata dkk. 2023 untuk NusaX, Guo dkk. 2020 untuk wiki40b, Harris 1955, Sastrawi,
   Transformer-XL, Hourglass dari Nawrot dkk. 2022).
5. **Eksperimen tambahan yang sangat disarankan** (bila compute unit tersedia lagi):

   | Eksperimen | Gunanya untuk naskah | Biaya |
   |---|---|---|
   | Potongan data bahasa Indonesia seukuran korpus Sunda | Memisahkan efek bahasa dari ukuran korpus di bagian 7.4 | sekitar 2,5 jam A100, 17 unit |
   | Seed 2 dan 3 untuk Fase D | Agar selisih di Fase D bisa diuji statistik | sekitar 9 jam A100, 60 unit |

   Tanpa eksperimen ini naskah tetap bisa dikirim, tetapi bagian 7.4 harus ditulis
   sebagai temuan awal, dan reviewer kemungkinan besar akan memintanya.

## 15. Anggaran halaman naskah utama

| Bagian | Halaman |
|---|---:|
| Abstrak dan Introduction | 1,5 |
| Background | 1 |
| Scope of reproducibility | 0,5 |
| Methodology | 2 |
| Reproduction results | 2 |
| Beyond reproduction | 4 |
| Discussion, Limitations, Conclusion | 1 |
| **Total** | **12** |

Rujukan, broader impact statement, dan lampiran tidak dihitung dalam anggaran ini.

---

## 16. Setelah submit: alur dan perkiraan waktu

Menurut FAQ TMLR:

| Tahap | Waktu | Yang perlu dilakukan |
|---|---|---|
| Pemeriksaan awal oleh action editor | | Naskah tidak anonim atau templat diubah bisa langsung ditolak |
| Review oleh 3 reviewer | 2 minggu untuk naskah utama sampai 12 halaman | Setiap review langsung terlihat oleh penulis saat dikirim, jadi tanggapannya bisa mulai disiapkan |
| Diskusi dengan reviewer | 2 sampai 4 minggu | Boleh bolak-balik dan merevisi naskah berkali-kali. Kirim tanggapan paling lambat 2 minggu setelah review ketiga. Setiap kali revisi diunggah, tinggalkan komentar di OpenReview |
| Rekomendasi reviewer dan keputusan | Keputusan akhir ditargetkan sekitar 9 minggu setelah submit | Kemungkinan keputusan termasuk "Accept with minor revision". Revisinya dilakukan di versi camera-ready |
| Camera-ready | | Versi final, diperiksa action editor, lalu langsung terbit. Kode bisa dilampirkan resmi |

Karena diskusinya hanya satu fase dan waktunya terbatas, eksperimen tambahan sebaiknya
sudah selesai **sebelum** submit. Menjalankan eksperimen baru selama masa diskusi 2 sampai
4 minggu itu mungkin, tetapi berisiko dengan anggaran compute unit yang terbatas.

Sumber: [TMLR FAQ](https://jmlr.org/tmlr/faq.html).
