# Fase A: audit biaya tokenisasi pada NusaX-MT

## Pertanyaan

Berapa token yang dibutuhkan untuk menyampaikan isi yang sama dalam 12 bahasa,
jika memakai tokenizer model-model populer? Pertanyaan ini memotivasi
*latent tokenization*: bila tokenizer tetap memberi "pajak" berbeda per bahasa,
model yang mempelajari segmentasinya sendiri bisa lebih adil.

## Data dan metode

- **Data:** NusaX-MT, 1000 kalimat paralel (train 500, valid 100, test 400)
  dalam 12 bahasa: Inggris, Indonesia, dan 10 bahasa daerah. Kalimat berasal
  dari ulasan dan komentar berbahasa Indonesia yang diterjemahkan oleh penutur
  asli. Commit data dipatok di `scripts/download_nusax.py`.
- **Normalisasi:** spasi ganda dan spasi di tepi dibuang. Tanpa langkah ini,
  Batak Toba (116 kalimat berspasi ganda) dirugikan dibanding Inggris (17) oleh
  tokenizer byte-level, padahal itu artefak anotasi.
- **Tokenizer:** GPT-2, Llama 3, Qwen3, Qwen3.5, Gemma 3, Gemma 4, mmBERT,
  XLM-R, ditambah byte UTF-8 sebagai acuan panjang teks. Revision dipatok.
  Token spesial (BOS, EOS, CLS) tidak dihitung. Tidak ada token UNK di semua
  tokenizer.
- **Metrik:**
  - *parity* L terhadap X: total token L dibagi total token X pada kalimat yang
    sama (Petrov et al., NeurIPS 2023). CI 95% dari bootstrap berpasangan,
    2000 sampel ulang.
  - *excess premium*: parity tokenizer dibagi parity byte. Ini mengoreksi
    perbedaan panjang teks asli, jadi yang tersisa adalah bias tokenizer.
  - *fertility*: token per kata. *chars/token*: tingkat kompresi.

Seluruh angka ada di [`results/fase_a/tables.md`](../results/fase_a/tables.md)
dan `results/fase_a/summary_long.csv`.

## Temuan

### 1. Panjang teks hampir sama, jadi selisih token adalah efek tokenizer

Dalam byte, semua bahasa berada dalam rentang 0,92 sampai 1,01 kali panjang
teks Inggris. Batak Toba 0,97. Jadi bila sebuah tokenizer memberi Batak Toba
1,4 kali lebih banyak token, hampir seluruh selisih itu berasal dari kosakata
tokenizer, bukan dari bahasanya yang "lebih bertele-tele".

![Parity terhadap Inggris](../results/fase_a/figures/parity_vs_eng.png)

### 2. Bahasa Indonesia sudah "diselamatkan", bahasa daerah belum

| Tokenizer | ind / eng | bbc / eng | bbc / ind |
|---|---:|---:|---:|
| GPT-2 | 1,63 | 1,62 | 0,99 |
| Llama 3 | 1,30 | 1,51 | 1,17 |
| Qwen3 | 1,30 | 1,51 | 1,16 |
| Qwen3.5 | 0,95 | 1,41 | 1,49 |
| Gemma 3/4 | 0,97 | 1,37 | 1,41 |
| XLM-R | 0,83 | 1,24 | 1,49 |

- GPT-2 sama buruknya untuk semua bahasa non-Inggris (sekitar 1,6x). Kosakatanya
  tidak mengenal bahasa Indonesia maupun bahasa daerah.
- Llama 3 dan Qwen3 hampir identik di semua bahasa. Penjelasan yang paling
  mungkin: keduanya dibangun di atas kosakata BPE `cl100k` milik tiktoken lalu
  ditambah token multibahasa. Ini dugaan dari dokumentasi model, belum diverifikasi
  dengan membandingkan isi kosakatanya.
- Tokenizer generasi baru dengan kosakata 250k ke atas (Qwen3.5, Gemma 3/4,
  mmBERT) membuat bahasa Indonesia **setara** bahasa Inggris (0,92 sampai 0,97).
- Namun premi bahasa daerah terhadap bahasa Indonesia justru **membesar**:
  Batak Toba dari 1,17x (Llama 3) menjadi 1,41 sampai 1,49x. Jumlah token absolut
  Batak Toba memang turun (54,7 ke 49,7 token per kalimat dari Llama 3 ke Gemma),
  tetapi kosakata tambahan hampir seluruhnya dinikmati bahasa Indonesia.

![Parity terhadap Indonesia](../results/fase_a/figures/parity_vs_ind.png)

### 3. Bahasa daerah yang paling mahal

Pada keempat tokenizer berkosakata 250k ke atas (Qwen3.5, Gemma 3/4, mmBERT, XLM-R), urutan termahal relatif terhadap bahasa Indonesia
konsisten: **Bugis** (1,53 sampai 1,66x), lalu **Batak Toba** dan **Madura**
(1,39 sampai 1,49x), lalu Aceh dan Sunda. Banjar paling murah (1,19 sampai 1,24x),
masuk akal karena kosakatanya paling dekat dengan bahasa Indonesia. Interval
kepercayaan 95% selebar sekitar ±0,01, jadi peringkat ini stabil.

![Token per kalimat](../results/fase_a/figures/tokens_per_sentence.png)

### 4. Contoh: imbuhan Batak Toba dipotong sembarangan

Dari [`results/fase_a/examples.md`](../results/fase_a/examples.md), kalimat
`train-016`:

```text
Gemma 4 [ 25] ... _mem·ast·ikannya ...   (ind: memastikannya)
Gemma 4 [ 36] ... _mam·ast·ih·on ...     (bbc: mamastihon)
XLM-R   [ 34] ... _mama·sti·hon ...      (bbc: mamastihon)
```

Analisis saya (mohon dikoreksi sebagai penutur asli): `mamastihon` kemungkinan
tersusun dari prefiks nasal `ma(N)-`, akar serapan `pasti`, dan sufiks `-hon`.
Tidak ada tokenizer yang memotong mengikuti struktur itu. XLM-R kebetulan
memisahkan `hon` di akhir.
**Ini titik masuk Fase C**: apakah batas yang dipelajari Dynamic Token Pooling
lebih dekat ke batas imbuhan daripada tokenizer BPE? Analisis morfologis
contoh Batak Toba menunggu validasi penutur asli.

## Implikasi untuk Fase B dan C

1. Biaya tokenizer berbeda hingga 1,5x antarbahasa daerah dengan isi yang sama.
   Model level karakter dengan pooling dinamis tidak membayar premi ini di
   lapisan input, sehingga perbandingan *shortening factor* per bahasa di Fase D
   menjadi ukuran "tokenisasi alami" yang dipelajari model.
2. Bahasa Indonesia sendiri sudah tertangani oleh tokenizer besar, jadi nilai
   tambah latent tokenization paling mungkin terlihat pada bahasa daerah.
3. NusaX-MT paralel dan kecil. Cocok untuk evaluasi segmentasi lintas bahasa di
   Fase C, tetapi bukan untuk pelatihan.

## Reproduksi

```bash
pip install -r requirements-audit.txt
python scripts/download_nusax.py
PYTHONPATH=src python -m tokaudit.audit      # sekitar 1 menit di CPU setelah tokenizer terunduh
PYTHONPATH=src python -m tokaudit.report
PYTHONPATH=src python -m tokaudit.examples --ids train-016 train-026 --langs ind bbc jav eng
```

Lingkungan saat angka ini dibuat: Python 3.13, transformers 5.23.0,
tokenizers 0.23.3 (lihat `results/fase_a/meta.json`).

## Batasan

- NusaX-MT adalah terjemahan dari teks Indonesia. Gaya bahasanya bisa lebih dekat
  ke bahasa Indonesia daripada teks asli berbahasa daerah, sehingga premi
  sebenarnya bisa lebih besar.
- Kalimatnya pendek dan bergenre ulasan. Parity bisa berbeda pada teks panjang
  seperti Wikipedia.
- Mirror Llama 3 dan Gemma 3 bukan repo resmi. Llama 3 bisa diverifikasi dengan
  `python -m tokaudit.audit --verify-llama` bila punya akses ke repo Meta.
