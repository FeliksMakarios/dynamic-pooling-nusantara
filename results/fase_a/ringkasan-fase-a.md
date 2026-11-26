# Ringkasan Fase A: audit biaya tokenisasi pada NusaX-MT

Status: **selesai**. Laporan lengkap dengan metode dan contoh ada di
[`docs/fase-a-audit-tokenisasi.md`](../../docs/fase-a-audit-tokenisasi.md). Tabel dan grafik
dibuat ulang dengan `PYTHONPATH=src python -m tokaudit.report`, lengkapnya di
[`tables.md`](tables.md).

## 1. Data dan metode

| | |
|---|---|
| Data | NusaX-MT: 1.000 kalimat paralel dalam 12 bahasa (Inggris, Indonesia, dan 10 bahasa daerah), diterjemahkan penutur asli dari ulasan berbahasa Indonesia |
| Normalisasi | Spasi ganda dan spasi di tepi dibuang, supaya artefak anotasi tidak merugikan bahasa tertentu (Batak Toba punya 116 kalimat berspasi ganda, Inggris 17) |
| Tokenizer | GPT-2, Llama 3, Qwen3, Qwen3.5, Gemma 3, Gemma 4, mmBERT, XLM-R, ditambah byte UTF-8 sebagai acuan panjang teks. Revisi dipatok di [`meta.json`](meta.json). Gemma 3 dan Gemma 4 identik pada seluruh kalimat, jadi digabung |
| Metrik | *Parity*: total token bahasa L dibagi total token bahasa acuan pada kalimat yang sama (Petrov dkk., 2023), dengan interval kepercayaan 95% dari bootstrap berpasangan. *Excess premium*: parity token dibagi parity byte, untuk mengoreksi beda panjang teks asli. *Fertility*: token per kata |
| Perangkat | CPU, sekitar 1 menit setelah tokenizer terunduh |

## 2. Hasil utama

Parity terhadap bahasa Indonesia (1,00 = sama dengan bahasa Indonesia). Kolom terakhir
adalah parity bahasa Indonesia terhadap bahasa Inggris.

| Tokenizer | Jawa | Sunda | Madura | Bugis | Batak Toba | Indonesia / Inggris |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 | 0,99 | 1,02 | 1,04 | 1,11 | 0,99 | 1,63 |
| Llama 3 | 1,09 | 1,17 | 1,18 | 1,28 | 1,17 | 1,30 |
| Qwen3 | 1,10 | 1,17 | 1,18 | 1,28 | 1,16 | 1,30 |
| Qwen3.5 | 1,33 | 1,44 | 1,49 | 1,66 | 1,49 | 0,95 |
| Gemma 3/4 | 1,25 | 1,31 | 1,39 | 1,53 | 1,41 | 0,97 |
| mmBERT | 1,29 | 1,38 | 1,44 | 1,60 | 1,45 | 0,92 |
| XLM-R | 1,24 | 1,34 | 1,48 | 1,63 | 1,49 | 0,83 |
| Byte UTF-8 | 0,97 | 0,99 | 1,01 | 1,05 | 1,02 | 0,96 |

![Parity terhadap bahasa Indonesia](figures/parity_vs_ind.png)

## 3. Temuan

1. **Panjang teksnya hampir sama, jadi selisih token adalah efek tokenizer.** Dalam byte,
   semua bahasa berada dalam rentang 0,92 sampai 1,01 kali panjang teks Inggris, dan
   paling jauh 5% dari bahasa Indonesia. Kalau sebuah tokenizer memberi Batak Toba 1,4
   kali lebih banyak token, hampir seluruh selisih itu berasal dari kosakata tokenizer,
   bukan dari bahasanya.

2. **Bahasa Indonesia sudah setara bahasa Inggris, bahasa daerah belum.** Tokenizer
   generasi baru dengan kosakata 250 ribu ke atas (Qwen3.5, Gemma 3/4, mmBERT) membuat
   bahasa Indonesia butuh 0,92 sampai 0,97 kali token bahasa Inggris. GPT-2 masih 1,63,
   Llama 3 dan Qwen3 1,30.

3. **Kosakata yang diperbesar hampir seluruhnya dinikmati bahasa Indonesia.** Premi
   Batak Toba terhadap bahasa Indonesia justru naik dari 1,17 (Llama 3) menjadi 1,41
   sampai 1,49 pada tokenizer generasi baru. Jumlah token Batak Toba memang turun (54,7 ke
   49,7 token per kalimat dari Llama 3 ke Gemma 3/4), tetapi bahasa Indonesia turun jauh
   lebih banyak (47,0 ke 35,3).

4. **Urutan bahasa termahal konsisten.** Pada keempat tokenizer berkosakata besar
   (Qwen3.5, Gemma 3/4, mmBERT, XLM-R), Bugis paling mahal (1,53 sampai 1,66), lalu
   Batak Toba dan Madura (1,39 sampai 1,49), lalu Aceh dan Sunda. Banjar paling murah
   (1,19 sampai 1,24), masuk akal karena kosakatanya paling dekat dengan bahasa
   Indonesia. Interval kepercayaan 95% hanya selebar sekitar ±0,01, jadi peringkat ini
   stabil.

5. **Llama 3 dan Qwen3 hampir identik di semua bahasa.** Dugaan paling mungkin: keduanya
   dibangun dari kosakata BPE yang sama lalu ditambah token multibahasa. Dugaan ini belum
   diverifikasi dengan membandingkan isi kosakatanya.

6. **Imbuhan tidak dipotong mengikuti struktur kata.** Contohnya `mamastihon` (Batak
   Toba, kira-kira prefiks nasal `ma(N)-`, akar serapan `pasti`, dan sufiks `-hon`)
   dipotong `mam·ast·ih·on` oleh Gemma 4 dan `mama·sti·hon` oleh XLM-R. Contoh lain di
   [`examples.md`](examples.md). Analisis morfologis contoh Batak Toba ini masih perlu
   divalidasi penutur asli.

## 4. Kaitan dengan fase lain

- **Fase C** memakai premi di atas sebagai pembanding. Model dengan predictor Unigram
  ternyata memecah bahasa daerah dengan urutan yang hampir sama persis dengan premi
  tokenizer Gemma 3/4 di sini (Spearman ρ = 0,97, dan ρ = 0,78 setelah panjang teks
  dikendalikan). Jadi bias tokenizer yang diukur di Fase A ikut terbawa ke model yang
  tidak lagi memakai tokenizer. Gumbel dan entropy tidak menunjukkan korelasi itu
  ([`../fase_c/ringkasan-fase-c.md`](../fase_c/ringkasan-fase-c.md)).
- **Fase D** melatih model terpisah untuk bahasa Jawa dan Sunda, dua bahasa daerah yang
  korpus Wikipedia-nya cukup besar
  ([`../fase_d/ringkasan-fase-d.md`](../fase_d/ringkasan-fase-d.md)).

## 5. Arti untuk *latent tokenization*

- Tokenizer tetap memberi "pajak" yang berbeda per bahasa untuk isi yang sama, sampai
  1,5 kali lebih mahal untuk bahasa daerah. Model yang membaca byte dan mempelajari
  segmentasinya sendiri tidak membayar pajak ini di lapisan input, karena jumlah bytenya
  hampir sama untuk semua bahasa.
- Bahasa Indonesia sudah tertangani oleh tokenizer besar. Nilai tambah *latent
  tokenization* paling mungkin terlihat pada bahasa daerah.
- NusaX-MT paralel dan kecil: cocok untuk evaluasi segmentasi lintas bahasa (dipakai di
  Fase C), tetapi bukan untuk pelatihan.

## 6. Batasan

- NusaX-MT adalah terjemahan dari teks Indonesia. Gaya bahasanya bisa lebih dekat ke
  bahasa Indonesia daripada teks asli berbahasa daerah, sehingga premi sebenarnya bisa
  lebih besar.
- Kalimatnya pendek dan bergenre ulasan. Parity bisa berbeda pada teks panjang seperti
  Wikipedia.
- Mirror Llama 3 dan Gemma 3 yang dipakai bukan repo resmi. Llama 3 bisa diverifikasi
  dengan `python -m tokaudit.audit --verify-llama` bila punya akses ke repo Meta.

## 7. Reproduksi

```bash
pip install -r requirements-audit.txt
python scripts/download_nusax.py
PYTHONPATH=src python -m tokaudit.audit
PYTHONPATH=src python -m tokaudit.report
```

## Rujukan

- Petrov, A., La Malfa, E., Torr, P., & Bibi, A. (2023). Language Model Tokenizers
  Introduce Unfairness Between Languages. NeurIPS 2023.
- Winata, G. I., dkk. (2023). NusaX: Multilingual Parallel Sentiment Dataset for 10
  Indonesian Local Languages. EACL 2023.
