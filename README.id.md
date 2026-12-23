# Dynamic Token Pooling untuk bahasa Indonesia dan bahasa daerah

*English version: [README.md](README.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FeliksMakarios/dynamic-pooling-nusantara/blob/main/notebooks/alur-lengkap.ipynb)

Reproduksi *Efficient Transformers with Dynamic Token Pooling*
(Nawrot, Chorowski, Łańcucki, Ponti, ACL 2023) untuk bahasa Indonesia, lalu
analisis di mana batas segmen yang dipelajari model jatuh pada bahasa Indonesia,
lalu model per bahasa untuk bahasa Jawa dan Sunda. Proyek belajar tentang *latent tokenization* dengan anggaran
satu GPU A100 di Google Colab.

## Status

| Fase | Isi | Status |
|---|---|---|
| A | Audit biaya tokenisasi pada NusaX-MT (12 bahasa, 8 tokenizer + byte) | Selesai ([ringkasan](results/fase_a/ringkasan-fase-a.md)) |
| B | Reproduksi DTP: text8 (uji kewarasan), lalu wiki40b-id, 6 konfigurasi ditambah fixed SF 5, masing-masing 3 seed | Selesai ([ringkasan](results/fase_b/ringkasan-fase-b.md)) |
| C | Batas segmen Gumbel, entropy, dan predictor Unigram vs batas kata dan imbuhan bahasa Indonesia, ditambah uji zero-shot pada bahasa daerah NusaX | Selesai ([ringkasan](results/fase_c/ringkasan-fase-c.md)) |
| D | Model terpisah untuk bahasa Jawa dan Sunda, ditambah kontrol bahasa Indonesia dengan jadwal yang sama | Selesai ([ringkasan](results/fase_d/ringkasan-fase-d.md)) |
| | Kurva latih seluruh 42 run | [Ringkasan](results/kurva-latih/ringkasan-kurva-latih.md) |

## Hasil Fase A dalam satu paragraf

Teks paralel NusaX-MT hampir sama panjangnya dalam byte di semua bahasa, tetapi
jumlah tokennya tidak. Tokenizer generasi baru (Gemma 3/4, Qwen3.5, mmBERT,
XLM-R) membuat bahasa Indonesia setara bahasa Inggris, sementara Batak Toba
masih butuh 1,41 sampai 1,49 kali token bahasa Indonesia, dan Bugis 1,53 sampai
1,66 kali. Kosakata yang diperbesar hampir seluruhnya menguntungkan bahasa
Indonesia. Rincian: [docs/fase-a-audit-tokenisasi.md](docs/fase-a-audit-tokenisasi.md).

![Parity terhadap bahasa Indonesia](results/fase_a/figures/parity_vs_ind.png)

## Hasil Fase B dalam satu paragraf

Di wiki40b bahasa Indonesia (15.000 langkah, 3 seed), keempat varian pooling dinamis
mengungguli Transformer vanilla sekitar 0,009 sampai 0,012 BPC (uji-t berpasangan,
p < 0,05), sambil 2,1 sampai 2,3 kali lebih cepat dan memakai memori sekitar 40% lebih
sedikit. Pada SF yang sama, pooling dinamis unggul 0,025 sampai 0,028 BPC atas pooling
tetap (fixed SF 5), yang justru lebih buruk dari vanilla. Gumbel, yang belajar
segmentasi tanpa tokenizer, tidak berbeda nyata dari Unigram. Rincian:
[results/fase_b/ringkasan-fase-b.md](results/fase_b/ringkasan-fase-b.md).

![Kualitas vs efisiensi](results/fase_b/figures/kualitas-vs-efisiensi.png)

## Hasil Fase C dalam satu paragraf

Batas entropy paling mirip morfologi: batas di dalam kata jatuh di batas imbuhan 7 kali
lebih sering dari acak, stabil di ketiga seed. Batas Gumbel mengikuti aturan huruf yang
berbeda di setiap seed (memotong setelah `s` atau `t`). Statistik batasnya (SF dan
porsi batas di spasi) sudah stabil di langkah 500, sebelum model mengenal bahasanya.
Aturan hurufnya sendiri hanya diukur pada model akhir. Predictor Unigram nyaris hanya
memotong di spasi.
Pada uji zero-shot, predictor Unigram mewarisi premi tokenizer untuk bahasa daerah
(Spearman ρ = 0,78 setelah panjang teks dikendalikan), sedangkan Gumbel dan entropy
tidak. Rincian: [results/fase_c/ringkasan-fase-c.md](results/fase_c/ringkasan-fase-c.md).

## Hasil Fase D dalam satu paragraf

Dengan jadwal 5.000 langkah, pooling dinamis tidak unggul atas vanilla, bahkan di bahasa
Indonesia. Kerugiannya tumbuh seiring jumlah lintasan atas korpus: +0,001 BPC di bahasa
Indonesia (0,28 epoch), +0,019 di bahasa Jawa (1,31 epoch), +0,038 di bahasa Sunda (2,12
epoch). Keunggulan pooling dinamis tampaknya butuh data yang cukup dan pelatihan yang
cukup panjang, sesuatu yang belum tentu tersedia untuk bahasa daerah. Bahasa dan ukuran
korpus masih tercampur. Rincian: [results/fase_d/ringkasan-fase-d.md](results/fase_d/ringkasan-fase-d.md).

![Selisih terhadap vanilla](results/fase_d/figures/selisih-vs-vanilla.png)

## Dokumen

- [Ringkasan makalah dan kode resmi](docs/01-ringkasan-makalah.md)
- [Rencana, struktur repo, dan anggaran compute](docs/02-rencana-dan-anggaran-compute.md)
- [Audit lisensi data dan kode](docs/03-lisensi-data-dan-kode.md)
- [Laporan Fase A](docs/fase-a-audit-tokenisasi.md)
- [Komponen inti DTP: penjelasan lalu kode](docs/04-komponen-inti.md)
- [Fase C: analisis batas segmen](docs/05-fase-c-analisis-batas.md)
- [Panduan menjalankan Fase B di Colab](docs/fase-b-panduan-colab.md)
- [Panduan Fase D: bahasa Jawa dan Sunda](docs/fase-d-panduan.md)

## Menjalankan Fase A

Fase A berjalan di CPU dalam beberapa menit.

```bash
pip install -r requirements-audit.txt
python scripts/download_nusax.py
PYTHONPATH=src python -m tokaudit.audit
PYTHONPATH=src python -m tokaudit.report
PYTHONPATH=src python -m pytest tests -q
```

## Menjalankan ulang seluruh alur

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FeliksMakarios/dynamic-pooling-nusantara/blob/main/notebooks/alur-lengkap.ipynb)

Klik badge di atas untuk membuka [`notebooks/alur-lengkap.ipynb`](notebooks/alur-lengkap.ipynb)
di Colab. Notebook ini memuat Fase A sampai D persis seperti yang dijalankan, termasuk
tambahan di tengah jalan, beserta durasi dan GPU setiap bagian. Setiap bagian menulis jenis
runtime yang dibutuhkan (CPU atau A100), dan semua sel pelatihan aman diulang. Notebook
lama yang dipakai selama proyek ada di [`notebooks/arsip/`](notebooks/arsip/). Durasi dan
GPU per fase: [results/durasi/ringkasan-durasi.md](results/durasi/ringkasan-durasi.md).

## Lisensi

Kode di repo ini: Apache-2.0. Data tidak disimpan di repo. NusaX-MT berlisensi
CC-BY-SA 4.0, dan dua kalimat contoh yang dikutip di `results/fase_a/examples.md`
mengikuti lisensi tersebut. Kode resmi dynamic-pooling tidak disalin, lihat
[audit lisensi](docs/03-lisensi-data-dan-kode.md).

## Rujukan

- Nawrot, P., Chorowski, J., Łańcucki, A., & Ponti, E. M. (2023). Efficient
  Transformers with Dynamic Token Pooling. ACL 2023. arXiv:2211.09761.
- Nawrot, P., Tworkowski, S., Tyrolski, M., Kaiser, Ł., Wu, Y., Szegedy, C., &
  Michalewski, H. (2022). Hierarchical Transformers Are More Efficient Language
  Models. Findings of NAACL 2022.
- Winata, G. I., et al. (2023). NusaX: Multilingual Parallel Sentiment Dataset
  for 10 Indonesian Local Languages. EACL 2023.
- Petrov, A., La Malfa, E., Torr, P., & Bibi, A. (2023). Language Model
  Tokenizers Introduce Unfairness Between Languages. NeurIPS 2023.
