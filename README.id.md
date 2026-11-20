# Dynamic Token Pooling untuk bahasa Indonesia dan bahasa daerah

*English version: [README.md](README.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FeliksMakarios/dynamic-pooling-nusantara/blob/main/notebooks/colab_train.ipynb)

Reproduksi *Efficient Transformers with Dynamic Token Pooling*
(Nawrot, Chorowski, Łańcucki, Ponti, ACL 2023) untuk bahasa Indonesia, lalu
analisis di mana batas segmen yang dipelajari model jatuh pada bahasa Indonesia
dan Batak Toba. Proyek belajar tentang *latent tokenization* dengan anggaran
satu GPU A100 di Google Colab.

## Status

| Fase | Isi | Status |
|---|---|---|
| A | Audit biaya tokenisasi pada NusaX-MT (12 bahasa, 8 tokenizer + byte) | Selesai |
| B | Reproduksi DTP: text8 (uji kewarasan), lalu wiki40b-id, 6 konfigurasi | Tahap 1 sampai 3 selesai ([ringkasan](results/fase_b/ringkasan-fase-b.md)), seed tambahan berjalan |
| C | Batas segmen Gumbel dan entropy spikes vs batas kata dan imbuhan bahasa Indonesia, ditambah uji zero-shot pada bahasa daerah NusaX | Kode siap ([penjelasan](docs/05-fase-c-analisis-batas.md)), menunggu run CPU |
| D | Model terpisah per bahasa daerah seperti desain makalah (Jawa, Sunda), shortening factor dan BPC per bahasa | Kode dan data siap ([panduan](docs/fase-d-panduan.md)) |

## Hasil Fase A dalam satu paragraf

Teks paralel NusaX-MT hampir sama panjangnya dalam byte di semua bahasa, tetapi
jumlah tokennya tidak. Tokenizer generasi baru (Gemma 3/4, Qwen3.5, mmBERT,
XLM-R) membuat bahasa Indonesia setara bahasa Inggris, sementara Batak Toba
masih butuh 1,41 sampai 1,49 kali token bahasa Indonesia, dan Bugis 1,53 sampai
1,66 kali. Kosakata yang diperbesar hampir seluruhnya menguntungkan bahasa
Indonesia. Rincian: [docs/fase-a-audit-tokenisasi.md](docs/fase-a-audit-tokenisasi.md).

![Parity terhadap bahasa Indonesia](results/fase_a/figures/parity_vs_ind.png)

## Hasil Fase B dalam satu paragraf

Di wiki40b bahasa Indonesia (15.000 langkah, 3 seed), pooling dinamis berbasis
Unigram dan Gumbel mengungguli Transformer vanilla sekitar 0,012 BPC (uji-t
berpasangan, p < 0,05), sambil 2,1 sampai 2,2 kali lebih cepat dan memakai memori
sekitar 40% lebih sedikit. Gumbel, yang belajar segmentasi tanpa tokenizer, tidak
berbeda nyata dari Unigram. Rincian: [results/fase_b/ringkasan-fase-b.md](results/fase_b/ringkasan-fase-b.md).

![Kualitas vs efisiensi](results/fase_b/figures/kualitas-vs-efisiensi.png)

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

## Menjalankan Fase B

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FeliksMakarios/dynamic-pooling-nusantara/blob/main/notebooks/colab_train.ipynb)

Klik badge di atas untuk membuka [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb)
versi terbaru di Colab dengan GPU A100 atau L4. Isi daftar `RUNS` (format
`"dataset:varian:seed"`), lalu Run all. Run dijalankan berurutan dan bisa dilanjutkan
setelah sesi terputus. Kode di `src/` diperbarui otomatis oleh sel Kode setiap kali
notebook dijalankan, jadi notebook hanya perlu dibuka ulang bila file notebook itu
sendiri berubah. Urutan run dan anggaran ada di
[panduan Fase B](docs/fase-b-panduan-colab.md).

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
