# Naskah TMLR (LaTeX)

Kerangka naskah untuk *Dynamic Token Pooling Revisited: Reproducibility, Boundary Analysis,
and Data Regimes in Indonesian, Javanese, and Sundanese*. Peta isinya ada di
[`../kerangka-tmlr.md`](../kerangka-tmlr.md). Folder ini adalah naskah yang akan Anda tulis
sendiri.

## Isi folder

| Berkas | Isi | Boleh diubah? |
|---|---|---|
| `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty`, `math_commands.tex` | Berkas gaya resmi TMLR, disalin apa adanya dari [JmlrOrg/tmlr-style-file](https://github.com/JmlrOrg/tmlr-style-file) commit `7bf90ef` (lisensi Apache-2.0, lihat `LICENSE-tmlr-style-file`) | **Tidak.** Mengubahnya bisa membuat naskah ditolak tanpa review |
| `main.tex` | Berkas utama: judul, abstrak, urutan bagian, broader impact statement, daftar pustaka | Ya |
| `sections/*.tex` | Satu berkas per bagian, berisi subbab, sub-subbab, panduan, dan tempat menulis | Ya, ini tempat Anda menulis |
| `main.bib` | Daftar pustaka awal | Ya. Periksa setiap entri dengan sumber resmi |
| `figures/` | Tempat gambar berbahasa Inggris (akan diisi) | Ya |

`main.tex` mengikuti templat resmi TMLR. Yang ditambahkan hanya paket isi (`graphicx`,
`booktabs`, `xcolor`) dan tiga perintah bantu. Tidak ada yang mengubah format, huruf, atau
tata letak.

## Cara memakai panduan

Di setiap subbab ada dua jenis penanda:

- **`\panduan{...}`**: teks biru berbahasa Indonesia. Isinya pertanyaan yang harus dijawab
  di subbab itu, angka yang relevan, dan berkas sumbernya di repo. Panduan menjawab "apa yang
  harus ditulis", bukan "bagaimana kalimatnya". Kalimatnya Anda tulis sendiri dalam bahasa
  Inggris.
- **`\tulis{...}`**: penanda merah `[TULIS: ...]` di tempat yang harus Anda isi. Hapus
  penanda ini setelah tempatnya terisi.

Alur yang disarankan untuk setiap subbab:
1. Baca panduannya, lalu buka berkas sumber yang disebut.
2. Jawab pertanyaan di panduan dengan kalimat Anda sendiri, langsung di bawahnya.
3. Hapus `\tulis{...}` di subbab itu.
4. Biarkan `\panduan{...}` sampai naskah selesai, supaya mudah ditinjau ulang.

Urutan menulis yang disarankan: bagian 4 (Methodology), 5 (Reproduction), 6 (Beyond),
lalu 7 dan 8, lalu 2 dan 3, lalu 1 (Introduction), dan terakhir abstrak. Introduction dan
abstrak paling mudah ditulis setelah hasilnya jelas.

Untuk menyembunyikan semua panduan sekaligus (misalnya untuk melihat panjang naskah), ganti
`\panduantrue` menjadi `\panduanfalse` di `main.tex`. Penanda `[TULIS: ...]` tetap tampil,
supaya tidak ada yang terlewat.

## Kompilasi

**Overleaf:** unggah seluruh isi folder ini sebagai proyek baru, lalu kompilasi dengan
pdfLaTeX.

**Lokal:**

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Kerangka ini sudah diuji dan terkompilasi tanpa galat, tanpa rujukan yang tidak terdefinisi,
dan tanpa baris yang melebihi lebar halaman (19 halaman termasuk lampiran, ukuran Letter).

## Tabel dan gambar

### Tabel dibuat otomatis dari `results/`

Angka di tabel tidak diketik dengan tangan. Skrip
[`scripts/buat_tabel_latex.py`](../../scripts/buat_tabel_latex.py) membaca CSV di `results/`
dan menulis `tables/<nama>.tex`, yang berisi isi tabel saja (lingkungan `tabular`). Keterangan
tabel (`\caption`) dan label tetap Anda tulis sendiri di berkas bagian.

```bash
python scripts/buat_tabel_latex.py
```

Untuk memeriksa apakah tabel masih sesuai dengan `results/` tanpa menulis apa pun:

```bash
python scripts/buat_tabel_latex.py --check
```

| Berkas | Tabel | Dipakai di | Sumber |
|---|---|---|---|
| `tables/main.tex` | Hasil utama wiki40b-id, selisih dan nilai p | Bagian 5.2 | `results/fase_b/runs-wiki40b-id.csv` |
| `tables/boundaries.tex` | Letak batas dan lift imbuhan | Bagian 6.2 | `results/fase_c/ringkasan.csv` |
| `tables/regional.tex` | BPC uji bahasa Indonesia (kontrol), Jawa, Sunda | Bagian 6.4 | `results/fase_d/runs-fase-d.csv` |
| `tables/hparams.tex` | Hiperparameter | Lampiran A | `configs/`, `src/dtp/train.py`, `src/dtp/model.py` |
| `tables/text8.tex` | Uji kewarasan text8 | Lampiran B | `results/fase_b/tahap1-text8.md`, disalin di skrip karena belum ada CSV |
| `tables/perseed.tex` | Hasil per seed | Lampiran C | `results/fase_b/runs-wiki40b-id.csv` |
| `tables/parity.tex` | Parity tokenizer terhadap bahasa Indonesia | Lampiran D | `results/fase_a/table_parity_ind.csv` |
| `tables/affix.tex` | Recall per imbuhan | Lampiran F | `results/fase_c/per-imbuhan.csv` |
| `tables/penalty.tex` | Kerugian varian dinamis menurut epoch | Lampiran G | `results/fase_d/runs-fase-d.csv` |
| `tables/fit.tex` | BPC latih vs validasi | Lampiran G | `results/kurva-latih/` |
| `tables/segmentation.tex` | SF per bahasa | Lampiran G | `results/fase_d/runs-fase-d.csv` |
| `tables/compute.tex` | Waktu latih, GPU, unit Colab | Lampiran H | `results/durasi/durasi-run.csv` |

Aturan pakainya:
- **Jangan mengedit berkas di `tables/` dengan tangan.** Kalau hasil di `results/` berubah
  (misalnya setelah seed tambahan Fase D), jalankan ulang skripnya.
- Kalau ingin mengubah tampilan tabel (judul kolom, jumlah desimal, urutan baris), ubah
  skripnya, bukan berkas `.tex`-nya.
- `tests/test_tabel_latex.py` gagal bila ada tabel yang belum diperbarui.
- Tabel 1 (enam varian), tabel data, tabel perbedaan pengaturan, dan tabel putusan per klaim
  tetap diisi manual, karena isinya kata-kata, bukan angka dari CSV.

### Gambar dibuat otomatis dari `results/`

[`scripts/buat_gambar_naskah.py`](../../scripts/buat_gambar_naskah.py) membuat gambar berbahasa
Inggris untuk naskah di `figures/`, dengan gaya makalah: titik desimal, tanpa judul dan catatan
di dalam gambar (penjelasannya masuk ke caption), PDF vektor selebar teks, dan latar putih.
Gambar berbahasa Indonesia di `results/*/figures/` tetap dipakai untuk laporan repo.

```bash
python scripts/buat_gambar_naskah.py
```

| Berkas | Gambar | Dipakai di | Sumber |
|---|---|---|---|
| `figures/overview.pdf` | Skema hourglass dan contoh segmentasi nyata | Bagian 2.2 | `results/fase_c/contoh.md` |
| `figures/quality-efficiency.pdf` | Kualitas vs efisiensi | Bagian 5.2 | `results/fase_b/runs-wiki40b-id.csv` |
| `figures/training-curves.pdf` | Selisih terhadap fixed dan SF selama pelatihan | Bagian 6.1 | `results/kurva-latih/` |
| `figures/affix-recall.pdf` | Recall per imbuhan | Bagian 6.2 | `results/fase_c/per-imbuhan.csv` |
| `figures/zero-shot.pdf` | Segmentasi zero-shot vs tokenizer | Bagian 6.3 | `results/fase_c/zero-shot.csv`, `results/fase_a/` |
| `figures/penalty-epochs.pdf` | Kerugian varian dinamis menurut epoch | Bagian 6.4 | `results/fase_d/runs-fase-d.csv` |

Gambar 1 memakai keluaran model yang nyata. Batas segmen di panel (b) dibaca langsung dari
`results/fase_c/contoh.md`, tidak disalin dengan tangan. Frasa contohnya diatur di
`EXAMPLE_PHRASE` dan `EXAMPLE_ROWS` di dalam skrip.

## Daftar periksa sebelum submit

Diambil dari Author Guidelines, Submission Instructions, dan FAQ TMLR.

**Format**
- [ ] Berkas gaya tidak diubah. Format, huruf, dan tata letak tidak diubah.
- [ ] PDF berukuran US Letter, dibuat dengan pdfLaTeX.
- [ ] `\panduanfalse`, atau semua `\panduan{...}` dihapus.
- [ ] Tidak ada `[TULIS: ...]` yang tersisa. Periksa dengan `grep -rn "tulis{" main.tex sections/`.
- [ ] Naskah utama paling banyak 12 halaman sebelum daftar pustaka, agar mendapat jadwal
      review normal.
- [ ] Semua entri `main.bib` sudah dicocokkan dengan sumber resmi.

**Anonimitas**
- [ ] Paket dipakai tanpa opsi (`\usepackage{tmlr}`), sehingga tertulis "Anonymous authors".
- [ ] Tidak ada nama, afiliasi, tautan GitHub, tautan Colab, atau path Drive pribadi di naskah.
- [ ] Bagian Author Contributions dan Acknowledgments masih dikomentari.
- [ ] Validasi imbuhan ditulis sebagai "a native speaker", bukan "the author".
- [ ] Materi tambahan (kode, konfigurasi, notebook) berupa ZIP atau PDF, paling besar 100 MB,
      dan sudah dianonimkan.
- [ ] Naskah tidak menautkan versi lain yang memuat nama penulis (misalnya preprint arXiv).

**Kebijakan**
- [ ] Catatan kaki penggunaan AI ada di halaman pertama dan jujur tentang cakupannya.
- [ ] Broader impact statement sudah ditulis, atau dipastikan tidak wajib karena risikonya
      rendah, setelah membaca Ethics Guidelines TMLR.
- [ ] Sudah membaca Editorial Policies, Acceptance Criteria, Code of Conduct, dan Ethics
      Guidelines, termasuk aturan dual submission dan self-plagiarism.
- [ ] Naskah tidak sedang dikirim ke venue lain.

**OpenReview**
- [ ] Profil OpenReview lengkap dan aktif: afiliasi, konflik kepentingan, riwayat publikasi.
- [ ] Siap mengisi informasi IRB, pendanaan, dan kepentingan bersaing.
- [ ] Siap merekomendasikan action editor yang sesuai setelah submit (email akan datang).

**Setelah diterima**
- [ ] Ganti ke `\usepackage[accepted]{tmlr}`, isi `\month`, `\year`, dan `\openreview`.
- [ ] Isi nama penulis, Author Contributions (opsional), dan Acknowledgments.
- [ ] Naskah berlisensi CC BY 4.0 sejak submit, dan hak cipta tetap milik penulis.
- [ ] Untuk arXiv, pakai `\usepackage[preprint]{tmlr}`.
