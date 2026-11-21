# Fase B: panduan menjalankan di Colab

> Panduan ini ditulis untuk notebook lama (`notebooks/arsip/colab_train.ipynb`) yang dipakai
> selama Fase B. Untuk menjalankan ulang, pakai `notebooks/alur-lengkap.ipynb`, bagian Fase B.
> Prinsipnya sama: daftar run, mode antrean, dan checkpoint di Drive.

## Persiapan sekali saja

1. Buka notebook lewat badge Open in Colab di README, atau langsung lewat tautan ini
   (simpan sebagai bookmark): https://colab.research.google.com/github/FeliksMakarios/dynamic-pooling-nusantara/blob/main/notebooks/alur-lengkap.ipynb
   Tautan ini selalu membuka versi terbaru di `main`, tanpa perlu mengunduh lalu
   mengunggah ke Drive. Perubahan yang Anda buat di sel (misalnya `RUNS`) tidak
   tersimpan kecuali lewat File, Save a copy in Drive.
2. Runtime, Change runtime type, pilih **A100 GPU**. Bila tersedia, aktifkan
   High-RAM (data latih wiki40b-id sekitar 300 MB, aman juga tanpa High-RAM).
3. Catat sisa compute unit di panel Resources sebelum dan sesudah run pertama.
   Angka ini menentukan berapa run yang realistis per bulan.
4. Biarkan `BRANCH = "main"` di sel Konfigurasi.
5. Perubahan kode di `src/`, `scripts/`, dan `configs/` terambil otomatis oleh sel
   Kode (`git pull`) setiap kali Run all. Notebook hanya perlu dibuka ulang lewat
   tautan di atas bila file notebook itu sendiri berubah.

## Urutan run

Setiap tahap cukup satu kali Run all. Isi daftar `RUNS` di sel Konfigurasi,
satu baris per run dengan format `"dataset:varian:seed"`. Notebook menjalankan
semuanya berurutan dan menyimpan hasil di
`MyDrive/dtp-nusantara/runs/<dataset>-<varian>-s<seed>/`.

Bila sesi terputus, sambungkan lagi lalu Run all tanpa mengubah apa pun. Run yang
sudah punya `final.json` dilewati, dan run yang terputus dilanjutkan dari
checkpoint terakhir. Run yang sudah selesai juga aman dibiarkan di daftar.

### Tahap 1: uji kewarasan text8

```python
RUNS = [
    "text8:vanilla:1",
    "text8:whitespace:1",
    "text8:gumbel:1",
]
```

| Run | Langkah | Yang diperiksa |
|---|---:|---|
| text8:vanilla:1 | 5.000 | `ms/langkah` dan `peak_mem_gb`. Ini angka kalibrasi anggaran. |
| text8:whitespace:1 | 5.000 | SF harus sekitar 5,7 (ditentukan data, seperti makalah). |
| text8:gumbel:1 | 5.000 | SF latih bergerak ke sekitar 5 (α = 0,2). Bandingkan `test_sf` dan `test_sf_sampled`. |

Kriteria lulus:
- Baris awal log berbunyi `uji autoregresif: selisih maksimum ...` dengan angka
  di bawah 1e-4. Angkanya 0 atau sangat kecil (di CPU pernah tercatat 2,4e-7)
  karena urutan operasi floating point bisa berbeda saat panjang urutan pendek berubah. Di atas 1e-4 pelatihan
  otomatis dibatalkan.
- BPC latih turun terus dan tidak ada `nan`.
- Pada 5.000 langkah BPC belum mendekati angka makalah (1,13 sampai 1,14 di
  200.000 langkah). Yang dicari adalah urutan relatif dan stabilitas, bukan angka
  akhir.

**Status: selesai.** Hasil dan biaya nyata ada di
[`results/fase_b/tahap1-text8.md`](../results/fase_b/tahap1-text8.md).

### Tahap 2: eksplorasi wiki40b-id, 1 seed

Hasil Tahap 1 ada di [`results/fase_b/tahap1-text8.md`](../results/fase_b/tahap1-text8.md).
Berdasarkan biaya nyata, semua run wiki40b-id memakai 15.000 langkah, warmup 1.000,
dan grad_accum 2. Nilai ini sudah tertulis di `configs/wiki40b-id/`, jadi `EXTRA`
bisa dikosongkan. Perkiraan di A100: sekitar 55 menit per varian dinamis dan
sekitar 2,5 jam untuk vanilla, total sekitar 7,5 jam atau 50 compute unit.

Urutan di bawah mendahulukan Gumbel dan entropy karena keduanya dipakai untuk
analisis batas segmen di Fase C.

```python
RUNS = [
    "wiki40b-id:gumbel:1",
    "wiki40b-id:entropy:1",
    "wiki40b-id:vanilla:1",
    "wiki40b-id:whitespace:1",
    "wiki40b-id:unigram:1",
    "wiki40b-id:fixed:1",
]
```

| Varian | Kenop | Nilai | Dasar pemilihan |
|---|---|---|---|
| vanilla | | | baseline |
| fixed | `train.fixed_sf` | 2 | pembanding utama di Tabel 1 makalah |
| whitespace | | SF 6,87 dari data | |
| unigram | `train.unigram_gold` | unigram-5000 (SF 4,91) | sebanding dengan text8 di makalah |
| entropy | `model.entropy_window` | 2 | nilai terbaik di makalah |
| gumbel | `model.prior` | 0,2 | SF sekitar 5, setara Unigram |

Enam run kemungkinan tidak muat dalam satu sesi Colab. Itu tidak masalah: setiap
kali sesi berakhir, sambungkan lagi dan Run all.

### Tahap 3: konfigurasi terbaik dan vanilla, seed 2 dan 3

Dipilih dari BPC validasi tahap 2. Bersama seed 1 dari tahap 2, ini memberi
3 seed per konfigurasi untuk uji-t berpasangan seperti makalah. Run seed 2 dan 3
harus memakai config yang sama persis dengan seed 1 (15.000 langkah, warmup 1.000,
grad_accum 2). Karena nilai itu sudah ada di `configs/wiki40b-id/`, cukup ubah
`RUNS`, misalnya `"wiki40b-id:gumbel:2"`, `"wiki40b-id:gumbel:3"`,
`"wiki40b-id:vanilla:2"`, `"wiki40b-id:vanilla:3"`.

## Bila terjadi masalah

| Gejala | Tindakan |
|---|---|
| `CUDA out of memory` | Isi `EXTRA = "train.grad_accum=2"` (hasil setara batch penuh, hanya lebih lambat). |
| Sel GPU menampilkan PERINGATAN bukan A100 | Runtime, Change runtime type, pilih A100, lalu Run all. |
| Sesi terputus | Jalankan ulang semua sel. Log akan berbunyi `lanjut dari langkah N`. |
| Ingin mengubah config run yang sudah berjalan | Tidak bisa. Config dibaca dari checkpoint. Pakai seed lain atau hapus folder run itu di Drive. |
| Gumbel tanpa batas saat evaluasi (`test_sf` sangat besar) | Wajar di awal pelatihan. Laporkan `test_bpc_sampled` juga. |

## Apa yang dicatat setiap run (`final.json`)

`valid_bpc`, `test_bpc`, `test_sf`, median `step_ms_median`, `peak_mem_gb`,
jumlah parameter, dan untuk Gumbel juga `*_sampled`. Log per 100 langkah di
`log.jsonl` memuat BPC latih, SF, presisi dan recall batas terhadap spasi
(`ws_precision`, `ws_recall`, `ws_f1`), serta kecepatan.
