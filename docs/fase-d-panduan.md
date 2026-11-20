# Fase D: model terpisah per bahasa daerah

## Tujuan

Meniru desain multibahasa makalah. Di makalah, Finlandia, Ibrani, dan Vietnam
masing-masing dilatih sebagai model terpisah, lalu BPC dan shortening factor (SF)
dibandingkan antarbahasa. Di sini bahasa Jawa dan Sunda, disandingkan dengan hasil
bahasa Indonesia dari Fase B.

## Data

Wikipedia `wikimedia/wikipedia` snapshot `20231101` (revision `b04c8d1`),
disiapkan oleh `scripts/prepare_wikipedia.py`:

| Bahasa | Latih | Validasi | Uji | Alfabet |
|---|---:|---:|---:|---|
| Jawa (`wiki-jv`) | 62,6 juta | 2,0 juta | 2,0 juta | a-z, spasi, baris baru, **é, è** (30 karakter) |
| Sunda (`wiki-su`) | 38,7 juta | 2,0 juta | 2,0 juta | a-z, spasi, baris baru, **é** (29 karakter) |

- **Pembagian per artikel**: artikel diacak dengan seed tetap. Satu artikel tidak
  pernah terbelah antara latih, validasi, dan uji.
- **Huruf khas dipertahankan.** Dipilih dari frekuensi di korpus: huruf non-ASCII di
  atas 0,5% dari semua huruf. Jawa: `é` 1,2%, `è` 0,6%. Sunda: `é` 2,6%. Huruf yang
  jarang (`ê`, `ō`, `á`) diubah ke huruf dasarnya. Aksara Jawa, Sunda, dan Arab
  dibuang, seperti makalah membuang aksara lain.
- **Id karakter lama tidak berubah**: huruf tambahan diletakkan setelah baris baru,
  sehingga model text8 dan wiki40b-id tetap memakai kosakata 28 karakter yang sama.
- **Angka dieja per digit dalam bahasa target**: Jawa `siji loro telu ...`,
  Sunda `hiji dua tilu ...`.

## Hiperparameter

Sama dengan bahasa Indonesia, kecuali jumlah langkah:

- 5.000 langkah, warmup 500, grad_accum 2. Korpus jauh lebih kecil dari wiki40b-id:
  5.000 langkah = 82 juta karakter, kira-kira 1,3 epoch Jawa dan 2,1 epoch Sunda.
- Unigram V = 5000 dan Gumbel α = 0,2, **sama untuk semua bahasa**, agar perbedaan SF
  mencerminkan bahasanya, bukan pilihan hiperparameter.

Angka acuan dari data (SF dihitung di set validasi):

| Bahasa | SF whitespace | SF Unigram V=5000 |
|---|---:|---:|
| Indonesia | 6,87 | 4,91 |
| Jawa | 6,65 | 4,44 |
| Sunda | 6,61 | 4,86 |

## Menjalankan di Colab

Isi `RUNS` di sel Konfigurasi (atau di sel baru di bawah sel Ringkasan):

```python
RUNS = [
    "wiki-jv:gumbel:1", "wiki-jv:unigram:1", "wiki-jv:whitespace:1",
    "wiki-jv:entropy:1", "wiki-jv:vanilla:1", "wiki-jv:fixed:1",
    "wiki-su:gumbel:1", "wiki-su:unigram:1", "wiki-su:whitespace:1",
    "wiki-su:entropy:1", "wiki-su:vanilla:1", "wiki-su:fixed:1",
]
EXTRA = ""
```

`EXTRA` boleh kosong, karena 5.000 langkah dan grad_accum 2 sudah tertulis di
`configs/wiki-jv/` dan `configs/wiki-su/`. Data diunduh dan disiapkan otomatis di run
pertama tiap bahasa (sekitar 15 detik), Unigram sekitar 1 menit.

Perkiraan di A100 per bahasa:
- varian dinamis sekitar 22 menit per run,
- vanilla sekitar 45 menit,
- fixed sekitar 26 menit.

Totalnya sekitar 2,6 jam per bahasa. Kedua bahasa sekitar 5,2 jam atau 35 compute unit.
