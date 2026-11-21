# Fase C: di mana batas segmen yang dipelajari jatuh?

Pertanyaannya: ketika model diberi kebebasan menentukan segmen sendiri (Gumbel)
atau mengikuti sinyal ketidakpastiannya sendiri (entropy), apakah batasnya jatuh di
tempat yang bermakna secara linguistik, yaitu batas kata dan batas imbuhan? Atau di
tempat lain? Sebagai pembanding: tokenizer Unigram, dan predictor yang meniru Unigram.

Bahasa: Indonesia (wiki40b-id, model dari Fase B), ditambah uji zero-shot pada
kalimat paralel NusaX. Batak Toba ditunda.

Setiap komponen di bawah dijelaskan dulu, lalu kodenya.

---

## 1. Mengambil batas dari model (`model_boundaries`)

### Apa dan kenapa

Model sudah memutuskan batas di setiap posisi saat berjalan maju. Kita tinggal
mencatat keputusan itu. Satu hal penting: **keputusan batas bergantung pada konteks**.
Model dilatih dengan konteks 2048 karakter, jadi batas di awal teks (konteks pendek)
bisa berbeda dengan batas di tengah. Karena itu teks dibaca dengan jendela geser,
sama seperti evaluasi BPC. Jendela pertama mencatat semua posisi. Jendela berikutnya
bergeser 1536 karakter dan hanya mencatat 1536 posisi terakhirnya. Hasilnya, setiap
posisi dicatat tepat sekali dengan konteks minimal 512 karakter.

Untuk Gumbel, batas diambil dengan ambang (bukan sampling). Fase B menunjukkan
keduanya praktis identik (BPC 1,1784 vs 1,1785).

```python
starts = [0] + list(range(stride, max(n - (total_len - stride), 1), stride))
for s in starts:
    e = min(s + total_len, n)
    keep_from = s if s == 0 else s + total_len - stride     # posisi yang dicatat
    ...
b = model(x, gold_b=gold)["boundaries"]
out[keep_from:e] = b[keep_from - s:e - s]
```

Uji `test_model_boundaries_cover_every_position` memastikan sambungan antarjendela
benar. Model whitespace mini harus mengembalikan batas yang persis sama dengan
posisi spasi di seluruh teks.

---

## 2. Acuan batas imbuhan (`dtp/morfologi.py`)

### Apa dan kenapa

Kita butuh "kunci jawaban": di mana batas imbuhan dalam setiap kata. Tidak ada
korpus bahasa Indonesia beranotasi morfem yang bebas lisensi dan siap pakai, jadi
acuannya dibuat otomatis:

1. Kata dasar dicari dengan **stemmer Sastrawi** (lisensi MIT, berbasis kamus).
2. Kata dasar dicari posisinya di dalam kata. Yang di depan adalah awalan, yang di
   belakang adalah akhiran.
3. Awalan dan akhiran dipecah lagi: `memper` = `mem` + `per`, `kannya` = `kan` + `nya`.

Contoh:

```
dikembalikan   ->  di | kembali | kan       batas di posisi 1 dan 8
keberhasilan   ->  ke | ber | hasil | an
mempermainkan  ->  mem | per | main | kan
```

### Peluluhan

`memukul` berasal dari `meN-` + `pukul`. Huruf `p` luluh menjadi `m`. Batas
`me|mukul` dan `mem|ukul` sama-sama bisa dibela, karena bunyi `m` milik keduanya.
Supaya adil, **kedua posisi diterima** sebagai satu batas, dan kasus peluluhan
dilaporkan terpisah (`recall_imbuhan_luluh`).

```python
i = kata.find(dasar)
if i < 0 and len(dasar) > 2:
    j = kata.find(dasar[1:])                 # huruf pertama kata dasar luluh
    if j > 0 and kata[:j].startswith(("me", "pe")):
        i, luluh = j, True
...
if luluh and k == len(pre) - 1:
    posisi.add(pos - (len(m) - 2))           # setelah "me"/"pe" juga diterima
```

### Keterbatasan

Stemmer berbasis aturan pasti salah pada sebagian kata. Contohnya nama diri
(`persia` dipotong `per·sia`) dan istilah asing (`sosiobiologi`). Sampel 120 kata
sudah divalidasi manual oleh penutur asli di
[`results/fase_c/validasi-imbuhan.md`](../results/fase_c/validasi-imbuhan.md):
115 dari 120 benar, jadi tingkat kesalahan acuan 4,2% (interval Wilson 95%: 1,8% sampai
9,4%). Kelima kesalahan berupa imbuhan palsu pada nama diri, kata asing, atau salah ketik.
Tidak ada batas imbuhan yang terlewat, dan 15 kasus peluluhan semuanya benar.

---

## 3. Mengelompokkan setiap batas (`analyse`)

### Apa dan kenapa

Setiap batas yang dibuat model (b_t = 1, segmen ditutup setelah karakter t) masuk
ke salah satu dari empat kelompok:

| Kelompok | Syarat | Contoh (`|` = batas) |
|---|---|---|
| spasi | karakter t adalah spasi | `uang |` |
| akhir kata | karakter t huruf terakhir kata | `uang| ` |
| imbuhan | t batas imbuhan menurut acuan | `di|kembalikan` |
| dalam kata | posisi lain di dalam kata | `dikem|balikan` |

"Spasi" dan "akhir kata" dipisah karena keduanya sama-sama batas kata, tetapi
dengan cara berbeda: whitespace menutup segmen di spasi, sedangkan Gumbel bebas
memilih menutup sebelum spasi.

---

## 4. Metrik dan pembanding acak

- **Sebaran batas**: persentase batas di tiap kelompok.
- **Recall kata**: berapa persen kata yang ujungnya ditandai (di huruf terakhir atau
  di spasi sesudahnya).
- **Recall imbuhan**: berapa persen batas imbuhan acuan yang ditandai model,
  keseluruhan dan per jenis imbuhan (`meN-`, `di-`, `-kan`, `-nya`, dan seterusnya).
- **Huruf sebelum batas** (`huruf-sebelum-batas.csv`): huruf terakhir sebelum setiap batas
  di dalam kata, dibanding sebaran huruf di semua posisi dalam kata. Ditambahkan setelah
  hasil pertama menunjukkan Gumbel cenderung memotong setelah huruf tertentu.
- **Lift imbuhan**: pertanyaan kuncinya adalah apakah batas di dalam kata lebih sering
  jatuh di batas imbuhan **daripada kebetulan**. Kalau model menaruh batas secara acak
  di dalam kata, peluang jatuh di posisi imbuhan sama dengan proporsi posisi imbuhan
  di antara semua posisi dalam kata (`peluang_acak`). Lift = porsi batas dalam kata
  yang jatuh di imbuhan ÷ peluang acak. Lift 1 berarti tidak lebih baik dari acak,
  lift 2 berarti dua kali lebih sering dari acak.

```python
inner = ~is_ws & ~nxt_ws                       # posisi di dalam kata
chance = affix_pos[inner].mean()               # peluang acak
share = cat["imbuhan"] / (cat["imbuhan"] + cat["dalam kata"])
lift = share / chance
```

---

## 5. Uji zero-shot pada bahasa daerah

Model bahasa Indonesia yang sama dijalankan pada 200 kalimat paralel NusaX untuk
11 bahasa. Karena kalimatnya paralel (isinya sama), perbedaan SF dan recall kata
antarbahasa mencerminkan seberapa "asing" bahasa itu bagi model. Hasilnya bisa
disandingkan dengan premi tokenizer di Fase A. Ini zero-shot, bukan segmentasi yang
dipelajari dari bahasa itu. Untuk itu ada Fase D.

---

## 6. Menjalankan

Buka bagian Fase C di `notebooks/alur-lengkap.ipynb` (dulu `notebooks/arsip/colab_fase_c.ipynb`) dengan **runtime CPU** (bisa bersamaan dengan
sesi A100), lalu jalankan bagian 0 dan bagian Fase C. Notebook otomatis memilih semua run Gumbel, Unigram, dan
entropy wiki40b-id yang sudah selesai. Perkiraannya sekitar 10 menit per model di CPU,
ditambah sekitar 35 menit zero-shot. Hasil ada di `MyDrive/dtp-nusantara/fase_c/`.

Setelah CSV disalin ke `results/fase_c/`, tabel dan grafik dibuat dengan
`python scripts/analyze_fase_c.py`. Hasil dan pembahasannya ada di
[`results/fase_c/ringkasan-fase-c.md`](../results/fase_c/ringkasan-fase-c.md).
