# Fase D: catatan awal (bahasa Jawa selesai, bahasa Sunda belum)

Status per 20 November 2026: keenam run bahasa Jawa (`wiki-jv`, 5.000 langkah, seed 1)
selesai. Run bahasa Sunda baru sampai sebagian `wiki-su-gumbel-s1` ketika sesi A100
diputus, jadi perlu dilanjutkan (lihat bagian terakhir). Laporan lengkap Fase D ditulis
setelah bahasa Sunda selesai.

## Hasil bahasa Jawa

| Varian | BPC uji | BPC validasi | SF uji | ms/langkah |
|---|---:|---:|---:|---:|
| Vanilla | **1,3704** | **1,3338** | 1,00 | 460 |
| Fixed (SF 2) | 1,3751 | 1,3387 | 2,00 | 275 |
| Unigram | 1,3876 | 1,3505 | 6,14 | 213 |
| Gumbel | 1,3890 | 1,3520 | 5,18 | 218 |
| Whitespace | 1,3890 | 1,3531 | 6,62 | 205 |
| Entropy | 1,3929 | 1,3565 | 4,45 | 220 |

Sumber: `final.json` setiap run di Drive. Tokenizer Unigram V = 5.000 untuk bahasa Jawa
memberi SF 4,43 pada data, sedangkan predictor-nya menghasilkan 6,14.

## Bagaimana membacanya

**Urutannya terbalik dari bahasa Indonesia: vanilla terbaik, dan semua varian dinamis
0,017 sampai 0,023 BPC di bawahnya.** Ini belum berarti pooling dinamis tidak cocok untuk
bahasa Jawa. Ada penjelasan yang lebih sederhana:

- Run bahasa Jawa memakai jadwal latih 5.000 langkah yang selesai penuh (laju belajar
  habis di langkah 5.000). Pada jadwal sependek ini, text8 di Tahap 1 menunjukkan pola yang
  sama: vanilla terbaik.
- Kurva latih bahasa Indonesia ([`../kurva-latih/ringkasan-kurva-latih.md`](../kurva-latih/ringkasan-kurva-latih.md))
  menunjukkan keunggulan pooling dinamis baru muncul setelah 5.000 langkah.

Jadi perbedaan bahasa dan perbedaan panjang latih masih tercampur. Perbandingan yang adil
antarbahasa butuh panjang latih yang sama.

Yang sudah bisa dibandingkan dengan aman adalah **segmentasinya**:

- SF whitespace bahasa Jawa 6,62, sedikit di bawah bahasa Indonesia (6,85). Kata bahasa
  Jawa sedikit lebih pendek, sesuai acuan dari data (6,65).
- Gumbel kembali menetapkan segmentasinya di langkah 500 (SF 4,96, recall spasi 1,0),
  persis seperti di bahasa Indonesia.
- Entropy memberi batas lebih sedikit (SF 4,45 vs 3,99), sejalan dengan uji zero-shot
  Fase C. Namun ini juga bisa efek panjang latih, karena SF entropy bahasa Indonesia di
  langkah 5.000 adalah 4,24.

## Pilihan untuk perbandingan yang adil

| Pilihan | Biaya A100 | Kelebihan | Kekurangan |
|---|---|---|---|
| A. Kontrol: bahasa Indonesia 5.000 langkah dengan jadwal penuh, 6 varian, seed 1 | sekitar 2,5 jam, 17 unit | Memisahkan efek bahasa dari efek panjang latih dengan biaya kecil | Hanya menjawab "apakah polanya sama", bukan "bagaimana bila dilatih lebih lama" |
| B. Bahasa Jawa dan Sunda 15.000 langkah | sekitar 13 jam, 90 unit | Setara dengan Fase B | Mahal, dan korpusnya kecil: 3,9 epoch untuk bahasa Jawa dan 6,3 epoch untuk bahasa Sunda, sehingga ada risiko overfitting |
| C. Tetap 5.000 langkah, tafsirkan sebagai "tahap awal pelatihan" | 0 | Tanpa biaya tambahan | Kesimpulan tentang kualitas antarbahasa menjadi lemah |

Saran saya pilihan A, setelah bahasa Sunda selesai. Kalau di bahasa Indonesia 5.000
langkah vanilla juga menang, berarti perbedaannya karena panjang latih, bukan bahasa.
Konfigurasinya belum dibuat dan menunggu keputusan.

## Melanjutkan bahasa Sunda

Jalankan lagi sel **FASE D** di notebook (setelah sel Konfigurasi, GPU dan Drive, dan Kode).
Run bahasa Jawa dilewati otomatis, dan `wiki-su-gumbel-s1` dilanjutkan dari checkpoint
terakhirnya. Sisa waktunya sekitar 2,5 jam.
