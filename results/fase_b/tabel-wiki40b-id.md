# Fase B: tabel wiki40b-id (dibuat otomatis oleh scripts/analyze_fase_b.py)

Rata-rata ± simpangan baku antar seed. Kolom 'vs' berisi selisih BPC uji rata-rata (negatif = lebih baik) dan p uji-t berpasangan per seed. Tanda ⋆ berarti lebih baik dengan p < 0,05.

| Varian | Seed | BPC uji | BPC validasi | SF | ms/langkah | Memori (GB) | vs vanilla | vs fixed |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Vanilla | 3 | 1,1793 ± 0,0025 | 1,1868 ± 0,0021 | 1,00x | 460 | 14,5 |  | butuh ≥ 2 seed |
| Fixed (SF 2) | 1 | 1,1695 | 1,1762 | 2,00x | 274 | 8,6 | butuh ≥ 2 seed |  |
| Whitespace | 1 | 1,1699 | 1,1768 | 6,85x | 202 | 8,0 | butuh ≥ 2 seed | butuh ≥ 2 seed |
| Unigram | 3 | 1,1672 ± 0,0007 | 1,1734 ± 0,0009 | 5,99x | 211 | 8,3 | -0,0121, p = 0,023 ⋆ | butuh ≥ 2 seed |
| Entropy | 1 | 1,1697 | 1,1756 | 3,99x | 220 | 8,1 | butuh ≥ 2 seed | butuh ≥ 2 seed |
| Gumbel | 3 | 1,1679 ± 0,0031 | 1,1745 ± 0,0035 | 4,95x | 217 | 8,8 | -0,0114, p = 0,007 ⋆ | butuh ≥ 2 seed |
