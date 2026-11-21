# Fase B: tabel wiki40b-id (dibuat otomatis oleh scripts/analyze_fase_b.py)

Rata-rata ± simpangan baku antar seed. Kolom 'vs' berisi selisih BPC uji rata-rata (negatif = lebih baik) dan p uji-t berpasangan per seed. Tanda ⋆ berarti lebih baik dengan p < 0,05.

| Varian | Seed | BPC uji | BPC validasi | SF | ms/langkah | Memori (GB) | vs Vanilla | vs Fixed (SF 2) | vs Fixed (SF 5) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| Vanilla | 3 | 1,1793 ± 0,0025 | 1,1868 ± 0,0021 | 1,00x | 460 | 14,5 |  | 0,0102, p = 0,025 | -0,0158, p = 0,003 ⋆ |
| Fixed (SF 2) | 3 | 1,1691 ± 0,0004 | 1,1759 ± 0,0004 | 2,00x | 274 | 8,6 | -0,0102, p = 0,025 ⋆ |  | -0,0261, p = 0,005 ⋆ |
| Fixed (SF 5) | 3 | 1,1951 ± 0,0029 | 1,2017 ± 0,0029 | 4,98x | 208 | 8,0 | 0,0158, p = 0,003 | 0,0261, p = 0,005 |  |
| Whitespace | 3 | 1,1676 ± 0,0028 | 1,1741 ± 0,0030 | 6,85x | 203 | 8,0 | -0,0117, p = 0,033 ⋆ | -0,0015, p = 0,410 | -0,0276, p = 0,004 ⋆ |
| Unigram | 3 | 1,1672 ± 0,0007 | 1,1734 ± 0,0009 | 5,99x | 211 | 8,3 | -0,0121, p = 0,023 ⋆ | -0,0018, p = 0,037 ⋆ | -0,0279, p = 0,006 ⋆ |
| Entropy | 3 | 1,1705 ± 0,0010 | 1,1768 ± 0,0014 | 3,98x | 221 | 8,3 | -0,0088, p = 0,010 ⋆ | 0,0014, p = 0,203 | -0,0246, p = 0,002 ⋆ |
| Gumbel | 3 | 1,1679 ± 0,0031 | 1,1745 ± 0,0035 | 4,95x | 217 | 8,8 | -0,0114, p = 0,007 ⋆ | -0,0012, p = 0,594 | -0,0272, p < 0,001 ⋆ |
