# Kurva latih (dibuat otomatis oleh scripts/analyze_kurva.py)

BPC validasi tengah latih dihitung pada 500 jendela pertama data validasi, jadi tidak sama dengan BPC akhir di final.json. Selisih rata-rata atas 3 seed, p dari uji-t berpasangan. ⋆ berarti lebih baik dengan p < 0,05.

## 1. wiki40b-id: selisih terhadap Fixed dan Vanilla di setiap titik evaluasi

| Langkah | Varian | BPC validasi | vs Fixed (SF 2) | vs Vanilla |
|---:|---|---:|---|---|
| 5.000 | Unigram | 1,2871 | +0,0013, p = 0,628 | -0,0079, p = 0,001 ⋆ |
| 5.000 | Whitespace | 1,2904 | +0,0046, p = 0,136 | -0,0046, p = 0,160 |
| 5.000 | Gumbel | 1,2903 | +0,0045, p = 0,448 | -0,0047, p = 0,202 |
| 5.000 | Entropy | 1,2897 | +0,0040, p = 0,093 | -0,0053, p = 0,085 |
| 5.000 | Fixed (SF 2) | 1,2858 |  | -0,0092, p = 0,073 |
| 5.000 | Vanilla | 1,2950 | +0,0092, p = 0,073 |  |
| 10.000 | Unigram | 1,1807 | -0,0034, p = 0,054 | -0,0145, p = 0,002 ⋆ |
| 10.000 | Whitespace | 1,1820 | -0,0020, p = 0,357 | -0,0132, p = 0,028 ⋆ |
| 10.000 | Gumbel | 1,1824 | -0,0017, p = 0,575 | -0,0128, p = 0,008 ⋆ |
| 10.000 | Entropy | 1,1851 | +0,0011, p = 0,502 | -0,0101, p < 0,001 ⋆ |
| 10.000 | Fixed (SF 2) | 1,1840 |  | -0,0112, p = 0,015 ⋆ |
| 10.000 | Vanilla | 1,1952 | +0,0112, p = 0,015 |  |
| 15.000 | Unigram | 1,1541 | -0,0049, p = 0,020 ⋆ | -0,0155, p = 0,009 ⋆ |
| 15.000 | Whitespace | 1,1553 | -0,0037, p = 0,171 | -0,0143, p = 0,022 ⋆ |
| 15.000 | Gumbel | 1,1559 | -0,0032, p = 0,315 | -0,0137, p = 0,005 ⋆ |
| 15.000 | Entropy | 1,1587 | -0,0004, p = 0,792 | -0,0109, p < 0,001 ⋆ |
| 15.000 | Fixed (SF 2) | 1,1591 |  | -0,0105, p = 0,018 ⋆ |
| 15.000 | Vanilla | 1,1696 | +0,0105, p = 0,018 |  |

## 2. wiki40b-id: statistik batas selama pelatihan (rata-rata 3 seed)

Presisi spasi = porsi batas yang jatuh di spasi. Loss batas = BCE (Unigram, entropy) atau loss prior Binomial (Gumbel).

| Varian | Besaran | 100 | 500 | 1.000 | 3.000 | 5.000 | 10.000 | 15.000 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gumbel | SF | 3,929 | 4,992 | 4,960 | 4,939 | 4,916 | 4,909 | 4,927 |
| Gumbel | presisi spasi | 0,103 | 0,704 | 0,705 | 0,702 | 0,698 | 0,698 | 0,700 |
| Gumbel | loss batas | 0,055 | 0,002 | 0,002 | 0,002 | 0,002 | 0,002 | 0,002 |
| Entropy | SF | 5,276 | 4,633 | 5,025 | 4,335 | 4,236 | 4,136 | 4,112 |
| Entropy | presisi spasi | 0,524 | 0,658 | 0,714 | 0,611 | 0,596 | 0,581 | 0,576 |
| Entropy | loss batas | 0,477 | 0,235 | 0,244 | 0,220 | 0,207 | 0,198 | 0,197 |
| Unigram | SF | 6,247 | 6,842 | 6,816 | 6,589 | 6,381 | 6,146 | 6,091 |
| Unigram | presisi spasi | 0,785 | 0,973 | 0,969 | 0,937 | 0,907 | 0,874 | 0,865 |
| Unigram | loss batas | 0,381 | 0,202 | 0,190 | 0,168 | 0,157 | 0,144 | 0,143 |

## 3. wiki-jv: BPC validasi di akhir pelatihan (5.000 langkah, 1 seed)

| Varian | BPC validasi (langkah 5.000) | vs Vanilla |
|---|---:|---:|
| Vanilla | 1,3042 | +0,0000 |
| Fixed (SF 2) | 1,3095 | +0,0053 |
| Unigram | 1,3213 | +0,0171 |
| Whitespace | 1,3227 | +0,0185 |
| Gumbel | 1,3234 | +0,0192 |
| Entropy | 1,3283 | +0,0241 |
