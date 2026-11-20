# Fase C: tabel (dibuat otomatis oleh scripts/analyze_fase_c.py)

## 1. Ke mana batas jatuh

Persentase dari semua batas. Lift imbuhan = porsi batas dalam kata yang jatuh di batas imbuhan dibagi peluang acak (0,068). Lift 1 berarti tidak lebih baik dari acak.

| Segmentasi | SF | % spasi | % akhir kata | % imbuhan | % dalam kata lain | recall kata | recall imbuhan | lift imbuhan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Whitespace (acuan) | 6,95 | 100,0 | 0,0 | 0,0 | 0,0 | 1,000 | 0,000 | 0,00 |
| Tokenizer Unigram (acuan) | 5,04 | 72,6 | 0,0 | 4,0 | 23,5 | 1,000 | 0,171 | 2,11 |
| Entropy (3 seed) | 3,99 ± 0,01 | 56,7 ± 0,1 | 26,2 ± 0,1 | 8,3 ± 0,0 | 8,8 ± 0,1 | 0,993 ± 0,000 | 0,454 ± 0,003 | 7,10 ± 0,05 |
| Predictor Unigram (3 seed) | 6,10 ± 0,01 | 87,7 ± 0,2 | 1,1 ± 0,1 | 0,8 ± 0,0 | 10,3 ± 0,1 | 1,000 ± 0,000 | 0,029 ± 0,001 | 1,07 ± 0,02 |
| Gumbel seed 1 | 4,94 | 71,1 | 2,4 | 5,2 | 21,3 | 1,000 | 0,230 | 2,87 |
| Gumbel seed 2 | 5,04 | 72,6 | 2,6 | 4,1 | 20,7 | 1,000 | 0,176 | 2,40 |
| Gumbel seed 3 | 5,01 | 72,2 | 3,4 | 1,7 | 22,8 | 1,000 | 0,072 | 0,99 |

## 2. Recall per jenis imbuhan

Imbuhan dengan n < 50 tidak ditampilkan.

| Imbuhan | n | Tokenizer Unigram | Entropy | Gumbel s1 | Gumbel s2 | Gumbel s3 | Predictor Unigram |
|---|---:|---:|---:|---:|---:|---:|---:|
| `meN-` | 2187 | 0,07 | 0,46 | 0,27 | 0,06 | 0,00 | 0,00 |
| `di-` | 1127 | 0,22 | 0,70 | 0,00 | 0,00 | 0,00 | 0,00 |
| `ber-` | 922 | 0,19 | 0,92 | 0,97 | 0,97 | 0,02 | 0,00 |
| `ter-` | 662 | 0,12 | 1,00 | 1,00 | 1,00 | 0,00 | 0,01 |
| `per-` | 491 | 0,16 | 1,00 | 1,00 | 1,00 | 1,00 | 0,00 |
| `peN-` | 817 | 0,11 | 0,31 | 0,28 | 0,05 | 0,00 | 0,00 |
| `ke-` | 856 | 0,17 | 0,08 | 0,00 | 0,00 | 0,00 | 0,00 |
| `se-` | 981 | 0,04 | 0,06 | 0,00 | 0,00 | 0,00 | 0,00 |
| `-an` | 2584 | 0,14 | 0,29 | 0,07 | 0,04 | 0,09 | 0,07 |
| `-kan` | 1485 | 0,18 | 0,33 | 0,04 | 0,04 | 0,07 | 0,10 |
| `-i` | 554 | 0,11 | 0,31 | 0,05 | 0,05 | 0,10 | 0,05 |
| `-nya` | 968 | 0,61 | 0,63 | 0,03 | 0,01 | 0,07 | 0,03 |
| `-pun` | 50 | 0,08 | 0,74 | 0,00 | 0,00 | 0,00 | 0,00 |

## 3. Zero-shot: jumlah segmen dibanding bahasa Indonesia

| Bahasa | Predictor Unigram | Gumbel | Entropy | Jumlah kata | Tokenizer Gemma 3/4 | Tokenizer XLM-R |
|---|---:|---:|---:|---:|---:|---:|
| ind | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |
| eng | 1,68 | 1,13 | 0,97 | 1,24 | 1,03 | 1,21 |
| bjn | 1,08 | 0,94 | 0,87 | 1,00 | 1,19 | 1,24 |
| min | 1,11 | 0,93 | 0,86 | 1,01 | 1,24 | 1,30 |
| nij | 1,17 | 0,96 | 0,90 | 1,07 | 1,24 | 1,32 |
| jav | 1,18 | 0,96 | 0,85 | 1,00 | 1,25 | 1,24 |
| ban | 1,17 | 0,97 | 0,89 | 1,01 | 1,27 | 1,32 |
| sun | 1,19 | 0,97 | 0,86 | 1,00 | 1,31 | 1,34 |
| ace | 1,27 | 0,93 | 0,89 | 1,04 | 1,33 | 1,40 |
| mad | 1,25 | 0,97 | 0,91 | 1,04 | 1,39 | 1,48 |
| bug | 1,30 | 0,96 | 0,91 | 1,09 | 1,53 | 1,63 |

Korelasi Spearman dengan premi tokenizer (jumlah token), atas 9 bahasa daerah:

| Segmentasi | vs Gemma 3/4 | vs XLM-R |
|---|---|---|
| Predictor Unigram | ρ = 0,97, p < 0,001 | ρ = 0,80, p = 0,010 |
| Gumbel | ρ = 0,42, p = 0,265 | ρ = 0,22, p = 0,576 |
| Entropy | ρ = 0,62, p = 0,077 | ρ = 0,82, p = 0,007 |
| Jumlah kata | ρ = 0,47, p = 0,205 | ρ = 0,67, p = 0,050 |

### Uji ketahanan: segmen per karakter vs excess premium Fase A

Mengendalikan panjang teks. Excess premium = parity token dibagi parity byte (Fase A).

| Segmentasi | vs excess premium Gemma 3/4 | vs excess premium XLM-R | vs excess premium Llama 3 |
|---|---|---|---|
| Predictor Unigram | ρ = 0,78, p = 0,013 | ρ = 0,72, p = 0,030 | ρ = 0,73, p = 0,025 |
| Gumbel | ρ = -0,05, p = 0,898 | ρ = -0,18, p = 0,637 | ρ = -0,17, p = 0,668 |
| Entropy | ρ = -0,02, p = 0,966 | ρ = 0,12, p = 0,765 | ρ = -0,13, p = 0,732 |

## 4. Huruf sebelum batas dalam kata

| Segmentasi | 3 huruf teratas sebelum batas dalam kata (porsi, rasio thd. acak) |
|---|---|
| acuan: Unigram (tokenizer) | `a` 16% (0,8x), `i` 13% (1,9x), `e` 11% (1,2x) |
| wiki40b-id-entropy-s1 | `r` 25% (4,7x), `n` 19% (2,4x), `i` 14% (2,0x) |
| wiki40b-id-entropy-s2 | `r` 24% (4,7x), `n` 19% (2,4x), `i` 14% (1,9x) |
| wiki40b-id-entropy-s3 | `r` 24% (4,6x), `n` 19% (2,4x), `i` 14% (2,1x) |
| wiki40b-id-gumbel-s1 | `s` 65% (12,8x), `r` 24% (4,6x), `g` 6% (1,8x) |
| wiki40b-id-gumbel-s2 | `r` 28% (5,3x), `t` 20% (3,7x), `s` 19% (3,7x) |
| wiki40b-id-gumbel-s3 | `t` 77% (14,6x), `r` 9% (1,8x), `s` 3% (0,7x) |
| wiki40b-id-unigram-s1 | `i` 17% (2,4x), `a` 12% (0,6x), `o` 11% (4,2x) |
| wiki40b-id-unigram-s2 | `i` 17% (2,5x), `a` 13% (0,7x), `o` 11% (4,2x) |
| wiki40b-id-unigram-s3 | `i` 17% (2,4x), `a` 12% (0,7x), `o` 11% (4,1x) |
