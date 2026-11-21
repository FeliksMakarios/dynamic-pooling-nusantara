# Fase D: tabel (dibuat otomatis oleh scripts/analyze_fase_d.py)

Semua run 5.000 langkah dengan jadwal yang sama, seed 1.

## 1. BPC dan SF per bahasa

| Bahasa | Varian | BPC uji | vs Vanilla | vs Fixed | SF uji | ms/langkah |
|---|---|---:|---:|---:|---:|---:|
| Indonesia (kontrol) | Vanilla | 1,3277 |  | +0,0071 | 1,00 | 460 |
| Indonesia (kontrol) | Fixed (SF 2) | 1,3206 | -0,0071 |  | 2,00 | 275 |
| Indonesia (kontrol) | Whitespace | 1,3311 | +0,0034 | +0,0105 | 6,85 | 204 |
| Indonesia (kontrol) | Unigram | 1,3260 | -0,0017 | +0,0054 | 6,44 | 212 |
| Indonesia (kontrol) | Entropy | 1,3259 | -0,0018 | +0,0052 | 4,14 | 221 |
| Indonesia (kontrol) | Gumbel | 1,3323 | +0,0046 | +0,0117 | 5,05 | 217 |
| Jawa | Vanilla | 1,3704 |  | -0,0047 | 1,00 | 460 |
| Jawa | Fixed (SF 2) | 1,3751 | +0,0047 |  | 2,00 | 275 |
| Jawa | Whitespace | 1,3890 | +0,0186 | +0,0139 | 6,62 | 205 |
| Jawa | Unigram | 1,3876 | +0,0171 | +0,0124 | 6,14 | 213 |
| Jawa | Entropy | 1,3929 | +0,0225 | +0,0177 | 4,45 | 220 |
| Jawa | Gumbel | 1,3890 | +0,0186 | +0,0138 | 5,18 | 218 |
| Sunda | Vanilla | 1,1029 |  | -0,0079 | 1,00 | 460 |
| Sunda | Fixed (SF 2) | 1,1108 | +0,0079 |  | 2,00 | 274 |
| Sunda | Whitespace | 1,1341 | +0,0312 | +0,0233 | 6,61 | 204 |
| Sunda | Unigram | 1,1417 | +0,0388 | +0,0309 | 6,38 | 212 |
| Sunda | Entropy | 1,1454 | +0,0425 | +0,0346 | 4,47 | 219 |
| Sunda | Gumbel | 1,1434 | +0,0405 | +0,0326 | 5,13 | 218 |

## 2. Kerugian varian dinamis terhadap vanilla, diurutkan menurut epoch

| Dataset | Epoch dalam 5.000 langkah | Varian dinamis vs Vanilla (min sampai maks) | Rata-rata | Fixed vs Vanilla |
|---|---:|---|---:|---:|
| Indonesia (kontrol) | 0,28 | -0,0018 sampai +0,0046 | +0,0011 | -0,0071 |
| text8 (Inggris) | 0,91 | +0,0050 sampai +0,0120 | +0,0085 |  |
| Jawa | 1,31 | +0,0171 sampai +0,0225 | +0,0192 | +0,0047 |
| Sunda | 2,12 | +0,0312 sampai +0,0425 | +0,0383 | +0,0079 |

text8 hanya punya Gumbel dan whitespace, dengan BPC 3 desimal.

## 3. BPC latih vs BPC validasi

BPC latih = rata-rata langkah 4.600 sampai 5.000 (dengan dropout). BPC validasi = 500 jendela pertama di langkah 5.000.

| Bahasa | Varian | BPC latih akhir | BPC validasi | Latih - validasi | Latih vs Vanilla | Validasi vs Vanilla |
|---|---|---:|---:|---:|---:|---:|
| Indonesia (kontrol) | Vanilla | 1,4303 | 1,3199 | +0,1104 |  |  |
| Indonesia (kontrol) | Fixed (SF 2) | 1,4151 | 1,3134 | +0,1017 | -0,0153 | -0,0065 |
| Indonesia (kontrol) | Whitespace | 1,4473 | 1,3227 | +0,1246 | +0,0169 | +0,0028 |
| Indonesia (kontrol) | Unigram | 1,4467 | 1,3185 | +0,1282 | +0,0164 | -0,0014 |
| Indonesia (kontrol) | Entropy | 1,4434 | 1,3186 | +0,1248 | +0,0130 | -0,0013 |
| Indonesia (kontrol) | Gumbel | 1,4533 | 1,3233 | +0,1300 | +0,0230 | +0,0034 |
| Jawa | Vanilla | 1,3940 | 1,3042 | +0,0898 |  |  |
| Jawa | Fixed (SF 2) | 1,4061 | 1,3095 | +0,0966 | +0,0121 | +0,0053 |
| Jawa | Whitespace | 1,4345 | 1,3227 | +0,1118 | +0,0405 | +0,0185 |
| Jawa | Unigram | 1,4334 | 1,3213 | +0,1121 | +0,0394 | +0,0171 |
| Jawa | Entropy | 1,4378 | 1,3283 | +0,1095 | +0,0438 | +0,0241 |
| Jawa | Gumbel | 1,4371 | 1,3234 | +0,1137 | +0,0431 | +0,0192 |
| Sunda | Vanilla | 1,1091 | 1,2273 | -0,1182 |  |  |
| Sunda | Fixed (SF 2) | 1,1190 | 1,2316 | -0,1126 | +0,0099 | +0,0043 |
| Sunda | Whitespace | 1,1589 | 1,2603 | -0,1014 | +0,0498 | +0,0330 |
| Sunda | Unigram | 1,1644 | 1,2676 | -0,1032 | +0,0552 | +0,0403 |
| Sunda | Entropy | 1,1673 | 1,2681 | -0,1008 | +0,0582 | +0,0408 |
| Sunda | Gumbel | 1,1711 | 1,2686 | -0,0975 | +0,0620 | +0,0413 |

## 4. Segmentasi yang dipelajari

| Bahasa | SF whitespace (data) | SF tokenizer Unigram (data) | Predictor Unigram | Batas tokenizer yang terlewat | Gumbel | Entropy |
|---|---:|---:|---:|---:|---:|---:|
| Indonesia (kontrol) | 6,87 | 4,91 | 6,44 | 24% | 5,05 | 4,14 |
| Jawa | 6,65 | 4,44 | 6,14 | 28% | 5,18 | 4,45 |
| Sunda | 6,61 | 4,86 | 6,38 | 24% | 5,13 | 4,47 |
