# Audit lisensi data dan kode

Diperiksa pada 18 November 2026. Aturan proyek: data mentah tidak pernah
di-commit, hanya skrip unduh. Kode pihak ketiga tidak disalin kecuali
lisensinya jelas dan atribusinya dicantumkan.

## Kode

| Sumber | Lisensi | Keputusan |
|---|---|---|
| PiotrNawrot/dynamic-pooling | Tidak ada file LICENSE. Header Apache-2.0 NVIDIA di file turunan Transformer-XL. Makalah (Lampiran A.4) menyatakan Apache-2.0. File karya penulis tanpa header. | Tidak disalin. Ditulis ulang dari makalah, kode resmi hanya dibaca sebagai rujukan. |
| NVIDIA DeepLearningExamples (Transformer-XL) | Apache-2.0 | Tidak disalin. Atensi relatif ditulis ulang dari Dai et al. (2019). |
| IndoNLP/nusax (kode) | Apache-2.0 | Tidak disalin. |
| Sastrawi (stemmer bahasa Indonesia) | MIT | Dipakai sebagai pustaka (`pip install Sastrawi`) untuk acuan batas imbuhan Fase C. Tidak disalin. |

## Data

| Dataset | Lisensi | Dipakai di | Cara masuk repo |
|---|---|---|---|
| NusaX-MT (Winata et al., EACL 2023) | CC-BY-SA 4.0 | Fase A, C | `scripts/download_nusax.py`, commit `75b0be5`. Repo hanya memuat hitungan token dan dua kalimat contoh dengan atribusi (`results/fase_a/examples.md`). |
| text8 (Mahoney, 2006) | Turunan Wikipedia Inggris, CC-BY-SA | Fase B uji kewarasan | `scripts/prepare_text8.py` |
| wiki40b `id` (Guo et al., 2020) | Turunan Wikipedia, CC-BY-SA | Fase B | `scripts/prepare_wiki40b_id.py`, revision `06bfe58` |
| Wikipedia `20231101` bahasa daerah (jv, su) | CC-BY-SA 3.0 dan GFDL | Fase D | `scripts/prepare_wikipedia.py`, revision `b04c8d1` |

Catatan: angka agregat (jumlah token, BPC) bukan salinan data, jadi bebas
dipublikasikan. Contoh kalimat yang dikutip di repo tetap membawa lisensi
CC-BY-SA 4.0 beserta atribusinya.

## Tokenizer (Fase A)

Tokenizer hanya diunduh saat skrip dijalankan dan dipakai untuk menghitung
token. Tidak ada file tokenizer yang disalin ke repo.

| Tokenizer | Repo HF | Lisensi |
|---|---|---|
| GPT-2 | openai-community/gpt2 | MIT |
| Llama 3 | unsloth/Llama-3.2-1B (mirror repo resmi yang gated) | Llama 3.2 Community License |
| Gemma 3 | unsloth/gemma-3-1b-pt (mirror repo resmi yang gated) | Gemma Terms of Use |
| Gemma 4 | google/gemma-4-e2b | Apache-2.0 |
| Qwen3 | Qwen/Qwen3-0.6B | Apache-2.0 |
| Qwen3.5 | Qwen/Qwen3.5-0.8B | Apache-2.0 |
| XLM-R | FacebookAI/xlm-roberta-base | MIT |
| mmBERT | jhu-clsp/mmBERT-base | MIT |

Revision (commit hash) setiap repo dipatok di `src/tokaudit/registry.py`.
