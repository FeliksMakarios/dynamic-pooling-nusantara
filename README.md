# Dynamic Token Pooling for Indonesian and regional languages of Indonesia

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FeliksMakarios/dynamic-pooling-nusantara/blob/main/notebooks/alur-lengkap.ipynb)

*Versi bahasa Indonesia: [README.id.md](README.id.md)*

A from-scratch reproduction of *Efficient Transformers with Dynamic Token Pooling*
(Nawrot, Chorowski, Łańcucki, Ponti, ACL 2023) on Indonesian, followed by an
analysis of where learned segment boundaries fall in Indonesian, and separate models
for Javanese and Sundanese.
The goal is to learn latent tokenization hands-on on a budget of one A100 GPU in
Google Colab.

## Summary

- **The paper's core claim holds for Indonesian.** On wiki40b-id (15,000 steps, 3
  seeds), all four dynamic pooling variants beat a vanilla Transformer by 0.009 to
  0.012 bits per character in every seed pair (paired t-test, p < 0.05), while
  training 2.1 to 2.3 times faster and using about 40% less memory.
- **At equal shortening, dynamic boundaries beat fixed ones by a wide margin.** Fixed
  pooling at SF 5 is 0.025 to 0.028 BPC worse than every dynamic variant at a similar
  SF (p ≤ 0.006), and even worse than vanilla.
- **Segmentation learned end-to-end matches tokenizer supervision in quality, but not in
  meaning.** Gumbel matches the Unigram-supervised predictor in BPC (difference 0.0007,
  p = 0.79), yet its boundaries follow seed-specific letter rules (65% of in-word
  boundaries after `s` in one seed, 77% after `t` in another) fixed by step 500.
  Entropy-based boundaries fall on Indonesian affix boundaries 7 times more often than
  chance.
- **Tokenizer supervision carries tokenizer bias.** Zero-shot on parallel NusaX
  sentences, the Unigram-supervised model fragments regional languages in the same
  order as tokenizer premiums from Phase A (Spearman ρ = 0.78 after controlling for
  length); Gumbel and entropy do not.
- **The advantage of dynamic pooling depends on the data regime.** With a 5,000-step
  schedule, dynamic pooling does not beat vanilla even in Indonesian, and its deficit
  grows with the number of passes over the corpus: +0.001 BPC for Indonesian, +0.019 for
  Javanese, +0.038 for Sundanese. Language and corpus size are still confounded.
- **Subword tokenizers are not neutral across Indonesian languages.** Parallel
  NusaX-MT sentences are almost equally long in UTF-8 bytes across 12 languages, yet
  recent tokenizers need 1.41 to 1.49 times as many tokens for Toba Batak as for
  Indonesian, and 1.53 to 1.66 times for Buginese.

## Status

| Phase | Content | Status |
|---|---|---|
| A | Tokenization cost audit on NusaX-MT (12 languages, 8 tokenizers plus raw bytes) | Done |
| B | DTP reproduction: text8 (sanity check), then wiki40b-id with 6 configurations plus fixed SF 5, 3 seeds each | Done ([summary, in Indonesian](results/fase_b/ringkasan-fase-b.md)) |
| C | Learned Gumbel, entropy and Unigram-predictor boundaries vs. Indonesian word and affix boundaries, plus zero-shot tests on NusaX regional languages | Done ([summary, in Indonesian](results/fase_c/ringkasan-fase-c.md)) |
| D | Separate models for Javanese and Sundanese, plus an Indonesian control on the same schedule | Done ([summary, in Indonesian](results/fase_d/ringkasan-fase-d.md)) |
| | Training curves across all 42 runs | [Summary, in Indonesian](results/kurva-latih/ringkasan-kurva-latih.md) |

## Phase A: tokenization cost across 12 languages

1,000 parallel sentences per language from NusaX-MT, whitespace normalized, special
tokens not counted. "Parity" is the token count relative to Indonesian.

| Tokenizer | Indonesian | Javanese | Sundanese | Toba Batak | Buginese |
|---|---:|---:|---:|---:|---:|
| GPT-2 | 1.00 | 0.99 | 1.02 | 0.99 | 1.11 |
| Llama 3 | 1.00 | 1.09 | 1.17 | 1.17 | 1.28 |
| Qwen3 | 1.00 | 1.10 | 1.17 | 1.16 | 1.28 |
| Qwen3.5 | 1.00 | 1.33 | 1.44 | 1.49 | 1.66 |
| Gemma 3/4 | 1.00 | 1.25 | 1.31 | 1.41 | 1.53 |
| mmBERT | 1.00 | 1.29 | 1.38 | 1.45 | 1.60 |
| XLM-R | 1.00 | 1.24 | 1.34 | 1.49 | 1.63 |

Newer tokenizers bring Indonesian to parity with English (0.92 to 0.97 times the
English token count for Qwen3.5, Gemma 3/4 and mmBERT), but the larger vocabularies
benefit Indonesian almost exclusively: the gap to the regional languages widens.
In UTF-8 bytes the same sentences differ by at most 5% from Indonesian (Toba Batak:
1.02), which is one argument for byte-level models with learned segmentation. Full tables:
[`results/fase_a/tables.md`](results/fase_a/tables.md).

![Token parity relative to Indonesian](results/fase_a/figures/parity_vs_ind.png)

## Phase B: reproducing DTP on wiki40b-id

Character-level Hourglass Transformer `[2, (8,), 2]`, d = 512, about 41M parameters,
Transformer-XL relative attention, 15,000 steps. All code was rewritten from the
paper (explained step by step in [`docs/04-komponen-inti.md`](docs/04-komponen-inti.md)).

| Boundaries | Seeds | Test BPC | Shortening factor | ms/step (A100) | Memory | vs. vanilla (paired t-test) |
|---|---:|---:|---:|---:|---:|---|
| Unigram (V = 5000) | 3 | **1.1672 ± 0.0007** | 5.99x | 211 | 8.3 GB | −0.0121, p = 0.023 |
| Gumbel (α = 0.2) | 3 | 1.1679 ± 0.0031 | 4.95x | 217 | 8.8 GB | −0.0114, p = 0.007 |
| Fixed (SF 2) | 1 | 1.1695 | 2.00x | 274 | 8.6 GB | seeds 2 and 3 pending |
| Entropy spikes | 1 | 1.1697 | 3.99x | 220 | 8.1 GB | seeds 2 and 3 pending |
| Whitespace | 1 | 1.1699 | 6.85x | **202** | 8.0 GB | seeds 2 and 3 pending |
| Vanilla | 3 | 1.1793 ± 0.0025 | 1.00x | 460 | 14.5 GB | |

![Quality vs. efficiency](results/fase_b/figures/kualitas-vs-efisiensi.png)

What carries over from the paper is the **pattern**, not the absolute numbers: the
language differs and training is 13 times shorter.

| Pattern | Paper | This reproduction |
|---|---|---|
| Dynamic pooling beats vanilla | Yes, for the best method on every dataset | Yes (Unigram, Gumbel, p < 0.05) |
| Dynamic beats fixed pooling at a comparable shortening factor | Yes | Yes |
| Best methods | Unigram and whitespace on English; varies by language | Unigram and Gumbel |
| Gumbel is less stable across seeds | Yes | Yes (std 0.0031 vs. 0.0007) |
| Speed-up at shortening factor above 4 | About 2.5x | 2.1 to 2.3x |

Two further observations:

- **Whitespace does not hurt Indonesian.** Its shortening factor is 6.85x, between
  English (5.7x) and Finnish (7.9x) in the paper, where whitespace hurt Finnish.
- **Differences from the paper's setup:** 15,000 instead of 200,000 steps (Colab
  budget), bf16 instead of fp16, and binary cross-entropy on logits for the boundary
  predictor, as described in the paper (the official code applies the sigmoid twice).

### Bugs found during the reproduction

1. **Upsampling gradient.** The first Gumbel run had a shortening factor jumping
   between 1.3 and 2048. My upsampling sent gradient to the boundaries, summed over
   every later position, which overpowered the Binomial prior; the official code
   cancels it through per-row normalization. Identical forward outputs do not
   guarantee identical gradients, and the leakage test only checks the forward pass.
2. **wiki40b text format on Hugging Face** is stored as literal Python bytes. Without
   decoding, structural markers became the words `start article`.
3. **Evaluation memory on L4** and **int64 training data (2.4 GB)**, both fixed before
   they affected results.

### Cost and limitations

About 20 GPU hours in total (roughly 110 Colab compute units). Training is about 0.8
epochs and BPC was still falling when the learning rate schedule ended, so the
ranking of methods could change with paper-length training. Three seeds give a
t-test with 2 degrees of freedom; the paper uses the same design. Comparisons
against fixed pooling wait for seeds 2 and 3.

## Phase C: where do learned boundaries fall?

When the model chooses its own segments (Gumbel) or follows its own uncertainty
(entropy spikes), do the boundaries land on word and affix boundaries? The affix
reference comes from the Sastrawi stemmer plus rules for prefix and suffix
stacking (`dikembalikan` → `di | kembali | kan`). A native speaker validated 120
words: 115 were correct (error rate 4.2%, Wilson 95% interval 1.8% to 9.4%), and
all 15 nasal-assimilation cases were correct. The key metric is **lift**: how much
more often a word-internal boundary falls on an affix boundary than chance would
predict.

## Running the code

Phase A runs on a CPU in a few minutes:

```bash
pip install -r requirements-audit.txt
python scripts/download_nusax.py
PYTHONPATH=src python -m tokaudit.audit
PYTHONPATH=src python -m tokaudit.report
PYTHONPATH=src python -m pytest tests -q
```

The whole pipeline, Phases A to D exactly as they were run, is in
[`notebooks/alur-lengkap.ipynb`](notebooks/alur-lengkap.ipynb) (badge at the top). Each section
states the runtime it needs (CPU or A100), and every training cell can be re-run safely:
finished runs are skipped and interrupted runs resume from their last checkpoint. Wall-clock
time and GPU per phase are in [results/durasi/](results/durasi/ringkasan-durasi.md): 42 training
runs, 33.6 hours of pure training time, 40 of them on an A100 40 GB. The notebooks used during
the project are archived in [`notebooks/arsip/`](notebooks/arsip/).

## Repository layout

```
src/tokaudit/   Phase A: tokenizer audit
src/dtp/        Phases B to D: model, boundary predictors, training, evaluation, boundary analysis
scripts/        data download and analysis scripts
notebooks/      Colab notebooks for training (Phase B) and boundary analysis (Phase C)
results/        tables, figures and summaries per phase
docs/           paper summary, plan and compute budget, license audit, component walkthroughs
tests/          unit tests, including an autoregressive leakage test
```

Most documents in `docs/` and the phase summaries are written in Indonesian.

## Related project

[bolmo-nusantara](https://github.com/FeliksMakarios/bolmo-nusantara) takes the same
question to scale: it evaluates byteified models (Bolmo) on Indonesian character
understanding.

## License

Code in this repository: Apache-2.0. No data is stored in the repository. NusaX-MT
is licensed CC-BY-SA 4.0, and the two example sentences quoted in
`results/fase_a/examples.md` follow that license. The official dynamic-pooling code
was not copied; see the [license audit](docs/03-lisensi-data-dan-kode.md).

## References

- Nawrot, P., Chorowski, J., Łańcucki, A., & Ponti, E. M. (2023). Efficient
  Transformers with Dynamic Token Pooling. ACL 2023. arXiv:2211.09761.
- Nawrot, P., Tworkowski, S., Tyrolski, M., Kaiser, Ł., Wu, Y., Szegedy, C., &
  Michalewski, H. (2022). Hierarchical Transformers Are More Efficient Language
  Models. Findings of NAACL 2022.
- Winata, G. I., et al. (2023). NusaX: Multilingual Parallel Sentiment Dataset
  for 10 Indonesian Local Languages. EACL 2023.
- Petrov, A., La Malfa, E., Torr, P., & Bibi, A. (2023). Language Model
  Tokenizers Introduce Unfairness Between Languages. NeurIPS 2023.
