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
  boundaries after `s` in one seed, 77% after `t` in another), and its boundary
  statistics are already stable by step 500.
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
| A | Tokenization cost audit on NusaX-MT (12 languages, 8 tokenizers plus raw bytes) | Done ([summary, in Indonesian](results/fase_a/ringkasan-fase-a.md)) |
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
[`results/fase_a/tables.md`](results/fase_a/tables.md). Full summary (in Indonesian): [`results/fase_a/ringkasan-fase-a.md`](results/fase_a/ringkasan-fase-a.md).

![Token parity relative to Indonesian](results/fase_a/figures/parity_vs_ind_en.png)

## Phase B: reproducing DTP on wiki40b-id

Character-level Hourglass Transformer `[2, (8,), 2]`, d = 512, about 41M parameters,
Transformer-XL relative attention, 15,000 steps, 3 seeds per configuration. All code was
rewritten from the paper (explained step by step in
[`docs/04-komponen-inti.md`](docs/04-komponen-inti.md)).

| Boundaries | Test BPC | Shortening factor | ms/step (A100) | Memory | vs. vanilla | vs. fixed SF 5 |
|---|---:|---:|---:|---:|---|---|
| Unigram (V = 5000) | **1.1672 ± 0.0007** | 5.99x | 211 | 8.3 GB | −0.0121, p = 0.023 | −0.0279, p = 0.006 |
| Whitespace | 1.1676 ± 0.0028 | 6.85x | **203** | 8.0 GB | −0.0117, p = 0.033 | −0.0276, p = 0.004 |
| Gumbel (α = 0.2) | 1.1679 ± 0.0031 | 4.95x | 217 | 8.8 GB | −0.0114, p = 0.007 | −0.0272, p < 0.001 |
| Fixed (SF 2) | 1.1691 ± 0.0004 | 2.00x | 274 | 8.6 GB | −0.0102, p = 0.025 | −0.0261, p = 0.005 |
| Entropy spikes | 1.1705 ± 0.0010 | 3.98x | 221 | 8.3 GB | −0.0088, p = 0.010 | −0.0246, p = 0.002 |
| Vanilla | 1.1793 ± 0.0025 | 1.00x | 460 | 14.5 GB | | −0.0158, p = 0.003 |
| Fixed (SF 5) | 1.1951 ± 0.0029 | 4.98x | 208 | 8.0 GB | +0.0158 | |

Differences are mean test BPC (negative is better) with paired t-tests over seeds. The
four dynamic variants are not significantly different from one another (for example
Unigram vs. Gumbel −0.0007, p = 0.79). Full table:
[`results/fase_b/tabel-wiki40b-id.md`](results/fase_b/tabel-wiki40b-id.md).

![Quality vs. efficiency](results/fase_b/figures/kualitas-vs-efisiensi_en.png)

What carries over from the paper is the **pattern**, not the absolute numbers: the
language differs and training is 13 times shorter.

| Pattern | Paper | This reproduction |
|---|---|---|
| Dynamic pooling beats vanilla | Yes, for the best method on every dataset | Yes, all four dynamic variants (p < 0.05) |
| Dynamic beats fixed pooling at a comparable shortening factor | Yes | Yes, by 0.025 to 0.028 BPC against fixed SF 5 |
| Best methods | Unigram and whitespace on English; varies by language | Unigram, whitespace and Gumbel, tied |
| Gumbel is less stable across seeds | Yes | Yes in BPC (std 0.0031 vs. 0.0007), and much more so in where its boundaries fall (Phase C) |
| Speed-up at shortening factor above 4 | About 2.5x | 2.1 to 2.3x |

Further observations:

- **The advantage over fixed pooling appears late.** Against fixed SF 2, all dynamic
  variants are behind at step 5,000; Unigram, whitespace and Gumbel are ahead at 10,000
  and further ahead at 15,000, when BPC is still falling and only the cosine schedule
  stops it
  ([training curves](results/kurva-latih/ringkasan-kurva-latih.md)).
- **The Unigram-imitating predictor misses about 18% of tokenizer boundaries**
  (shortening factor 5.99 instead of 4.91): it predicts boundaries causally, while
  Unigram segments whole words. Phase C shows which boundaries it misses.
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

## Phase C: where do learned boundaries fall?

The first 300,000 characters of the wiki40b-id validation set (43,182 words) were
segmented by each Phase B model. The affix reference comes from the Sastrawi stemmer
plus rules for prefix and suffix stacking (`dikembalikan` → `di | kembali | kan`),
13,733 affix boundaries in total. A native speaker validated 120 words: 115 were
correct (error rate 4.2%, Wilson 95% interval 1.8% to 9.4%). The key metric is
**lift**: how much more often a word-internal boundary falls on an affix boundary than
chance would predict (6.8% of word-internal positions are affix boundaries, which is
lift 1).

| Segmentation | Shortening factor | % of boundaries at spaces | Affix recall | Affix lift |
|---|---:|---:|---:|---:|
| Unigram tokenizer (reference) | 5.04 | 72.6 | 0.17 | 2.1 |
| **Entropy spikes** (3 seeds) | 3.99 | 56.7 | **0.45** | **7.1 ± 0.05** |
| Gumbel seed 1 | 4.94 | 71.1 | 0.23 | 2.9 |
| Gumbel seed 2 | 5.04 | 72.6 | 0.18 | 2.4 |
| Gumbel seed 3 | 5.01 | 72.2 | 0.07 | 1.0 |
| Unigram predictor (3 seeds) | 6.10 | 87.7 | 0.03 | 1.1 ± 0.02 |

All models mark the end of almost every word; they differ inside words.

1. **Entropy boundaries are the most morphological.** Word-internal boundaries fall on
   affix boundaries 7.1 times more often than chance, consistently across seeds; `ter-`,
   `per-` and `ber-` are caught 92 to 100% of the time, `di-` 70%, `-nya` 63%. After a
   prefix such as `ter` or `di` many roots can follow, so the model's uncertainty rises
   exactly at the morpheme boundary, the old idea of successor variety (Harris, 1955)
   emerging from a character-level language model.
2. **Gumbel learns a different letter rule in each seed, not morphology.** 65% of seed
   1's word-internal boundaries fall after `s` (`s|eribu`, `mas|ing`), and 77% of seed
   3's fall after `t` (`sat|u`, `mat|ahari`). The Binomial prior asks for about 20%
   boundaries, spaces supply about 14%, and the rest is filled with boundaries that can
   be decided from the current letter alone. The training logs show that Gumbel's
   boundary statistics are already stable by step 500 (shortening factor 4.99, 70% of
   boundaries at spaces) and barely change until step 15,000, while at step 500 the
   learning rate is still warming up and BPC is about 2.6. The prior loss is near zero
   from then on, so nothing pushes the boundaries to change. The letter rules themselves
   were measured only on the final models; that they were already in place by step 500
   is an inference from these statistics.
3. **The Unigram predictor collapses to whitespace.** 88% of its boundaries are at
   spaces, and its word-internal boundaries are no closer to affixes than chance; they
   appear almost only in names and foreign words (`gulfstre|am`).
4. **Alignment with morphology does not make a better language model at this scale.**
   Entropy is the most morphological but has the worst BPC among dynamic variants, and
   the Gumbel seed with lift 1.0 has the best BPC of the three.
5. **Tokenizer supervision carries tokenizer bias to languages the model never saw.**
   On 200 parallel NusaX-MT sentences per language, the Unigram-predictor model
   fragments regional languages 8 to 30% more than Indonesian, in nearly the same order
   as the tokenizer premiums from Phase A (Spearman ρ = 0.97 for Gemma 3/4; ρ = 0.78,
   p = 0.013, after controlling for length). Gumbel and entropy show no such correlation
   (|ρ| ≤ 0.18). Entropy fails in the opposite direction: on unfamiliar languages its
   uncertainty is high everywhere, so it produces 9 to 15% fewer segments.

Full summary (in Indonesian): [`results/fase_c/ringkasan-fase-c.md`](results/fase_c/ringkasan-fase-c.md).

## Phase D: separate models for Javanese and Sundanese

Separate models for Javanese (Wikipedia, 62.6M characters) and Sundanese (38.7M), plus
an Indonesian control on the same schedule: 5,000 steps, all six variants, seed 1.

| Variant | Indonesian (control) | Javanese | Sundanese |
|---|---:|---:|---:|
| Vanilla | 1.3277 | **1.3704** | **1.1029** |
| Fixed (SF 2) | **1.3206** | 1.3751 | 1.1108 |
| Whitespace | 1.3311 | 1.3890 | 1.1341 |
| Unigram | 1.3260 | 1.3876 | 1.1417 |
| Entropy | 1.3259 | 1.3929 | 1.1454 |
| Gumbel | 1.3323 | 1.3890 | 1.1434 |

BPC is comparable within a language, not across languages.

1. **With a 5,000-step schedule, dynamic pooling does not beat vanilla, even in
   Indonesian.** Part of the gap between Phase B and Phase D is training length.
2. **The deficit grows with the number of passes over the corpus.** The mean deficit of
   the dynamic variants against vanilla is +0.001 BPC for Indonesian (0.28 epochs),
   +0.009 for text8 (0.91), +0.019 for Javanese (1.31) and +0.038 for Sundanese (2.12).
3. **It is not overfitting by the dynamic models.** On Sundanese, they also trail
   vanilla on the training data, by more than on validation. A plausible explanation:
   vanilla runs 12 layers at full character resolution, the hourglass only 4, and with a
   small, repeated corpus the capacity to memorize character-level patterns matters more
   than the efficiency of shortening.
4. **Language and corpus size are still confounded.** The discriminating test, an
   Indonesian subset the size of the Sundanese corpus, is listed under future work.
5. **Learned segmentations behave the same in all three languages.** Gumbel's boundary
   statistics are again stable by step 500, and the Unigram predictor misses about a
   quarter of tokenizer boundaries.

Full summary (in Indonesian): [`results/fase_d/ringkasan-fase-d.md`](results/fase_d/ringkasan-fase-d.md).

## What this means for latent tokenization

- **Supervision from a tokenizer carries the tokenizer's bias**, including its premium
  on regional languages, into a model that no longer uses a tokenizer.
- **End-to-end segmentation (Gumbel) matches tokenizer supervision in BPC, but its
  boundaries depend on the seed, their statistics settle early in training, and they
  carry no linguistic meaning.**
  If latent units are meant to be interpretable or to transfer across languages, they
  need an inductive bias beyond a prior on how many boundaries there are.
- **The model's own uncertainty (entropy) yields the most morpheme-like units without
  any annotation**, but only for languages the model already knows.
- **The advantage of dynamic pooling depends on the data regime**, which matters for
  low-resource languages whose corpora must be repeated.

## Future work

Not run because the Colab compute budget ran out:

1. An Indonesian subset the size of the Sundanese corpus (38.7M characters), to separate
   the effect of corpus size from the effect of language. About 2.5 A100 hours.
2. Seeds 2 and 3 for Phase D, so differences between dynamic variants within a language
   can be tested.
3. Multilingual training (Indonesian plus regional languages), to test whether the
   deficit disappears when regional corpora no longer need to be repeated.
4. Toba Batak, postponed from the start.

## Cost

42 training runs, 33.6 hours of pure training time, 40 of them on an A100 40 GB, over
3.3 calendar days. Per-run times: [`results/durasi/`](results/durasi/ringkasan-durasi.md).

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
notebooks/      alur-lengkap.ipynb (whole pipeline, Phases A to D); arsip/ holds the notebooks used during the project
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
