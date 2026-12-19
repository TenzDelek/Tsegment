# Results: Tsegment on benchmark v1

## The released model: `bert-small` (since version 0.3.0)

A BERT with 4 layers and width 256 (10.9M parameters, 44 MB), trained by `train/distill.py` to copy `ky-e3`, the earlier 434 MB model. Boundary F1 with particles:

| Segmenter | Classical | Colloquial | Modern | All | All, ids 1–500 | Moore & Li, words only | Syllables/s |
|---|---|---|---|---|---|---|---|
| Botok 1.1.7 | 0.954 | 0.940 | 0.899 | 0.925 | 0.921 | 0.704 | 8,300 |
| Tsegment, large (`ky-e3`) | 0.972 | 0.993 | 0.968 | 0.975 | 0.973 | 0.801 | 2,100 |
| **Tsegment (`bert-small`)** | **0.969** | **0.992** | **0.969** | **0.975** | **0.972** | **0.797** | **33,500** |

- **How it was chosen.** Four small models were trained. On the 29,680-row dev split of the training data they scored 0.9890 (`bert-small`), 0.9887 (`bilstm-2l`), 0.9885 (`bert-3l`) and 0.9863 (`bilstm`), against 0.9890 for `ky-e3`. `bert-small` was picked on those scores and on its speed.
- **The benchmark was scored once for `bert-small`** (2026-12-19), after it was chosen. The rule was set before scoring: replace the large model if the small one is within 0.005 of it. The other three small models were not scored on the benchmark.
- **On unfamiliar text it may be slightly weaker:** 0.797 against 0.801 on Moore & Li. The set has only 99 sentences, so the gap is not conclusive.
- Speed was measured on the 159 dev set sentences, on the CPU of an M3 Mac.

Everything below is about the large model, `ky-e3`.

# The large model: `ky-e3`

Scored 2026-12-19, once, with `eval/score.py` on `data/test/benchmark_v1.jsonl` (900 sentences, 300 per type).
The model is `ky-e3`: `KoichiYasuoka/bert-base-tibetan`, fine-tuned for one epoch on the unified training data plus news and colloquial sentences. The raw scorer output is in `eval/results/`.

The scores are boundary F1. "With particles" also counts the `+` splits before fused particles. "Words only" ignores them. The baselines are from `docs/baselines.md`.

## Full benchmark (ids 1–900)

| Segmenter | Classical | Colloquial | Modern | All (with particles) | All (words only) |
|---|---|---|---|---|---|
| Syllable (split at every tsek) | 0.776 | 0.833 | 0.753 | 0.779 | 0.811 |
| BERT-UPOS (Yasuoka) | 0.902 | 0.926 | 0.889 | 0.902 | 0.946 |
| Botok 1.1.7 | 0.954 | 0.940 | 0.899 | 0.925 | 0.929 |
| **Tsegment (ky-e3)** | **0.972** | **0.993** | **0.968** | **0.975** | **0.976** |

The type columns use the "with particles" view. Tsegment's precision is 0.956 and its recall 0.996: like the other tools, what it still gets wrong is mostly an extra cut inside a word.

Against Botok, Tsegment removes about two thirds of the boundary errors overall (F1 0.925 → 0.975). The gain is largest on modern text (0.899 → 0.968) and colloquial text (0.940 → 0.993), and smallest on classical text (0.954 → 0.972).

## Native-reviewed subset (ids 1–500)

| Segmenter | Classical | Colloquial | Modern | All (with particles) | All (words only) |
|---|---|---|---|---|---|
| Botok 1.1.7 | 0.947 | 0.944 | 0.898 | 0.921 | 0.925 |
| BERT-UPOS (Yasuoka) | 0.897 | 0.924 | 0.884 | 0.897 | 0.941 |
| **Tsegment (ky-e3)** | **0.967** | **0.991** | **0.968** | **0.973** | **0.973** |

The subset gives the same picture as the full benchmark.

## Moore & Li 2026 (outside data, other rules)

99 Lhasa news-speech utterances, cut under Moore & Li's rules, which join more syllables into one word than ours do and do not mark fused particles.

| Segmenter | All (with particles) | All (words only) |
|---|---|---|
| Syllable | 0.603 | 0.603 |
| Botok 1.1.7 | 0.661 | 0.704 |
| BERT-UPOS (Yasuoka) | 0.768 | 0.768 |
| **Tsegment (ky-e3)** | 0.752 | **0.801** |

On whole words Tsegment is the best of the four. In the "with particles" view BERT-UPOS is ahead: this gold never splits a fused particle, so every `+` that Tsegment writes counts as an error there.

## How to read these numbers

- **The rules are ours.** The benchmark and the training data both follow `docs/rules.md`. Botok follows its own word list, so part of its gap is a difference in rules, not a Botok error. The Moore & Li table is the check under someone else's rules.
- **The colloquial score is the most favourable one.** The benchmark's colloquial sentences and the colloquial training sentences were written by the same author (Claude). Training sentences that share half of their 4-grams with a benchmark row were left out, but the vocabulary and sentence patterns are close. Real chat or transcribed speech will score lower than 0.993.
- **The news training sentences come from Voice of Tibet**, which is also the source of 16 of the 300 modern benchmark rows. Near-duplicates of benchmark rows were left out the same way.
- **The benchmark was not used for tuning.** Word lists, training rows and model choice were decided on the training data and on the dev set (`data/devset/`): there ky-e2 scored 0.971 and ky-e3 0.988, against Botok's 0.916.
- Rows 501–900 of the benchmark have not been reviewed by a native speaker, and no second annotator has cut a sample yet.

## Reproduce

```
python eval/score.py data/test/benchmark_v1.jsonl --segmenter tsegment --model tenzdelek/tsegment
python eval/score.py data/test/benchmark_v1.jsonl --segmenter botok
```
