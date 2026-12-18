# Baselines on benchmark v1

Scored 2026-12-19 with `eval/score.py` on `data/test/benchmark_v1.jsonl` (900 sentences, 300 per type).
The scores are boundary F1. "With particles" also counts the `+` splits before fused particles. "Words only" ignores them.

## Full benchmark (ids 1–900)

| Segmenter | Classical | Colloquial | Modern | All (with particles) | All (words only) |
|---|---|---|---|---|---|
| Syllable (split at every tsek) | 0.776 | 0.833 | 0.753 | 0.779 | 0.811 |
| Botok 1.1.7 | 0.954 | 0.940 | 0.899 | 0.925 | 0.929 |
| BERT-UPOS (Yasuoka) | 0.902 | 0.926 | 0.889 | 0.902 | 0.946 |

## Native-reviewed subset (ids 1–500)

| Segmenter | Classical | Colloquial | Modern | All (with particles) | All (words only) |
|---|---|---|---|---|---|
| Syllable | 0.768 | 0.832 | 0.750 | 0.772 | 0.804 |
| Botok 1.1.7 | 0.947 | 0.944 | 0.898 | 0.921 | 0.925 |
| BERT-UPOS (Yasuoka) | 0.897 | 0.924 | 0.884 | 0.897 | 0.941 |

The type columns use the "with particles" view.

BERT-UPOS is `KoichiYasuoka/bert-base-tibetan-upos`, the model that esupar wraps. It runs through `eval/score.py --segmenter upos`, which calls transformers directly rather than esupar. It never splits fused particles (འི ས ར …) off the syllable, so it loses recall in the "with particles" view. On whole words it is the strongest baseline: its "words only" score of 0.946 beats Botok's 0.929.

The two sets give nearly the same results, so the unreviewed rows (501–900) don't change the picture.

Botok skips 1 sentence (id 311). It drops the tsek after the precomposed letter གྷ (U+0F43), so its output no longer rebuilds the input, and the scorer leaves the row out.

## Where Botok goes wrong

Botok's precision is low and its recall is high. It mostly **splits too much** and rarely misses a boundary:

| Type | Extra splits | Missed splits |
|---|---|---|
| Modern | 911 | 94 |
| Colloquial | 213 | 102 |
| Classical | 206 | 79 |

The extra splits fall on compounds and names that are one word under our rules:

- **Modern:** ཨ་རི, བོད་མི, བོད་དོན, སྒྲིག་འཛུགས, རྒྱལ་སྤྱི, ལྷན་ཚོགས, རྒྱལ་ཚོགས, ཕྱི་ཟླ, གློག་བརྙན, ཚོགས་གཙོ, གཞུང་འབྲེལ
- **Colloquial:** ཁྱེད་རང, ཁ་པར, མོ་ཊ, སློབ་གྲྭ, ད་རིང, གློག་ཀླད, ལས་ཀ, ག་རེ, དུས་ཚོད
- **Classical:** དེ་བཞིན་གཤེགས་པ, རབ་ཏུ་བྱུང་བ, ཐེག་པ་ཆེན་པོ, and number words such as ལྔ་བརྒྱ

The gap is largest on modern text. This is the text type that Botok's dictionary covers least well, and the one Tsegment is built for.

Caveat: part of this gap comes from different rules, not from Botok errors. Botok follows its own word list, and the benchmark follows `docs/rules.md`. Most of the compounds above are standard dictionary words, so they are true misses for any segmenter meant to find words.

## Moore & Li 2026 (outside data)

The set is 100 Lhasa news-speech utterances from Moore & Li (arXiv 2610.27002), released under CC-BY-4.0 by `billingsmoore/tibetan-word-segmentation-ds` on Hugging Face. `scripts/convert_moore.py` converts it into our format, and the result is in `data/external/moore2026.jsonl`. One row (63) doesn't rebuild its raw text, so 99 are scored. The data follows Moore & Li's word rules, not ours, so treat these scores as secondary evidence.

| Segmenter | All (with particles) | All (words only) | Paper |
|---|---|---|---|
| Syllable | 0.603 | 0.603 | — |
| Botok 1.1.7 | 0.661 | 0.704 | 0.569 |
| BERT-UPOS (Yasuoka) | 0.768 | 0.768 | 0.693 |

**Does Botok reproduce 0.569? No, and the gap is in the Botok setup, not the scorer.**

- Our converted gold marks 41.0% of syllable gaps as word boundaries. The paper reports 41.1%, so the conversion matches.
- In our run, Botok marks 76.3% of the gaps. The paper reports 86.7%, so their Botok split more. That points to a different Botok version or configuration.
- Both tools score about 0.08–0.09 higher here than in the paper, and the ranking matches: syllable < Botok < BERT-UPOS.

Every tool scores far lower here than on benchmark v1. This set has long, run-on spoken utterances, and its rules join more syllables into one word than ours do. The recall of 0.97–1.00 shows that every tool over-splits relative to this gold.

## Still to do

- Tsegment itself is scored on this benchmark **once**, at release (Phase 7), alongside the three baselines above.
