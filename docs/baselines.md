# Baselines on benchmark v1

Scored 2026-12-19 with `eval/score.py` on `data/test/benchmark_v1.jsonl` (900 sentences, 300 per type).
The scores are boundary F1. "With particles" also counts the `+` splits before fused particles. "Words only" ignores them.

## Full benchmark (ids 1–900)

| Segmenter | Classical | Colloquial | Modern | All (with particles) | All (words only) |
|---|---|---|---|---|---|
| Syllable (split at every tsek) | 0.776 | 0.833 | 0.753 | 0.779 | 0.811 |
| Botok 1.1.7 | 0.954 | 0.940 | 0.899 | 0.925 | 0.929 |

## Native-reviewed subset (ids 1–500)

| Segmenter | Classical | Colloquial | Modern | All (with particles) | All (words only) |
|---|---|---|---|---|---|
| Syllable | 0.768 | 0.832 | 0.750 | 0.772 | 0.804 |
| Botok 1.1.7 | 0.947 | 0.944 | 0.898 | 0.921 | 0.925 |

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

## Still to do (plan Phase 5)

- Add an esupar / Yasuoka BERT-UPOS segmenter option and score it.
- Score the Moore et al. 100-utterance set, and check that Botok reproduces their 0.569 (`scripts/convert_moore.py`).
- Tsegment itself is scored on this benchmark **once**, at release (Phase 7).
