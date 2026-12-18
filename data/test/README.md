# Tsegment benchmark v1

A hand-segmented test set for Tibetan word segmentation: 900 sentences, with 300 each of classical, modern and colloquial text.

**Never train or tune on this file.** Models are scored on it once, at release.

## Format

`benchmark_v1.jsonl` has one JSON object per line:

| Field | Meaning |
|---|---|
| `id` | 1–900 |
| `type` | `classical`, `modern` or `colloquial` |
| `source` | where the sentence comes from (with an article URL for news) |
| `raw` | the sentence as written |
| `cut` | the segmentation. A space is a word boundary. `+` marks a fused particle (འི ས ར འམ འང འོ), as in `བདེ་བ+འི་`. |
| `note` | the reason for a non-obvious decision, if any |
| `drafted_by` | who drafted the cut |
| `reviewed_by` | the native-speaker reviewer and date; empty if not reviewed |

Removing spaces and `+` from `cut` gives back `raw` without its spaces. Spaces in `raw` are always word boundaries.

The rules are in `docs/rules.md` (rules v1).

## Sources

| Type | Rows | Source |
|---|---|---|
| Classical | 300 | Public-domain works: ལྡེའུ་ཆོས་འབྱུང་ (13th c.) and བུ་སྟོན་ཆོས་འབྱུང་ (1322), e-texts from MonlamAI |
| Modern | 141 | VOA Tibetan (VOA-original stories only, public domain) |
| Modern | 143 | Tibet Times (tibettimes.net) |
| Modern | 16 | Voice of Tibet (vot.org) |
| Colloquial | 300 | Written for this benchmark |

Tibet Times and Voice of Tibet articles are copyrighted. They are used with permission (written confirmation pending), and each row records its article URL.

## How it was made

- Claude drafted every cut by following `docs/rules.md`, not Botok. Drafting from Botok output would bias the benchmark toward Botok.
- **Ids 1–500** were reviewed line by line by a native speaker (TenzDelek), who accepted 500 of 500 with almost no changes.
- **Ids 501–900** were drafted and checked the same way but not reviewed line by line. Report scores on both sets (all rows, and ids 1–500).
- Every sentence was checked against the training data with `scripts/check_overlap.py`. Sentences sharing 50% or more of their 4-grams with training text were replaced.
- `tests/check_labels.py` confirms that every cut converts to syllable labels and back.

## Baselines

See `docs/baselines.md`. Boundary F1 with particles: syllable baseline 0.779, Botok 0.925 (modern 0.899).
