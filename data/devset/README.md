# Tsegment dev set v1

159 sentences cut under `docs/rules.md`, for checking a model on news and colloquial text while it is being built.
It is separate from the benchmark (`data/test/`), which is scored once, at release.

| Type | Rows | Source |
|---|---|---|
| Modern | 86 (ids 1–86) | Voice of Tibet (vot.org), sentences that are not in the benchmark; each row records its article URL |
| Colloquial | 73 (ids 87–159) | Written for this dev set |

The format is the same as the benchmark's (`data/test/README.md`): `raw`, `cut`, `type`, `source`, `note`, `drafted_by`, `reviewed_by`.

## How it was made

- Claude drafted every cut by following `docs/rules.md`. `reviewed_by` is empty: no native speaker has reviewed these rows yet, so treat a difference of a few thousandths as noise.
- No row shares half or more of its 4-grams with a benchmark row or with a row of the training data (`scripts/check_overlap.py`).
- The news and colloquial training rows (`scripts/news_rows.py`, `scripts/colloquial_rows.py`) leave out every sentence that is close to a row here.

## Use

```
python eval/score.py data/devset/dev_v1.jsonl --segmenter botok
python eval/score.py data/devset/dev_v1.jsonl --segmenter tsegment --model models/ky-e2
```

## Scores (boundary F1, with particles)

| Tool | News | Colloquial | All |
|---|---|---|---|
| Syllable baseline | 0.764 | 0.847 | 0.791 |
| Botok | 0.904 | 0.939 | 0.916 |
| Tsegment ky-e1 (before the training data was unified) | 0.916 | 0.943 | 0.925 |
| Tsegment ky-e2 (unified training data) | 0.967 | 0.977 | 0.971 |
| Tsegment ky-e3 (plus news and colloquial training sentences) | 0.984 | 0.996 | 0.988 |

Some of the words that ky-e2 got wrong here went into the word lists for ky-e3, so the ky-e3 row is not an independent test. The benchmark is.
