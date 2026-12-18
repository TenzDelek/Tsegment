# Tsegment

**An open-source Tibetan word segmenter (tokenizer) for classical, modern and colloquial text, with a public hand-checked test set.**

Tibetan writes no spaces between words. A tsek (་) separates syllables, but a word can be one syllable or several. Tsegment cuts Tibetan text into words.

> **Status:** early stage. The test set and the scoring script come first. The model comes after.

## Why

Most Tibetan word segmentation today works from a dictionary and rules. That approach is fast and needs no training data. It cannot use context, though, and it struggles with words it has never seen. Those are common in modern and colloquial Tibetan.

Chinese, Japanese and Thai faced the same problem, and each moved from dictionary matching to learned models. Tsegment takes that route for Tibetan:

1. **A public test set.** Hand-checked sentences across classical, modern and colloquial Tibetan, so any segmenter can be measured the same way.
2. **A baseline.** Existing tools are scored on that test set.
3. **A learned model.** A Tibetan BERT is fine-tuned to label each syllable, with a dictionary as a helper.

Tsegment must stay free to use. It runs locally, with no paid API behind it.

## Repository layout

```
data/test/     hand-checked test sentences (JSONL)
eval/score.py  scores a segmenter against the test set
src/tsegment/  the segmenter (work in progress)
```

## Test set format

One JSON object per line:

```json
{"id": 3, "type": "modern", "source": "...", "raw": "སློབ་གྲྭའི་སློབ་ཕྲུག་ཚོས་...", "cut": "སློབ་གྲྭ+འི་ སློབ་ཕྲུག་ ཚོ+ས་ ...", "note": ""}
```

| Field | Meaning |
|---|---|
| `id` | Unique number |
| `type` | `classical`, `modern` or `colloquial` |
| `source` | Where the sentence came from |
| `raw` | The original sentence, unchanged |
| `cut` | The same sentence, segmented |
| `note` | Open questions about the cut |

In `cut`:

- a **space** marks a word boundary
- a **`+`** marks an attached particle inside a syllable, for example `བདེ་བ+འི་`

Removing every space and `+` from `cut` must give back `raw` exactly (whitespace aside).

`data/test/sample.jsonl` holds a few **draft** rows that show the format. They have not been reviewed yet and are not a benchmark.

## Scoring

```bash
pip install -e ".[eval]"
python eval/score.py data/test/sample.jsonl --segmenter syllable
python eval/score.py data/test/sample.jsonl --segmenter botok
```

The script prints precision, recall and F1 for word boundaries, overall and for each text type, both with and without attached-particle splits.

## License

[Apache-2.0](LICENSE)
