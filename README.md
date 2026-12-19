# Tsegment

**An open-source Tibetan word segmenter (tokenizer) for classical, modern and colloquial text, with a public hand-checked test set.**

Tibetan writes no spaces between words. A tsek (་) separates syllables, but a word can be one syllable or several. Tsegment cuts Tibetan text into words.

> **Status:** the model is trained and scored. Packaging for `pip install` and the model upload are next.

## Results

Boundary F1 on benchmark v1 (900 hand-cut sentences, 300 per type). Details and caveats are in [docs/results.md](docs/results.md).

| Segmenter | Classical | Colloquial | Modern | All |
|---|---|---|---|---|
| Syllable (split at every tsek) | 0.776 | 0.833 | 0.753 | 0.779 |
| BERT-UPOS (Yasuoka) | 0.902 | 0.926 | 0.889 | 0.902 |
| Botok 1.1.7 | 0.954 | 0.940 | 0.899 | 0.925 |
| **Tsegment** | **0.972** | **0.993** | **0.968** | **0.975** |

The benchmark follows Tsegment's own rules ([docs/rules.md](docs/rules.md)), so part of the gap to other tools is a difference in rules.

## Why

Most Tibetan word segmentation today works from a dictionary and rules. That approach is fast and needs no training data. It cannot use context, though, and it struggles with words it has never seen. Those are common in modern and colloquial Tibetan.

Chinese, Japanese and Thai faced the same problem, and each moved from dictionary matching to learned models. Tsegment takes that route for Tibetan:

1. **A public test set.** Hand-checked sentences across classical, modern and colloquial Tibetan, so any segmenter can be measured the same way.
2. **A baseline.** Existing tools are scored on that test set.
3. **A learned model.** A Tibetan BERT is fine-tuned to label each syllable, with a dictionary as a helper.

Tsegment must stay free to use. It runs locally, with no paid API behind it.

## Repository layout

```
data/test/               hand-checked test sentences (JSONL)
data/devset/             159 news and colloquial sentences for tuning
docs/plan.md             project plan: phases, decisions, risks
docs/research.md         base models, datasets and prior work, with sources
docs/baselines.md        scores of the existing tools
docs/results.md          Tsegment's scores, and how to read them
docs/rules.md            segmentation rules and how sentences enter the benchmark
eval/score.py            scores a segmenter against the test set
scripts/draft_cuts.py    Botok's cut in the test-set format (for comparing tools)
scripts/prepare_bows.py  builds training data from Bo-word-segmentation-data
scripts/convert_bows.py  converts that data to the Tsegment rules
scripts/check_overlap.py checks benchmark sentences against the training data
scripts/review_sheet.py  turns drafts into a plain-text review sheet and reads it back
src/tsegment/            the segmenter: labels.py (syllable tags), encoding.py, segmenter.py
tests/check_labels.py    cut -> tags -> cut round trip on any data file
train/train.py           fine-tunes a Tibetan BERT on the converted data
train/colab.ipynb        runs data building and training on a free Colab GPU
```

## Training data

Training data comes from [WeBuddhist/Bo-word-segmentation-data](https://github.com/WeBuddhist/Bo-word-segmentation-data), used with permission. Only its human-reviewed rows are used. The SegPOS part is left out: it records no annotator or reviewer, and it closely matches Botok's own output.

```bash
git clone https://github.com/WeBuddhist/Bo-word-segmentation-data
python scripts/prepare_bows.py Bo-word-segmentation-data/output/dataset
python scripts/convert_bows.py
python scripts/unify_style.py
```

The first command writes `data/train/bows_train.jsonl` and `data/dev/bows_dev.jsonl`. The second converts them to the Tsegment rules ([docs/rules.md](docs/rules.md)) as `tsegment_train.jsonl` and `tsegment_dev.jsonl`: it cuts off glued punctuation, splits fused particles, and restores tseks missing in the source. Together they hold about 580,000 chunks in the test-set format: classical commentary, plus modern dictionary text full of technical vocabulary. Reviewer emails are not copied. The files are about 500 MB, so they are not stored in this repository.

The third command writes `tsegment_train_v2.jsonl` and `tsegment_dev_v2.jsonl`, which is what `train/train.py` reads. The source chunks come from many reviewers, and they cut the same word in different ways: one text writes `ཁྱེད་རང་`, the next `ཁྱེད་ རང་`. A model trained on that mix learns to guess the reviewer, and on short modern sentences it cuts everything apart. `unify_style.py` picks one cut per word, following the rules, and applies it everywhere. Its word lists are in [scripts/style_words.txt](scripts/style_words.txt). It changes about 258,000 of the 550,000 training chunks and never reads `data/test/`.

The dev set is for checking progress during training. The benchmark in `data/test/` stays separate and is never used for training.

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
| `drafted_by`, `reviewed_by` | Who drafted the cut and who checked it (benchmark rows) |

In `cut`:

- a **space** marks a word boundary
- a **`+`** marks an attached particle inside a syllable, for example `བདེ་བ+འི་`

Removing every space and `+` from `cut` must give back `raw` exactly (whitespace aside).

`data/test/sample.jsonl` holds a few rows that show the format. `data/test/drafts.jsonl` holds benchmark sentences waiting for review. Neither is a benchmark yet.

## Scoring

```bash
pip install -e ".[eval]"
python eval/score.py data/test/sample.jsonl --segmenter syllable
python eval/score.py data/test/sample.jsonl --segmenter botok
python eval/score.py reviewed.jsonl --segmenter file --pred-file other.jsonl   # agreement between two files
```

The script prints precision, recall and F1 for word boundaries, overall and for each text type, both with and without attached-particle splits. Splits inside a run of punctuation (`། །` vs `།།`) are not scored.

## Adding benchmark sentences

See [docs/rules.md](docs/rules.md). In short: cuts are drafted by following the rules (not with Botok, so reviewers aren't anchored to its answers), a native speaker reviews every row, and only reviewed rows enter the benchmark.

## License

[Apache-2.0](LICENSE)
