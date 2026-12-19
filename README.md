# Tsegment

**An open-source Tibetan word segmenter (tokenizer) for classical, modern and colloquial text, with a public hand-checked test set.**

Tibetan writes no spaces between words. A tsek (་) separates syllables, but a word can be one syllable or several. Tsegment cuts Tibetan text into words.

> **Status:** version 0.1. The model is trained and scored. Until it is uploaded to the Hugging Face Hub, pass your own model folder to `load()`.

## Install and use

```bash
pip install git+https://github.com/TenzDelek/Tsegment
```

```python
from tsegment import segment, cut

segment("ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།")
# ['ང་', 'ཚོ་', 'སློབ་གྲྭ', 'ར་', 'འགྲོ་', 'གི་', 'ཡིན', '།']

segment("ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།", particles=False)
# ['ང་', 'ཚོ་', 'སློབ་གྲྭར་', 'འགྲོ་', 'གི་', 'ཡིན', '།']

cut("ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།")
# 'ང་ ཚོ་ སློབ་གྲྭ+ར་ འགྲོ་ གི་ ཡིན །'
```

The model (about 430 MB) is downloaded from the Hugging Face Hub on first use and runs on a CPU. To use a local folder or another model, call `tsegment.load("path/to/model")` first, or set the `TSEGMENT_MODEL` environment variable.

From the command line:

```bash
tsegment "ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།"
tsegment < file.txt > cut.txt        # one text per line
```

In the output a space is a word boundary and `+` marks a fused particle (འི ས ར འམ འང འོ). What counts as a word is set out in [docs/rules.md](docs/rules.md).

## Results

Boundary F1 on benchmark v1 (900 hand-cut sentences, 300 per type). Details and caveats are in [docs/results.md](docs/results.md).

| Segmenter | Classical | Colloquial | Modern | All |
|---|---|---|---|---|
| Syllable (split at every tsek) | 0.776 | 0.833 | 0.753 | 0.779 |
| BERT-UPOS (Yasuoka) | 0.902 | 0.926 | 0.889 | 0.902 |
| Botok 1.1.7 | 0.954 | 0.940 | 0.899 | 0.925 |
| **Tsegment** | **0.972** | **0.993** | **0.968** | **0.975** |

The benchmark follows Tsegment's own rules, so part of the gap to other tools is a difference in rules.

## Why

Most Tibetan word segmentation today works from a dictionary and rules. That approach is fast and needs no training data. It cannot use context, though, and it struggles with words it has never seen. Those are common in modern and colloquial Tibetan.

Chinese, Japanese and Thai faced the same problem, and each moved from dictionary matching to learned models. Tsegment takes that route for Tibetan:

1. **A public test set.** Hand-cut sentences across classical, modern and colloquial Tibetan, so any segmenter can be measured the same way.
2. **Baselines.** Existing tools are scored on that test set ([docs/baselines.md](docs/baselines.md)).
3. **A learned model.** A Tibetan BERT is fine-tuned to label each syllable as the start or the inside of a word, with or without a fused particle.

Tsegment must stay free to use. It runs locally, with no paid API behind it.

## Repository layout

```
src/tsegment/            the package: segmenter.py, labels.py (syllable tags), encoding.py
data/test/               benchmark v1: 900 hand-cut sentences (never trained on)
data/devset/             159 news and colloquial sentences for tuning
data/external/           Moore & Li's 100 utterances in our format
eval/score.py            scores a segmenter against a test file
eval/results/            the scorer's output for the released model
train/train.py           fine-tunes a Tibetan BERT
train/colab.ipynb        runs the training on a free Colab GPU
scripts/                 builds the training data (see below) and the benchmark tooling
tests/                   unit tests, and check_labels.py for data files
docs/rules.md            the segmentation rules
docs/baselines.md        scores of the existing tools
docs/results.md          Tsegment's scores, and how to read them
docs/research.md         base models, datasets and prior work, with sources
docs/plan.md             the project plan and its log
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

Two smaller files add the kinds of text the source lacks:

```bash
python scripts/news_rows.py --model models/ky-e2   # news sentences, cut by a model and then corrected
python scripts/colloquial_rows.py                  # colloquial sentences built from hand-cut pieces
python train/train.py --out models/run --extra data/train/news_silver.jsonl:3 data/train/colloquial_rows.jsonl:2
```

`news_rows.py` reads `data/train/news_raw.json`, a list of `{"raw", "url"}` news sentences that is not stored here. Both scripts leave out any sentence close to a benchmark or dev set row.

`tsegment_dev_v2.jsonl` and `data/devset/` are for checking progress. The benchmark in `data/test/` stays separate and is never used for training or tuning.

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

The benchmark is `data/test/benchmark_v1.jsonl` ([data/test/README.md](data/test/README.md)). `data/test/sample.jsonl` holds a few rows that show the format.

## Scoring

```bash
pip install -e ".[eval]"
python eval/score.py data/test/sample.jsonl --segmenter syllable
python eval/score.py data/test/sample.jsonl --segmenter botok
python eval/score.py data/test/benchmark_v1.jsonl --segmenter tsegment --model path/to/model
python eval/score.py reviewed.jsonl --segmenter file --pred-file other.jsonl   # agreement between two files
```

The script prints precision, recall and F1 for word boundaries, overall and for each text type, both with and without attached-particle splits. Splits inside a run of punctuation (`། །` vs `།།`) are not scored.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

[Apache-2.0](LICENSE)
