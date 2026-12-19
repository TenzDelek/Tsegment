# Tsegment (ཚེག་མེན)

**Tibetan word segmenter (tokenizer) for classical, modern and colloquial text.**

Tibetan writes no spaces between words. A tsek (་) separates syllables, but a word can be one syllable or several. Tsegment cuts Tibetan text into words.

## Install and use

```bash
pip install tsegment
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

The model ([tenzdelek/tsegment](https://huggingface.co/tenzdelek/tsegment), about 44 MB) is downloaded from the Hugging Face Hub on first use and runs on a CPU. To use a local folder or another model, call `tsegment.load("path/to/model")` first, or set the `TSEGMENT_MODEL` environment variable.

Until December 2026 the model was a 434 MB BERT. The current one is a small copy of it that scores the same on the benchmark and runs about 16 times faster on a CPU. The large one is still available: `hf download tenzdelek/tsegment --revision large --local-dir tsegment-large`, then `tsegment.load("tsegment-large")`.

From the command line:

```bash
tsegment "ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།"
tsegment < file.txt > cut.txt        # one text per line
```

### Your own words

The model sometimes cuts a name or a new foreign word in two. Give it a list of words to keep whole (version 0.2.0 or later):

```python
cut("ངས་ཡུ་ཊུབ་ལ་བལྟས་པ་ཡིན།")
# 'ང+ས་ ཡུ་ ཊུབ་ ལ་ བལྟས་པ་ ཡིན །'

cut("ངས་ཡུ་ཊུབ་ལ་བལྟས་པ་ཡིན།", words=["ཡུ་ཊུབ་"])
# 'ང+ས་ ཡུ་ཊུབ་ ལ་ བལྟས་པ་ ཡིན །'
```

For a longer list, use `WordList.from_file("words.txt")` (one word per line) as `words`, or `tsegment --words words.txt` on the command line. Fused particles are still split off a listed word, and a longer word that the model kept whole is not cut up. The list doesn't look at context, so use it for names and terms, not for everyday words.

In the output a space is a word boundary and `+` marks a fused particle (འི ས ར འམ འང འོ). What counts as a word is set out in [docs/rules.md](https://github.com/TenzDelek/Tsegment/blob/main/docs/rules.md).

## Results

Boundary F1 on benchmark v1 (900 hand-cut sentences, 300 per type). Details and caveats are in [docs/results.md](https://github.com/TenzDelek/Tsegment/blob/main/docs/results.md).

| Segmenter                      | Classical | Colloquial | Modern    | All       |
| ------------------------------ | --------- | ---------- | --------- | --------- |
| Syllable (split at every tsek) | 0.776     | 0.833      | 0.753     | 0.779     |
| BERT-UPOS (Yasuoka)            | 0.902     | 0.926      | 0.889     | 0.902     |
| Botok 1.1.7                    | 0.954     | 0.940      | 0.899     | 0.925     |
| **Tsegment**                   | **0.969** | **0.992**  | **0.969** | **0.975** |

The benchmark follows Tsegment's own rules, so part of the gap to other tools is a difference in rules.

Speed on an M3 Mac, CPU only: Tsegment about 33,500 syllables per second, Botok about 8,300.

## Why

Most Tibetan word segmentation today works from a dictionary and rules. That approach is fast and needs no training data. It cannot use context, though, and it struggles with words it has never seen. Those are common in modern and colloquial Tibetan.

Chinese, Japanese and Thai faced the same problem, and each moved from dictionary matching to learned models. Tsegment takes that route for Tibetan:

1. **A public test set.** Hand-cut sentences across classical, modern and colloquial Tibetan, so any segmenter can be measured the same way.
2. **Baselines.** Existing tools are scored on that test set ([docs/baselines.md](https://github.com/TenzDelek/Tsegment/blob/main/docs/baselines.md)).
3. **A learned model.** A Tibetan BERT is fine-tuned to label each syllable as the start or the inside of a word, with or without a fused particle. A small BERT (4 layers) then learns to copy it, and that small model is the one released.

Tsegment must stay free to use. It runs locally, with no paid API behind it.

## Architecture

How a sentence is cut:

<img src="https://raw.githubusercontent.com/TenzDelek/Tsegment/main/docs/img/how-it-cuts.png" alt="How a sentence is cut: split into syllables, tag each syllable with the BERT model, apply the fixed rules, join syllables into words" width="420">

`B` starts a word, `I` continues it, and `+P` means the syllable ends in a fused particle.

How the model is built and tested:

<img src="https://raw.githubusercontent.com/TenzDelek/Tsegment/main/docs/img/how-it-is-built.png" alt="How the model is built and tested: three kinds of training data and a base model go into training; the model is scored on benchmark v1" width="760">

## Repository layout

```
src/tsegment/            the package: segmenter.py, labels.py (syllable tags), encoding.py, wordlist.py
data/test/               benchmark v1: 900 hand-cut sentences (never trained on)
data/devset/             159 news and colloquial sentences for tuning
data/external/           Moore & Li's 100 utterances in our format
eval/score.py            scores a segmenter against a test file
eval/results/            the scorer's output for the released model
train/train.py           fine-tunes a Tibetan BERT
train/colab.ipynb        runs the training on a free Colab GPU
train/distill.py         trains small, fast models to copy Tsegment (colab_distill.ipynb runs it)
scripts/                 builds the training data and the benchmark tooling
tests/                   unit tests, and check_labels.py for data files
docs/rules.md            the segmentation rules
docs/baselines.md        scores of the existing tools
docs/results.md          Tsegment's scores, and how to read them
docs/research.md         base models, datasets and prior work, with sources
docs/plan.md             the project plan and its log
```

## Test set format

One JSON object per line. Here one is spread over several lines so it is easy to read:

```json
{
  "id": 3,
  "type": "modern",
  "source": "...",
  "raw": "སློབ་གྲྭའི་སློབ་ཕྲུག་ཚོས་...",
  "cut": "སློབ་གྲྭ+འི་ སློབ་ཕྲུག་ ཚོ+ས་ ...",
  "note": ""
}
```

| Field                       | Meaning                                                 |
| --------------------------- | ------------------------------------------------------- |
| `id`                        | Unique number                                           |
| `type`                      | `classical`, `modern` or `colloquial`                   |
| `source`                    | Where the sentence came from                            |
| `raw`                       | The original sentence, unchanged                        |
| `cut`                       | The same sentence, segmented                            |
| `note`                      | Open questions about the cut                            |
| `drafted_by`, `reviewed_by` | Who drafted the cut and who checked it (benchmark rows) |

In `cut`:

- a **space** marks a word boundary
- a **`+`** marks an attached particle inside a syllable, for example `བདེ་བ+འི་`

Removing every space and `+` from `cut` must give back `raw` exactly (whitespace aside).

The benchmark is `data/test/benchmark_v1.jsonl` ([data/test/README.md](https://github.com/TenzDelek/Tsegment/blob/main/data/test/README.md)). `data/test/sample.jsonl` holds a few rows that show the format.

## License

[Apache-2.0](https://github.com/TenzDelek/Tsegment/blob/main/LICENSE)
