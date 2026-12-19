# Tsegment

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

The model ([tenzdelek/tsegment](https://huggingface.co/tenzdelek/tsegment), about 430 MB) is downloaded from the Hugging Face Hub on first use and runs on a CPU. To use a local folder or another model, call `tsegment.load("path/to/model")` first, or set the `TSEGMENT_MODEL` environment variable.

From the command line:

```bash
tsegment "ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།"
tsegment < file.txt > cut.txt        # one text per line
```

In the output a space is a word boundary and `+` marks a fused particle (འི ས ར འམ འང འོ). What counts as a word is set out in [docs/rules.md](docs/rules.md).

## Results

Boundary F1 on benchmark v1 (900 hand-cut sentences, 300 per type). Details and caveats are in [docs/results.md](docs/results.md).

| Segmenter                      | Classical | Colloquial | Modern    | All       |
| ------------------------------ | --------- | ---------- | --------- | --------- |
| Syllable (split at every tsek) | 0.776     | 0.833      | 0.753     | 0.779     |
| BERT-UPOS (Yasuoka)            | 0.902     | 0.926      | 0.889     | 0.902     |
| Botok 1.1.7                    | 0.954     | 0.940      | 0.899     | 0.925     |
| **Tsegment**                   | **0.972** | **0.993**  | **0.968** | **0.975** |

The benchmark follows Tsegment's own rules, so part of the gap to other tools is a difference in rules.

## Why

Most Tibetan word segmentation today works from a dictionary and rules. That approach is fast and needs no training data. It cannot use context, though, and it struggles with words it has never seen. Those are common in modern and colloquial Tibetan.

Chinese, Japanese and Thai faced the same problem, and each moved from dictionary matching to learned models. Tsegment takes that route for Tibetan:

1. **A public test set.** Hand-cut sentences across classical, modern and colloquial Tibetan, so any segmenter can be measured the same way.
2. **Baselines.** Existing tools are scored on that test set ([docs/baselines.md](docs/baselines.md)).
3. **A learned model.** A Tibetan BERT is fine-tuned to label each syllable as the start or the inside of a word, with or without a fused particle.

Tsegment must stay free to use. It runs locally, with no paid API behind it.

## Architecture

How a sentence is cut:

```mermaid
flowchart TD
    A["Input text<br/>སློབ་གྲྭར་འགྲོ།"] --> B["Split into syllables<br/>སློབ་ | གྲྭར་ | འགྲོ | །"]
    B --> C["Encode as BERT tokens<br/>long texts are cut into windows"]
    C --> D["Fine-tuned Tibetan BERT<br/>one tag per syllable: B | I+P | B | B"]
    D --> E["Fixed rules<br/>spaces in the input, numbers, non-Tibetan words"]
    E --> F["Join syllables into words<br/>སློབ་གྲྭ+ར་ འགྲོ །"]
    F --> G["cut(): one string"]
    F --> H["segment(): list of words"]
```

`B` starts a word, `I` continues it, and `+P` means the syllable ends in a fused particle.

How the model is built and tested:

```mermaid
flowchart TD
    W["WeBuddhist data<br/>human-reviewed rows"] --> P["Convert to the Tsegment rules,<br/>one cut per word"]
    N["News sentences<br/>cut by a model, then corrected"] --> T
    Q["Colloquial sentences<br/>built from hand-cut pieces"] --> T
    P --> T["train/train.py"]
    K["Base model<br/>KoichiYasuoka/bert-base-tibetan"] --> T
    T --> M["Tsegment model<br/>on the Hugging Face Hub"]
    M --> S["eval/score.py"]
    X["Benchmark v1<br/>900 sentences, never trained on"] --> S
    S --> R["Boundary F1"]
```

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

The benchmark is `data/test/benchmark_v1.jsonl` ([data/test/README.md](data/test/README.md)). `data/test/sample.jsonl` holds a few rows that show the format.

## License

[Apache-2.0](LICENSE)
