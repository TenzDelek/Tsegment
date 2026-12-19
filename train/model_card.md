---
language:
- bo
license: apache-2.0
library_name: transformers
pipeline_tag: token-classification
base_model: KoichiYasuoka/bert-base-tibetan
tags:
- tibetan
- word-segmentation
- tokenizer
---

# Tsegment

A Tibetan word segmenter for classical, modern and colloquial text. Tibetan writes no spaces between words; Tsegment cuts a text into words and marks fused particles.

Code, benchmark and rules: https://github.com/TenzDelek/Tsegment

## Use

```bash
pip install tsegment
```

```python
from tsegment import segment, cut

segment("ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།")
# ['ང་', 'ཚོ་', 'སློབ་གྲྭ', 'ར་', 'འགྲོ་', 'གི་', 'ཡིན', '།']

cut("ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།")
# 'ང་ ཚོ་ སློབ་གྲྭ+ར་ འགྲོ་ གི་ ཡིན །'
```

The model runs on a CPU. Use it through the `tsegment` package, not through a plain `transformers` pipeline: the package splits the text into syllables, feeds them to the model, and turns the tags back into words.

## How it works

The model is a small BERT (4 layers, width 256, 10.9M parameters, 44 MB) with a token-classification head. It was trained to copy a larger Tsegment model, which is `KoichiYasuoka/bert-base-tibetan` fine-tuned on the data below. The larger one (434 MB) is kept in this repository under the revision `large`. Each syllable gets one of four tags: `B` (starts a word), `I` (inside a word), and `B+P` / `I+P` for a syllable that also carries a fused particle (འི ས ར འམ འང འོ), which is then split off: `བདེ་བའི་` becomes `བདེ་བ` + `འི་`. Runs of digits and of non-Tibetan letters are kept whole by rule.

What counts as a word is written down in the [segmentation rules](https://github.com/TenzDelek/Tsegment/blob/main/docs/rules.md).

## Results

Boundary F1 on Tsegment benchmark v1: 900 hand-cut sentences, 300 each of classical, modern and colloquial Tibetan.

| Segmenter | Classical | Colloquial | Modern | All |
|---|---|---|---|---|
| Syllable (split at every tsek) | 0.776 | 0.833 | 0.753 | 0.779 |
| BERT-UPOS (Yasuoka) | 0.902 | 0.926 | 0.889 | 0.902 |
| Botok 1.1.7 | 0.954 | 0.940 | 0.899 | 0.925 |
| **Tsegment** | **0.969** | **0.992** | **0.969** | **0.975** |
| Tsegment, large version | 0.972 | 0.993 | 0.968 | 0.975 |

On the 100 utterances of Moore & Li (2026), which follow other rules, Tsegment scores 0.797 on whole words (the large version 0.801, Botok 0.704, BERT-UPOS 0.768).

On the CPU of an M3 Mac it cuts about 33,500 syllables per second, against about 8,300 for Botok and 2,100 for the large version.

Read these numbers with care:

- The benchmark follows Tsegment's own rules. Part of the gap to other tools is a difference in rules, not an error of theirs.
- The colloquial score is the most favourable one: the colloquial benchmark sentences and the colloquial training sentences were written by the same author. Real chat or transcribed speech will score lower.
- The benchmark was not used for training or tuning, and was scored once for each of the two versions.

The full tables are in [docs/results.md](https://github.com/TenzDelek/Tsegment/blob/main/docs/results.md).

## Training data

- About 550,000 human-reviewed chunks from [WeBuddhist/Bo-word-segmentation-data](https://github.com/WeBuddhist/Bo-word-segmentation-data) (classical commentary and modern dictionary text), used with permission, converted to the Tsegment rules and made consistent: the source cuts many words in more than one way.
- About 10,400 news sentences, cut by an earlier model and then corrected with word lists and rules.
- 6,000 colloquial sentences built from hand-cut pieces.

The training data is not published. The large version was trained for one epoch (batch size 32, learning rate 5e-5). The small one was trained on the same data for three epochs (batch size 64, learning rate 5e-4): 70% of its loss comes from the large model's probabilities and 30% from the tags in the data. Its syllable embeddings start as a projection of the large model's.

## Limits

- It follows one set of rules. If you need Botok's or another convention, the cuts will differ in systematic ways.
- Rare compounds and foreign names are sometimes cut in two.
- Text with many spelling errors, and mixed Tibetan–Chinese or Tibetan–English text, were not tested.
- Input longer than 510 tokens is cut into windows without overlap, so a word at a window edge can be cut wrongly.

## Licence and provenance

The code and this model are released under Apache-2.0. The base model of the large version, `KoichiYasuoka/bert-base-tibetan`, is published under Apache-2.0 and is derived from [`Pagewood/Tibetan-BERT-wwm`](https://huggingface.co/Pagewood/Tibetan-BERT-wwm) (Qinghai Normal University and Lanzhou University), whose model card states no licence.
