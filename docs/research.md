# Research notes

Primary-source facts behind the choices in [plan.md](plan.md). Checked December 2026. Each claim links to its source. "Not found" means it was looked for and not found, not that it is false.

## 1. Base models

| Model | Licence | Architecture | Tokenizer and syllable fit | Notes |
|---|---|---|---|---|
| [`UTibetNLP/tibetan_bert`](https://huggingface.co/UTibetNLP/tibetan_bert) | Apache-2.0 | BERT-12, hidden 768, max 512, vocab 32,267 | WordPiece; [vocab](https://huggingface.co/UTibetNLP/tibetan_bert/raw/main/vocab.txt) entries are syllables without the tsek | Pretraining corpus released as `UTibetNLP/tibetan_news_classification`. Paper: Zhang et al., ICCIR 2022. **Shortlisted (clean provenance).** |
| [`KoichiYasuoka/bert-base-tibetan`](https://huggingface.co/KoichiYasuoka/bert-base-tibetan) | Apache-2.0 | BERT-12, hidden 768, max 512 ([config](https://huggingface.co/KoichiYasuoka/bert-base-tibetan/raw/main/config.json)) | WordPiece, vocab 29,849, `do_basic_tokenize: true` ([tokenizer_config](https://huggingface.co/KoichiYasuoka/bert-base-tibetan/raw/main/tokenizer_config.json)). The tsek is Unicode category Po, so the basic tokenizer splits on it and every syllable starts a new token | Derived from [`Pagewood/Tibetan-BERT-wwm`](https://huggingface.co/Pagewood/Tibetan-BERT-wwm). Checked again 2026-12-19: that model card and its repository ([Dslab-NLP/Tibetan-PLM](https://github.com/Dslab-NLP/Tibetan-PLM)) state no licence; the README says the models were released by Qinghai Normal University and Lanzhou University to help Tibetan NLP researchers and developers. **Used for Tsegment (upstream licence not stated).** |
| [`KoichiYasuoka/bert-base-tibetan-upos`](https://huggingface.co/KoichiYasuoka/bert-base-tibetan-upos) | Apache-2.0 | As above, token classification | Same | The "BERT-UPOS" segmenter scored by Moore & Li. **Baseline to beat.** |
| [`KoichiYasuoka/roberta-base-tibetan`](https://huggingface.co/KoichiYasuoka/roberta-base-tibetan) | CC-BY-SA-4.0 | RoBERTa-12, vocab 8,094 | Not checked | Share-alike licence. Not used. |
| [`openpecha/tibetan_RoBERTa_S_e6`](https://huggingface.co/openpecha/tibetan_RoBERTa_S_e6) | None stated | RoBERTa-6, 83.5M params ([config](https://huggingface.co/openpecha/tibetan_RoBERTa_S_e6/raw/main/config.json)) | Byte-level BPE, vocab 52k ([tokenizer.json](https://huggingface.co/openpecha/tibetan_RoBERTa_S_e6/raw/main/tokenizer.json)). Many tokens cross a syllable boundary or start with a vowel sign | No licence, and the pretraining data is not stated. Not used. |
| [`CMLI-NLP/TiBERT`](https://huggingface.co/CMLI-NLP/TiBERT) | "Academic research purposes only. Prohibited for any commercial…" | BERT-12, vocab 30,005 | SentencePiece unigram ([paper](https://arxiv.org/abs/2205.07303)) | Not compatible with Apache-2.0. Not used. |
| [`hfl/cino-base-v2`](https://huggingface.co/hfl/cino-base-v2) | Apache-2.0 | XLM-R base, 190M | Adds a 16k Tibetan SentencePiece to XLM-R ([paper](https://arxiv.org/pdf/2202.13558)) | The paper notes that CC-100 has no Tibetan and that the plain XLM-R tokenizer cannot handle Tibetan script. Possible later option. |
| [`cis-lmu/glot500-base`](https://huggingface.co/cis-lmu/glot500-base) | Apache-2.0 | XLM-R base, vocab 401k | SentencePiece | Includes `bod` from mixed-licence sources ([README](https://github.com/cisnlp/Glot500)). |

## 2. Datasets

| Resource | What | Licence | Use for Tsegment |
|---|---|---|---|
| [`billingsmoore/tibetan-word-segmentation-ds`](https://huggingface.co/datasets/billingsmoore/tibetan-word-segmentation-ds) | 100 Lhasa news-speech utterances (from the NICT-Tib1 test set) with columns `transcription` and `segmented_transcription`. One annotator, no written guideline, no agreement score ([paper](https://arxiv.org/html/2610.27002)) | CC-BY-4.0 | Secondary out-of-domain test. Never used for training. |
| [ACTib v2.0](https://zenodo.org/record/3951503) | Large Classical corpus, **automatically** segmented (Botok plus a tagger) | CC-BY-4.0 | Silver data only. Not gold. |
| [Classical Tibetan Annotation Manual II](https://doi.org/10.5281/zenodo.7880130) | Segmentation and POS guideline | CC-BY-4.0 | Reference when writing [rules.md](rules.md). |
| [`tibetan-nlp/classical-tibetan-corpus`](https://github.com/tibetan-nlp/classical-tibetan-corpus) | 5 hand-POS-tagged Classical texts in CoNLL-U | No licence file | Reference only. |
| [Esukhia/Corpora](https://github.com/Esukhia/Corpora) | Mixed corpora, including Nanhai | CC-BY-4.0 | How each part was segmented is not verified. |
| UD Tibetan treebank | None exists ([UD](https://universaldependencies.org/)) | n/a | n/a |
| WeBuddhist/Bo-word-segmentation-data | Source of our training data; human-reviewed CSV part only | Used with permission. The repo is not publicly reachable now (GitHub API 404). | Training and dev data (Phase 3). |

## 3. Prior learned segmenters

| Work | Method | Data | Reported result | Code |
|---|---|---|---|---|
| [Liu et al. 2011](https://aclanthology.org/Y11-1018/) | CRF syllable tagging | 131,903 **machine-segmented** training sentences | F 95.12% | Not found |
| [TIP-LAS](https://github.com/liyc7711/tip-las) | Perceptron | Not stated | 1st place, CIPS 2017 evaluation | Research only; commercial use by negotiation |
| [Meelen & Hill 2017](https://journalpub.escholarship.org/himalayanlinguistics/article/34987/galley/26090/download) | Memory-based tagger plus rules | About 377k hand-corrected Classical syllables | 93.0% syllable-tag accuracy | Released under a CC licence |
| [Meelen, Roux & Hill 2021](https://doi.org/10.1145/3409488) | Rules, memory-based and neural | BDRC / ACTib | 91.99% pipeline accuracy (not segmentation F1) | Botok-based |
| Wang & Yang 2018; Duanzhu et al. 2021; [Li et al. 2022](https://doi.org/10.1145/3511600) | BiLSTM/CRF variants | About 160k sentences (Duanzhu) | F1 94.1 / 94.11 / 92.31, as cited in [Brown 2024](https://aclanthology.org/2024.eurali-1.2.pdf) | Not found |
| [Brown 2024](https://aclanthology.org/2024.eurali-1.2/) | Word2Vec plus a windowed classifier | UVA Spoken Corpus, about 70k sentences | 96.87% accuracy (not F1) | Not found |
| [Moore & Li 2026](https://arxiv.org/html/2610.27002) | Compares Botok, BERT-UPOS and LLMs on the 100-utterance gold set | n/a | Boundary F1: Botok 0.569, BERT-UPOS 0.693, Gemini 0.799 | Dataset above |

**These numbers are not comparable with each other.** The test data differs, the guidelines differ, and the training data is often machine-segmented. There is no open, hand-segmented benchmark covering modern and colloquial Tibetan. That is the gap the Tsegment benchmark fills.

## 4. The "Botok cuts too often" claim

[Moore & Li 2026](https://arxiv.org/html/2610.27002), §III.B, Table 1:

| Segmenter | Share of syllable gaps marked as boundaries | κ | Boundary F1 |
|---|---|---|---|
| Human | 41.1% | n/a | n/a |
| Botok | 86.7% | 0.027 | 0.569 |
| BERT-UPOS | 67.5% | 0.372 | 0.693 |
| Gemini | 42.4% | 0.656 | 0.799 |

The paper says Botok "keeps an unrecognized syllable as a separate token". It does not use the word "over-segments". Its own caveats: one annotator, news speech, Lhasa dialect only. The rounded "87% vs 41%" figures appear in [arXiv 2610.13398](https://arxiv.org/html/2610.13398v1).

## Tokenizer check on our data (2026-12-18)

Both tokenizers were loaded with `AutoTokenizer.from_pretrained` (transformers 5.27) and run on 200k tokens of `data/dev/tsegment_dev.jsonl`. Both split each syllable from its tsek, so a syllable is usually one token.

| Model | [UNK] rate | Example |
|---|---|---|
| `KoichiYasuoka/bert-base-tibetan` | 0.0% | `མིའི` → `མིའི` |
| `UTibetNLP/tibetan_bert` | 2.5% | `མིའི` → `[UNK]` |

Note: in transformers 5, `BertTokenizer(vocab_file=...)` silently loads no vocabulary, so every token becomes [UNK]. Use `from_pretrained` with the model folder.
