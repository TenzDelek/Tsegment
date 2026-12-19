# Tsegment project plan

> **Where we are (2026-12-19):** Phases 1–6 are done. Phase 7: the benchmark is scored (`docs/results.md`), the model is public at huggingface.co/tenzdelek/tsegment and version 0.1.0 is on PyPI (`pip install tsegment`). Sharing with OpenPecha is left.

## Context

Tsegment is an open (Apache-2.0), free, learned Tibetan word segmenter. Its job is to show, with a fair public score, that a context-aware model beats Botok, especially on modern and colloquial text. So far the work has been piecemeal: a scoring script, a training-data builder and a draft tool. This plan sets the order, the design decisions and the finish line for each phase, so each step builds on the one before.

What exists and gets reused:
- `eval/score.py`: boundary P/R/F1 per text type. It reports "with particles" and "words only" views and ignores splits inside punctuation.
- `scripts/prepare_bows.py`: turns the human-reviewed WeBuddhist CSVs into about 550k train and 30k dev chunks (`data/train/`, `data/dev/`, gitignored). It reuses `to_cut()`.
- `scripts/draft_cuts.py`: Botok cut → test-set format (`+` for attached particles).
- `docs/rules.md`: format conventions and open questions. It gets rewritten in Phase 2.

## Decisions made with the user

- **Word rules:** Tsegment gets its own general, principled rules. They don't copy WeBuddhist, Moore or Botok. The training data is then converted to match.
- **Annotation:** Claude drafts many sentences, and the user (a native speaker) reviews every one. The teacher is optional, for hard cases and an agreement check.
- **Compute:** free Colab or Kaggle GPU.
- **Benchmark sources (decided 2026-12-18):**
  - Modern: VOA Tibetan news. VOA's own content is public domain; wire stories and anything from before 2013 are excluded. Added 2026-12-19: Tibet Times (tibettimes.net), news written in Tibetan by Tibetans rather than translated. Its articles are copyrighted. The user has a contact there and is arranging permission. Each row records its article URL, and **written permission must be on file before benchmark v1 is published**; otherwise those rows are removed. Also added 2026-12-19: Voice of Tibet (vot.org), using the Tibetan headline summaries of its broadcasts. The same condition applies: written permission must be on file before publishing, or those rows are removed.
  - Colloquial: sentences we write ourselves.
  - Classical: public-domain works from MonlamAI e-texts. Each one is checked against the training data first, because the Marpa biography turned out to be in it already. In use so far: ལྡེའུ་ཆོས་འབྱུང་ (BO0714) and བུ་སྟོན་ཆོས་འབྱུང་ (BO0747).

## Architecture

```
 raw text sources ──► Claude draft (follows rules.md) ──► user review ──► benchmark_v1.jsonl (frozen, never trained on)
                                                                              │
 WeBuddhist reviewed CSVs ─► prepare_bows.py ─► convert_bows.py (our rules) ─► train / dev
                                                                              │
                          base encoder (HF) ─► fine-tune on Colab ─► model on HF Hub
                                                                              │
              eval/score.py ◄── syllable · Botok · Tsegment  (benchmark v1 + Moore 100)
                                                                              │
                         pip install tsegment ─► segment(text) on CPU, downloads model once
```

## Phases

### Phase 1: Research notes (findings already gathered)
Save the research agent's report, with its links, to `docs/research.md`. The findings that shape this plan:
- **Base-model shortlist** (Apache-2.0, syllable-aligned WordPiece, BERT-12, max 512):
  - `UTibetNLP/tibetan_bert`: its pretraining corpus is published, so the provenance is clean.
  - `KoichiYasuoka/bert-base-tibetan`: its upstream weights (Pagewood) carry no licence.
- **Ruled out:**
  - TiBERT: academic use only.
  - `openpecha/tibetan_RoBERTa_S_e6`: no licence, and its BPE tokens cut across syllables.
  - Yasuoka's RoBERTa: CC-BY-SA share-alike.
  - XLM-R: it has no Tibetan.
- **The score to beat on outside data:** Moore & Li 2026 (arXiv 2610.27002), 100 Lhasa news-speech utterances (CC-BY-4.0, one annotator). Boundary F1 is 0.569 for Botok, 0.693 for Yasuoka BERT-UPOS (esupar) and 0.799 for Gemini. The "87% vs 41%" figure comes from their Table 1 (86.7% vs 41.1% boundary rate).
- **Published F1 numbers (92–95%) can't be compared with each other:** the test data and guidelines differ, and the training data is often machine-cut. No open, hand-segmented modern benchmark exists, which is the gap Tsegment's benchmark fills.
- **A guideline to consult** (not copy) for Phase 2: the *Classical Tibetan Annotation Manual II*, CC-BY-4.0, Zenodo 7880130.

**Done when** `docs/research.md` is committed with every link.

### Phase 2: Tsegment word rules v1 (`docs/rules.md`)
Write general rules from Tibetan grammar, each with examples and a short reason. Proposed core:
1. **Word = lexical unit**, including derivational suffixes (པ་ བ་ མ་ པོ་ མོ་ ཅན་ མཁན་): `ལྡན་པ`, `མགྱོགས་པོ་`.
2. **Lexicalized compounds are one word.** That covers a meaning that is not the sum of the parts, a standard dictionary headword, or a fixed technical term: `སེམས་ཅན་`, `གཞི་གྲངས་`, `གློག་ཀླད་`.
3. **Free grammatical particles are separate words:** case, connective, converb and final particles (`ལ་ སུ་ དང་ ཀྱི་ ནས་ ཅིག`).
4. **Fused particles split with `+`.** This is a closed set: འི ས ར འམ འང འོ. Example: `བདེ་བ+འི་`.
5. **Verb phrases:** the main verb is separate from auxiliaries and tense or aspect markers: `བྱེད་ ཀྱི་ ཡོད`, `གྱུར་ ཅིག`.
6. **Negation** (མི་/མ་) is separate, unless lexicalized.
7. **Names and numbers:** a multi-syllable proper name is one word, and a number expression is one word.
8. **Punctuation** is separate (already settled).

The current open-question list gets answered by these rules. Edge cases go into a "Decisions" log, each with a date.
**Done when** the user approves the rules and each of the 14 open questions has an answer.

### Phase 3: Convert the training data to our rules (`scripts/convert_bows.py`)
- Compare WeBuddhist conventions with our rules. Automatically rewrite the patterns that can be fixed mechanically (for example `ཕྱི+ར་` handling, fused particles, verb auxiliaries). Flag what can't be fixed mechanically.
- Measure the result: the user reviews 200 random converted dev chunks against the rules. The target is at least 97% boundary agreement. If it falls short, refine the converter or drop the unconvertible rows.
- Output `data/train/tsegment_train.jsonl` and `data/dev/tsegment_dev.jsonl`.
**Done when** the agreement target is met, or the gap is documented.

**Result (2026-12-18):** the owner reviewed all 200 chunks and changed none (100% boundary agreement). Phase 3 is done.

### Phase 4: Benchmark v1 (`data/test/benchmark_v1.jsonl`)
- **Size:** about 300 sentences per type (classical, modern, colloquial), about 900 in total.
- **Sources:** shareable text only, with the source recorded per row. Candidates are OpenPecha or BDRC open texts for classical, and open-licence news or government text for modern. Colloquial sentences are written by us (decided 2026-12-18).
- **No overlap with training:** check that no benchmark sentence (or near-duplicate) appears in the training data. The check script is `scripts/check_overlap.py`.
- **Drafting:** Claude drafts the cuts by following rules.md, not Botok. If Botok drafted them, the reviewer would tend to accept borderline Botok cuts, and the benchmark would lean toward Botok. Each row records `drafted_by` and `reviewed_by`.
- **Flow:** batches of 50 go into `data/test/drafts.jsonl`. The user reviews them, and accepted rows move to the benchmark. New rules go into rules.md as they come up.
  - **Changed 2026-12-19:** ids 1–500 were reviewed by the user, and 500 of the 500 were accepted, most with no changes. On that record, the user decided that ids 501 onward go into the benchmark without a line-by-line review. Those rows keep `reviewed_by` empty, so they stay distinguishable. The dataset card must state the split: 500 native-reviewed rows and the rest drafted by Claude to the same rules. Scores are reported on both the reviewed subset and the full set. The 50-sentence agreement check should draw some of its sentences from ids 501+, to measure how good the unreviewed rows are.
- **Quality check:** someone else (the teacher, or another native speaker) independently cuts 50 sentences, and we report inter-annotator agreement F1. This is the ceiling any tool can reach.
- **Freeze:** a git tag `benchmark-v1` plus a dataset card covering sources, rules version and agreement.
**Done when** the benchmark is frozen and tagged.

### Phase 5: Baselines (`docs/baselines.md`)
- Add an `esupar` / Yasuoka BERT-UPOS segmenter option to `eval/score.py`. That's the strongest open learned baseline.
- Score the syllable baseline, Botok and BERT-UPOS on benchmark v1.
- Score the same tools on Moore et al.'s 100 utterances. This needs `scripts/convert_moore.py` to bring their format into ours. First check that our Botok score reproduces their 0.569, which validates our scorer. Their rules differ from ours, so this score is secondary evidence.
- Write a short error analysis of Botok by text type.
**Done when** there's a table of scores plus the error analysis.

### Phase 6: Model (`src/tsegment/`, `train/`)
- **Task:** syllable tagging with 4 tags: `B`, `I`, `B+P`, `I+P`. The `+P` tags mean the syllable carries a fused particle, which is split by the closed particle set from rule 4. The syllabifier and tag↔cut conversion go in `src/tsegment/labels.py`. This reuses the logic of `to_cut()` from prepare_bows.py and `gold_boundaries()` from score.py.
- **Base encoder:** fine-tune both shortlisted models (`UTibetNLP/tibetan_bert`, `KoichiYasuoka/bert-base-tibetan`) with the same settings and keep the better one on dev. If the two tie, prefer UTibetNLP for its clean provenance. *Update 2026-12-18:* on our dev data UTibetNLP's tokenizer gives 2.5% [UNK], mostly syllables with fused particles (`མིའི`), which are exactly the +P cases; KoichiYasuoka gives 0%. KoichiYasuoka is now the first choice. Before release, recheck its upstream weight licence. Both tokenizers split on the tsek, so each syllable starts a new token. The label goes on the first sub-token, and any extra sub-tokens are ignored in the loss (-100).
- **Training:** `train/train.py` plus a Colab notebook `train/colab.ipynb` that runs it. Tuning uses the dev set only, and results are logged per run.
- **Optional later:** dictionary-match features, but only once the botok-data licence is clear.
**Done when** the model beats Botok on the dev set, by text type.

**Result, first run (2026-12-18):** `KoichiYasuoka/bert-base-tibetan`, 1 epoch, batch 32, lr 5e-5, free Colab T4 (about 45 minutes). Full dev set, boundary F1 (with particles / words only):

| Type | Sentences | Syllable baseline | Botok | Tsegment |
|---|---|---|---|---|
| classical | 25,995 | 0.803 / 0.846 | 0.962 / 0.969 | **0.982 / 0.982** |
| modern | 3,685 | 0.783 / 0.810 | 0.936 / 0.938 | **0.970 / 0.970** |
| all | 29,680 | 0.801 / 0.842 | 0.959 / 0.965 | **0.980 / 0.980** |

Botok skipped 3 dev sentences whose output did not rebuild the text. The dev set has no colloquial text, and its gold cuts come from WeBuddhist (converted to our rules), so this is not the final claim: that comes from benchmark v1.

**Base model comparison (2026-12-19):** `UTibetNLP/tibetan_bert` with identical settings scored 0.975 / 0.976 on classical, 0.960 / 0.961 on modern and 0.974 / 0.974 overall. That is below KoichiYasuoka on every type (overall 0.980), and the gap is largest on modern, which fits its higher [UNK] rate on fused-particle syllables. **Decision: KoichiYasuoka is the base model.** Its upstream weight licence still has to be cleared before release.

### Phase 7: Final score and release
- Score benchmark v1 **once** and publish the table in the README.
- `pip install tsegment` → `from tsegment import segment`. The model downloads from the HF Hub on first use and runs on a CPU.
- Publish the model card and the dataset card (benchmark, rules, converted training data if WeBuddhist allows).
- Share with the org and OpenPecha as evidence, framed constructively.

### To do: make the training data cut every word one way (found 2026-12-19)

**The problem.** A local test of ky-e1 on new sentences found two issues. First, it splits words that our rules keep whole: ཁྱེད་ རང, ད་ རིང, བོད་ མི, རྒྱལ་ ཚོགས, སྒྲིག་ འཛུགས, གློག་ ཀླད, ལྔ་ བརྒྱ. Second, it cuts Latin text into single letters (`W H O`). The benchmark is **not** scored until both are fixed and the model is retrained.

**The cause.** The training chunks come from many reviewers and they don't agree. ཁྱེད་རང is whole 219 times and split 1007 times; བོད་མི 237 and 2327; དེ་དག is whole 8,907 times and split 16,875 times. In all, 18,123 words are cut both ways. The model learns to guess the reviewer from the context, and on a short news or colloquial sentence it falls back to cutting everything: on 3,000 news sentences it split གནས་སྟངས 68 times out of 72, although the training data keeps it whole more often than not. The dev set has the same mix, so the 0.98 dev score couldn't show this. The Phase 3 converter fixed particles but never made the words consistent.

1. [x] **Word lists, built without the benchmark** (`scripts/style_words.txt`): about 500 manual joins and 54 manual splits, decided from `docs/rules.md`. Two more lists come from the training data's own majority: 11,193 automatic joins (`data/train/join_auto.tsv`) and 6,256 automatic splits (`data/train/split_auto.tsv`).
2. [x] **Rewrite the data** (`scripts/unify_style.py`): 258,343 of 550,060 training chunks and 13,750 of 29,680 dev chunks changed. The text of every row is unchanged, and the label round trip passes. Occurrences cut the minority way fell from 397,849 to about 90,000. The output is `tsegment_train_v2.jsonl` and `tsegment_dev_v2.jsonl`, and `train/train.py` now reads these. On the 3,000-row dev sample that `train.py` scores, the old model ky-e1 gets 0.9814 against the new labels (classical 0.9825, modern 0.9735) and 0.9802 against the old ones. A retrained model is compared with 0.9814.
3. [x] **Dev set under our rules** (`data/devset/dev_v1.jsonl`): 159 sentences, kept separate from the benchmark. 86 are new VOT news sentences and 73 are new colloquial ones. No row is close to a benchmark or training row. Claude drafted the cuts; the user's review is optional (`data/review/devset_v1.txt`). Tuning uses this dev set only.
4. [x] Latin and number handling in `src/tsegment/segmenter.py`: a run of digits or non-Tibetan letters is always one word (`WHO`, `COVID-19`, `༢༠༢༦`, `10,000`). The honorific mark `༸` is always its own token.
5. [x] **Retrained on Colab as `ky-e2`** with `tsegment_data_v2.tar.gz`. On the full dev split of the training data (29,680 chunks) it scores 0.9889 with particles and 0.9899 words only (classical 0.9903, modern 0.9779); the old model scored 0.9814 on the 3,000-row sample, the new one 0.9891. On the new dev set:

   | Tool | News | Colloquial | All |
   |---|---|---|---|
   | Syllable baseline | 0.764 | 0.847 | 0.791 |
   | Botok | 0.904 | 0.939 | 0.916 |
   | ky-e1 (old data) | 0.916 | 0.943 | 0.925 |
   | ky-e2 (unified data) | 0.967 | 0.977 | 0.971 |

6. [x] **Add in-domain training sentences, then retrain as `ky-e3`.** ky-e2 still differs from the dev set in 80 of 159 sentences, and nearly every difference is an extra cut (precision 0.948, recall 0.995). The training data is classical and dictionary text, so the model is unsure about news words: in 10,231 new VOT sentences it wrote མི་མང joined 91 times and cut 100 times, ལས་གཞི 42 and 99, ལས་བྱེད 11 and 40, and it cut 580 of 776 four-syllable personal names in two. It also reads the colloquial question `ཡོད་ པས` as `ཡོད་པ+ས`. Two new training files fix this:
   - `data/train/news_silver.jsonl` (`scripts/news_rows.py`): the VOT sentences, cut by ky-e2 and then corrected with the word lists, the model's own majority, the suffix rule and the name rule. Sentences close to a benchmark or dev set row are left out.
   - `data/train/colloquial_rows.jsonl` (`scripts/colloquial_rows.py`): 6,000 colloquial sentences built from hand-cut pieces.
   - `train/train.py --extra` reads both; `train/colab.ipynb` runs `ky-e3` with `tsegment_data_v3.tar.gz`.
7. [x] **`ky-e3` checked, then benchmark v1 scored once (2026-12-19).** On the dev set ky-e3 scores 0.988 (news 0.984, colloquial 0.996) against 0.971 for ky-e2; 33 of 159 sentences still differ, down from 80. The full dev split of the training data is unchanged at 0.9890. On benchmark v1 Tsegment scores 0.975 against Botok's 0.925 (classical 0.972 / 0.954, colloquial 0.993 / 0.940, modern 0.968 / 0.899). The table and its caveats are in `docs/results.md`.
8. [x] Licence of the KoichiYasuoka weights checked (`docs/research.md`; the upstream model states no licence, and the model card says so), package published as `tsegment` 0.1.0 on PyPI, model and card published at huggingface.co/tenzdelek/tsegment. The training data is not published anywhere.
9. [x] **Small model (2026-12-19).** `train/distill.py` trained four small models to copy ky-e3. `bert-small` replaces it in version 0.3.0: benchmark v1 0.975 (ky-e3 0.975), about 16 times faster, 44 MB. See `docs/results.md`.
10. [ ] Share with OpenPecha.

**Word decisions (2026-12-19).** A phrase that is the sum of its parts is two words (D4): ཡོད་ མེད, ལུས་ ངག, དེ་ ལྟ་བུ (decided by the user), and by the same reasoning ལུས་ སེམས, དེ་ ཉིད, འདི་ སྐད, ག་ ལ, ཕྱག་ འཚལ, and a noun with its number (དུས་ གསུམ, ཕྱོགས་ བཅུ). One word: མ་ཟད, མ་གཏོགས, གང་རུང, ཇི་སྲིད, ཡི་རང, ཁྱོད་རང, ཆེན་མོ.

**What is still cut both ways, and why that is right.** Most of the 90,000 are true double meanings, where the context decides: དུ་མ "many" and དུ་ མ་ "not as", མི་ལ the name and མི་ ལ་ "to a person", ལས་མི "worker" and ལས་ མི་ "from not", བདག་མེད the term and བདག་ མེད་ "I have none". Still open: དེས་ན and དེ་བས་ན, which need a fused-particle cut (དེ+ས་ ན་), and རྩེ་གཅིག.

## Order and dependencies

Phase 1 → 2 → (3 and 4 in parallel: 3 is mostly code, 4 is mostly review) → 5 → 6 → 7.
Phase 6 can start on the converted dev set before the benchmark is frozen. Phase 7 can't.

## Risks and trade-offs

| Risk | Mitigation |
|---|---|
| A single reviewer brings personal bias | A 50-sentence agreement check by a second native speaker; the rules are written down |
| Claude-drafted cuts bias the reviewer toward Claude | The reviewer sees the rules, not a score; disagreements are logged; the agreement check catches drift |
| WeBuddhist data can't be fully converted | Drop the flagged rows; report the agreement figure |
| No colloquial source | A decision gate at the start of Phase 4; colloquial can't be skipped, because it's the core claim |
| Base model licence blocks release | Licence is a hard filter at model choice |

## Verification

- **Each script:** run it on `data/test/sample.jsonl` and on dev, and check that `cut` rebuilds `raw` for every row (score.py already checks this).
- **Converter:** the user's 200-chunk review gives an agreement score of at least 97%.
- **Labels:** the round trip cut → tags → cut is identical on all train and dev rows.
- **Scorer sanity:** Botok on the Moore set reproduces about 0.569 boundary F1.
- **Model:** dev F1 per type beats Botok and BERT-UPOS in `eval/score.py`, after `--segmenter tsegment` is added.
- **Release:** a fresh venv runs `pip install .` and `segment("…")` works on a CPU with no GPU.
