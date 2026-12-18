# Segmentation rules

These rules decide where one word ends and the next begins in the Tsegment
benchmark. Every cut in `data/test/` must follow them. When a new case comes
up, the decision is written here first, with an example, and then applied to
every sentence.

Status: **draft**. Only the format conventions are settled. The language
questions below are waiting for review.

## How sentences get into the benchmark

1. **Collect.** Put raw sentences in a text file, one per line. Note where they
   come from and whether we may publish them.
2. **Draft.** Let Botok make a first cut:
   ```bash
   python scripts/draft_cuts.py batch.txt --type modern --source "..." --start-id 101 >> data/test/drafts.jsonl
   ```
3. **Review.** Correct each `cut` by hand against these rules. Add a rule
   here whenever a decision is new. Put any doubt in `note`.
4. **Accept.** Move the reviewed row to `data/test/benchmark.jsonl` and clear
   the "DRAFT" note.
5. **Freeze.** At 500–1,000 reviewed sentences, tag the file as benchmark v1.
   Any later change makes a new version (v1.1, v2), never a silent edit.

Benchmark sentences are never used for training.

## Format conventions (settled)

| Rule | Example |
|---|---|
| A space marks a word boundary. | `སེམས་ཅན་ ཐམས་ཅད་` |
| The tsek stays with the syllable before it. | `བདེ་བ་ དང་` |
| `+` marks a particle attached inside a syllable. | `བདེ་བ+འི་`, `ལྡན་པ+ར་`, `ཚོ+ས་` |
| Punctuation is its own token, cut off from the word. | `ཡོད །` |
| Splits inside a run of punctuation are not scored. `། །` and `།།` count the same. | |
| Removing every space and `+` from `cut` must give back `raw` exactly. | |

## Language questions (open)

Each needs a decision and an example. These came from the draft sentences
and from comparing Botok with the reviewed Bo-word-segmentation-data.

### Verb endings and auxiliaries
- [ ] Is `བྱེད་ཀྱི་ཡོད` one word, or `བྱེད་ ཀྱི་ ཡོད`? (sample id 3)
- [ ] Is `གྱུར་ཅིག` one word, or `གྱུར་ ཅིག`? (sample id 2)
- [ ] Are `བཞིན་` and `ཡོད` separate words in `འགྲོ་བཞིན་ཡོད`? (sample id 4)
- [ ] Is a final `འོ` attached (`མཆི+འོ`) or part of the verb (`མཆིའོ`)? (sample id 1)

### Compounds and new words
- [ ] Are modern compounds one word: `གློག་ཀླད་`, `གཞི་གྲངས་`, `རྩིས་འཕྲུལ་`, `དྲ་རྒྱ`? (The reviewed data joins them, and Botok splits them.)
- [ ] Is `མི་བཟོས་རིག་ནུས་` one word, or `མི་བཟོས་ རིག་ནུས་`? (sample id 4)
- [ ] Is `ཁྱེད་རང་` one word? (sample id 6)
- [ ] General test: when is a phrase of two nouns one word? (For example: it has a meaning of its own, or it is in a dictionary.)

### Particles
- [ ] Is `ཕྱིར་` one word, or `ཕྱི+ར་`? (The reviewed data splits it, and Botok does not.)
- [ ] Is `ཡོངས་སུ་` one word, or `ཡོངས་ སུ་`? (The reviewed data splits it.)
- [ ] Is `སྐྱབས་སུ་` cut as `སྐྱབས་ སུ་`? (sample id 1)

### Colloquial
- [ ] `ཁོ་ན་གི་འདུག`: is it `ཁོ་ ན་ གི་ འདུག`? (Botok makes `ཁོ་ན་` one word.) (sample id 5)
- [ ] Is the sentence-final `གས` one word or `ག+ས`? (sample id 7)
- [ ] Is `ག་པར་` one word, or `ག་པ+ར་`? (sample id 6)

## Decisions

Write each decision here once it is made: the rule, one or two examples, and
the date.

<!-- Example:
### D1. Modern compounds are one word (2026-12-xx)
A compound that names one thing is one word, even if its parts are words too.
`གློག་ཀླད་`, `རྩིས་འཕྲུལ་`
-->
