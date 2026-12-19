# Tsegment segmentation rules

These rules decide where one word ends and the next begins. Every cut in the benchmark (`data/test/`) and in the converted training data must follow them. When a new case comes up, the decision is written in the [Decisions](#decisions) log, with an example, before it is applied.

**Version:** v1. **Status:** approved by the project owner (native speaker) on 2026-12-18. Refinements go in the [Decisions](#decisions) log.

## Principles

Three principles sit behind every rule. When two rules seem to conflict, they decide:

1. **Grammar decides the cut.** A word is one lexical unit, and a grammatical particle is its own word. The cut doesn't depend on any particular dictionary or tool.
2. **Consistency beats nuance.** When a rule would need guessing to apply, choose the version two careful annotators would make the same way. A cut that is always made the same way is worth more than a subtle cut made differently each time.
3. **The same rules for every register.** Classical, modern and colloquial text follow one rule set. Colloquial forms get rules only where they bring new particles or auxiliaries.

## Format

| Rule | Example |
|---|---|
| A space marks a word boundary. | `སེམས་ཅན་ ཐམས་ཅད་` |
| The tsek stays with the syllable before it. | `བདེ་བ་ དང་` |
| `+` marks a particle fused inside a syllable. | `བདེ་བ+འི་` |
| Punctuation is its own token. Splits inside a run of punctuation (`། །` vs `།།`) are not scored. | `ཡོད །` |
| Removing every space and `+` from `cut` must give back `raw` exactly. | n/a |

## Rules

### R1. A word is a lexical unit, including its derivational suffix
A noun, verb, adjective or adverb stays one word together with its suffixes: པ བ མ པོ བོ མོ ཅན མཁན པ་པོ ཅན་མ.
- `ལྡན་པ` · `མགྱོགས་པོ་` · `སློབ་ཕྲུག་` · `བྱེད་མཁན་`
- A nominalized verb is one word: `བྱེད་པ་`, `ཡོད་པ་`.

*Why:* these suffixes don't carry meaning on their own. They make the word.

### R2. A lexicalized compound is one word
A multi-syllable unit is one word if **any** of these holds:
- (a) its meaning is not just the sum of its parts (`སེམས་ཅན་` "sentient being", `ཁྱེད་རང་` "you");
- (b) it is a headword in a standard dictionary (Tsikchen / Monlam);
- (c) it is a fixed technical or modern term naming one concept (`གཞི་གྲངས་`, `གློག་ཀླད་`, `རྩིས་འཕྲུལ་`, `དྲ་རྒྱ`, `མི་བཟོས་རིག་ནུས་`).

If none holds, it is a phrase: cut it into its words (`ཆུ་ ཚ་པོ་`).

*Why:* a learned segmenter should find units of meaning, and new technical vocabulary is exactly where dictionary tools fail.

### R3. Free grammatical particles are separate words
Case markers, connectives, converbs, adverbializers and final or imperative particles stand alone when they are written as their own syllable:
`ཀྱི་ གྱི་ གི་ ཡི་ ཀྱིས་ གྱིས་ གིས་ ཡིས་ ལ་ ན་ ཏུ་ དུ་ སུ་ རུ་ ནས་ ལས་ དང་ ཅིང་ ཞིང་ ཤིང་ སྟེ་ ཏེ་ དེ་ ཀྱང་ ཡང་ འང་ ཅིག་ ཞིག་ ཤིག་ གམ་ ངམ་ …`
- `སྐྱབས་ སུ་` · `ཡོངས་ སུ་` · `གྱུར་ ཅིག`

The case marker is still cut off when the phrase looks fixed (`ཡོངས་ སུ་`). Rule R2 covers only words; it does not glue particles onto them.

### R4. A fused particle is split with `+`
When a particle is written fused into the last syllable of the word before it, split it with `+`. This is a closed set: **འི ས ར འམ འང འོ**.
- `བདེ་བ+འི་` · `ཚོ+ས་` · `ལྡན་པ+ར་` · `མཆི+འོ` · `ཕྱི+ར་` · `ག་པ+ར་`

The split happens **only** when that letter is a particle. A final ས or ར that belongs to the word itself is not split (`གས`, `ཡར་`, `ཕར་`).

*Why:* this is mechanical and consistent. The "words only" score ignores these splits, so register-specific habits don't affect the main comparison.

### R5. A verb phrase is cut into the verb, its auxiliaries and its particles
The main verb is one word. Tense, aspect and evidential auxiliaries (`ཡོད་ ཡིན་ འདུག་ རེད་ བཞིན་ མྱོང་ ཚར་ …`) and the particles that link them (`ཀྱི་ གི་ ནས་ …`) are each a separate word.
- `བྱེད་ ཀྱི་ ཡོད` · `འགྲོ་ བཞིན་ ཡོད` · `ཕེབས་ ཀྱི་ ཡིན` · `ན་ གི་ འདུག`

*Why:* auxiliaries combine freely, and the same verb takes many of them. Treating each combination as one word would make the word list endless.

### R6. A negation is separate unless lexicalized
`མི་` and `མ་` before a verb are separate words: `མི་ འགྲོ`, `མ་ བྱས`. When the result is lexicalized (rule R2), it stays one word: `མི་རྟག་པ`, `མ་རིག་པ`.

Note: in `མི་བཟོས་` the syllable `མི` means "person", not "not", so it is not a negation.

### R7. Names and numbers
A multi-syllable proper name is one word: `བཀྲ་ཤིས་`, `ལྷ་ས་`. A name plus a title or honorific is cut into words: `བཀྲ་ཤིས་ ལགས་`.

A number expression is one word (`བཅུ་གཉིས་`, `༡༩༥༩`). Digits stay together.

### R8. Punctuation
Shad, ornaments and other marks are separate from words (see Format).

## The 14 open questions, answered by these rules

| # | Case | Cut | Rule |
|---|---|---|---|
| 1 | `བྱེད་ཀྱི་ཡོད` | `བྱེད་ ཀྱི་ ཡོད` | R5 |
| 2 | `གྱུར་ཅིག` | `གྱུར་ ཅིག` | R3 |
| 3 | `འགྲོ་བཞིན་ཡོད` | `འགྲོ་ བཞིན་ ཡོད` | R5 |
| 4 | `མཆིའོ` | `མཆི+འོ` | R4 |
| 5 | `གློག་ཀླད་`, `གཞི་གྲངས་`, `རྩིས་འཕྲུལ་`, `དྲ་རྒྱ` | one word each | R2c |
| 6 | `མི་བཟོས་རིག་ནུས་` | one word | R2c (and R6 note) |
| 7 | `ཁྱེད་རང་` | one word | R2a |
| 8 | When are two nouns one word? | The R2 tests (a)–(c); otherwise cut | R2 |
| 9 | `ཕྱིར་` | `ཕྱི+ར་` | R4 |
| 10 | `ཡོངས་སུ་` | `ཡོངས་ སུ་` | R3 |
| 11 | `སྐྱབས་སུ་` | `སྐྱབས་ སུ་` | R3 |
| 12 | `ཁོ་ན་གི་འདུག` | `ཁོ་ ན་ གི་ འདུག` | R5 (ན = "be ill") |
| 13 | final `གས` | `གས` (one word, not `ག+ས`) | R4 |
| 14 | `ག་པར་` | `ག་པ+ར་` | R4 |

## How sentences get into the benchmark

1. **Collect** raw sentences from shareable sources, one per line. Record the source and licence.
2. **Draft:** Claude cuts them by following these rules, not with Botok, so the reviewer isn't anchored to Botok's answer. Rows go into `data/test/drafts.jsonl` with `drafted_by`.
3. **Review:** `scripts/review_sheet.py export` writes a plain-text sheet. A native speaker corrects every row there, and `review_sheet.py import` reads it back and fills `reviewed_by`. Any new decision goes in the log below.
4. **Accept:** the reviewed row moves to `data/test/benchmark_v1.jsonl`.
5. **Agreement check:** a second native speaker cuts 50 sentences independently, and we report the F1 between the two.
6. **Freeze:** at about 900 sentences, tag the file `benchmark-v1`. Any later change makes a new version.

Benchmark sentences are never used for training. `scripts/draft_cuts.py` (Botok drafts) stays only for comparing tools.

## Decisions

Add each decision here: number, date, rule, examples.

### D1. A fused ར that replaces a final འ is split too (2026-12-18)
`མཐར` is `མཐའ` + `ར`, so it is cut `མཐ+ར་`, the same as `ཐོག་མ+ར་`. Example: `བསླབ་པ་ མཐ+ར་ སོན་པ་`.

### D2. A space in the source is always a boundary (2026-12-18)
The scorer treats every space in `raw` as a boundary. `ཐེངས་༦༦ པ་` is therefore cut `ཐེངས་ ༦༦ པ་`, even though R7 would make the number one word.

### D3. Light verbs are separate words (2026-12-18)
A noun followed by a light verb is cut like any verb phrase (R5): `ངོ་རྒོལ་ བྱེད་`, `གསུང་ གནང་`.

### D4. Noun phrases that are just the sum of their parts are cut (2026-12-18)
A phrase whose meaning is the sum of its words is cut, even when it is a common term:
`ཆབ་སྲིད་ བཙོན་པ་`, `འགྲོ་བ་མི+འི་ ཐོབ་ཐང་`, `རྒྱ་ནག་ གཞུང་`. A fixed set phrase or abbreviation that names one thing is one word: `འཛིན་སྐྱོང་སྤེལ་གསུམ་`, `རྒྱ་གཞུང་`, `གཞུང་ཚབ་ཁང་`.

### D5. Names: titles, clans and particles stay outside the name (2026-12-18)
A personal or place name is one word, but a title before it, or a particle inside an institution's name, is cut off:
`དྲང་སྲོང་ སྲིན་བུ་རི+འི་`, `བོད་ ཀྱི་ སྨན་རྩིས་ཁང་`, `སྤེན་པ་ཚེ་རིང་ མཆོག་`. A book title is one word: `ཤེལ་དཀར་ཕྲེང་བ་`.
Where it is unclear whether a phrase is a name (`མཁར་ གཡུ་བུ`, `བྱེ་ཆུང་ ལྷ་སྟོན་`), cut it.

### D6. The future nominalizer རྒྱུ is its own word (2026-12-18)
`བྱ་ རྒྱུ+འི་`, `ཞུ་ རྒྱུ་ ཡིན`. A particle inside a fixed verb is still cut: `རབ་ ཏུ་ བྱུང་`.

### D7. Small cases settled in batch 2 (2026-12-18)
- `ལ་སོགས་པ` is two words: `ལ་ སོགས་པ་`.
- Fixed connectives are one word: `དེ་ནས་`, `དེ་ལྟར་`, `དེ་བཞིན་`.
- Negation that is part of the word stays inside it (R6): `མི་དགེ་བ་`.
- A title is one word (D5), but a fused particle inside it is still cut: `འབྲས་དཀར་ བསམ་པ+འི་ དོན་གྲུབ་`.
- Verb plus manner suffix is one word: `བྱེད་སྟངས་`. `འགོ་ཚུགས་` (begin) is one verb.


### D8. Cases settled while building the dev set (2026-12-19)
- The honorific mark `༸` is its own token (R8): `༸ གོང་ས་ མཆོག་`. The segmenter enforces this, because the training data almost never cuts it.
- A verb or noun with ཐབས, སྟངས or ལུགས is one word, as with `བྱེད་སྟངས་` (D7): `གཏོང་ཐབས་`, `ཡོད་ལུགས་`, `བྱུང་ལུགས་`.
- `ལྷག་པར་` (especially) is one word; the ར is no longer felt as a particle.
- A phrase that is the sum of its parts is two words (D4): `ཡོད་ མེད་`, `ལུས་ ངག་`, `དེ་ ལྟ་བུ་`.
- The plural markers ཚོ, དག and རྣམས are particles (R3) and are always separate, also after a pronoun: `ང་ ཚོ་`, `ཁོང་ ཚོ+ས་`, `མི་ ཚོ་`, `དེ་ དག་`. They attach to any noun or phrase (`དེབ་ འདི་ ཚོ་`), so they can't be listed as words, and the hand-cut training data separates `ང་ ཚོ` four times out of five.
- Fixed time and linking words are one word: `དེ་སྔོན་`, `དེ་རྗེས་`, `འདི་ལོ་`, `ཉིན་ལྟར་`, `ལོ་ལྟར་`, `འབྲེལ་ཡོད་`, `ཁག་ཅིག་`, `གལ་ཆེན་པོ་`.
- Colloquial words are one word: `ཨ་ནི་`, `ཧ་གོ་`, `ཞེ་དྲག་`, `དགོང་དག་`, `པ་ལགས་`.
- The colloquial question ending is a particle of its own (R3), not a fused ས: `ཡོད་ པས`, `རེད་ པས`, `འདུག་ གས`, `སོང་ ངམ`.
- The parts of a personal name are one word (D5), with the honorific outside: `བསྟན་འཛིན་དབང་འདུས་ ལགས་`.
- A request with རོགས is verb plus auxiliary (R5): `ཕེབས་ རོགས་`.
