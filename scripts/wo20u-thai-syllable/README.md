# WO20u Thai syllable-boundary conditioning probe (issue interscript-models#581)

SOTA-2027 landscape follow-up (§1 Thai, §2.7, §3.4 of
`interscript-models/TODO.sota/105-sota-2027-landscape.md`). Everything
below the **Execution result** heading is PRE-REGISTERED and frozen
before the full run launches; the Execution result section is appended
only after the run completes (or is declared incomplete).

## Question

Does adding generated Thai syllable-boundary markers to the **input**
of the Thai lexicon-lane ByT5-small phonemic model improve clean-v1
phoneme-token PER over the shipped reference? External context only
(IEEE Access 2026 Thai/Isarn split, different PER convention — not
comparable): transformer PER 2.45 char input -> 2.12 with generated
syllable boundaries (1.83 oracle). We have never tested boundary
conditioning on our lexicon lane.

## Baselines (published, quotable; same lane/protocol)

| model | lane | protocol | PER | tone accuracy (all / gold-toned) |
|---|---|---|---|---|
| `tha-phonemic-1.0` (ByT5-small v6a, `run-080-thai-lex-v6a/oepoch-3`) | lexicon | phoneme-token PER, clean v1 test split (3,210 rows, sha256 `dfd748b7…`), single-row greedy | **19.29%** (6,350 / 32,923) | 0.9769 / 0.9379 |
| WO20u Arm B — schedule (small, 8ep) | lexicon | same | 20.47% | — |
| WO20u Arm A — capacity (base, 4ep) | lexicon | same | 19.34% | — |

WO20u capacity/schedule arms FAILED (do not repeat). The shipped v6a
reference remains the gate baseline. The Kaikki lane / hybrid lane
numbers use different test sets and target conventions — NEVER
cross-compare across lanes.

## Arm (single)

- Backbone: `google/byt5-small` (unchanged).
- Corpus: `run-080-thai-lexicon-v5` (`tha-phonemic-v5-train.jsonl`
  92,669 rows, `tha-phonemic-v5-dev.jsonl` 1,223 rows; loaded-row
  counts asserted by data prep) with **only** the pre-registered input
  transform below.
- Protocol: the v6a reference recipe via the UNCHANGED
  `train_thai_lexicon_hf.py` — `T_EPOCHS=4`, `T_BS=4`, `T_ACCUM=1`,
  lr 3e-4 AdamW cosine (warmup 5%), grad-clip 1.0, MAXLEN 256,
  23,168 batches/epoch => 92,672 updates over 4 epochs (the same
  update budget as the WO20u Arm A reference run; v6a's WO20u table
  figure 92,668 reflects that run's batch count).
- Run dir: `run-wo20u-thai-syllable-4ep` on
  `hf://buckets/Interscript/isx-training/`.

## Pre-registered input transform (frozen)

- **Segmenter**: `pythainlp==5.3.5`,
  `pythainlp.tokenize.syllable_tokenize(word, engine="dict")`
  (explicit engine: bundled `syllables_th.txt` syllable dictionary +
  newmm; pure Python, no network corpus download, no CRF dependency;
  same pythainlp version family that built the corpus's royin layer).
  Version asserted at data-prep time; mismatch aborts.
- **Marker**: ASCII `|` (U+007C, one UTF-8 byte 0x7C).
- **Transform**: `word -> "|".join(syllables)`; boundaries only
  BETWEEN syllables; no leading/trailing marker; single-syllable words
  unchanged. Applied to the stripped `word` field.
- **Input only**: `word` is replaced; every other field (including the
  gold `phonemic` target) is byte-identical to the source row. The
  target is NOT altered: the v5 gold phonemic string already encodes
  syllable boundaries as whitespace-split `.` tokens, and altering the
  target would change the PER denominator/convention and break
  comparability with the clean-v1 eval of record.
- **Same transform on all splits**: train, dev, and the clean eval
  split all receive the identical transform (eval inputs must be
  marked exactly like training inputs).
- **Eval split identity**: derived from
  `run-080-thai-evalclean/tha-phonemic-test.jsonl`, sha256
  `dfd748b7ee8940b73368999b7eaedc9b80859fea4ce8444c4952788927cd4f98`
  (verified before transform; abort on mismatch), 3,210 loadable rows,
  same row order, targets byte-identical; only `word` marked.
- **Safety assertions** (data prep aborts on failure): segmenter
  round-trip `"".join(syllables) == word`; no `|` in any source word;
  kept-row counts equal 92,669 / 1,223 / 3,210. Counts recorded:
  rows with a boundary, total boundaries, syllable-count histogram,
  rows whose marked input exceeds the trainer's 256-byte input cap,
  max marked input bytes, generated syllable count vs gold
  `.`-count+1 agreement (aggregates only).
- **Derived files** (written by `make_syllable_corpus.py` into the run
  dir): `tha-phonemic-v5-train-syllable.jsonl`,
  `tha-phonemic-v5-dev-syllable.jsonl`,
  `test-syllable/tha-phonemic-test.jsonl`, plus
  `data-manifest.json` (counts, sha256s, pythainlp version/engine,
  transform provenance). No corpus text in logs, PRs, issues, or docs.

## Eval protocol and pre-registered gate (fixed — do not edit)

- Gate PER: `eval_thai_lex.py` UNCHANGED, `E_CKPT=run-wo20u-thai-syllable-4ep`,
  `E_DATA=run-wo20u-thai-syllable-4ep/test-syllable`, latest
  `oepoch-*`, single-row greedy (`num_beams=1`,
  `max_input_length=256`, `max_new_tokens=256`), phoneme-token PER on
  the 3,210-row clean split. The marked clean split differs from the
  clean split only in the pre-registered input transform above.
- Secondary tone metric (reported, not gating): the WO82
  `skeleton_aligned_tone_accuracy_v1` metric via
  `eval_thai_syllable_tone.py`, which decodes the same marked split
  with the same single-row greedy protocol and scores predictions with
  `score_pairs` imported UNCHANGED from `scripts/eval_thai_tone.py`
  (models repo, sha256 `8ccfa38a…`). Reports `tone_accuracy` (all
  aligned base-token pairs) and `tone_accuracy_gold_toned` plus PER /
  string CER context. Reference: 0.9769 / 0.9379.
- **PASS iff clean-split phoneme-token PER < 0.1929** (strictly better
  than the shipped v6a small-4ep `tha-phonemic-1.0`). PASS => input
  syllable-boundary conditioning is a positive lever on the lexicon
  lane; candidate recipe staged for owner inspection (release = owner
  version decision). FAIL => recorded as a negative; shipped
  `tha-phonemic-1.0` remains the lexicon-lane reference.
- Attribution note recorded either way: PER delta vs the 0.1929
  baseline, plus tone-accuracy delta vs 0.9769 / 0.9379.

## Fixture-scale smoke (before the full launch)

Data-prep job writes the marked corpus + manifest; fixture builder
`make_syllable_fixture.py` slices 400 marked train / 80 marked dev rows
into `run-wo20u-thai-syllable-4ep/fixture/`; fixture job (l4x1,
byt5-small, `T_EPOCHS=1`, `T_BS=8`) trains 1 epoch and runs both eval
harnesses on the marked clean split. Fixture PASS = job completes,
`oepoch-0` saved, `eval-verdict.json` and `tone-verdict.json` written.
The fixture's PER/tone values are meaningless (400-row training); it
is a chain check only.

## Jobs, resume, and contingency (declared now)

- Order: (1) data-prep job on `python:3.12` + `pythainlp==5.3.5`
  (default CPU flavor) — verify manifest; (2) fixture job on `l4x1`;
  (3) full job on `a100-large`, detached, `--timeout 4h`, env
  `python:3.12` + `torch==2.5.1` / `transformers==4.46.3` /
  `accelerate>=1.1.0` / `sentencepiece` (the v6a/WO20u environment);
  (4) eval job on `a100-large` running the unchanged `eval_thai_lex.py`
  and `eval_thai_syllable_tone.py`.
- Resume mechanism (WO20u Arm B pattern): epoch checkpoints
  `oepoch-0..3` land in the bucket while the job runs; if a 4h window
  is killed before `oepoch-3`, relaunch the same full command and the
  unchanged trainer resumes from the last `oepoch-*`. Max 4 launch
  windows; if `oepoch-3` is still not reached after 4 windows, stop and
  record the probe INCOMPLETE (no verdict, no numbers invented).
- `hf jobs ps` checked before every launch; at most 2 big-GPU apps
  running at once. No LLM teachers anywhere (standing rule). No RL.
- Any data-prep/precondition failure (sha mismatch, row-count
  mismatch, round-trip failure, pythainlp version mismatch) aborts
  before training; the probe is not re-specified post hoc — a different
  segmenter/marker would be a new pre-registration.

## Files (run dir `isx-training:/run-wo20u-thai-syllable-4ep/`)

- `make_syllable_corpus.py`, `make_syllable_fixture.py`,
  `eval_thai_syllable_tone.py` — this directory
  (`interscript-train/scripts/wo20u-thai-syllable/`).
- `train_thai_lexicon_hf.py`, `eval_thai_lex.py` — copied UNCHANGED
  from the `interscript-train` repo root (WO20u reference trainer and
  gate evaluator).
- `eval_thai_tone.py` — copied UNCHANGED from
  `interscript-models/scripts/eval_thai_tone.py` (sha256
  `8ccfa38aae37e0c9091712c6aa56125ff5b30763c9989fdbd9ae40718f64a62e`).

## Execution result

PENDING — to be appended after the run. Do not edit the pre-registered
sections above after the full launch.
