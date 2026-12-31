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

## Execution result (2026-12-31) — GATE PASS (narrow)

All pre-registered preconditions held; the arm ran in one a100-large 4h
window. The sections above are unchanged from pre-registration commit
`c886c94`.

**Data prep** — job `6b3655e68ed4b5948fa0c6e2` (cpu-basic, COMPLETED,
13s). `pythainlp 5.3.5`, `engine=dict`, marker `|` (0x7C); clean-split
source sha256 `dfd748b7…` verified; kept rows 92,669 / 1,223 / 3,210,
0 unloadable rows dropped; round-trip exact on every row; 0 rows over
the 256-byte cap (max marked input bytes: train 101, dev 94, test 125).

| split | rows | rows w/ boundary | boundaries | syllables | gold `.`+1 | gold pure-tone tokens | derived sha256 |
|---|---|---|---|---|---|---|---|
| train | 92,669 | 75,427 | 129,989 | 222,658 | 199,393 | 195,584 | `80237742402afd666a3935ff89d3b079fca5d3cfc959ae5ec39901141143d6eb` |
| dev | 1,223 | 1,157 | 2,567 | 3,790 | 5,549 | 5,173 | `bc4516390c4964b3d3b54b261f5aafcbc00d64a9dd9c3ff2705dd3aafa2e007d` |
| test (clean) | 3,210 | 2,800 | 4,145 | 7,355 | 7,621 | 7,344 | `fd08ada89435d686bec4cdfff0d16a517bdf3142781afe26c22c4b3d8014c3cc` |

Aggregate diagnostics only (no text): generated syllable count equals
gold `.`-count+1 on 60,254 train / 603 dev / 2,326 test rows (generated
more: 22,849 / 245 / 521; fewer: 9,566 / 375 / 363); on test the
generated syllable total (7,355) matches the gold pure-tone-token total
(7,344) to 11. 25 test rows carry internal whitespace (transformed and
round-trip exact like all others). Manifest:
`isx-training:/run-wo20u-thai-syllable-4ep/data-manifest.json`.

**Fixture smoke** — PASS. Job `6b365bca8ed4b5948fa0d578` (l4x1,
COMPLETED, 47m15s): `oepoch-0` saved, `eval-verdict.json` and
`tone-verdict.json` written into `run-wo20u-thai-syllable-4ep/fixture/`
(fixture PER 3.7559 / tone 0.8005 / 0.7180 — meaningless values, chain
check only). Harness note: the first fixture job
`6b3656238ed4b5948fa0c72e` (45m timeout) was canceled at the timeout
margin — the 400-row fixture checkpoint emits long outputs, so the two
full-clean-split decode passes did not fit 45m on l4x1; the identical
fixture command was relaunched with `--timeout 3h` and the trainer
resumed with `[resume] from oepoch-0` (0 epochs to run) before both
eval harnesses ran. Harness timing only; no arm or gate change.

**Full run** — job `6b36685c96fdc27e8a63e50d` (a100-large, 4h timeout,
COMPLETED, 2h17m50s, no resume window needed). Trainer log:
`[data] train=92669 dev=1223`; 92,672 updates (23,168 batches/epoch ×
4). Epoch checkpoints `oepoch-0..3` saved to
`isx-training:/run-wo20u-thai-syllable-4ep/`; dev CER (marked dev
split): 0.5329, 0.5290, 0.5316, **0.5273** (best at `oepoch-3`).

**Eval** — job `6b3688df8ed4b5948fa11645` (a100-large, COMPLETED,
24m23s). `eval_thai_lex.py` UNCHANGED:
`E_CKPT=run-wo20u-thai-syllable-4ep`,
`E_DATA=run-wo20u-thai-syllable-4ep/test-syllable`, latest
`oepoch-3`, single-row greedy on the 3,210-row marked clean split
(derived from clean source sha `dfd748b7…`; targets byte-identical).

| model | run dir | backbone | epochs | updates | final dev CER | clean-split PER | string CER | token errors | gate (< 0.1929) |
|---|---|---|---|---|---|---|---|---|---|
| syllable-marked | `run-wo20u-thai-syllable-4ep` | byt5-small | 4 | 92,672 | 0.5273 | **0.1903** | 0.1652 | 6,266 / 32,923 | **PASS** (−0.26pp) |
| shipped reference | `run-080-thai-lex-v6a` | byt5-small | 4 | 92,668 | — | 0.1929 | 0.1679 | 6,350 / 32,923 | baseline |
| WO20u Arm A | `run-wo20u-thai-base-4ep` | byt5-base | 4 | 92,672 | 0.5355 | 0.1934 | 0.1682 | 6,366 / 32,923 | FAIL |
| WO20u Arm B | `run-wo20u-thai-small-8ep` | byt5-small | 8 | 185,344 | 0.5403 | 0.2047 | 0.1808 | 6,739 / 32,923 | FAIL |

**Gate verdict: PASS** — clean-split phoneme-token PER **0.1903 <
0.1929** (strictly better than shipped `tha-phonemic-1.0`). Delta:
−0.0026 absolute (−0.26pp; 84 fewer token errors; −1.35% relative).
The probe also beats both WO20u failed arms.

**Secondary tone metric** (WO82 `skeleton_aligned_tone_accuracy_v1`,
via `eval_thai_syllable_tone.py` = same decode protocol + `score_pairs`
imported unchanged from `eval_thai_tone.py` sha
`8ccfa38a…`; verdict `tone-verdict.json`):

| metric | probe | shipped reference | delta |
|---|---|---|---|
| tone accuracy (all aligned pairs) | **0.9757** (20,920 / 21,440; 520 errors) | 0.9769 (20,933 / 21,429; 496 errors) | −0.0012 |
| tone accuracy (gold-toned pairs) | **0.9365** (5,691 / 6,077; 386 errors) | 0.9379 (5,674 / 6,050; 376 errors) | −0.0014 |
| missing / wrong / spurious tones | 156 / 230 / 134 | 151 / 225 / 120 | — |
| aligned base pairs / subs / ins / del | 21,440 / 1,247 / 797 / 2,892 | 21,429 / 1,258 / 866 / 2,892 | — |
| predicted tokens (base + `.` + mixed + tone) | 30,355 = 19,793 + 3,690 + 1 + 6,871 | 30,439 = 19,850 + 3,703 + 0 + 6,886 | — |

Tone accuracy is slightly lower (−0.12pp all aligned, −0.14pp
gold-toned) — recorded as a secondary, non-gating observation: the PER
gain comes with a small tone-reproduction cost on aligned bases.

**Attribution / disposition.** Input-side syllable-boundary conditioning
is a positive but narrow lever on the Thai lexicon lane under the v6a
small-4ep protocol: PER 19.03% vs 19.29% shipped reference (and 19.34%
WO20u base-4ep / 20.47% small-8ep). PASS => the marked-input v6a recipe
is staged as a lexicon-lane candidate for owner inspection; release and
version remain an owner decision. `tha-phonemic-1.0` remains the shipped
reference until then.

**Provenance.** Run dir
`isx-training:/run-wo20u-thai-syllable-4ep/` holds the scripts and
artifacts of record: `train_thai_lexicon_hf.py` (sha256 `3829e8a2…`,
unchanged), `eval_thai_lex.py` (sha256 `b6b601bd…`, unchanged),
`eval_thai_tone.py` (sha256 `8ccfa38a…`, unchanged),
`make_syllable_corpus.py` (`419fafea…`), `make_syllable_fixture.py`
(`8b76e550…`), `eval_thai_syllable_tone.py` (`8d579a63…`),
`data-manifest.json`, `eval-verdict.json` (PER verdict),
`tone-verdict.json`, `orchestrator-state.json`, plus `oepoch-0..3/`,
`test-syllable/`, `fixture/`. Jobs: data prep
`6b3655e68ed4b5948fa0c6e2`; fixture canceled
`6b3656238ed4b5948fa0c72e`, fixture chain
`6b365bca8ed4b5948fa0d578`; train `6b36685c96fdc27e8a63e50d`; eval
`6b3688df8ed4b5948fa11645`. Env pins torch 2.5.1 / transformers 4.46.3
(the v6a environment). No corpus text in logs, PRs, issues, or docs;
no LLM teachers; no RL.
