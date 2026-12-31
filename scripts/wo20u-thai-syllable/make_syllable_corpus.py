"""WO20u Thai syllable-boundary conditioning probe — marked-corpus builder.

Issue: interscript/interscript-models#581 (SOTA-2027 §2.7/§3.4 Thai).

Runs INSIDE the HF job with the isx-training bucket mounted at /ckpt.
Reads the v5 lexicon corpus (run-080-thai-lexicon-v5) and the clean v1
eval split (run-080-thai-evalclean), and writes derived splits whose
input ``word`` field carries generated Thai syllable-boundary markers.
The trainer (train_thai_lexicon_hf.py) and evaluator (eval_thai_lex.py)
are used UNCHANGED on the derived splits; only the input strings differ.

Pre-registered convention (frozen before full launch):
  segmenter  pythainlp==5.3.5
             pythainlp.tokenize.syllable_tokenize(word, engine="dict")
             (explicit engine: bundled syllable dictionary + newmm;
             pure Python, no network corpus download, no CRF)
  marker     "|" (U+007C, UTF-8 0x7C)
  transform  word -> "|".join(syllables)
             boundaries only BETWEEN syllables; no leading/trailing
             marker; single-syllable words unchanged
  scope      input ``word`` only; every other field — including the
             gold ``phonemic`` target — is byte-identical to the source
  splits     the SAME transform is applied to train, dev and the clean
             eval split (eval inputs must be marked like train inputs)

Prints counts and sha256 only — never corpus text. Writes
``data-manifest.json`` next to the derived splits.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pythainlp
from pythainlp.tokenize import syllable_tokenize

V5 = Path("/ckpt/run-080-thai-lexicon-v5")
EVAL = Path("/ckpt/run-080-thai-evalclean")
DST = Path("/ckpt/run-wo20u-thai-syllable-4ep")

MARKER = "|"
ENGINE = "dict"
PINNED_VERSION = "5.3.5"
CLEAN_SHA = "dfd748b7ee8940b73368999b7eaedc9b80859fea4ce8444c4952788927cd4f98"
MAX_INPUT_BYTES = 256
TONE_LO, TONE_HI = 0x02E5, 0x02E9

# logical split -> (source path, derived relative path, expected loadable rows,
#                  expected source sha256 or None)
SPLITS = {
    "train": (V5 / "tha-phonemic-v5-train.jsonl",
              "tha-phonemic-v5-train-syllable.jsonl", 92669, None),
    "dev": (V5 / "tha-phonemic-v5-dev.jsonl",
            "tha-phonemic-v5-dev-syllable.jsonl", 1223, None),
    "test": (EVAL / "tha-phonemic-test.jsonl",
             "test-syllable/tha-phonemic-test.jsonl", 3210, CLEAN_SHA),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_pure_tone(token: str) -> bool:
    return bool(token) and all(TONE_LO <= ord(c) <= TONE_HI for c in token)


def mark_word(word: str) -> tuple[str, int]:
    """Return (marked_word, boundary_count). Asserts the transform is
    lossless on the source characters."""
    if MARKER in word:
        raise SystemExit(f"marker {MARKER!r} already present in a source word")
    syls = syllable_tokenize(word, engine=ENGINE)
    if not syls:
        raise SystemExit("segmenter returned no syllables for a non-empty word")
    if "".join(syls) != word:
        raise SystemExit("segmenter round-trip mismatch on a source word")
    return MARKER.join(syls), len(syls) - 1


def build_split(name: str) -> dict:
    src_path, rel_out, expected_rows, expected_sha = SPLITS[name]
    out_path = DST / rel_out
    src_sha = sha256(src_path)
    if expected_sha is not None and src_sha != expected_sha:
        raise SystemExit(f"{name}: source sha256 {src_sha} != expected "
                         f"{expected_sha} — aborting before any transform")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_rows = kept = dropped = 0
    with_boundary = 0
    total_boundaries = 0
    max_boundaries = 0
    over_max_bytes = 0
    max_marked_bytes = 0
    words_with_ws = 0
    syl_hist: Counter = Counter()
    matched = more = fewer = 0
    total_syllables = 0
    total_gold_dot_plus1 = 0
    total_gold_tones = 0

    with (src_path.open(encoding="utf-8") as fin,
          out_path.open("w", encoding="utf-8") as fout):
        for line in fin:
            if not line.strip():
                continue
            raw_rows += 1
            row = json.loads(line)
            word = (row.get("word") or "").strip()
            phonemic = (row.get("phonemic") or "").strip()
            if not word or not phonemic:
                dropped += 1
                continue
            kept += 1
            marked, nb = mark_word(word)
            out = dict(row)
            out["word"] = marked
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

            if nb:
                with_boundary += 1
            total_boundaries += nb
            max_boundaries = max(max_boundaries, nb)
            nbytes = len(marked.encode("utf-8"))
            max_marked_bytes = max(max_marked_bytes, nbytes)
            if nbytes > MAX_INPUT_BYTES:
                over_max_bytes += 1
            if any(c.isspace() for c in word):
                words_with_ws += 1
            nsyl = nb + 1
            syl_hist[min(nsyl, 10)] += 1
            total_syllables += nsyl

            toks = phonemic.split()
            gold_dots = sum(1 for t in toks if t == ".")
            gold_tones = sum(1 for t in toks if is_pure_tone(t))
            gold_syl = gold_dots + 1
            total_gold_dot_plus1 += gold_syl
            total_gold_tones += gold_tones
            if nsyl == gold_syl:
                matched += 1
            elif nsyl > gold_syl:
                more += 1
            else:
                fewer += 1

    if kept != expected_rows:
        raise SystemExit(f"{name}: kept rows {kept} != expected {expected_rows}")

    derived_sha = sha256(out_path)
    print(f"[split] {name} rows={kept} raw={raw_rows} dropped={dropped} "
          f"src_sha256={src_sha} derived_sha256={derived_sha} "
          f"rows_with_boundary={with_boundary} boundaries={total_boundaries} "
          f"max_boundaries={max_boundaries} over_256_bytes={over_max_bytes} "
          f"max_marked_bytes={max_marked_bytes} words_with_ws={words_with_ws}",
          flush=True)
    print(f"[split] {name} syllables total={total_syllables} "
          f"gold_dots_plus1 total={total_gold_dot_plus1} "
          f"gold_tones total={total_gold_tones} "
          f"count_vs_gold_dots_plus1 equal={matched} more={more} fewer={fewer}",
          flush=True)
    return {
        "source": str(src_path.relative_to(Path("/ckpt"))),
        "source_sha256": src_sha,
        "source_bytes": src_path.stat().st_size,
        "derived": rel_out,
        "derived_sha256": derived_sha,
        "derived_bytes": out_path.stat().st_size,
        "raw_rows": raw_rows,
        "rows": kept,
        "dropped_unloadable_rows": dropped,
        "rows_with_boundary": with_boundary,
        "total_boundaries": total_boundaries,
        "max_boundaries": max_boundaries,
        "syllable_count_histogram": {str(k): v for k, v in sorted(syl_hist.items())},
        "over_256_input_bytes_rows": over_max_bytes,
        "max_marked_input_bytes": max_marked_bytes,
        "words_with_internal_whitespace": words_with_ws,
        "total_syllables": total_syllables,
        "gold_dot_plus1_total": total_gold_dot_plus1,
        "gold_pure_tone_total": total_gold_tones,
        "syllable_count_vs_gold_dot_plus1": {
            "equal": matched, "generated_more": more, "generated_fewer": fewer},
    }


def main() -> None:
    ver = getattr(pythainlp, "__version__", "?")
    if ver != PINNED_VERSION:
        raise SystemExit(f"pythainlp {ver} != pinned {PINNED_VERSION}")
    DST.mkdir(parents=True, exist_ok=True)
    print(f"[env] pythainlp={ver} engine={ENGINE} marker={MARKER!r} "
          f"marker_hex=0x{ord(MARKER):02X}", flush=True)

    splits = {name: build_split(name) for name in SPLITS}
    manifest = {
        "probe": "WO20u Thai syllable-boundary conditioning probe "
                 "(interscript-models#581)",
        "created_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "pythainlp_version": ver,
        "segmenter": "pythainlp.tokenize.syllable_tokenize(word, engine='dict')",
        "engine": ENGINE,
        "marker": MARKER,
        "marker_codepoint": f"U+{ord(MARKER):04X}",
        "transform": 'word -> "|".join(syllables); boundaries between '
                     'syllables only; no leading/trailing marker; '
                     'single-syllable words unchanged',
        "fields_changed": ["word"],
        "target_unchanged": True,
        "trainer": "train_thai_lexicon_hf.py (unchanged)",
        "evaluator": "eval_thai_lex.py (unchanged)",
        "max_input_bytes_trainer": MAX_INPUT_BYTES,
        "splits": splits,
        "corpus_text_logged": False,
    }
    (DST / "data-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[manifest] {DST / 'data-manifest.json'} written", flush=True)
    print("[done] make_syllable_corpus", flush=True)


if __name__ == "__main__":
    main()
