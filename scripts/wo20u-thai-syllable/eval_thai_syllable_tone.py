"""WO20u Thai syllable-boundary probe — tone accuracy on the marked split.

Companion to the unchanged ``eval_thai_lex.py`` PER gate (issue
interscript-models#581). Decodes the syllable-marked clean v1 split with
the same protocol as ``eval_thai_lex.py`` / ``eval_thai_tone.py``
(single-row greedy, num_beams=1, max_input_length=256,
max_new_tokens=256; latest ``oepoch-*`` checkpoint) and scores the
predictions with ``score_pairs`` IMPORTED UNCHANGED from
``scripts/eval_thai_tone.py`` (models repo; metric
``skeleton_aligned_tone_accuracy_v1``, sha256 pinned in the run record).

The marked eval split keeps the clean split's row order and targets
byte-identical; only the input ``word`` field carries the pre-registered
syllable-boundary markers. The source clean-split sha256
(dfd748b7...) is verified through ``data-manifest.json`` before decode.

Writes a counts-only verdict JSON; no corpus text is persisted.

Usage (bucket mounted at /ckpt):
    E_CKPT=run-wo20u-thai-syllable-4ep \
    E_DATA=run-wo20u-thai-syllable-4ep/test-syllable \
    python /ckpt/run-wo20u-thai-syllable-4ep/eval_thai_syllable_tone.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_thai_tone import EXPECTED_SPLIT_SHA256, load_split, score_pairs  # noqa: E402

TEST_FILE = "tha-phonemic-test.jsonl"
DECODE = ("single-row greedy, num_beams=1, max_input_length=256, "
          "max_new_tokens=256 (eval_thai_lex.py protocol)")


def main() -> None:
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    root = Path("/ckpt")
    ckpt_dir = root / os.environ.get("E_CKPT", "run-wo20u-thai-syllable-4ep")
    data_dir = root / os.environ.get("E_DATA",
                                     "run-wo20u-thai-syllable-4ep/test-syllable")
    manifest_path = root / os.environ.get(
        "E_MANIFEST", "run-wo20u-thai-syllable-4ep/data-manifest.json")
    out_path = root / os.environ.get(
        "E_OUT", "run-wo20u-thai-syllable-4ep/tone-verdict.json")
    model_label = os.environ.get("E_MODEL", "wo20u-thai-syllable-4ep")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_meta = manifest["splits"]["test"]
    if test_meta["source_sha256"] != EXPECTED_SPLIT_SHA256:
        raise SystemExit("manifest source clean-split sha256 mismatch")
    test_path = data_dir / TEST_FILE
    sha = hashlib.sha256(test_path.read_bytes()).hexdigest()
    if sha != test_meta["derived_sha256"]:
        raise SystemExit(f"marked split sha256 {sha} != manifest "
                         f"{test_meta['derived_sha256']}")

    dev = load_split(test_path)
    if len(dev) != test_meta["rows"]:
        raise SystemExit(f"split rows {len(dev)} != manifest {test_meta['rows']}")

    eps = sorted(ckpt_dir.glob("oepoch-*"), key=lambda p: int(p.name.split("-")[1]))
    if not eps:
        raise SystemExit(f"no oepoch-* checkpoints in {ckpt_dir}")
    latest = eps[-1]
    model = AutoModelForSeq2SeqLM.from_pretrained(latest).cuda().eval()
    tok = AutoTokenizer.from_pretrained(latest)
    print(f"[eval-tone] {model_label} {ckpt_dir.name}/{latest.name}, "
          f"{len(dev)} rows", flush=True)

    pairs: list[tuple[str, str]] = []
    with torch.no_grad():
        for i, (src, tgt) in enumerate(dev, 1):
            ids = tok(src, return_tensors="pt", truncation=True,
                      max_length=256).input_ids.cuda()
            out = model.generate(ids, max_new_tokens=256, num_beams=1)
            pred = tok.decode(out[0], skip_special_tokens=True)
            pairs.append((pred, tgt))
            if i % 500 == 0:
                print(f"[eval-tone] decoded {i}/{len(dev)}", flush=True)

    meta = {
        "model": model_label,
        "run_dir": ckpt_dir.name,
        "checkpoint": latest.name,
        "split": f"{data_dir.name}/{TEST_FILE}",
        "split_sha256": sha,
        "split_rows": len(dev),
        "source_split": test_meta["source"],
        "source_split_sha256": test_meta["source_sha256"],
        "input_transform": manifest["transform"],
        "pythainlp_version": manifest["pythainlp_version"],
        "segmenter": manifest["segmenter"],
        "marker": manifest["marker"],
        "decode": DECODE,
    }
    verdict = score_pairs(pairs, meta=meta)
    summary = {
        "model": verdict["model"],
        "checkpoint": verdict["checkpoint"],
        "rows": verdict["rows"],
        "per": verdict["per"],
        "string_cer": verdict["string_cer"],
        "token_errors": verdict["token_errors"],
        "phoneme_tokens": verdict["phoneme_tokens"],
        "aligned_pairs": verdict["tone"]["aligned_pairs"],
        "tone_accuracy": verdict["tone"]["tone_accuracy"],
        "tone_accuracy_gold_toned": verdict["tone"]["tone_accuracy_gold_toned"],
        "tone_error_count": verdict["tone"]["tone_error_count"],
        "gold_toned_pairs": verdict["tone"]["gold_toned_pairs"],
        "gold_toned_error_count": verdict["tone"]["gold_toned_error_count"],
    }
    print(json.dumps(summary), flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verdict, indent=2, sort_keys=True)
                        + "\n", encoding="utf-8")
    HfApi(token=True)  # mounted-bucket writeback flushes on shutdown


if __name__ == "__main__":
    main()
