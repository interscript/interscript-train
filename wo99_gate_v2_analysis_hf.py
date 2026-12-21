# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.5.1",
#   "transformers==4.46.3",
#   "accelerate>=1.1.0",
#   "onnx",
#   "onnxruntime",
#   "pyyaml",
#   "numpy",
# ]
# ///
"""WO99 ship gate v2 analysis: teacher-forced margin / defect pass.

The wo99-ship-export job (6b293add1ba84414f289033e) measured:
  int8 parity cer_delta 0.0184pp (<= 2.0 PASS)
  int8-vs-fp32 row flip rate 45/600 = 7.5% (the WO03 1% flip gate FAIL)
  fp32-onnx vs torch sanity flips 2/600
  torch ref vs gold 15.4951pp; fp32 zip 15.5377pp; int8 zip 15.4767pp

A 7.5% flip rate with a CER delta of 0.0184pp is the WO95 signature:
the torch-relative 1%-flip gate cannot hold on low-margin outputs —
poetry rows carry word_acc 4.8% (vs docs 80.5%), so argmax margins are
tiny and int8 rounding flips near-ties without moving quality. This job
runs the WO95 gate-v2 defect pass — teacher-forced single-step top-1
agreement torch vs the ONNX graphs (deterministic, no generative
amplification) + the margin report (are co-located flips at low
margins?) — over the same committed 600-row slice.

Pre-registered gate v2 for this artifact (thresholds fixed before the
run, same as WO95):
  defect gate:  teacher-forced single-step top-1 agreement
                torch vs fp32 onnx >= 0.99
                (the int8 teacher-forced agreement is reported
                informationally, as in WO95)
  quality gate: int8 zip CER vs gold <= torch reference CER + 3.5pp
                (15.4951 + 3.5 = 18.9951pp)
                AND parity cer_delta <= 2.0pp (already measured 0.0184pp)
  flips + margin report: informational

Outputs -> /ckpt/wo99-ship/gate-v2.json
Env: REPO_PIN (models commit with the conformance/wo99 slice).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO_PIN = os.environ["REPO_PIN"]
REPO_DIR = "/repo"
CKPT = Path(os.environ.get("CKPT", "/ckpt"))
CKPT_DIR = CKPT / "run-101-fas-poetry-specialist" / "best"
OUT = CKPT / "wo99-ship"
SLICE = "conformance/wo99/fas_poetry_eval_600.jsonl"
SLICE_SHA = "ab2b90050529682993c2718c58867542241019bba288e64f45c3142cd06fc0ce"
CKPT_STATE_SHA = (
    "4472bbf34ae11b93507ccea39e550b53ca917b117b9ffe8bbe8caf9caf3f517e")
MAXLEN = 256
TEACHER_AGREE_MIN = 0.99
QUALITY_MARGIN_PP = 3.5
RUN = "wo99-ship-gate-v2"


def log(msg: str) -> None:
    print(f"[{RUN}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()

    if not Path(REPO_DIR).exists():
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/interscript/interscript-models.git",
                        REPO_DIR], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "--depth", "1", "origin",
                    REPO_PIN], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "checkout", "--detach", "FETCH_HEAD"],
                   check=True)
    head = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    log(f"repo pinned {head[:12]}")
    sys.path.insert(0, f"{REPO_DIR}/src")

    slice_path = Path(REPO_DIR) / SLICE
    assert sha256_file(slice_path) == SLICE_SHA, "slice sha mismatch"
    rows = [json.loads(l) for l in slice_path.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    pairs = [(r["src"].strip(), r["tgt"].strip()) for r in rows]
    assert len(pairs) == 600
    log(f"slice ok: {len(pairs)} rows ({SLICE})")

    verdict = json.loads((OUT / "verdict.json").read_text(encoding="utf-8"))
    torch_cer = float(verdict["torch_reference_vs_gold_cer_pp"])
    int8_cer = float(verdict["int8_zip_vs_gold_cer_pp"])
    parity_delta = float(verdict["int8_parity_cer_delta_pp"])
    quality_max = round(torch_cer + QUALITY_MARGIN_PP, 4)
    log(f"export verdict read: torch {torch_cer}pp int8 {int8_cer}pp "
        f"delta {parity_delta}pp flip {verdict['row_flip_rate']}")

    import torch
    from imf.export import load_byte_seq2seq
    from imf.parity import run_margin_analysis

    state = CKPT_DIR / "model.safetensors"
    assert sha256_file(state) == CKPT_STATE_SHA, "checkpoint sha mismatch"
    shm = Path("/dev/shm/run-101-poetry-gate")
    if not shm.exists():
        log("copying checkpoint to /dev/shm")
        shutil.copytree(CKPT_DIR, shm)
    model = load_byte_seq2seq(shm)
    model.eval()
    log(f"model loaded vocab={model.config.vocab_size}")

    reports: dict[str, dict] = {}
    for precision in ("fp32", "int8"):
        zp = OUT / f"fas-vocalized-poetry-1.0-{precision}.zip"
        assert zp.is_file(), f"missing {zp}"
        log(f"margin analysis {precision}: {zp} ({zp.stat().st_size} B)")
        rep = run_margin_analysis(model, zp, pairs, max_len=MAXLEN)
        reports[precision] = asdict(rep)
        log(f"{precision}: teacher-forced flip_rate={rep.flip_rate} "
            f"tokens={rep.tokens} flipped={rep.flipped_tokens} "
            f"low_margin_share={rep.flip_low_margin_share} "
            f"margins p1/p10/p50={rep.margin_p1}/{rep.margin_p10}/{rep.margin_p50}")

    agree = {p: round(1.0 - reports[p]["flip_rate"], 6) for p in reports}
    confident = {
        p: round(reports[p]["flip_rate"] * (1.0 - reports[p]["flip_low_margin_share"]), 6)
        for p in reports
    }
    quality_pass = (int8_cer <= quality_max and parity_delta <= 2.0)
    defect_pass = agree["fp32"] >= TEACHER_AGREE_MIN
    gate_v2_pass = bool(defect_pass and quality_pass)

    out = {
        "run": RUN,
        "model_id": "fas-vocalized-poetry-1.0",
        "repo_pin": head,
        "slice": {"file": SLICE, "sha256": SLICE_SHA, "rows": len(pairs)},
        "checkpoint": {
            "path": "isx-training:/run-101-fas-poetry-specialist/best",
            "state_dict_sha256": CKPT_STATE_SHA,
        },
        "export_verdict_ref": {
            "job": "6b293add1ba84414f289033e",
            "torch_reference_vs_gold_cer_pp": torch_cer,
            "fp32_zip_vs_gold_cer_pp": verdict["fp32_zip_vs_gold_cer_pp"],
            "int8_zip_vs_gold_cer_pp": int8_cer,
            "int8_parity_cer_delta_pp": parity_delta,
            "row_flip_rate_int8_vs_fp32": verdict["row_flip_rate"],
            "row_flips_int8_vs_fp32": verdict["row_flips_int8_vs_fp32"],
            "fp32onnx_vs_torch_sanity_flips": verdict["fp32onnx_vs_torch_sanity_flips"],
            "flip_gate_pass": verdict["flip_gate_pass"],
        },
        "teacher_forced": reports,
        "teacher_forced_agreement": agree,
        "confident_flip_rate": confident,
        "gate_v2": {
            "spec": "WO95 gate v2: defect = teacher-forced single-step top-1 "
                    "agreement torch vs fp32 ONNX >= 0.99; quality = int8 zip "
                    "CER vs gold <= torch reference CER + 3.5pp and parity "
                    "cer_delta <= 2.0pp; flips/margins/int8-agreement "
                    "informational",
            "teacher_agree_min": TEACHER_AGREE_MIN,
            "quality_max_cer_pp": quality_max,
            "defect_pass": bool(defect_pass),
            "quality_pass": bool(quality_pass),
            "gate_v2_pass": gate_v2_pass,
        },
        "seconds": round(time.time() - t0, 1),
    }
    (OUT / "gate-v2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log("GATE-V2 " + json.dumps({
        "agree_fp32": agree["fp32"], "agree_int8": agree["int8"],
        "quality_pass": quality_pass, "defect_pass": defect_pass,
        "gate_v2_pass": gate_v2_pass}))
    log(f"done in {out['seconds']}s")


if __name__ == "__main__":
    main()
