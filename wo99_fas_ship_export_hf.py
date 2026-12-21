# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.5.1",
#   "transformers==4.46.3",
#   "accelerate>=1.1.0",
#   "onnx",
#   "onnxruntime",
#   "pyyaml",
# ]
# ///
"""WO99 ship export: fas-vocalized-poetry-1.0 — export + parity + golden + vectors.

Poetry-register specialist export (SOTA-2027 R1, WO99): the
run-101-fas-poetry-specialist/best torch source — WO99 PASS 2026-12-21
(poetry gate 0.148401 row-mean raw CER on the pinned Ganjoor 3,497-verse
eval, gate <= 0.151375; docs-clean informational 0.199303; ganjoor
held-out shard 7 3.7071%; holdout exclusion 0 rows dropped). The WO17
two-model register line: the specialist ships BESIDE the crown
fas-vocalized-base-1.0 (the crown stays the general model).

Persian is SINGLE-LANGUAGE: no sentinel, no prefix fold (the WO95
FoldedEncoder machinery does not apply) — plain byte-encoded input_ids,
standard ByT5 greedy. The encoder + plain decoder + KV decoder export via
the house export_graphs (deep-copied internally; the reference model
stays pristine). Arms: fp32 ONNX (the parity reference) + int8-DYNAMIC
(house quantize_int8: MatMul/Gemm only, tied head fp32 excluded — the
urd-vocalized-2.1 shipped arm; the T5 bias subgraph is never QDQ'd
because only MatMul/Gemm nodes are candidates).

Decode protocol of record (the WO99 trainer protocol): greedy
num_beams=1, max_new_tokens MAXLEN 256, bs 16
(train_fas_poetry_specialist_hf.py evaluate(); run-101 verdict.json) —
export parity runs the same budget, single-row greedy (the WO51 law —
exports take only input_ids).

Parity (identical to the WO94/WO95 gate law):
- int8 CER-delta <= 2.0pp vs the torch reference (house Parity gate,
  >= 500 samples; write_parity enforces + strict-validates),
- row flip-rate (int8 output != fp32-onnx output) <= 1%,
- fp32-onnx vs torch sanity flips + fp32 CER-delta recorded.
Slice: the committed eval600 (conformance/wo99/fas_poetry_eval_600.jsonl,
sha256 asserted in-job) — 600 rows sampled seed-42 from the pinned
Ganjoor poetry gate instrument (run-089-fas-poetry-eval/fas-poetry-eval.jsonl,
3,497 rows, sha256 94f318f6...); decontamination inherited — the WO99
holdout law verified 0 curriculum rows overlap the pinned evals.

Golden ({"input","tokens"} from the shipped int8 arm) and conformance
vectors ({src,out,lang:"fas"}, single-row greedy, the urd-vocalized-2.1
vectors shape).

Outputs -> isx-training:/wo99-ship/ (zips, golden/, vectors json,
SHA256SUMS.txt, verdict.json, EXPORT_DONE). Verdict carries every gate
number; STOP happens at the orchestration level.

Env: REPO_PIN (interscript-models commit — REQUIRED, must contain the
committed slice), CKPT (/ckpt).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_PIN = os.environ["REPO_PIN"]
REPO_DIR = "/repo"
CKPT = Path(os.environ.get("CKPT", "/ckpt"))
CKPT_DIR = CKPT / "run-101-fas-poetry-specialist" / "best"
# Identity pin: the run-101 best state dict sha256 (hashed from
# isx-training:/run-101-fas-poetry-specialist/best/model.safetensors,
# recorded in the committed slice manifest); asserted in-job before load.
CKPT_STATE_SHA = (
    "4472bbf34ae11b93507ccea39e550b53ca917b117b9ffe8bbe8caf9caf3f517e")
OUT = CKPT / "wo99-ship"
WORK = Path("/work")
# Decode protocol of record: the WO99 trainer protocol (greedy, MAXLEN 256).
MAXLEN = 256
FLIP_GATE = 0.01
SEED = 42

SLICE = "conformance/wo99/fas_poetry_eval_600.jsonl"
# The committed slice of record (models PR #542); asserted in-job.
SLICE_SHA = (
    "ab2b90050529682993c2718c58867542241019bba288e64f45c3142cd06fc0ce")
MODEL_ID = "fas-vocalized-poetry-1.0"
RUN = "wo99-ship-export"

LINEAGE = (
    "Persian poetry: Ganjoor vocalized corpus — CC BY-SA 3.0 (site-stated; "
    "WO94 license record) — share-alike: the weights carry the copyleft "
    "dependency note (the tashkeela lane)."
)


def log(msg: str) -> None:
    print(f"[{RUN}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_slice(repo: Path, rel: str, want_sha: str):
    rows = [json.loads(l) for l in (repo / rel).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    got = sha256_file(repo / rel)
    assert got == want_sha, f"{rel} sha mismatch: {got} != {want_sha}"
    return [(r["src"].strip(), r["tgt"].strip()) for r in rows], got


def main() -> None:
    assert SLICE_SHA, "SLICE_SHA must be pinned pre-dispatch (the merged slice commit)"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "golden").mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---------------- pinned ship-chain repo ----------------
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

    # ---------------- checkpoint (copy-then-load law) ----------------
    import torch
    torch.manual_seed(SEED)
    state = CKPT_DIR / "model.safetensors"
    log("hashing specialist state dict (identity pin) ...")
    state_sha = sha256_file(state)
    if CKPT_STATE_SHA:
        assert state_sha == CKPT_STATE_SHA, (
            f"specialist state dict sha mismatch: {state_sha} != {CKPT_STATE_SHA}")
    log(f"specialist state dict sha256 {state_sha} ({state.stat().st_size} B)")
    shm = Path("/dev/shm/run-101-poetry")
    if not shm.exists():
        log("copying checkpoint to /dev/shm (mmap lesson)")
        shutil.copytree(CKPT_DIR, shm)
    from imf.export import (decode_tokens, export_graphs, head_matmul_names,
                            load_byte_seq2seq, onnx_greedy_kv, quantize_int8)
    model = load_byte_seq2seq(shm)
    model.eval()
    log(f"model loaded vocab={model.config.vocab_size}")

    # ---------------- slice ----------------
    pairs, slice_sha = load_slice(Path(REPO_DIR), SLICE, SLICE_SHA)
    srcs = [s for s, _g in pairs]
    log(f"slice: {len(pairs)} rows sha ok ({SLICE})")

    # ---------------- fp32 graphs (single language, no fold) ----------------
    graphs_dir = WORK / "graphs"
    graphs = export_graphs(model, graphs_dir)
    log("fp32 graphs exported (encoder, decoder, decoder-kv; opset 14)")

    # ---------------- zips ----------------
    from imf.pack import pack_zip
    from imf.schema import Metric, ModelMetadata

    trained_from = (
        "run-101-fas-poetry-specialist/best (model.safetensors sha256 "
        f"{state_sha}): ByT5-base, init run-078-fas-diac-base/best (the "
        "fas-vocalized-base-1.0 crown lineage), 3 epochs bs 16x2 MAXLEN 256 "
        "on the vocalized Ganjoor poetry train split 215,067 rows (fas-"
        "ganjoor shards 0-6, holdout exclusion 0 rows dropped; corpus "
        "manifest sha256 81a25fe02e058fdc112903e76cfc2ce91da109e6728a2a6004"
        "f9407986d0cdfb) — the WO99 poetry-register specialist (two-model "
        "line beside fas-vocalized-base-1.0; the crown stays the general "
        "model); poetry gate of record 0.148401 row-mean raw CER on the "
        "pinned 3,497-verse Ganjoor eval (gate <= 0.151375; baseline 0.3367; "
        "run-099 precedent 0.151375) — WO99 verdict 2026-12-21. " + LINEAGE
    )

    def base_meta_for(precision: str) -> ModelMetadata:
        return ModelMetadata(
            format="imf-v1",
            id=MODEL_ID,
            task="diacritization",
            source_script="Arab",
            target="Arab",
            tokenizer="bytes",
            opset=14,
            decoder="kv",
            precision=precision,
            license="BSD-3-Clause",
            trained_from=trained_from,
            # the of-record metrics (the strict validator requires a
            # non-empty metrics block; write_parity adds the parity block on
            # top) — Metric objects, not dicts (pack._to_dict reads .name)
            metrics=(
                Metric(
                    name="poetry_cer_row_mean",
                    value=0.148401,
                    protocol=("greedy num_beams=1 MAXLEN 256 bs 16, row-mean "
                              "raw CER on the pinned 3,497-verse Ganjoor "
                              "poetry eval (word_acc 0.048041)"),
                    source=("isx-training:/run-101-fas-poetry-specialist/"
                            "verdict.json sha256 498d11df6e38640a87b17716e08"
                            "ee32325a3957421c77f7cdb15de4493049700 (WO99)"),
                ),
                Metric(
                    name="docs_cer_row_mean_informational",
                    value=0.199303,
                    protocol=("greedy num_beams=1 MAXLEN 256 bs 16, row-mean "
                              "raw CER on the 7,621-row clean docs instrument "
                              "(word_acc 0.000262; informational — the crown "
                              "stays the general model)"),
                    source=("isx-training:/run-101-fas-poetry-specialist/"
                            "verdict.json (WO99)"),
                ),
                Metric(
                    name="ganjoor_val_cer_row_mean",
                    value=0.037071,
                    protocol=("greedy num_beams=1 MAXLEN 256 bs 16, row-mean "
                              "raw CER on the 5,000-row Ganjoor held-out "
                              "shard 7 (word_acc 0.4698)"),
                    source=("isx-training:/run-101-fas-poetry-specialist/"
                            "verdict.json (WO99)"),
                ),
            ),
        )

    readme = (
        f"# {MODEL_ID}\n\nPersian vocalization poetry-register specialist "
        "(Arab->Arab diacritization) — the WO99 specialist: a generative "
        "ByT5-base initialized from the fas-vocalized-base-1.0 crown "
        "lineage, trained on the vocalized Ganjoor poetry corpus (CC BY-SA "
        "3.0), exported to ONNX with the canonical byte tokenizer (pad=0, "
        "EOS=1, byte b -> id b+3). Greedy decode, MAXLEN 256 (the WO99 "
        "protocol of record). Ships BESIDE the crown: use this model for "
        "poetry, fas-vocalized-base-1.0 for general text. See WO99 "
        "(TODO.sota/99-fas-poetry-specialist.md) and the slice manifest in "
        "conformance/wo99 of the pinning commit.\n")

    zips: dict[str, Path] = {}
    for precision in ("fp32", "int8"):
        pdir = WORK / precision
        pdir.mkdir(parents=True, exist_ok=True)
        for name, src in graphs.items():
            dst = pdir / name
            if precision == "fp32":
                dst.write_bytes(src.read_bytes())
            elif name == "encoder.onnx":
                # the shipped int8 arm keeps the encoder fp32 (the WO95
                # arm construction: only the decoder graphs are quantized)
                shutil.copy(src, dst)
            else:
                quantize_int8(src, dst,
                              nodes_to_exclude=head_matmul_names(src))
        fname = f"{MODEL_ID}-{precision}.zip"
        out_zip = OUT / fname
        pack_zip(pdir, base_meta_for(precision), readme, out_zip)
        zips[precision] = out_zip
        log(f"exported {precision}: {fname} {out_zip.stat().st_size} B")

    # ---------------- torch reference (house math, plain — no fold) ----------------
    from imf.parity import ParityReport, _sessions_from_zip, reference_decode, write_parity
    from imf.text_metrics import char_error_rate

    log(f"torch reference decode ({len(srcs)} rows, MAXLEN {MAXLEN})")
    refs = reference_decode(model, srcs, MAXLEN,
                            resume_path=WORK / "ref-fas.jsonl")

    # ---------------- parity + flips ----------------
    from imf.validator import validate_zip

    fp32_zip = zips["fp32"]
    int8_zip = zips["int8"]
    enc32, kv32 = _sessions_from_zip(fp32_zip)
    enc8, kv8 = _sessions_from_zip(int8_zip)

    cer_ref_sum = 0.0      # torch vs gold (house metric)
    cer_f32_sum = 0.0      # fp32 zip vs gold
    cer_i8_sum = 0.0       # int8 zip vs gold
    flips = 0
    sanity_flips = 0
    t32_all: list[list[int]] = []
    t8_all: list[list[int]] = []
    for i, (src, gold) in enumerate(pairs):
        ref = refs[i]
        t32 = onnx_greedy_kv(enc32, kv32, src, MAXLEN)
        t8 = onnx_greedy_kv(enc8, kv8, src, MAXLEN)
        t32_all.append(t32)
        t8_all.append(t8)
        o32 = decode_tokens(t32)
        o8 = decode_tokens(t8)
        if t8 != t32:
            flips += 1
        if t32 != ref:
            sanity_flips += 1
        cer_ref_sum += char_error_rate(decode_tokens(ref), gold)
        cer_f32_sum += char_error_rate(o32, gold)
        cer_i8_sum += char_error_rate(o8, gold)
        if (i + 1) % 50 == 0:
            log(f"decode pass {i + 1}/{len(pairs)}")
    del enc32, kv32, enc8, kv8
    import gc
    gc.collect()

    n = len(pairs)
    cer_ref_pp = round(100.0 * cer_ref_sum / n, 4)
    cer_f32_pp = round(100.0 * cer_f32_sum / n, 4)
    cer_i8_pp = round(100.0 * cer_i8_sum / n, 4)
    delta_f32 = round(abs(cer_f32_pp - cer_ref_pp), 4)
    delta_i8 = round(abs(cer_i8_pp - cer_ref_pp), 4)
    flip_rate = round(flips / n, 6)
    gate_pass = delta_i8 <= 2.0 and flip_rate <= FLIP_GATE and n >= 500

    verdict: dict = {
        "run": RUN,
        "model_id": MODEL_ID,
        "repo_pin": head,
        "maxlen": MAXLEN,
        "decode_protocol_of_record": (
            "WO99 trainer eval protocol: greedy num_beams=1 MAXLEN 256 bs 16 "
            "(train_fas_poetry_specialist_hf.py; run-101 verdict.json) — "
            "export parity runs the same budget, single-row"),
        "checkpoint": {
            "path": "isx-training:/run-101-fas-poetry-specialist/best",
            "state_dict_sha256": state_sha,
            "state_dict_bytes": state.stat().st_size,
        },
        "slice": {
            "file": SLICE,
            "sha256": slice_sha,
            "rows": n,
            "provenance": "seed-42 sample of the pinned Ganjoor vocalized-"
                          "poetry gate instrument (conformance/wo99 manifest, "
                          "same commit; the WO99 holdout exclusion verified "
                          "0 rows overlap)",
        },
        "gates": {"cer_delta_pp_max": 2.0,
                  "flip_rate_max": FLIP_GATE,
                  "min_samples": 500},
        "torch_reference_vs_gold_cer_pp": cer_ref_pp,
        "fp32_zip_vs_gold_cer_pp": cer_f32_pp,
        "int8_zip_vs_gold_cer_pp": cer_i8_pp,
        "fp32_parity_sanity_delta_pp": delta_f32,
        "int8_parity_cer_delta_pp": delta_i8,
        "int8_parity_gate_pass": delta_i8 <= 2.0 and n >= 500,
        "row_flips_int8_vs_fp32": flips,
        "row_flip_rate": flip_rate,
        "flip_gate_pass": flip_rate <= FLIP_GATE,
        "fp32onnx_vs_torch_sanity_flips": sanity_flips,
        "informational_int8_row_mean_cer": round(cer_i8_sum / n, 5),
        "gate_pass": gate_pass,
    }
    log(f"GATE {'PASS' if gate_pass else 'FAIL'} "
        f"int8_delta={delta_i8}pp flips={flip_rate} sanity_flips={sanity_flips}")

    # write the house parity block into the SHIPPED int8 zip (strict gate)
    report = ParityReport(samples=n, cer_reference=cer_ref_pp,
                          cer_onnx=cer_i8_pp, cer_delta=delta_i8,
                          token_mismatches=sum(1 for a, b in zip(refs, t8_all) if a != b),
                          precision="int8")
    try:
        write_parity(int8_zip, report)
        log("parity block written + strict validation ok")
    except RuntimeError as e:
        log(f"write_parity FAILED: {e}")
        gate_pass = False
        verdict["write_parity_error"] = str(e)

    # golden from the shipped int8 arm
    golden_path = OUT / "golden" / f"{MODEL_ID}-int8.jsonl"
    with golden_path.open("w", encoding="utf-8") as fh:
        for (src, _g), t8 in zip(pairs, t8_all):
            fh.write(json.dumps({"input": src, "tokens": t8},
                                ensure_ascii=False) + "\n")
    verdict["golden_rows"] = len(t8_all)

    # vectors (the urd-vocalized-2.1 shape, single language)
    vectors = {
        "model": MODEL_ID,
        "decode": {"mode": "single-row-greedy",
                   "maxlen": MAXLEN,
                   "note": "plain byte-encoded input; no language sentinel "
                           "(single-language model)"},
        "source_slice": {
            "files": [
                {"file": SLICE, "sha256": slice_sha, "rows": n, "lang": "fas"},
            ],
        },
        "candidate": {
            "zip_file": int8_zip.name,
            "zip_sha256": sha256_file(int8_zip),
        },
        "vectors": [
            {"src": src, "out": decode_tokens(t8), "lang": "fas"}
            for (src, _g), t8 in zip(pairs, t8_all)
        ],
    }
    vec_path = OUT / f"{MODEL_ID}-vectors.json"
    vec_path.write_text(json.dumps(vectors, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    verdict["vectors_rows"] = len(vectors["vectors"])

    # strict-validate both shipped zips (the release gate)
    for precision, zp in zips.items():
        r = validate_zip(zp, strict=(precision == "int8"))
        verdict[f"strict_zip_validation_{precision}"] = bool(r.ok)
        if not r.ok:
            gate_pass = False
            log(f"{precision} validation FAILED: {r.errors}")

    verdict["all_pass"] = gate_pass
    verdict["seconds"] = round(time.time() - t0, 1)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=1))
    log("VERDICT " + json.dumps({"all_pass": gate_pass,
                                 "int8_parity_cer_delta_pp": delta_i8,
                                 "row_flip_rate": flip_rate}))

    # SHA256SUMS sidecar over everything shipped to the bucket
    sums = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "EXPORT_DONE"):
            sums.append(f"{sha256_file(p)}  {p.relative_to(OUT)}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (OUT / "EXPORT_DONE").write_text("ok\n" if gate_pass else "GATE FAIL\n")
    log(f"done in {verdict['seconds']}s; artifacts at {OUT}")


if __name__ == "__main__":
    main()
