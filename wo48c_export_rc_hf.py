# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.5.1",
#   "transformers==4.46.3",
#   "onnx==1.17.0",
#   "onnxruntime==1.20.1",
#   "numpy>=1.26",
#   "pyyaml>=6.0",
# ]
# ///
"""WO48c candidate export + parity + conformance staging (issue #642).

Runs ONLY on a PASS gate: it refuses unless
`/ckpt/run-102-heb-wikisource-sft/verdict.json` records `gate_pass: true`
(crown-protocol DER <= 8.18 AND g2p-chain CER < 0.2393).

One in-job pass (the WO92 shipgate doctrine) over the run-102 best
checkpoint (crown gold SFT on he-wikisource-mined + hebrew-v4 replay):

  1. pins verified in-job: inventory digest `edd595d96d09`, crown test
     sha256 `77e9b5dc...`, committed eval600 slice sha256 `993581cc...`;
  2. torch fp32 reference decode of the 600-row eval600 heb slice
     (single-row greedy K=3 — the shipped decode mode);
  3. fp32 plane ONNX export (input_ids + plane_ids; opset 17);
  4. int8-DYNAMIC quantization (the crown lineage's shipped mode) and
     int8-STATIC quantization (WO92 house recipe: QDQ, MatMul/Gemm only,
     100-row calibration from reference predictions + MASK mix);
  5. ORT CPU decode of the 600 rows per arm;
  6. parity gates per the classification gate law (#459): DER delta vs
     the fp32 ONNX reference on the committed slice <= 0.25pp (>= 500
     samples); mean/max per-row CER delta and row flip rate recorded
     informationally (WO92 style);
  7. the unmodified `benchmarks/heb_g2p_bench.py <zip> --stress` (and
     without) run as a subprocess on the staged candidate zip — the
     artifact-level phonikud/heb-g2p-benchmark chain numbers;
  8. candidate zip(s) (only arms that clear the DER-delta gate) with the
     RC lane id `heb-vocalized-plane-wo48c` (final
     `heb-vocalized-plane-{major.minor}` = owner decision), golden
     {"input","output"} x 600, conformance vectors {src,out} x 600,
     parity report, verdict, SHA256SUMS, EXPORT_DONE -> /ckpt/wo48c-rc/.

STAGING ONLY: no Release, no index entry, no version number. Publication
and version selection are owner calls.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

_CODE = Path("/code")
if _CODE.is_dir():
    for _p in (_CODE, _CODE / "src", _CODE / "py_src", _CODE / "models_src"):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

DATA = Path("/train_data")
CKPT = Path("/ckpt")
RUN = os.environ.get("HEB_RUN", "run-102-heb-wikisource-sft")
RUN_DIR = CKPT / RUN
RC = CKPT / "wo48c-rc"
BACKBONE = "google/byt5-base"
K_PASSES = 3
SLICE_ROWS = 600
SLICE_SHA = "993581cc411b73f3196e6441d0e4f8ae2a01810c2e2e7974a2651b179cdce5c3"
CHANNEL_SHA = "77e9b5dc3a3b9e7d70924e670f7361455b714ec8212e046662ea04187b153ccc"
INVENTORY_DIGEST = "edd595d96d09"
CAND_ID = "heb-vocalized-plane-wo48c"   # RC lane id; final version = owner decision
DER_DELTA_GATE_PP = 0.25                # classification gate law #459
CALIB_ROWS = 100
GT_SHA = "b7cd3db93cbad54d915f5423ecc1ff504e0e69b82b2493c7918c72b228ea2f3d"


def log(*a):
    print("[wo48c-rc]", *a, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cer(a: str, b: str) -> float:
    if not b:
        return 0.0 if not a else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(b)


def load_slice() -> list[dict]:
    path = Path("/code/eval600/heb_eval_600.jsonl")
    got = sha256_file(path)
    if got != SLICE_SHA:
        raise SystemExit(f"PIN FAIL: eval600 slice sha {got} != {SLICE_SHA}")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) != SLICE_ROWS:
        raise SystemExit(f"PIN FAIL: slice rows {len(rows)} != {SLICE_ROWS}")
    chan = sha256_file(DATA / "test.jsonl")
    if chan != CHANNEL_SHA:
        raise SystemExit(f"PIN FAIL: crown test sha {chan} != {CHANNEL_SHA}")
    log(f"eval600 slice {len(rows)} rows, sha verified; crown test sha verified")
    return rows


def main() -> None:
    import torch
    import torch.nn as nn
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    import nikud_planes as NP
    from rababa.evaluate import seq2seq_der

    t0 = time.time()

    # ---- gate precondition: PASS verdict ----
    vpath = RUN_DIR / "verdict.json"
    if not vpath.exists():
        raise SystemExit("ABORT: no verdict.json — the training gate has not run")
    verdict = json.loads(vpath.read_text(encoding="utf-8"))
    if verdict.get("verdict") != "PASS" or not verdict.get("gate", {}).get("gate_pass"):
        raise SystemExit("ABORT: WO48 gate is not PASS — candidate export refused "
                         "(recorded negative; nothing staged)")
    log(f"gate PASS verdict verified: DER {verdict['gate']['crown_der_pct']}% / "
        f"chain CER {verdict['gate']['g2p_chain_cer_stress']}")

    inv_path = RUN_DIR / "inventory.json"
    if not inv_path.exists():
        inv_path = CKPT / "run-094-heb-gold-sft" / "inventory.json"
    digest = hashlib.sha256(inv_path.read_bytes()).hexdigest()[:12]
    if digest != INVENTORY_DIGEST:
        raise SystemExit(f"PIN FAIL: inventory digest {digest}")
    classes = json.loads(inv_path.read_text(encoding="utf-8"))
    n_classes = len(classes)
    MASK_ID = n_classes
    ckpt_path = RUN_DIR / "best" / "model.pt"
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if sd.get("classes") is not None and sd["classes"] != classes:
        raise SystemExit("PIN FAIL: checkpoint classes != inventory")
    log(f"checkpoint {ckpt_path} (sha256 {sha256_file(ckpt_path)[:16]}...); "
        f"{n_classes} classes, digest {digest}")

    tok = AutoTokenizer.from_pretrained(BACKBONE)

    def encode_ids(text: str) -> list[int]:
        return tok(text).input_ids[:-1]  # ByT5 byte table; drop EOS

    def render(skel: str, preds) -> str:
        pos = 0
        char_preds: list[str] = []
        for ch in skel:
            n = len(ch.encode("utf-8"))
            votes = preds[0, pos: pos + n].tolist()
            cid = max(set(votes), key=votes.count)
            char_preds.append(classes[cid] if cid < n_classes else "")
            pos += n
        return NP.render(skel, char_preds)

    # ---- 1. torch fp32 reference decode (shipped decode mode) ----
    backbone = AutoModelForSeq2SeqLM.from_pretrained(BACKBONE)
    encoder = backbone.encoder.cuda().eval()
    d_model = encoder.config.d_model
    plane_emb = nn.Embedding(n_classes + 1, d_model).cuda().eval()
    head = nn.Linear(d_model, n_classes).cuda().eval()
    encoder.load_state_dict(sd["encoder"])
    plane_emb.load_state_dict(sd["plane_emb"])
    head.load_state_dict(sd["head"])

    def torch_predict(ids_cpu):
        t = ids_cpu.cuda()
        am = torch.ones_like(t)
        plane = torch.full_like(t, MASK_ID)
        preds = None
        for _ in range(K_PASSES):
            with torch.autocast("cuda", torch.bfloat16):
                embeds = encoder.embed_tokens(t) + plane_emb(plane)
                out = encoder(inputs_embeds=embeds, attention_mask=am)
                logits = head(out.last_hidden_state)
            preds = logits.argmax(-1)
            plane = preds
        return preds

    slice_rows = load_slice()
    torch_rows = []
    calib_inputs: list[torch.Tensor] = []
    calib_preds: list[torch.Tensor] = []
    for i, row in enumerate(slice_rows):
        skel, _ = NP.split_planes(row["src"])
        ids_cpu = torch.tensor([encode_ids(skel)], dtype=torch.long)
        preds = torch_predict(ids_cpu)
        torch_rows.append({"input": row["src"], "output": render(skel, preds)})
        if i < CALIB_ROWS:
            calib_inputs.append(ids_cpu)
            calib_preds.append(preds.detach().cpu())
        if (i + 1) % 100 == 0:
            log(f"torch decode {i + 1}/{len(slice_rows)} ({time.time() - t0:.0f}s)")
    torch_path = RC / "reference-torch-bf16.jsonl"
    RC.mkdir(parents=True, exist_ok=True)
    torch_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in torch_rows),
        encoding="utf-8")
    log(f"torch decode done ({time.time() - t0:.0f}s)")

    # ---- 2. fp32 ONNX export ----
    class PlaneOnnxMod(nn.Module):
        def __init__(self, enc, emb, hd):
            super().__init__()
            self.encoder = enc
            self.plane_emb = emb
            self.head = hd

        def forward(self, input_ids, plane_ids):
            embeds = self.encoder.embed_tokens(input_ids) + self.plane_emb(plane_ids)
            out = self.encoder(inputs_embeds=embeds)
            return self.head(out.last_hidden_state)

    plane_onnx = PlaneOnnxMod(encoder.cpu(), plane_emb.cpu(), head.cpu()).eval()
    fp32_path = RC / "plane-fp32.onnx"
    dummy_ids = torch.zeros((1, 64), dtype=torch.long)
    dummy_plane = torch.full_like(dummy_ids, MASK_ID)
    with torch.no_grad():
        torch.onnx.export(
            plane_onnx, (dummy_ids, dummy_plane), str(fp32_path),
            input_names=["input_ids", "plane_ids"],
            output_names=["class_logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                          "plane_ids": {0: "batch", 1: "seq"},
                          "class_logits": {0: "batch", 1: "seq"}},
            opset_version=17, dynamo=False,
        )
    log(f"fp32 onnx {fp32_path.stat().st_size / 1e6:.1f} MB")

    # ---- 3. int8-DYNAMIC (the crown's shipped mode) ----
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                          QuantType, quantize_dynamic,
                                          quantize_static)
    dyn_path = RC / "plane-int8dynamic.onnx"
    quantize_dynamic(str(fp32_path), str(dyn_path), weight_type=QuantType.QInt8)
    log(f"int8dynamic onnx {dyn_path.stat().st_size / 1e6:.1f} MB")

    # ---- 4. int8-STATIC (WO92 house recipe: QDQ MatMul/Gemm only) ----
    calib_inputs_all = list(calib_inputs)
    calib_preds_all = list(calib_preds)
    for j in range(0, len(calib_preds), 2):
        calib_preds_all.append(torch.full_like(calib_preds[j], MASK_ID))
        calib_inputs_all.append(calib_inputs[j])

    class PlaneCalibReader(CalibrationDataReader):
        def __init__(self):
            self._iter = iter(zip(calib_inputs_all, calib_preds_all))

        def get_next(self):
            for ids, preds in self._iter:
                return {"input_ids": ids.numpy(), "plane_ids": preds.numpy()}
            return None

    static_path = RC / "plane-int8static.onnx"
    quantize_static(
        str(fp32_path), str(static_path),
        calibration_data_reader=PlaneCalibReader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    log(f"int8static onnx {static_path.stat().st_size / 1e6:.1f} MB "
        f"({len(calib_preds_all)} calibration rows)")

    # ---- 5. ORT CPU decode per arm ----
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8

    def ort_session(path: Path):
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        return s

    def ort_decode(session, rows):
        out_rows = []
        for i, row in enumerate(rows):
            skel, _ = NP.split_planes(row["src"])
            ids = torch.tensor([encode_ids(skel)], dtype=torch.long)
            plane = torch.full_like(ids, MASK_ID)
            preds = None
            for _ in range(K_PASSES):
                logits = session.run(None, {"input_ids": ids.numpy(),
                                            "plane_ids": plane.numpy()})[0]
                preds = torch.from_numpy(logits).argmax(-1)
                plane = preds
            out_rows.append({"input": row["src"], "output": render(skel, preds)})
            if (i + 1) % 100 == 0:
                log(f"ort decode {i + 1}/{len(rows)} ({time.time() - t_onnx:.0f}s)")
        return out_rows

    t_onnx = time.time()
    fp32_sess = ort_session(fp32_path)
    _skel0, _ = NP.split_planes(slice_rows[0]["src"])
    _ids0 = torch.tensor([encode_ids(_skel0)], dtype=torch.long)
    _plane0 = torch.full_like(_ids0, MASK_ID)
    fp32_sess.run(None, {"input_ids": _ids0.numpy(), "plane_ids": _plane0.numpy()})
    ref_rows = ort_decode(fp32_sess, slice_rows)
    ref_path = RC / "reference-fp32-onnx.jsonl"
    ref_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ref_rows),
                        encoding="utf-8")
    sanity_flips = sum(1 for a, b in zip(ref_rows, torch_rows) if a["output"] != b["output"])
    log(f"fp32 reference decode done ({time.time() - t_onnx:.0f}s); "
        f"sanity fp32onnx-vs-torch flips={sanity_flips}/{len(ref_rows)}")

    def slice_der(rows) -> float:
        wrong, total = 0.0, 0
        for row, out in zip(slice_rows, rows):
            d, n = seq2seq_der(out["output"], row["tgt"].strip())
            wrong += d * n
            total += n
        return 100.0 * wrong / max(1, total)

    arms: dict[str, dict] = {}
    arm_outputs: dict[str, list[dict]] = {}
    der_ref = slice_der(ref_rows)
    for arm, path in (("int8-dynamic", dyn_path), ("int8-static", static_path)):
        sess = ort_session(path)
        rows = ort_decode(sess, slice_rows)
        arm_outputs[arm] = rows
        deltas = [cer(c["output"], r["output"]) for c, r in zip(rows, ref_rows)]
        flips = sum(1 for c, r in zip(rows, ref_rows) if c["output"] != r["output"])
        mean_pp = 100.0 * sum(deltas) / len(deltas)
        max_pp = 100.0 * max(deltas)
        der_arm = slice_der(rows)
        der_delta = der_arm - der_ref
        arms[arm] = {
            "parity": {
                "der_delta_pp": round(der_delta, 4),
                "der_delta_gate_pp": DER_DELTA_GATE_PP,
                "der_gate_pass": der_delta <= DER_DELTA_GATE_PP,
                "mean_cer_delta_pp": round(mean_pp, 4),
                "max_cer_delta_pp": round(max_pp, 4),
                "flips": flips,
                "flip_rate": round(flips / len(rows), 6),
                "samples": len(rows),
                "reference": "fp32 ONNX artifact decoded under ORT CPU x86",
            },
            "informational_slice_der_pp": {
                "fp32_onnx": round(der_ref, 4),
                "int8": round(der_arm, 4),
                "der_cost_pp": round(der_delta, 4),
                "torch_bf16": round(slice_der(torch_rows), 4),
            },
        }
        log(f"parity {arm}: der_delta={der_delta:+.4f}pp (gate <= {DER_DELTA_GATE_PP}) "
            f"mean_cer_delta={mean_pp:.4f}pp flips={flips}/{len(rows)} "
            f"pass={der_delta <= DER_DELTA_GATE_PP}")

    # ---- 6. candidate zips (arms that clear the DER-delta gate only) ----
    classes_bytes = json.dumps(classes, ensure_ascii=False, indent=1).encode("utf-8")
    verdict_gate = verdict["gate"]
    zips: dict[str, dict] = {}
    golden_paths: dict[str, Path] = {}
    vectors: dict[str, list[dict]] = {}
    for arm, onnx_path in (("int8-dynamic", dyn_path), ("int8-static", static_path)):
        if not arms[arm]["parity"]["der_gate_pass"]:
            log(f"skip zip for {arm}: DER-delta gate not cleared")
            continue
        onnx_bytes = onnx_path.read_bytes()
        onnx_member = "plane-int8dynamic.onnx" if arm == "int8-dynamic" else "plane-int8static.onnx"
        meta = (
            f"id: {CAND_ID}  # RC lane id; final heb-vocalized-plane-{{major.minor}} = owner decision\n"
            "task: diacritization\n"
            "target: Hebr\n"
            "kind: plane\n"
            f"precision: {arm}\n"
            f"k_passes: {K_PASSES}\n"
            "decode: single-row-greedy\n"
            "license: BSD-3-Clause\n"
            "trained_from: interscript-train train_hebrew_wikisource_sft_hf.py (WO48c crown gold SFT,\n"
            "  run-102-heb-wikisource-sft) on run-094-heb-gold-sft best (crown plane-3.0); gold =\n"
            "  he-wikisource-mined (CC BY-SA 4.0, owner-approved license_review, issue #642) + hebrew-v4 train replay\n"
            "data_attribution: Wikimedia Hebrew Wikisource (he.wikisource.org) dump snapshot 2026-12-01,\n"
            "  CC BY-SA 4.0; per-row attribution via title+pageid+revid (page history); share-alike\n"
            "  dependency note on derived weights\n"
            "metrics:\n"
            "- name: der_total_greedy\n"
            f"  value: {verdict_gate['crown_der_pct']}\n"
            "  protocol: crown protocol (greedy K=3, seq2seq_der), Nakdimon test 1,864 rows\n"
            "  source: isx-training:/run-102-heb-wikisource-sft/verdict.json\n"
            "- name: g2p_chain_cer_stress\n"
            f"  value: {verdict_gate['g2p_chain_cer_stress']}\n"
            "  protocol: phonikud/heb-g2p-benchmark 250 sentences, plane -> nikud_to_ipa(stress=True) -> adapter\n"
            "  source: isx-training:/run-102-heb-wikisource-sft/verdict.json\n"
            "parity:\n"
            f"  samples: {len(slice_rows)}\n"
            f"  der_delta_pp: {arms[arm]['parity']['der_delta_pp']}\n"
            f"  cer_delta: {arms[arm]['parity']['mean_cer_delta_pp']}\n"
            f"  flip_rate: {arms[arm]['parity']['flip_rate']}\n"
            "  gate: classification law #459 (DER-delta <= 0.25pp vs fp32 ONNX, 600 samples)\n"
            "sha256:\n"
            f"  {onnx_member}: {hashlib.sha256(onnx_bytes).hexdigest()}\n"
            f"  classes.json: {hashlib.sha256(classes_bytes).hexdigest()}\n"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr("metadata.yaml", meta)
            zf.writestr("classes.json", classes_bytes)
            zf.writestr(onnx_member, onnx_bytes)
        zip_path = RC / f"{CAND_ID}-{arm.replace('-', '')}.zip"
        zip_path.write_bytes(buf.getvalue())
        golden_path = RC / f"{CAND_ID}-{arm.replace('-', '')}-golden.jsonl"
        golden_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in arm_outputs[arm]),
            encoding="utf-8")
        golden_paths[arm] = golden_path
        vectors[arm] = [{"src": r["input"], "out": r["output"]} for r in arm_outputs[arm]]
        zips[arm] = {
            "zip": zip_path.name,
            "zip_sha256": sha256_file(zip_path),
            "zip_bytes": zip_path.stat().st_size,
            "onnx_member": onnx_member,
            "onnx_member_sha256": hashlib.sha256(onnx_bytes).hexdigest(),
            "golden": golden_path.name,
            "golden_sha256": sha256_file(golden_path),
            "classes_sha256": hashlib.sha256(classes_bytes).hexdigest(),
        }
        log(f"candidate zip {zip_path.name} ({zip_path.stat().st_size / 1e6:.1f} MB) "
            f"sha256 {zips[arm]['zip_sha256'][:16]}...")

    # ---- 7. chain bench on the candidate zip (unmodified bench script) ----
    chain_artifact: dict[str, dict] = {}
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_CODE / 'py_src'}:{_CODE}"
    for arm, z in zips.items():
        zpath = RC / z["zip"]
        chain_artifact[arm] = {}
        for flag in ("--stress", ""):
            cmd = [sys.executable, str(_CODE / "benchmarks" / "heb_g2p_bench.py"),
                   str(zpath)] + ([flag] if flag else [])
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
            if proc.returncode != 0:
                raise SystemExit(f"chain bench failed ({arm} {flag}): {proc.stderr[-800:]}")
            line = [l for l in proc.stdout.splitlines() if l.strip().startswith("{")][-1]
            res = json.loads(line)
            chain_artifact[arm]["stress" if flag else "no_stress"] = res
            log(f"chain bench {arm} {flag or 'no-stress'}: {json.dumps(res)}")

    # ---- 8. reports, vectors, SHA256SUMS, EXPORT_DONE ----
    parity_report = {
        "stage": "wo48c-rc export",
        "run": RUN,
        "candidate_id": CAND_ID,
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "slice": {"file": "conformance/wo20/eval600/heb_eval_600.jsonl",
                  "rows": len(slice_rows), "sha256": SLICE_SHA},
        "decode_mode": "single-row greedy K=3 (shipped)",
        "reference": "the fp32 ONNX artifact decoded under ORT CPU (the published "
                     "round's definition); torch bf16-autocast decode is a sanity lane only",
        "sanity": {"fp32onnx_vs_torch_flips": sanity_flips,
                   "note": "autocast noise indicator, not a gate"},
        "gate": {"kind": "classification law #459",
                 "der_delta_max_pp": DER_DELTA_GATE_PP,
                 "samples_min": 500},
        "arms": arms,
        "chain_bench_artifact": chain_artifact,
        "trainer_gate": verdict_gate,
        "trainer_verdict_sha256": sha256_file(vpath),
    }
    (RC / "parity-report.json").write_text(json.dumps(parity_report, indent=1),
                                           encoding="utf-8")
    for arm, vecs in vectors.items():
        vectors_doc = {
            "model": CAND_ID,
            "decode": {"mode": "single-row-greedy",
                       "note": f"plane contract: K={K_PASSES} mask-predict greedy; candidate lane (owner version decision pending)"},
            "source_slice": {"file": "conformance/wo20/eval600/heb_eval_600.jsonl",
                             "sha256": SLICE_SHA},
            "candidate": {"zip_sha256": zips[arm]["zip_sha256"],
                          "onnx_member_sha256": zips[arm]["onnx_member_sha256"]},
            "vectors": vecs,
        }
        (RC / f"conformance-vectors-{arm.replace('-', '')}.json").write_text(
            json.dumps(vectors_doc, indent=1, ensure_ascii=False), encoding="utf-8")

    final = {
        "stage": "wo48c-rc",
        "status": ("STAGED — NOT PUBLISHED. No release, no index entry, no "
                   "version number; publication and version selection are owner "
                   "decisions (explicit owner-stated semver)."),
        "candidate_id": CAND_ID,
        "run": RUN,
        "trainer_gate": {"crown_der_pct": verdict_gate["crown_der_pct"],
                         "crown_der_gate_pct": verdict_gate["crown_der_gate_pct"],
                         "g2p_chain_cer_stress": verdict_gate["g2p_chain_cer_stress"],
                         "g2p_chain_gate_cer": verdict_gate["g2p_chain_gate_cer"],
                         "gate_pass": True},
        "arms": {arm: {"parity": arms[arm]["parity"],
                       "informational_slice_der_pp": arms[arm]["informational_slice_der_pp"],
                       "staged_zip": zips.get(arm)}
                 for arm in arms},
        "chain_bench_artifact": chain_artifact,
        "sanity_fp32onnx_vs_torch_flips": sanity_flips,
        "elapsed_s": round(time.time() - t0),
    }
    (RC / "verdict.json").write_text(json.dumps(final, indent=1), encoding="utf-8")

    sums = []
    for name in sorted(p.name for p in RC.iterdir()
                       if p.is_file() and p.name not in ("SHA256SUMS.txt", "EXPORT_DONE")):
        sums.append(f"{sha256_file(RC / name)}  {name}")
    (RC / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (RC / "EXPORT_DONE").write_text(json.dumps(
        {"arms": list(zips), "elapsed_s": round(time.time() - t0)}) + "\n", encoding="utf-8")
    log("summary " + json.dumps({"arms": {a: arms[a]["parity"]["der_gate_pass"] for a in arms},
                                 "zips": {a: zips[a]["zip"] for a in zips},
                                 "elapsed_s": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
