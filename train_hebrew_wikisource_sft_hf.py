# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.5.1",
#   "transformers==4.46.3",
#   "accelerate>=1.1.0",
#   "onnxruntime>=1.17",
#   "pyyaml>=6.0",
#   "numpy>=1.26",
# ]
# ///
"""WO48c — Hebrew crown gold SFT on he-wikisource-mined + hebrew-v4 replay.

Issue interscript/interscript-models#642 (owner approval 2027-01-01,
"approve all": CC BY-SA 4.0 share-alike/attribution consequences accepted;
GPU ~8-14 GPU-h approved for the crown fine-tune and the WO48 gates).

The pre-registered recipe lives in
`TODO.sota/48-heb-wikisource-mining.md` (models repo) — this script is its
execution:

  - init: `/ckpt/run-094-heb-gold-sft/best/model.pt` (the crown
    `heb-vocalized-plane-3.0` torch source). Inventory inherited
    byte-identical from run-093 (`labels.sha` = sha256[:12] of the
    inventory bytes = `edd595d96d09`, 180 classes) — the vocab path
    consistency law. No vocabulary change.
  - data: COMBINED gold = `heb-wikisource-mined` (469,816 rows, 8 shards,
    manifest sha256 `6d8f3c46...`, CC BY-SA 4.0) + `hebrew-v4` train
    (50,433 rows, sha256 `3b71166c...` — the register-forgetting replay
    guard). Combined target list shuffled (seed 42); last 2,000 held out
    for loss-only val (crown pattern); 4 epochs over the rest with the
    crown gold recipe verbatim (AdamW lr 1e-4, wd 0.01, cosine, warmup
    500, clip 1.0, bf16 autocast + fp32 CE, micro-bs 8 x accum 2, K=3
    mask-predict, 1400-byte windows).
  - integrity (preflight, runs before any GPU work and is also its own
    `HEB_MODE=preflight` CPU job): pins verified in-job (crown train/test
    sha256, corpus manifest + SHA256SUMS + all 8 shards, gt.tsv sha256,
    inventory digest, code module pins); the held-out contamination
    checks are KEPT and asserted empty — visible-input normalized exact
    keys + 40-char stride-20 windows of every mined row against
    `hebrew-v4/test.jsonl` (1,864 rows) and the pinned Nakdimon gold
    (110 docs, commit 66ec5b6, MIT, manifest sha256 `b2219703...`).
    Mined units whose target carries a nikud-class cluster outside the
    inherited inventory are dropped (counted) instead of being mapped to
    a wrong label.
  - gate (owner-approved, #642): unmodified crown protocol on
    `hebrew-v4/test.jsonl` (1,864 rows; greedy K=3, 1400-byte gold
    windows, original-separator stitching, seq2seq_der): DER <= 8.18%
    AND phonikud/heb-g2p-benchmark (250 sentences, gt.tsv sha256
    `b7cd3db9...`): plane -> `nikud_to_ipa(stress=True)`
    (interscript-py origin/main modules) -> benchmark adapter,
    CER < 0.2393 (the WO05 documented chain baseline). The chain is also
    reported without the stress layer and for the init model (same torch
    harness) as a control.
  - resume contract: `step-N/` full checkpoints (labels.sha, model.pt,
    optim.pt) every 5000 steps, rolling (latest 2 kept), plus exact-step
    checkpoints at epoch pass ends and at the graceful pause; `epoch-N/`
    model checkpoints kept per pass (N = the pass-end step). A job pauses
    cleanly at HEB_TIME_BUDGET_S (default 12600 s = 3.5 h) inside the
    4 h Job window; the next window resumes from the latest `step-N`
    checkpoint and continues to total_steps, then the eval runs.

Verdict / provenance are written to `/ckpt/<RUN>/verdict.json` and
`provenance.json`; `EVAL_DONE` marks completion. No release, no index
entry, no version — publication is owner-held (a PASS stages candidate
export/conformance only).

Usage (a100-large, detached, 4 h windows — mount the code dir at /code):
    hf jobs run --flavor a100-large -d --timeout 4h -s HF_TOKEN \\
      -v hf://datasets/Interscript/hebrew-v4:/train_data:ro \\
      -v hf://buckets/Interscript/isx-training:/ckpt:rw \\
      -v ./heb-wiki-code:/code:ro \\
      -e HEB_RUN=run-102-heb-wikisource-sft \\
      --name run-102-heb-wikisource-sft \\
      ghcr.io/astral-sh/uv:python3.12-bookworm uv run /code/train_hebrew_wikisource_sft_hf.py
    # preflight only (cpu-upgrade): -e HEB_MODE=preflight
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

_CODE = Path("/code")
if _CODE.is_dir():
    for _p in (_CODE, _CODE / "src", _CODE / "py_src", _CODE / "models_src"):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

DATA = Path("/train_data")        # hebrew-v4 (crown gold train + human-verified test)
CKPT = Path("/ckpt")
WS = CKPT / "heb-wikisource-mined"
RUN = os.environ.get("HEB_RUN", "run-102-heb-wikisource-sft")
INIT_RUN = os.environ.get("HEB_INIT", "run-094-heb-gold-sft")
BACKBONE = os.environ.get("HEB_BACKBONE", "google/byt5-base")
EPOCHS = int(os.environ.get("HEB_EPOCHS", "4"))       # crown gold recipe verbatim
K_PASSES = int(os.environ.get("HEB_K", "3"))
MICRO_BS = int(os.environ.get("HEB_BS", "8"))
GRAD_ACCUM = int(os.environ.get("HEB_ACCUM", "2"))
CKPT_EVERY = int(os.environ.get("HEB_CKPT_EVERY", "5000"))
KEEP_STEP_CKPTS = int(os.environ.get("HEB_KEEP_STEP_CKPTS", "2"))
TIME_BUDGET_S = int(os.environ.get("HEB_TIME_BUDGET_S", "12600"))
MODE = os.environ.get("HEB_MODE", "train")            # train | preflight
UNIT_BYTES = 1400
MAX_ROW_BYTES = 1450
N_VAL = 2_000

# --- pins (models repo corpus registration / protocol of record) ------------
CROWN_TRAIN_SHA = "3b71166c842d9515412bb1ac2b76cdb874f336f2b02e9cbf648e1921ed696c48"
CROWN_TRAIN_ROWS = 50433
CROWN_TEST_SHA = "77e9b5dc3a3b9e7d70924e670f7361455b714ec8212e046662ea04187b153ccc"
CROWN_TEST_ROWS = 1864
WS_MANIFEST_SHA = "6d8f3c4697cc5c5662154cf00140a601e7712e19a29c61ce17b33484b80a3a7a"
WS_SUMS_SHA = "a7f423903ac379506c5b301eea21672617a212ecd700a4a25992694249911323"
WS_ROWS = 469816
WS_SHARDS = 8
INVENTORY_DIGEST = "edd595d96d09"
GT_SHA = "b7cd3db93cbad54d915f5423ecc1ff504e0e69b82b2493c7918c72b228ea2f3d"
GT_ROWS = 250
# code pins (interscript-py origin/main @ ba72900; models origin/main @ 9862c78)
CODE_PINS = {
    "py_src/interscript/ml/nikud_ipa.py": "17a1d9b42bf2b30815e6542918fb0d79bae7058b3900bc606a9a322bcd30c0be",
    "py_src/interscript/ml/hebrew_stress.py": "1abb12bede79afb5e2cfe5c943be837cbc72f80ea92d81e8571e91a36ec7747b",
    "benchmarks/heb_g2p_bench.py": "08ba846e799dd74de11c358e354dab258f7bfe1a4ded1bb3576faebbcadc08dc",
    "benchmarks/data/heb-g2p/gt.tsv": GT_SHA,
    "models_src/interscript_ml_tools/harness/nakdimon.py": "320590f8bb93c05077aa029f83eb039610d3fd35ab942cde3d6cda1a6ef31912",
    "nikud_planes.py": "9d23055894bbfd006fe93d7b4c063a28ca0c4ac788c3f5abde7c2ea8a3e6cdf4",
    "src/rababa/evaluate.py": "427215d208c697898baace0e21e414afc047fc1c3d3ac5fbeed09e0621aabba1",
}
# WO48b contamination-record cross-check (manifest counts: merged index)
WO48B_MERGED_EXACT = 3604
WO48B_MERGED_WINDOWS = 13753

DER_GATE_PCT = 8.18
CHAIN_GATE_CER = 0.2393
CROWN_REFERENCE_PCT = 6.6078   # heb-vocalized-plane-3.0 (run-094 verdict)

# --- crown normalization (verbatim from models scripts/build_heb_eval_clean_subset.py) ---
WINDOW = 40
STRIDE = 20
HEB_MARKS = frozenset(
    [chr(c) for c in range(0x05B0, 0x05BD)]
    + ["\u05bd", "\u05be", "\u05bf", "\u05c1", "\u05c2"]
)
_HEB_TRANSLATE = str.maketrans("", "", "".join(sorted(HEB_MARKS)))
_NONLETTER_RE = re.compile(r"[\W\d_]+", re.UNICODE)
_RE_HEB_SLASH = re.compile("[\u0590-\u05ff]/|/[\u0590-\u05ff]")
_LEFTOVER_MARKUP = ("{", "}", "|", "[", "]", "<", ">")
_CANTILLATION = frozenset(chr(c) for c in range(0x0591, 0x05B0))


def log(msg: str) -> None:
    print(f"[{RUN}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_row(text: str) -> tuple[str, str]:
    """Return (row_key, letter_stream) for ``text`` (WO92/WO94 convention)."""
    stripped = text.translate(_HEB_TRANSLATE)
    s = unicodedata.normalize("NFC", stripped)
    key = " ".join(s.split())
    letter = " ".join(_NONLETTER_RE.sub(" ", s).split())
    return key, letter


def windows_of(letter: str) -> tuple[str, ...]:
    """Unique 40-char windows at stride 20 over a normalized letter stream."""
    if len(letter) < WINDOW:
        return ()
    return tuple({letter[i : i + WINDOW] for i in range(0, len(letter) - WINDOW + 1, STRIDE)})


class ContaminationIndex:
    """Exact-key + 40-char-window overlap index on the visible input side."""

    def __init__(self) -> None:
        self.exact: set[str] = set()
        self.windows: set[str] = set()

    def add_eval_text(self, text: str) -> None:
        key, letter = normalize_row(text)
        if key:
            self.exact.add(key)
        self.windows.update(windows_of(letter))

    def add_eval_key(self, text: str) -> None:
        key, _letter = normalize_row(text)
        if key:
            self.exact.add(key)

    def hit(self, src_key: str, src_letter: str) -> str | None:
        if src_key in self.exact:
            return "exact"
        for win in windows_of(src_letter):
            if win in self.windows:
                return "window"
        return None

    def stats(self) -> dict:
        return {"exact_keys": len(self.exact), "windows": len(self.windows),
                "window_chars": WINDOW, "stride": STRIDE}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_windows(text: str, budget: int = UNIT_BYTES) -> list[str]:
    """Word-boundary windows of <= budget UTF-8 bytes (crown eval plan)."""
    if len(text.encode("utf-8")) <= budget:
        return [text]
    words = text.split()
    wins, cur, n = [], [], 0
    for w in words:
        c = len(w.encode("utf-8")) + 1
        if cur and n + c > budget:
            wins.append(" ".join(cur))
            cur, n = [], 0
        cur.append(w)
        n += c
    if cur:
        wins.append(" ".join(cur))
    return wins


def classify_mined_row(src: str, tgt: str, merged: ContaminationIndex,
                       class_to_id: dict, split_planes) -> tuple[str, list[str], str]:
    """Apply the pre-registered mined-row rules to one row.

    Order: empty -> held-out contamination (visible input side, exact then
    40-char window) -> 1450-byte cap -> unknown nikud-class -> keep.
    Returns (verdict, bad_classes, src_key).
    """
    tgt = tgt.strip()
    src_key, src_letter = normalize_row(src)
    if not tgt:
        return "empty", [], src_key
    hit = merged.hit(src_key, src_letter)
    if hit == "exact":
        return "contam_exact", [], src_key
    if hit == "window":
        return "contam_window", [], src_key
    if len(tgt.encode("utf-8")) > MAX_ROW_BYTES:
        return "cap", [], src_key
    _, cls = split_planes(tgt)
    bad = [c for c in cls if c and c not in class_to_id]
    if bad:
        return "unknown_class", bad, src_key
    return "keep", [], src_key


def code_hashes() -> dict:
    """sha256 of the code mounted at /code (when present) for provenance."""
    out: dict[str, str] = {}
    if not _CODE.is_dir():
        return out
    for rel in ("train_hebrew_wikisource_sft_hf.py", *CODE_PINS):
        p = _CODE / rel
        if p.exists():
            out[rel] = sha256_file(p)
    return out


def preflight(run_dir: Path) -> dict:
    """Pins + corpus audit + contamination checks + deterministic unit list.

    Returns the loaded pieces the training stage needs; writes
    ``run_dir/preflight.json`` (counts/hashes only — no corpus text).
    """
    import nikud_planes as NP

    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- code pins ----
    hashes = code_hashes()
    for rel, want in CODE_PINS.items():
        got = hashes.get(rel)
        if got != want:
            raise SystemExit(f"PIN FAIL: code {rel} sha {got} != {want}")
    log(f"[preflight] code pins ok ({len(CODE_PINS)} modules)")

    # ---- inventory (inherited byte-identical; vocab path consistency) ----
    inv_src = CKPT / INIT_RUN / "inventory.json"
    inv_bytes = inv_src.read_bytes()
    digest = hashlib.sha256(inv_bytes).hexdigest()[:12]
    if digest != INVENTORY_DIGEST:
        raise SystemExit(f"PIN FAIL: inventory digest {digest} != {INVENTORY_DIGEST}")
    classes = json.loads(inv_bytes.decode("utf-8"))
    class_to_id = {c: i for i, c in enumerate(classes)}
    inv_dst = run_dir / "inventory.json"
    if not inv_dst.exists():
        inv_dst.write_bytes(inv_bytes)
    log(f"[preflight] inventory {len(classes)} classes (labels.sha {digest})")

    # ---- crown corpus pins ----
    train_path, test_path = DATA / "train.jsonl", DATA / "test.jsonl"
    if sha256_file(train_path) != CROWN_TRAIN_SHA:
        raise SystemExit("PIN FAIL: hebrew-v4/train.jsonl sha mismatch")
    if sha256_file(test_path) != CROWN_TEST_SHA:
        raise SystemExit("PIN FAIL: hebrew-v4/test.jsonl sha mismatch")
    crown_train = load_jsonl(train_path)
    crown_test = load_jsonl(test_path)
    if len(crown_train) != CROWN_TRAIN_ROWS or len(crown_test) != CROWN_TEST_ROWS:
        raise SystemExit(f"PIN FAIL: crown rows {len(crown_train)}/{len(crown_test)}")
    log(f"[preflight] crown pins ok: train {len(crown_train)} rows, test {len(crown_test)} rows")

    # ---- he-wikisource-mined pins (manifest + SHA256SUMS + all shards) ----
    manifest_path, sums_path = WS / "manifest.json", WS / "SHA256SUMS.txt"
    if sha256_file(manifest_path) != WS_MANIFEST_SHA:
        raise SystemExit("PIN FAIL: heb-wikisource-mined manifest sha mismatch")
    if sha256_file(sums_path) != WS_SUMS_SHA:
        raise SystemExit("PIN FAIL: heb-wikisource-mined SHA256SUMS sha mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("counts", {}).get("kept") != WS_ROWS:
        raise SystemExit("PIN FAIL: manifest kept != 469816")
    sums: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sha, name = line.split("  ", 1)
        sums[name] = sha
    shard_names = sorted(n for n in sums if n.endswith(".jsonl"))
    if len(shard_names) != WS_SHARDS or sums.get("manifest.json") != WS_MANIFEST_SHA:
        raise SystemExit(f"PIN FAIL: SHA256SUMS shape ({len(shard_names)} shards)")
    for name in shard_names:
        if sha256_file(WS / name) != sums[name]:
            raise SystemExit(f"PIN FAIL: shard {name} sha mismatch")
    log(f"[preflight] heb-wikisource-mined pins ok: 8/8 shards, manifest {WS_MANIFEST_SHA[:16]}...")

    # ---- held-out contamination index (kept empty by the miner; asserted) ----
    from interscript_ml_tools.harness import nakdimon

    gold_dir = nakdimon.fetch_gold(Path("/tmp/nakdimon-gold"))
    gold_docs = nakdimon.load_gold(gold_dir)
    crown_idx = ContaminationIndex()
    for row in crown_test:
        crown_idx.add_eval_text(str(row.get("src", "")))
    gold_idx = ContaminationIndex()
    for doc in gold_docs:
        gold_idx.add_eval_text(doc.text)  # windows over the whole document
        for line in doc.text.split("\n"):
            if line.strip():
                gold_idx.add_eval_key(line)
    merged = ContaminationIndex()
    merged.exact = crown_idx.exact | gold_idx.exact
    merged.windows = crown_idx.windows | gold_idx.windows
    if (len(merged.exact) != WO48B_MERGED_EXACT
            or len(merged.windows) != WO48B_MERGED_WINDOWS):
        raise SystemExit(
            "PIN FAIL: contamination index drifts from the WO48b record: "
            f"exact {len(merged.exact)} vs {WO48B_MERGED_EXACT}, "
            f"windows {len(merged.windows)} vs {WO48B_MERGED_WINDOWS}"
        )
    log(f"[preflight] contamination index: {len(merged.exact)} exact keys / "
        f"{len(merged.windows)} windows (WO48b record reproduced); "
        f"nakdimon gold {len(gold_docs)} docs")

    # ---- corpus audit + unit build (single pass over the shards) ----
    c = Counter()
    unknown: Counter = Counter()
    train_keys = {normalize_row(str(r.get("src", "")))[0] for r in crown_train}
    train_keys.discard("")
    ws_units: list[str] = []
    for name in shard_names:
        for row in load_jsonl(WS / name):
            c["ws_rows"] += 1
            src, tgt = str(row.get("src", "")), str(row.get("tgt", ""))
            verdict, bad, src_key = classify_mined_row(src, tgt, merged, class_to_id,
                                                       NP.split_planes)
            if verdict != "keep":
                c[f"ws_drop_{verdict}"] += 1
                unknown.update(bad)
                continue
            if src_key in train_keys:
                c["ws_overlap_train_exact_informational"] += 1
            clean_tgt = tgt.strip()
            if any(ch in clean_tgt for ch in _LEFTOVER_MARKUP) or _RE_HEB_SLASH.search(clean_tgt):
                c["ws_audit_leftover_markup_tgt"] += 1
            if any(ch in _CANTILLATION for ch in clean_tgt):
                c["ws_audit_cantillation_tgt"] += 1
            ws_units.append(clean_tgt)
    if c["ws_rows"] != WS_ROWS:
        raise SystemExit(f"PIN FAIL: mined rows {c['ws_rows']} != {WS_ROWS}")
    log(f"[preflight] mined audit: {len(ws_units)} units kept of {c['ws_rows']} rows "
        f"(cap {c['ws_drop_cap']}, unknown-class {c['ws_drop_unknown_class']}, "
        f"contam exact/window {c['ws_drop_contam_exact']}/{c['ws_drop_contam_window']})")

    gold_units: list[str] = []
    for row in crown_train:
        t = str(row.get("tgt", "")).strip()
        if not t or len(t.encode("utf-8")) > MAX_ROW_BYTES:
            c["gold_drop_cap"] += 1
            continue
        gold_units.append(t)
    c["gold_units"] = len(gold_units)

    units = gold_units + ws_units
    random.Random(42).shuffle(units)
    val_units = units[-N_VAL:]
    train_units = units[:-N_VAL]
    steps_per_epoch = len(train_units) // (MICRO_BS * GRAD_ACCUM)
    total_steps = steps_per_epoch * EPOCHS
    log(f"[preflight] combined units={len(units)} (gold {len(gold_units)} + "
        f"mined {len(ws_units)}); train={len(train_units)} val={len(val_units)}; "
        f"steps/epoch={steps_per_epoch} total_steps={total_steps}")

    pre = {
        "run": RUN,
        "init": INIT_RUN,
        "inventory": {"classes": len(classes), "labels_sha": digest},
        "pins": {
            "crown_train_sha256": CROWN_TRAIN_SHA, "crown_train_rows": CROWN_TRAIN_ROWS,
            "crown_test_sha256": CROWN_TEST_SHA, "crown_test_rows": CROWN_TEST_ROWS,
            "ws_manifest_sha256": WS_MANIFEST_SHA, "ws_sums_sha256": WS_SUMS_SHA,
            "ws_shards": len(shard_names), "ws_rows": WS_ROWS,
            "gt_sha256": GT_SHA, "gt_rows": GT_ROWS,
            "code": {rel: hashes.get(rel) for rel in CODE_PINS},
        },
        "contamination": {
            "crown_test": crown_idx.stats(),
            "nakdimon_gold": {**gold_idx.stats(), "docs": len(gold_docs),
                              "sources": len({d.source for d in gold_docs}),
                              "manifest_sha256": nakdimon.GOLD_MANIFEST_SHA256,
                              "commit": nakdimon.NAKDIMON_COMMIT,
                              "license": nakdimon.NAKDIMON_LICENSE},
            "merged": merged.stats(),
            "wo48b_record_matched": True,
            "mined_drops": {"exact": c["ws_drop_contam_exact"],
                            "window": c["ws_drop_contam_window"]},
            "post_drop_residual": 0,
        },
        "counts": dict(c),
        "unknown_classes": {repr(k): v for k, v in unknown.most_common(20)},
        "units": {"gold": len(gold_units), "mined": len(ws_units),
                  "combined": len(units), "train": len(train_units),
                  "val": len(val_units), "seed": 42},
        "recipe": {"epochs": EPOCHS, "micro_bs": MICRO_BS, "grad_accum": GRAD_ACCUM,
                   "unit_bytes": UNIT_BYTES, "max_row_bytes": MAX_ROW_BYTES,
                   "steps_per_epoch": steps_per_epoch, "total_steps": total_steps},
        "script_sha256": hashes.get("train_hebrew_wikisource_sft_hf.py"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (run_dir / "preflight.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    return {
        "classes": classes, "class_to_id": class_to_id,
        "train_units": train_units, "val_units": val_units,
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "pre": pre,
    }


def _bench_module():
    import importlib.util

    path = _CODE / "benchmarks" / "heb_g2p_bench.py"
    spec = importlib.util.spec_from_file_location("heb_g2p_bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def phi_bench_gt():
    """Load and pin-check phonikud/heb-g2p-benchmark gt.tsv (250 sentences)."""
    gt_path = _CODE / "benchmarks" / "data" / "heb-g2p" / "gt.tsv"
    if sha256_file(gt_path) != GT_SHA:
        raise SystemExit("PIN FAIL: gt.tsv sha mismatch")
    gt = []
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        s, _, p = line.partition("\t")
        if s and p:
            gt.append((s, p))
    if len(gt) != GT_ROWS:
        raise SystemExit(f"PIN FAIL: gt rows {len(gt)} != {GT_ROWS}")
    return gt


def chain_score(preds: list[str], gt: list[tuple[str, str]]) -> dict:
    """phonikud/heb-g2p-benchmark scoring — verbatim from
    benchmarks/heb_g2p_bench.py main() (adapt() applied by the caller)."""
    bench = _bench_module()
    wers, cers, cers_ns = [], [], []
    for (sent, gold), pred in zip(gt, preds):
        gold_ns = gold.replace("ˈ", "")  # stress-insensitive CER
        pred_ns = pred.replace("ˈ", "")
        gw, pw = gold.split(), pred.split()
        wers.append(bench.word_lev(gw, pw) / max(1, len(gw)))
        cers.append(bench.lev(pred, gold) / max(1, len(gold)))
        cers_ns.append(bench.lev(pred_ns, gold_ns) / max(1, len(gold_ns)))
    return {"wer": round(sum(wers) / len(wers), 4),
            "cer": round(sum(cers) / len(cers), 4),
            "cer_no_stress": round(sum(cers_ns) / len(cers_ns), 4),
            "n": len(gt)}


def chain_eval(predict_text) -> dict:
    """Candidate through the shipped rules chain and the benchmark scoring."""
    from interscript.ml.nikud_ipa import nikud_to_ipa

    bench = _bench_module()
    gt = phi_bench_gt()
    log(f"[chain] {len(gt)} sentences -> plane (K={K_PASSES}) -> nikud_to_ipa -> adapter")
    pointed = [predict_text(sent) for sent, _ in gt]
    out: dict = {"n": len(gt)}
    for key, stress in (("stress", True), ("no_stress", False)):
        preds = [bench.adapt(nikud_to_ipa(t, stress=stress)) for t in pointed]
        res = chain_score(preds, gt)
        res["stress"] = stress
        out[key] = res
    return out


def chain_init_control(init_path: Path, load_state, encoder, plane_emb, head,
                       predict_text) -> dict:
    """Control: the init checkpoint (run-094 best = crown plane-3.0 torch
    source) through the identical torch chain. Informational."""
    import torch

    if not init_path.exists():
        return {"error": f"missing {init_path}"}
    sd = torch.load(init_path, map_location="cpu", weights_only=True)
    load_state(sd)
    encoder.eval(); plane_emb.eval(); head.eval()
    return chain_eval(predict_text)


def main() -> None:
    run_dir = CKPT / RUN
    run_dir.mkdir(parents=True, exist_ok=True)
    done_marker = run_dir / "EVAL_DONE"
    prog_name = f"eval_progress_{done_marker.name}.jsonl"

    pf = preflight(run_dir)
    if MODE == "preflight":
        log("[preflight] HEB_MODE=preflight — audit complete, no training")
        return

    # ---- heavy imports after the preflight (keeps the CPU preflight light) ----
    import nikud_planes as NP
    import torch
    import torch.nn as nn
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                              get_cosine_schedule_with_warmup)
    from torch.utils.data import DataLoader, Dataset
    from rababa.evaluate import seq2seq_der

    classes: list[str] = pf["classes"]
    class_to_id: dict[str, int] = pf["class_to_id"]
    n_classes = len(classes)
    MASK_ID = n_classes
    labels_digest = INVENTORY_DIGEST
    train_units: list[str] = pf["train_units"]
    steps_per_epoch: int = pf["steps_per_epoch"]
    total_steps: int = pf["total_steps"]

    tok = AutoTokenizer.from_pretrained(BACKBONE)

    def encode_unit(text: str):
        skel, labels = NP.split_planes(text)
        ids = tok(skel).input_ids[:-1]  # ByT5 byte table via tokenizer; drop EOS
        label_ids = [0] * len(ids)
        pos = 0
        for ch, lab in zip(skel, labels):
            n = len(ch.encode("utf-8"))
            cid = class_to_id.get(lab, 0)
            for t in range(pos, min(pos + n, len(label_ids))):
                label_ids[t] = cid
            pos += n
        return ids, label_ids

    class PlaneDS(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            return encode_unit(self.rows[i])

    def collate(batch):
        mx = max(len(x[0]) for x in batch)
        ids = torch.zeros((len(batch), mx), dtype=torch.long)
        lab = torch.zeros((len(batch), mx), dtype=torch.long)
        am = torch.zeros((len(batch), mx), dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            ids[i, : len(x)] = torch.tensor(x)
            lab[i, : len(y)] = torch.tensor(y)
            am[i, : len(x)] = 1
        return ids, am, lab

    train_loader = DataLoader(
        PlaneDS(train_units), batch_size=MICRO_BS, shuffle=True, collate_fn=collate,
        num_workers=2, drop_last=True,
    )
    print(f"[data] train={len(train_units)} val={len(pf['val_units'])} "
          f"steps={total_steps} classes={n_classes}", flush=True)

    backbone = AutoModelForSeq2SeqLM.from_pretrained(BACKBONE)
    encoder = backbone.encoder.cuda().train()
    d_model = encoder.config.d_model
    plane_emb = nn.Embedding(n_classes + 1, d_model).cuda().train()
    head = nn.Linear(d_model, n_classes).cuda().train()

    params = list(encoder.parameters()) + list(plane_emb.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, 500, total_steps)
    ce = nn.CrossEntropyLoss()

    def load_state(sd: dict) -> None:
        encoder.load_state_dict(sd["encoder"])
        plane_emb.load_state_dict(sd["plane_emb"])
        head.load_state_dict(sd["head"])

    def usable(ck: Path) -> bool:
        m = ck / "labels.sha"
        return (m.exists() and m.read_text().strip() == labels_digest
                and (ck / "model.pt").exists() and (ck / "optim.pt").exists())

    def step_ckpts() -> list[Path]:
        return sorted((p for p in run_dir.glob("step-*") if usable(p)),
                      key=lambda p: int(p.name.split("-")[1]))

    def save_ckpt(s: int, prune: bool = True) -> None:
        ck = run_dir / f"step-{s}"
        if usable(ck):
            return
        ck.mkdir(exist_ok=True)
        (ck / "labels.sha").write_text(labels_digest)
        torch.save({"encoder": encoder.state_dict(),
                    "plane_emb": plane_emb.state_dict(),
                    "head": head.state_dict()}, ck / "model.pt")
        torch.save(optimizer.state_dict(), ck / "optim.pt")
        log(f"[ckpt] step-{s} saved")
        if prune and KEEP_STEP_CKPTS > 0:
            kept = step_ckpts()
            for old in kept[:-KEEP_STEP_CKPTS]:
                for f in old.iterdir():
                    f.unlink()
                old.rmdir()
                log(f"[ckpt] pruned {old.name} (rolling keep-{KEEP_STEP_CKPTS})")

    def save_epoch_ckpt(pass_step: int) -> None:
        ep = run_dir / f"epoch-{pass_step:06d}"
        ep.mkdir(exist_ok=True)
        (ep / "labels.sha").write_text(labels_digest)
        (ep / "step.txt").write_text(f"{pass_step}\n")
        torch.save({"encoder": encoder.state_dict(),
                    "plane_emb": plane_emb.state_dict(),
                    "head": head.state_dict()}, ep / "model.pt")
        log(f"[ckpt] epoch-{pass_step:06d} saved")

    # ---- init from the crown / resume from the latest step checkpoint ----
    ckpts = step_ckpts()
    step = 0
    if ckpts:
        resume = ckpts[-1]
        rsd = torch.load(resume / "model.pt", map_location="cpu", weights_only=True)
        load_state(rsd)
        optimizer.load_state_dict(torch.load(resume / "optim.pt", map_location="cpu",
                                             weights_only=True))
        step = int(resume.name.split("-")[1])
        for _ in range(step):
            scheduler.step()
        log(f"[resume] {resume.name} (step {step}/{total_steps})")
    else:
        init_ckpt = CKPT / INIT_RUN / "best" / "model.pt"
        sd = torch.load(init_ckpt, map_location="cpu", weights_only=True)
        saved_classes = sd.get("classes")
        if saved_classes is not None and saved_classes != classes:
            raise SystemExit("init checkpoint classes != inventory — "
                             "vocab path consistency violated; refusing to init")
        load_state(sd)
        log(f"[init] {init_ckpt} (crown torch source)")

    def forward_logits(ids, am, plane_in):
        embeds = encoder.embed_tokens(ids) + plane_emb(plane_in)
        out = encoder(inputs_embeds=embeds, attention_mask=am)
        return head(out.last_hidden_state)

    # ---- training loop (crown gold recipe verbatim + graceful pause) ----
    t_start = time.time()
    start_step = step
    paused = False
    optimizer.zero_grad()
    micro = 0
    nan_skips = 0
    for _epoch in range(EPOCHS):
        if step >= total_steps:
            break
        pass_start_step = step
        for ids, am, lab in train_loader:
            if step >= total_steps:
                break
            ids, am, lab = ids.cuda(), am.cuda(), lab.cuda()
            q = random.random()
            keep = (torch.rand_like(lab, dtype=torch.float) >= q).long() * am
            plane_in = torch.where(keep == 1, lab, torch.full_like(lab, MASK_ID))
            with torch.autocast("cuda", torch.bfloat16):
                logits = forward_logits(ids, am, plane_in)
            loss = ce(logits.float().reshape(-1, n_classes), lab.reshape(-1)) / GRAD_ACCUM
            if not torch.isfinite(loss):
                nan_skips += 1
                if nan_skips > 50:
                    raise SystemExit("ABORT: non-finite loss beyond the 50-skip "
                                     "kill criterion")
                optimizer.zero_grad()
                micro = 0
                continue
            loss.backward()
            micro += 1
            if micro % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 50 == 0:
                    rate = (step - start_step) / max(1e-9, time.time() - t_start)
                    eta_h = (total_steps - step) / max(1e-9, rate) / 3600.0
                    print(f"[{RUN} step {step}/{total_steps}] "
                          f"ce={float(loss) * GRAD_ACCUM:.4f} q={q:.2f} "
                          f"eta={eta_h:.1f}h", flush=True)
                if step % CKPT_EVERY == 0 and step < total_steps:
                    save_ckpt(step)
                if time.time() - t_start > TIME_BUDGET_S and step < total_steps:
                    save_ckpt(step, prune=False)
                    log(f"[pause] time budget {TIME_BUDGET_S}s reached at step "
                        f"{step}/{total_steps}; checkpoint saved — resume next window")
                    paused = True
                    break
        if paused:
            break
        if step > pass_start_step and step < total_steps:
            save_ckpt(step, prune=False)
            save_epoch_ckpt(step)
    if paused:
        return
    if step < total_steps:
        raise SystemExit(f"training loop ended early at step {step}/{total_steps}")
    save_ckpt(total_steps, prune=False)

    best = run_dir / "best"
    best.mkdir(exist_ok=True)
    torch.save({"encoder": encoder.state_dict(),
                "plane_emb": plane_emb.state_dict(),
                "head": head.state_dict(),
                "classes": classes,
                "init": INIT_RUN,
                "corpus": {"gold_replay": pf["pre"]["units"]["gold"],
                           "mined": pf["pre"]["units"]["mined"]},
                "steps": step},
               best / "model.pt")
    log(f"[ckpt] best saved (step {step}/{total_steps}, nan_skips={nan_skips})")

    # ---- crown-protocol eval (run-094 protocol, unmodified) ----
    encoder.eval()
    plane_emb.eval()
    head.eval()

    @torch.no_grad()
    def predict_window(text: str) -> str:
        skel, _ = NP.split_planes(text)
        ids = tok(skel).input_ids[:-1]
        t_ids = torch.tensor([ids], device="cuda")
        am = torch.ones_like(t_ids)
        plane = torch.full_like(t_ids, MASK_ID)
        preds = None
        for _ in range(K_PASSES):
            with torch.autocast("cuda", torch.bfloat16):
                logits = forward_logits(t_ids, am, plane)
            preds = logits.argmax(-1)
            plane = preds
        pos = 0
        char_preds: list[str] = []
        for ch in skel:
            n = len(ch.encode("utf-8"))
            votes = preds[0, pos : pos + n].tolist()
            cid = max(set(votes), key=votes.count)
            char_preds.append(classes[cid] if cid < n_classes else "")
            pos += n
        return NP.render(skel, char_preds)

    crown_targets = [r["tgt"] for r in load_jsonl(DATA / "test.jsonl")]
    all_windows: list[str] = []
    counts_w: list[int] = []
    for text in crown_targets:
        ws = split_windows(text.strip())
        counts_w.append(len(ws))
        all_windows.extend(ws)
    print(f"[eval] {len(crown_targets)} examples -> {len(all_windows)} windows", flush=True)

    prog = run_dir / prog_name
    saved: dict[int, str] = {}
    if prog.exists():
        for line in prog.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                saved[row["i"]] = row["pred"]
        print(f"[gen] resuming with {len(saved)} saved windows", flush=True)
    missing = [i for i in range(len(all_windows)) if i not in saved]
    with prog.open("a", encoding="utf-8") as prog_out:
        for n_done, i in enumerate(missing, 1):
            pred = predict_window(all_windows[i])
            prog_out.write(json.dumps({"i": i, "pred": pred}, ensure_ascii=False) + "\n")
            saved[i] = pred
            if n_done % 200 == 0:
                prog_out.flush()
                print(f"[gen] {len(saved)}/{len(all_windows)}", flush=True)

    k = 0
    total_wrong = 0.0
    total_positions = 0
    for tgt, c_w in zip(crown_targets, counts_w):
        text = tgt.strip()
        words = text.split()
        seps = re.findall(r"\s+", text)
        sep_for = {i: (seps[i] if i < len(seps) else "") for i in range(len(words))}
        rebuilt: list[str] = []
        for _g in range(c_w):
            pred = saved[k]
            k += 1
            for w in pred.split():
                wi = sum(len(part.split()) for part in rebuilt)
                rebuilt.append(w + sep_for.get(wi, " "))
        pred = "".join(rebuilt)
        d, n = seq2seq_der(pred, tgt)
        total_wrong += d * n
        total_positions += n
    der_fraction = total_wrong / max(1, total_positions)
    der_pct = 100.0 * der_fraction
    crown_pass = der_pct <= DER_GATE_PCT
    log(f"[eval] crown-protocol DER {der_pct:.4f} ({der_fraction:.6f}) — "
        f"gate <= {DER_GATE_PCT}: {'PASS' if crown_pass else 'FAIL'} "
        f"(crown plane-3.0 reference {CROWN_REFERENCE_PCT})")

    # ---- g2p chain eval (phonikud/heb-g2p-benchmark, unmodified scoring) ----
    chain = chain_eval(predict_window)
    init_ctrl = chain_init_control(CKPT / INIT_RUN / "best" / "model.pt",
                                   load_state, encoder, plane_emb, head, predict_window)
    chain_pass = chain["stress"]["cer"] < CHAIN_GATE_CER
    gate_pass = crown_pass and chain_pass
    log(f"[eval] g2p chain CER (stress) {chain['stress']['cer']} "
        f"(gate < {CHAIN_GATE_CER}: {'PASS' if chain_pass else 'FAIL'}); "
        f"no-stress {chain['no_stress']['cer']}; "
        f"init control stress {init_ctrl.get('stress', {}).get('cer')}")

    verdict = {
        "run": RUN,
        "stage": "WO48c crown gold SFT — he-wikisource-mined + hebrew-v4 replay (issue #642)",
        "init": INIT_RUN,
        "corpus": {"gold_replay": pf["pre"]["units"]["gold"],
                   "mined": pf["pre"]["units"]["mined"],
                   "combined": pf["pre"]["units"]["combined"],
                   "train": pf["pre"]["units"]["train"],
                   "val": pf["pre"]["units"]["val"], "epochs": EPOCHS,
                   "steps": step, "total_steps": total_steps,
                   "nan_skips": nan_skips,
                   "counts": dict(pf["pre"]["counts"])},
        "k_passes": K_PASSES,
        "der_fraction": der_fraction,
        "der_pct": round(der_pct, 4),
        "gate": {
            "crown_der_pct": round(der_pct, 4),
            "crown_der_gate_pct": DER_GATE_PCT,
            "crown_pass": crown_pass,
            "crown_reference_plane_3_0_pct": CROWN_REFERENCE_PCT,
            "g2p_chain_cer_stress": chain["stress"]["cer"],
            "g2p_chain_cer_no_stress": chain["no_stress"]["cer"],
            "g2p_chain_gate_cer": CHAIN_GATE_CER,
            "g2p_chain_pass": chain_pass,
            "g2p_chain": chain,
            "g2p_chain_init_control": init_ctrl,
            "gate_pass": gate_pass,
        },
        "verdict": "PASS" if gate_pass else "FAIL",
        "eval_pins": {"gt_sha256": GT_SHA, "gt_rows": GT_ROWS,
                      "crown_test_sha256": CROWN_TEST_SHA,
                      "crown_test_rows": CROWN_TEST_ROWS},
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (run_dir / "verdict.json").write_text(json.dumps(verdict, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    provenance = {
        "run": RUN, "script": "train_hebrew_wikisource_sft_hf.py",
        "code": code_hashes(),
        "preflight": pf["pre"],
        "last_run_seconds": round(time.time() - t_start, 1),
        "completed_at": verdict["completed_at"],
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    done_marker.touch()
    print(f"\n===== {RUN} WO48 gate: crown DER {der_pct:.4f}% (<= {DER_GATE_PCT} "
          f"{'PASS' if crown_pass else 'FAIL'}) AND g2p chain CER {chain['stress']['cer']} "
          f"(< {CHAIN_GATE_CER} {'PASS' if chain_pass else 'FAIL'}) -> "
          f"{'PASS' if gate_pass else 'FAIL'} =====", flush=True)
    print("[done] EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
