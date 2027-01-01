"""WO69 B8 — language-agnostic ByT5 byte seq2seq SFT trainer (JSONL {src,tgt}).

The registered language-agnostic ``sft`` route for the 2-YAML path: the
generic ``{src,tgt}`` jsonl trainer named by the WO69 B8 friction log
(``train_fas_diac_hf.py`` was reusable but Persian/Urdu-named and emitted
CER only). Reads ``/ckpt/<U_DATA or U_RUN>/{train,test}.jsonl`` (rows
``{src, tgt}``), trains ``google/byt5-small`` (or ``U_BACKBONE``) and
evaluates the held-out test split with the house row-mean metrics:

- ``cer``      row-mean raw-char CER: mean_rows lev(pred, gold) / len(gold)
- ``per``      row-mean token error rate on the target, token convention
               ``U_PER_CONVENTION``:
                 ``whitespace``  whitespace-delimited tokens (transliteration
                                 / word-spaced targets)
                 ``ipa``         IPA phoneme tokens — stress marks are
                                 tokens, syllable dots are separators,
                                 tie-bar affricates (t͡ʃ) and length marks
                                 (ː) attach to their base symbol
               = mean_rows lev(tok(pred), tok(gold)) / len(tok(gold))
- ``word_acc`` exact-match fraction (pred == gold)

Verdict gate: ``U_GATE`` threshold on ``U_GATE_METRIC`` (``cer`` or
``per``), strict ``<`` — the pre-registered recipe bar. Writes
``verdict.json`` + ``GATE_DONE`` into the run dir.

Env: U_RUN, U_DATA (default U_RUN), U_TRAIN (train.jsonl), U_TEST
(test.jsonl), U_BACKBONE (google/byt5-small), U_EPOCHS (3), U_BS (16),
U_ACCUM (2), U_LR (3e-4), U_WD (0.01), U_WARMUP (200), U_SCHED
(cosine|linear), U_MAXLEN (1024 — truncation cap only; batches pad to
batch max), U_SEED (42), U_CKPT_EVERY (500 optimizer steps; 0 disables
step checkpoints), U_GATE (float | unset), U_GATE_METRIC (cer),
U_PER_CONVENTION (whitespace|ipa).

Checkpoints: ``epoch-<k>/`` after each epoch (resume = last epoch-<k>),
``step-<n>/`` every U_CKPT_EVERY optimizer steps, ``best/`` at end.

Usage (HF Jobs via ``isxml plan``; a100-large / l4x1):
    -v hf://buckets/Interscript/isx-training:/ckpt:rw
    python /ckpt/<run>/train_byt5_seq2seq_hf.py
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

MAXLEN_DEFAULT = 1024
IPA_MODIFIERS = "ːʰʲˠˤⁿ"


def lev(a, b) -> int:
    """Levenshtein distance over two sequences."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ipa_tokens(ipa: str) -> list[str]:
    """IPA phoneme-token segmentation for the ``ipa`` PER convention.

    Outer ``/.../`` delimiters are stripped; syllable dots are separators
    (not tokens); stress marks (ˈ ˌ) are their own tokens; parentheses
    (optional-epenthesis marks) are separators; a tie-bar affricate
    (``t͡ʃ``) is one token; length/quality modifiers attach to the
    preceding symbol.
    """
    s = ipa.strip()
    if len(s) >= 2 and s[0] == "/" and s[-1] == "/":
        s = s[1:-1]
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ".:" or ch.isspace():
            i += 1
            continue
        if ch in "ˈˌ":
            out.append(ch)
            i += 1
            continue
        if ch in "()":
            i += 1
            continue
        if i + 2 < n and s[i + 1] == "͡":
            tok = s[i:i + 3]
            i += 3
        else:
            tok = ch
            i += 1
        while i < n and s[i] in IPA_MODIFIERS:
            tok += s[i]
            i += 1
        out.append(tok)
    return out


def per_tokens(text: str, convention: str = "whitespace") -> list[str]:
    if convention == "whitespace":
        return text.split()
    if convention == "ipa":
        return ipa_tokens(text)
    raise ValueError(
        f"unknown PER convention {convention!r} "
        "(known: whitespace, ipa)")


def evaluate_predictions(pairs, per_convention: str = "whitespace") -> dict:
    """House row-mean metrics over (pred, gold) pairs.

    ``cer`` is the pre-registered gate metric of the diacritization
    recipes; ``per`` of the g2p / transliteration recipes. Both are
    row-mean: each row contributes its own error ratio, the rows are
    averaged. ``word_acc`` is the exact-match fraction.
    """
    n = len(pairs)
    if n == 0:
        return {"rows": 0, "cer": 0.0, "per": 0.0, "word_acc": 0.0,
                "per_convention": per_convention}
    cer_sum = 0.0
    per_sum = 0.0
    exact = 0
    for pred, gold in pairs:
        p = pred.strip()
        g = gold.strip()
        cer_sum += lev(p, g) / max(1, len(g))
        pt = per_tokens(p, per_convention)
        gt = per_tokens(g, per_convention)
        per_sum += lev(pt, gt) / max(1, len(gt))
        if p == g:
            exact += 1
    return {
        "rows": n,
        "cer": round(cer_sum / n, 5),
        "per": round(per_sum / n, 5),
        "word_acc": round(exact / n, 5),
        "per_convention": per_convention,
    }


def main() -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset

    run = os.environ.get("U_RUN", "run-000-seq2seq")
    data_dir = Path("/ckpt") / os.environ.get("U_DATA", run)
    ckpt = Path("/ckpt") / os.environ.get("U_RUN", run)
    train_file = os.environ.get("U_TRAIN", "train.jsonl")
    test_file = os.environ.get("U_TEST", "test.jsonl")
    backbone = os.environ.get("U_BACKBONE", "google/byt5-small")
    epochs = int(os.environ.get("U_EPOCHS", "3"))
    bs = int(os.environ.get("U_BS", "16"))
    accum = int(os.environ.get("U_ACCUM", "2"))
    maxlen = int(os.environ.get("U_MAXLEN", str(MAXLEN_DEFAULT)))
    seed = int(os.environ.get("U_SEED", "42"))
    ckpt_every = int(os.environ.get("U_CKPT_EVERY", "500"))
    gate_raw = os.environ.get("U_GATE", "").strip()
    gate = float(gate_raw) if gate_raw else None
    gate_metric = os.environ.get("U_GATE_METRIC", "cer").strip().lower()
    per_convention = os.environ.get("U_PER_CONVENTION", "whitespace")
    lr = float(os.environ.get("U_LR", "3e-4"))
    wd = float(os.environ.get("U_WD", "0.01"))
    warmup = int(os.environ.get("U_WARMUP", "200"))
    sched_kind = os.environ.get("U_SCHED", "cosine")

    if gate_metric not in ("cer", "per"):
        raise SystemExit(f"U_GATE_METRIC must be cer|per, got {gate_metric!r}")

    ckpt.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)

    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
        get_linear_schedule_with_warmup,
    )

    def load(name):
        rows = [json.loads(line) for line in (data_dir / name).read_text(
            encoding="utf-8").splitlines() if line.strip()]
        return [(str(r["src"]).strip(), str(r["tgt"]).strip()) for r in rows
                if str(r.get("src", "")).strip() and str(r.get("tgt", "")).strip()]

    train = load(train_file)
    test = load(test_file)
    random.Random(seed).shuffle(train)
    print(f"[data] train={len(train)} test={len(test)} maxlen={maxlen} "
          f"backbone={backbone} seed={seed} per={per_convention}", flush=True)

    tok = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForSeq2SeqLM.from_pretrained(backbone).cuda().train()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    eps = sorted(ckpt.glob("epoch-*"), key=lambda p: int(p.name.split("-")[1]))
    start_ep = 0
    if eps:
        model = AutoModelForSeq2SeqLM.from_pretrained(eps[-1]).cuda().train()
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        start_ep = int(eps[-1].name.split("-")[1]) + 1
        print(f"[resume] {eps[-1].name} (epoch {start_ep})", flush=True)

    class DS(Dataset):
        def __len__(self):
            return len(train)

        def __getitem__(self, i):
            return train[i]

    def collate(b):
        es = [tok(s, truncation=True, max_length=maxlen).input_ids
              for s, _ in b]
        ds_ = [tok(t, truncation=True, max_length=maxlen).input_ids
               for _, t in b]
        mx = max(len(e) for e in es)
        md = max(len(d) for d in ds_)
        ids = torch.zeros((len(b), mx), dtype=torch.long)
        am = torch.zeros((len(b), mx), dtype=torch.long)
        lb = torch.full((len(b), md), -100, dtype=torch.long)
        for i, (e, d) in enumerate(zip(es, ds_, strict=True)):
            ids[i, :len(e)] = torch.tensor(e)
            am[i, :len(e)] = 1
            lb[i, :len(d)] = torch.tensor(d)
        return ids, am, lb

    loader = DataLoader(DS(), batch_size=bs, shuffle=True, collate_fn=collate,
                        num_workers=2, drop_last=True)
    updates_per_epoch = len(loader) // accum
    total_steps = updates_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if sched_kind == "linear":
        sched = get_linear_schedule_with_warmup(opt, warmup, total_steps)
    else:
        sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)

    gstep = start_ep * updates_per_epoch
    micro = 0
    t0 = time.time()
    for _ep in range(start_ep, epochs):
        micro = 0
        for ids, am, lb in loader:
            ids, am, lb = ids.cuda(), am.cuda(), lb.cuda()
            with torch.autocast("cuda", torch.bfloat16):
                out = model(input_ids=ids, attention_mask=am, labels=lb)
            finite = torch.isfinite(out.loss)
            if not finite:
                print(f"[nan] update {gstep}", flush=True)
            else:
                (out.loss / accum).backward()
            micro += 1
            if micro % accum == 0:
                if finite:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                opt.zero_grad()
                gstep += 1
                if gstep % 50 == 0:
                    print(f"[train] {gstep}/{total_steps} "
                          f"loss={float(out.loss):.3f} "
                          f"({gstep / max(time.time() - t0, 1e-6):.1f} it/s)",
                          flush=True)
                if ckpt_every and gstep % ckpt_every == 0:
                    step_dir = ckpt / f"step-{gstep}"
                    step_dir.mkdir(exist_ok=True)
                    model.save_pretrained(step_dir)
                    tok.save_pretrained(step_dir)
                    print(f"[ckpt] step-{gstep} saved", flush=True)
        if micro % accum != 0:
            opt.zero_grad()  # drop the partial accumulation group
        ep_dir = ckpt / f"epoch-{_ep}"
        ep_dir.mkdir(exist_ok=True)
        model.save_pretrained(ep_dir)
        tok.save_pretrained(ep_dir)
        print(f"[ckpt] epoch-{_ep} saved", flush=True)

    model.config.use_cache = True
    model.eval()
    best = ckpt / "best"
    best.mkdir(exist_ok=True)
    model.save_pretrained(best)
    tok.save_pretrained(best)

    preds = []
    with torch.no_grad():
        for i in range(0, len(test), 16):
            batch = [s for s, _ in test[i:i + 16]]
            enc = tok(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=maxlen).to("cuda")
            with torch.autocast("cuda", torch.bfloat16):
                gen = model.generate(**enc, max_new_tokens=maxlen,
                                     num_beams=1)
            preds.extend(tok.batch_decode(gen, skip_special_tokens=True))

    metrics = evaluate_predictions(
        list(zip(preds, [g for _, g in test], strict=True)), per_convention)
    metrics.update({
        "backbone": backbone,
        "run": run,
        "pairs": len(train),
        "epochs": epochs,
        "bs": bs,
        "accum": accum,
        "maxlen": maxlen,
        "seed": seed,
        "per_convention": per_convention,
        "decode": "greedy num_beams=1, bs 16, max_new_tokens maxlen",
    })
    if gate is not None:
        value = metrics.get(gate_metric)
        metrics.update({
            "gate_metric": gate_metric,
            "gate": f"{gate_metric} < {gate} (pre-registered recipe bar)",
            "baseline": gate,
            "verdict": "PASS" if (value is not None and value < gate)
            else "MISS",
        })
    print(json.dumps(metrics), flush=True)
    (ckpt / "verdict.json").write_text(json.dumps(metrics, indent=1))
    (ckpt / "GATE_DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
