"""Specs for the WO69 B8 language-agnostic seq2seq trainer helpers.

The trainer itself needs torch/transformers/CUDA; the metric helpers are
pure Python and are what the pre-registered gates read, so they are
pinned here: row-mean CER, row-mean PER under the two token conventions,
and the IPA phoneme-token segmentation.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "train_byt5_seq2seq_hf", ROOT / "train_byt5_seq2seq_hf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load()


def test_lev_basic():
    assert M.lev("abc", "abc") == 0
    assert M.lev("abc", "abd") == 1
    assert M.lev("", "abc") == 3
    assert M.lev("kitten", "sitting") == 3


def test_ipa_tokens_stress_and_dots():
    assert M.ipa_tokens("/abˈdɪl.la/") == ["a", "b", "ˈ", "d", "ɪ", "l", "l", "a"]


def test_ipa_tokens_affricate_and_length():
    assert M.ipa_tokens("/al.d͡ʒɛˈriː.ja/") == [
        "a", "l", "d͡ʒ", "ɛ", "ˈ", "r", "iː", "j", "a"]


def test_ipa_tokens_optional_epenthesis_and_modifiers():
    assert M.ipa_tokens("/(ɪ)l ˈfuː.ʔ‿u ˈl‿ɪs.fɛl/")[:6] == [
        "ɪ", "l", "ˈ", "f", "uː", "ʔ"]


def test_ipa_tokens_non_phonemic_still_parses():
    assert M.ipa_tokens("[jaːˈnʌm]") == ["[", "j", "aː", "ˈ", "n", "ʌ", "m", "]"]


def test_per_whitespace_convention():
    pairs = [("a b c", "a b c"), ("x y", "a b c"), ("", "a b")]
    out = M.evaluate_predictions(pairs, "whitespace")
    assert out["rows"] == 3
    # row 1: 0, row 2: 3/3 = 1.0, row 3: lev([], [a,b]) = 2 / 2 = 1.0
    assert out["per"] == round((0 + 1.0 + 1.0) / 3, 5)
    assert out["cer"] == round(
        (0 + M.lev("x y", "a b c") / 5 + M.lev("", "a b") / 3) / 3, 5)
    assert out["word_acc"] == round(1 / 3, 5)


def test_per_ipa_convention_is_row_mean():
    pairs = [("/abˈdɪl.la/", "/abˈdɪl.la/"), ("/abˈdɪl.la/", "/a/")]
    out = M.evaluate_predictions(pairs, "ipa")
    # row 2: gold tokens ["a"]; pred tokens 8 -> lev = 7 / 1 = 7
    assert out["per"] == round((0 + 7.0) / 2, 5)
    assert out["cer"] == round((0 + M.lev("/abˈdɪl.la/", "/a/") / 3) / 2, 5)


def test_identity_baseline_shapes_match_intake():
    # Vietnamese test row: identity CER for (src, tgt) — row mean over the
    # two published sample rows (intake test metric 0.2278 is dataset-wide;
    # here we only pin the helper's arithmetic against a hand count).
    src = "Sap xep"
    gold = "Sắp xếp"
    out = M.evaluate_predictions([(src, gold)], "whitespace")
    assert out["cer"] == round(M.lev(src, gold) / len(gold), 5)
    assert out["per"] == 1.0
    assert out["word_acc"] == 0.0


def test_unknown_convention_raises():
    try:
        M.per_tokens("x", "bogus")
    except ValueError as e:
        assert "unknown PER convention" in str(e)
    else:
        raise AssertionError("expected ValueError")
