"""Tests for the WO48c Hebrew crown SFT trainer's pure rule helpers.

Synthetic Hebrew strings only — no corpus text, no network, no torch.
Covers the pre-registered mined-row rules (contamination exact/window,
1450-byte cap, unknown-class drop), the crown normalization/window
helpers, and the eval window plan.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nikud_planes


def _load_trainer():
    path = Path(__file__).resolve().parent / "train_hebrew_wikisource_sft_hf.py"
    spec = importlib.util.spec_from_file_location("train_heb_ws_sft", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load_trainer()


class TestNormalization(unittest.TestCase):
    def test_marks_stripped_in_row_key(self):
        key_pointed, _ = T.normalize_row("בְּרֵאשִׁית בָּרָא")
        key_plain, _ = T.normalize_row("בראשית ברא")
        self.assertEqual(key_pointed, key_plain)
        self.assertEqual(key_plain, "בראשית ברא")

    def test_maqaf_stripped_joins_words(self):
        # the 18-char crown mark set includes maqaf U+05BE, so the key
        # "knows" the words join without a space (WO92/WO94 convention)
        key, _ = T.normalize_row("כָּל־הָעָם")
        self.assertEqual(key, "כלהעם")

    def test_letter_stream_separates_punctuation(self):
        _, letter = T.normalize_row("אָב, אֵם.")
        self.assertEqual(letter, "אב אם")

    def test_windows_of_short_is_empty(self):
        self.assertEqual(T.windows_of("שלום"), ())
        short = "א" * 39
        self.assertEqual(T.windows_of(short), ())

    def test_windows_of_stride_20(self):
        letters = "".join(chr(0x05D0 + (i % 22)) for i in range(80))
        wins = T.windows_of(letters)
        self.assertEqual(len(wins), 3)  # starts 0, 20, 40 (40-char windows)
        self.assertEqual(set(wins), {letters[0:40], letters[20:60], letters[40:80]})




class TestContaminationIndex(unittest.TestCase):
    def setUp(self):
        self.idx = T.ContaminationIndex()
        # 80-letter synthetic row -> one exact key + 3 windows
        self.eval_text = "".join(chr(0x05D0 + (i % 22)) for i in range(80))
        self.idx.add_eval_text(self.eval_text)

    def test_exact_hit(self):
        key, letter = T.normalize_row(self.eval_text)
        self.assertEqual(self.idx.hit(key, letter), "exact")

    def test_window_hit_on_substring(self):
        window = self.eval_text[20:60]
        key, letter = T.normalize_row(window)
        self.assertNotIn(key, self.idx.exact)
        self.assertEqual(self.idx.hit(key, letter), "window")

    def test_no_hit(self):
        key, letter = T.normalize_row("שלום עולם טוב ויפה מאוד מאוד מאוד מאוד")
        self.assertIsNone(self.idx.hit(key, letter))

    def test_add_eval_key_is_exact_only(self):
        idx = T.ContaminationIndex()
        idx.add_eval_key("שִׁיר הַשִּׁירִים")
        key, letter = T.normalize_row("שִׁיר הַשִּׁירִים")
        self.assertEqual(idx.hit(key, letter), "exact")
        self.assertEqual(idx.stats()["windows"], 0)


class TestClassifyMinedRow(unittest.TestCase):
    def setUp(self):
        self.eval_text = "".join(chr(0x05D0 + (i % 22)) for i in range(80))
        self.merged = T.ContaminationIndex()
        self.merged.add_eval_text(self.eval_text)
        self.classes = nikud_planes.plane_classes(["בְּרֵאשִׁית בָּרָא", "שָׁלוֹם"])
        self.class_to_id = {c: i for i, c in enumerate(self.classes)}

    def _call(self, src, tgt):
        return T.classify_mined_row(src, tgt, self.merged, self.class_to_id,
                                    nikud_planes.split_planes)

    def test_valid_row_kept(self):
        verdict, bad, src_key = self._call("בראשית ברא", "בְּרֵאשִׁית בָּרָא")
        self.assertEqual(verdict, "keep")
        self.assertEqual(bad, [])
        self.assertEqual(src_key, "בראשית ברא")

    def test_empty_dropped(self):
        self.assertEqual(self._call("שלום", "   ")[0], "empty")

    def test_exact_contamination_dropped(self):
        verdict, _, _ = self._call(self.eval_text,
                                   "שָׁלוֹם עַל הָעוֹלָם וְעַל כֻּלּוֹ")
        self.assertEqual(verdict, "contam_exact")

    def test_window_contamination_dropped(self):
        win = self.eval_text[20:60]
        verdict, _, _ = self._call(win, "שָׁלוֹם עַל הָעוֹלָם וְעַל כֻּלּוֹ")
        self.assertEqual(verdict, "contam_window")

    def test_cap_dropped(self):
        tgt = "שָׁלוֹם " * 220  # well over 1450 UTF-8 bytes
        self.assertGreater(len(tgt.encode("utf-8")), T.MAX_ROW_BYTES)
        self.assertEqual(self._call("שלום " * 220, tgt)[0], "cap")

    def test_unknown_class_dropped(self):
        _, cls = nikud_planes.split_planes("בְּרֵאשִׁית")
        self.assertIn("ֵ", cls)
        slim = {"": 0}  # inventory without any nikud cluster
        verdict, bad, _ = T.classify_mined_row(
            "בראשית", "בְּרֵאשִׁית", self.merged, slim, nikud_planes.split_planes
        )
        self.assertEqual(verdict, "unknown_class")
        self.assertTrue(bad)


class TestSplitWindows(unittest.TestCase):
    def test_short_text_single_window(self):
        self.assertEqual(T.split_windows("שלום עולם"), ["שלום עולם"])

    def test_long_text_windows_within_budget(self):
        text = " ".join(["שָׁלוֹם"] * 400)
        wins = T.split_windows(text)
        self.assertGreater(len(wins), 1)
        for w in wins:
            self.assertLessEqual(len(w.encode("utf-8")), T.UNIT_BYTES)
        self.assertEqual(" ".join(wins).split(), text.split())


if __name__ == "__main__":
    unittest.main()
