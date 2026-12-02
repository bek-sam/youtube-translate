"""Tests for pipeline/words.py (Whisper fallback chunking, #9).

Stdlib only -- run with:  python3 -m unittest discover -s tests -v
from the repo root (no models, no network: the transcriber is mocked).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))

import words  # noqa: E402
from common import DEFAULTS  # noqa: E402

SR = 16000


def fake_chunk_factory(hits):
    """A transcriber that returns canned words per window.

    hits: {(window_start_s, window_end_s): [(t_rel, word), ...]}; the returned
    words are the same no matter which window hears them, so an edge word shows
    up twice unless the keep-region logic drops one copy.
    """
    def run(samples, offset_s):
        out = []
        for (a, b), ws in hits.items():
            if abs(a - offset_s) < 0.01:
                out.extend(ws)
        return out
    return run


class TestChunkWindows(unittest.TestCase):
    def test_windows_tile_without_gaps_or_overlaps(self):
        wins = words.chunk_windows(75 * SR, SR, 30, 5)
        self.assertEqual([(a, b) for a, b, _, _ in wins],
                         [(0, 30 * SR), (20 * SR, 50 * SR), (40 * SR, 70 * SR), (60 * SR, 75 * SR)])
        # keep regions tile [0, 75) exactly: each starts where the previous ended
        keeps = [(kf, kt) for _, _, kf, kt in wins]
        self.assertEqual(keeps, [(0, 25), (25, 45), (45, 65), (65, 75)])

    def test_short_audio_is_one_window(self):
        wins = words.chunk_windows(10 * SR, SR, 30, 5)
        self.assertEqual(len(wins), 1)
        self.assertEqual(wins[0][2:], (0, 10))

    def test_exact_multiple_of_step(self):
        wins = words.chunk_windows(60 * SR, SR, 30, 5)
        keeps = [(kf, kt) for _, _, kf, kt in wins]
        self.assertEqual(keeps, [(0, 25), (25, 45), (45, 60)])

    def test_stride_must_leave_a_core(self):
        with self.assertRaises(ValueError):
            words.chunk_windows(60 * SR, SR, 30, 15)
        with self.assertRaises(ValueError):
            words.chunk_windows(60 * SR, SR, 30, -1)


class TestTranscribeWords(unittest.TestCase):
    def test_edge_word_kept_once_with_correct_time(self):
        # 75 s of audio; the word at 30 s is heard by window [20, 50) as t=10
        # and by window [40, 70) as t=-10 (out of range for that window, so a
        # real transcriber would not emit it -- emulate the realistic case:
        # window [0,30) hears it at its very end, window [20,50) hears it early).
        audio = [0.0] * (75 * SR)
        hits = {
            (0, 30): [(29.9, "edge"), (10.0, "early")],
            (20, 50): [(10.0, "edge"), (15.0, "mid")],
            (40, 70): [(5.0, "late"), (22.0, "tail")],
            (60, 75): [(8.0, "end")],
        }
        got = words.transcribe_words(audio, SR, fake_chunk_factory(hits), chunk_s=30, stride_s=5)
        self.assertEqual(got, [[10.0, "early"], [30.0, "edge"], [35.0, "mid"],
                               [45.0, "late"], [62.0, "tail"], [68.0, "end"]])

    def test_word_in_overlap_kept_from_later_window_only(self):
        # word at 26 s: window [0,30) hears it at 26 (in its stride zone, dropped),
        # window [20,50) hears it at 6 (in its core, kept).
        audio = [0.0] * (40 * SR)
        hits = {(0, 30): [(26.0, "overlap")], (20, 40): [(6.0, "overlap")]}
        got = words.transcribe_words(audio, SR, fake_chunk_factory(hits), chunk_s=30, stride_s=5)
        self.assertEqual(got, [[26.0, "overlap"]])

    def test_stride_zero_reproduces_old_fixed_chunks(self):
        # stride 0 = the old behaviour: back-to-back 30 s cuts, no overlap.
        audio = [0.0] * (65 * SR)
        hits = {(0, 30): [(29.5, "before-cut")], (30, 60): [(0.5, "after-cut")],
                (60, 65): [(1.0, "tail")]}
        got = words.transcribe_words(audio, SR, fake_chunk_factory(hits),
                                     chunk_s=30, stride_s=0, dedupe=False)
        self.assertEqual(got, [[29.5, "before-cut"], [30.5, "after-cut"], [61.0, "tail"]])

    def test_empty_audio(self):
        self.assertEqual(words.transcribe_words([], SR, fake_chunk_factory({})), [])


class TestDedupeWords(unittest.TestCase):
    def test_same_word_same_time_dropped(self):
        got = words.dedupe_words([[10.0, "Allah"], [10.02, "allah"], [12.0, "Allah"]])
        self.assertEqual(got, [[10.0, "Allah"], [12.0, "Allah"]])

    def test_genuine_repeats_survive(self):
        got = words.dedupe_words([[10.0, "evet"], [10.4, "evet"], [11.0, "evet"]])
        self.assertEqual(len(got), 3)

    def test_different_words_same_time_survive(self):
        got = words.dedupe_words([[10.0, "bir"], [10.01, "iki"]])
        self.assertEqual(len(got), 2)


class TestFasterWhisperModelName(unittest.TestCase):
    def test_hf_ids(self):
        self.assertEqual(words.faster_whisper_model_name("openai/whisper-small"), "small")
        self.assertEqual(words.faster_whisper_model_name("openai/whisper-large-v3-turbo"),
                         "large-v3-turbo")
        self.assertEqual(words.faster_whisper_model_name("openai/whisper-tiny"), "tiny")

    def test_bare_names_pass_through(self):
        self.assertEqual(words.faster_whisper_model_name("small"), "small")
        self.assertEqual(words.faster_whisper_model_name("large-v3"), "large-v3")


class TestVttWords(unittest.TestCase):
    def test_timed_vtt_parses(self):
        vtt = ("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n"
               "<00:00:01.000><c>merhaba</c> <00:00:01.500><c>dünya</c>\n\n"
               "00:00:03.000 --> 00:00:05.000\nplain line without tags\n")
        p = os.path.join(os.path.dirname(__file__), "fixture.vtt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(vtt)
        try:
            self.assertEqual(words.vtt_words(p), [[1.0, "merhaba"], [1.5, "dünya"]])
        finally:
            os.remove(p)


class TestCompareWords(unittest.TestCase):
    def test_stats(self):
        ref = [[1.0, "merhaba"], [2.0, "dünya"], [3.0, "evet"]]
        hyp = [[1.05, "merhaba"], [2.4, "dünya"], [9.0, "hayır"]]
        stats = words.compare_words(ref, hyp, tol=0.5)
        self.assertEqual(stats["matched"], 2)
        self.assertEqual(stats["match_rate"], 0.667)
        self.assertEqual(stats["median_abs_err_s"], 0.225)
        self.assertEqual(stats["extra_hyp_words"], 1)
        self.assertEqual(stats["missing_ref_words"], 1)

    def test_empty(self):
        self.assertEqual(words.compare_words([], [])["matched"], 0)


class TestConfigDefaults(unittest.TestCase):
    def test_new_keys_have_sane_defaults(self):
        self.assertEqual(DEFAULTS["WHISPER_BACKEND"], "transformers")
        self.assertEqual(DEFAULTS["WHISPER_CHUNK_S"], "30")
        self.assertEqual(DEFAULTS["WHISPER_STRIDE_S"], "5")
        self.assertEqual(DEFAULTS["WHISPER_MODEL"], "openai/whisper-small")


if __name__ == "__main__":
    unittest.main()
