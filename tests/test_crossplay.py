"""Tests for the turn logic in scripts/crossplay.py (no word vectors needed).
Run:  python -m unittest discover tests"""
import importlib.util
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("crossplay", os.path.join(ROOT, "scripts", "crossplay.py"))
crossplay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crossplay)

BOARD = {"team": ["pilot", "plane", "nurse"], "opponent": ["ship"], "neutral": ["lemon"],
         "assassin": ["scuba diver"]}


class Scripted:
    def __init__(self, guesses):
        self.guesses = guesses

    def guess(self, clue, n, words):
        return self.guesses[:n]


class TestPlay(unittest.TestCase):
    def test_all_hits(self):
        self.assertEqual(crossplay.play(Scripted(["plane", "pilot"]), "flight", 2, BOARD), (2, None))

    def test_turn_ends_on_first_miss(self):
        self.assertEqual(crossplay.play(Scripted(["plane", "ship", "pilot"]), "x", 3, BOARD),
                         (1, "opponent"))

    def test_assassin(self):
        self.assertEqual(crossplay.play(Scripted(["scuba diver"]), "ocean", 2, BOARD), (0, "assassin"))

    def test_strategy_overrides(self):
        name, over = crossplay.parse_strategy("x:temperature=0.2,robust=true,top=3")
        self.assertEqual((name, over), ("x", {"temperature": 0.2, "robust": True, "top": 3}))


if __name__ == "__main__":
    unittest.main()
