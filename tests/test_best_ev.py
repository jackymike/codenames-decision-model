"""Plain `guess` (Settings.n = 0) compares clue counts by expected value.
Uses a fake similarity matrix, so the word vectors don't need to be built."""
import unittest

import numpy as np

from codenames_solver.solver import Settings, Solver, auto_counts

BOARD = {"team": ["nurse", "hospital", "pilot", "plane"],
         "opponent": ["beach", "dog"], "neutral": ["apple"], "assassin": ["knight"]}
CLUES = ["wide", "pair", "dud"]
# similarity of each clue to each board word, in the order of BOARD's roles
SIM = {"wide": [0.6, 0.6, 0.6, 0.6, 0.0, 0.0, 0.0, 0.0],   # a safe 4
       "pair": [0.8, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # a perfect 2
       "dud":  [0.2, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]}


class FakeVectors:
    words = CLUES
    index = {w: i for i, w in enumerate(words)}


def fake_solver():
    solver = Solver.__new__(Solver)
    solver.v = FakeVectors()
    solver._zipf_cache = {w: 6.0 for w in CLUES}
    solver._candidates = lambda *a: np.arange(len(CLUES))

    def similarity(ids, words, nb):
        order = [w for role in ("team", "opponent", "neutral", "assassin") for w in BOARD[role]]
        cols = [order.index(w) for w in words]
        return np.array([[SIM[CLUES[i]][c] for c in cols] for i in ids])
    solver.similarity = similarity
    return solver


class AutoCounts(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(auto_counts(9), (2, 3, 4))
        self.assertEqual(auto_counts(3), (2, 3))
        self.assertEqual(auto_counts(2), (2,))
        self.assertEqual(auto_counts(1), (1,))
        self.assertEqual(auto_counts(9, max_n=5), (2, 3, 4, 5))


class BestEV(unittest.TestCase):
    def test_a_good_four_beats_a_perfect_two(self):
        out = fake_solver().solve(BOARD, (), Settings(n=0, simulations=2000))
        self.assertEqual((out[0].word, out[0].n), ("wide", 4))
        self.assertEqual(out[1].word, "pair")
        self.assertEqual([c.word for c in out].count("wide"), 1)  # one row per clue word

    def test_never_below_two(self):
        out = fake_solver().solve(BOARD, (), Settings(n=0, simulations=500))
        self.assertTrue(all(c.n >= 2 for c in out))

    def test_one_word_left_gives_a_one(self):
        out = fake_solver().solve(BOARD, ("hospital", "pilot", "plane"),
                                  Settings(n=0, simulations=500))
        self.assertTrue(all(c.n == 1 for c in out))

    def test_fixed_count_still_works(self):
        out = fake_solver().solve(BOARD, (), Settings(n=2, simulations=500))
        self.assertTrue(all(c.n == 2 for c in out))
        self.assertEqual(out[0].word, "pair")


if __name__ == "__main__":
    unittest.main()
