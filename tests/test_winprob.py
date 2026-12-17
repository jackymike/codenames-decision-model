"""Tests for the win percentage simulation, with made-up similarities so the
word vectors don't need to be built.  Run:  python -m unittest discover tests"""
import io
import unittest

import numpy as np

from codenames_solver.cli import Session
from codenames_solver.winprob import WinSettings, format_result, win_percentage

WORDS = [f"w{i:02d}" for i in range(25)]
# 9 red, 8 blue, 7 innocent, 1 assassin
LETTERS = list("rrrrrrrrr" "bbbbbbbb" "iiiiiii" "x")


class FakeVectors:
    def __init__(self, n):
        self.words = ["clue" + chr(97 + i) for i in range(n)]


class FakeSolver:
    """Clue k links strongly to the board words in groups[k] and to nothing else."""

    def __init__(self, groups):
        self.groups = groups
        self.v = FakeVectors(len(groups))

    def _candidates(self, vocab_size, min_zipf):
        return np.arange(len(self.groups))

    def similarity(self, ids, board_words, nb_weight):
        S = np.full((len(ids), len(board_words)), 0.05)
        for r, k in enumerate(ids):
            for w in self.groups[k]:
                S[r, board_words.index(w)] = 0.8
        return S

    def rarity(self, word, s):
        return 0.0


# red's nine words fall into three tight groups; blue's eight have one clue each
GROUPED = FakeSolver([WORDS[0:3], WORDS[3:6], WORDS[6:9]] + [[w] for w in WORDS[9:17]])


class WinPercentage(unittest.TestCase):
    def run_games(self, solver=GROUPED, **kw):
        return win_percentage(solver, WORDS, LETTERS, settings=WinSettings(games=60, **kw))

    def test_grouped_team_is_favoured(self):
        res = self.run_games()
        self.assertEqual(res.red.wins + res.blue.wins + res.draws, 60)
        self.assertEqual(res.first, "red")  # the team with more words starts
        self.assertGreater(res.pct("red"), 0.9)
        self.assertEqual(res.favourite(), "red")
        self.assertGreater(res.red.per_turn, 2.5)
        self.assertLess(res.blue.per_turn, 1.5)
        self.assertEqual(res.red.opening.split()[1], "3")

    def test_revealed_words_and_first_team(self):
        # blue starts with only two words left and goes first: blue should win
        revealed = WORDS[9:15]
        res = win_percentage(GROUPED, WORDS, LETTERS, revealed,
                             WinSettings(games=40, first="blue"))
        self.assertEqual(res.first, "blue")
        self.assertEqual(res.blue.words, 2)
        self.assertGreater(res.pct("blue"), 0.9)
        self.assertIn("blue goes first", format_result(res))

    def test_finished_game_is_an_error(self):
        with self.assertRaises(ValueError):
            win_percentage(GROUPED, WORDS, LETTERS, WORDS[9:17], WinSettings(games=5))


class WinCommand(unittest.TestCase):
    def session(self, text):
        out = io.StringIO()
        s = Session(stdin=io.StringIO(text), out=out, interactive=False,
                    solver_factory=lambda: GROUPED)
        return s.run(), out.getvalue()

    def test_win_command(self):
        board = "new_board\n" + "\n".join(WORDS) + "\n" + "".join(LETTERS) + "\n"
        code, out = self.session(board + "win --games 30\nwin --games 0\n")
        self.assertIn("win percentage over 30 simulated games (red goes first)", out)
        self.assertIn("Red is favoured.", out)
        self.assertIn("error: --games must be at least 1", out)
        self.assertEqual(code, 1)

    def test_win_needs_a_board(self):
        code, out = self.session("win\n")
        self.assertIn("no board yet", out)


class HeaderEstimate(unittest.TestCase):
    def test_estimate_leaves_header_when_board_changes(self):
        items = []
        s = Session(stdin=io.StringIO(""), out=io.StringIO(), interactive=False,
                    solver_factory=lambda: GROUPED)
        s.ui.set_header_items = lambda xs: items.append(list(xs))
        from codenames_solver.board import Board
        s.board = Board(list(WORDS), list(LETTERS))
        s.dispatch("win --games 10")
        self.assertTrue(items[-1][0].startswith("win: red"))
        s._drop_stale_win()
        self.assertEqual(len(items), 1)  # unchanged board keeps the estimate
        s.dispatch("reveal w00")
        s._drop_stale_win()
        self.assertEqual(items[-1], [])
