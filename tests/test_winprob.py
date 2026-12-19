"""Tests for the win percentage simulation, with made-up similarities so the
word vectors don't need to be built.  Run:  python -m unittest discover tests"""
import io
import unittest

import numpy as np

from codenames_solver.cli import Session
from codenames_solver.winprob import (WinSettings, board_similarity, format_result,
                                      format_similarity,
                                      win_percentage)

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

    def board_similarity(self, board_words, nb_weight):
        """Words in the same group score 0.6 with each other, others 0.1; w16 sits
        close to the assassin (w24)."""
        k = len(board_words)
        M = np.full((k, k), 0.1)
        for g in self.groups:
            ix = [board_words.index(w) for w in g]
            M[np.ix_(ix, ix)] = 0.6
        a, b = board_words.index("w16"), board_words.index("w24")
        M[a, b] = M[b, a] = 0.5
        np.fill_diagonal(M, 1.0)
        return M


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
        self.assertIn("cosine similarity between each team's covered words", out)
        self.assertIn("cosine similarity to the assassin (W24)", out)
        self.assertEqual(code, 1)

    def test_win_needs_a_board(self):
        code, out = self.session("win\n")
        self.assertIn("no board yet", out)


class Similarity(unittest.TestCase):
    def test_team_and_assassin_scores(self):
        sim = board_similarity(GROUPED, WORDS, LETTERS)
        self.assertEqual(sim.assassin, "w24")
        self.assertEqual(sim.red.words, WORDS[0:9])
        self.assertEqual(sim.red.matrix.shape, (9, 9))
        # each red word has 2 teammates at 0.6 and 6 at 0.1
        self.assertAlmostEqual(sim.red.mean, (2 * 0.6 + 6 * 0.1) / 8)
        self.assertAlmostEqual(sim.blue.mean, 0.1)
        self.assertEqual(sim.blue.assassin[0], ("w16", 0.5))
        self.assertEqual(len(sim.blue.assassin), 8)

    def test_revealed_words_are_left_out(self):
        sim = board_similarity(GROUPED, WORDS, LETTERS, revealed=WORDS[:8])
        self.assertEqual(sim.red.words, ["w08"])
        self.assertIn("red: 1 word, average over all pairs -", format_similarity(sim))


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


class TurnEvents(unittest.TestCase):
    def test_every_turn_is_reported(self):
        events = []
        res = win_percentage(GROUPED, WORDS, LETTERS, settings=WinSettings(games=20),
                             on_turn=events.append)
        self.assertEqual(len(events), sum(res.lengths))
        self.assertEqual(len(res.running), 20)
        self.assertEqual(sum(res.endings.values()), 20)
        self.assertEqual([e.turn for e in res.sample], list(range(len(res.sample))))
        last = res.sample[-1]
        self.assertIsNotNone(last.winner)
        self.assertEqual(last.reason, "cleared")
        # the opening decision lists the best clue it weighed for each count
        self.assertEqual([n for n, _, _ in res.sample[0].decision.options], [1, 2, 3, 4])
        self.assertGreater(res.reused, 0)  # later games reuse earlier positions
        for e in events:
            for p in e.picks:
                self.assertIn(p.word, e.revealed)

    def test_live_view_and_report_draw(self):
        try:
            from rich.console import Console
        except ImportError:
            self.skipTest("rich not installed")
        from codenames_solver.board import Board
        from codenames_solver.ui import Pane, RichUI, WinView, win_report, PANE_HEIGHT
        board = Board(list(WORDS), list(LETTERS))
        c = Console(file=io.StringIO(), width=130, record=True)
        ws = WinSettings(games=30)
        view = WinView(board, ws, c)
        ui = RichUI(io.StringIO())
        pane = Pane(ui)
        pane.board, pane.view = board, view
        seen = []

        def on_turn(ev):
            view.turn(ev)
            if ev.game == 5 and ev.turn == 1:
                lines = pane.lines(130)
                self.assertEqual(len(lines), PANE_HEIGHT)
                for line in lines:
                    c.print(line)
                c.print(view.render())
                seen.append(True)
        res = win_percentage(GROUPED, WORDS, LETTERS, settings=ws,
                             progress=lambda d, t, r: view.progress(d, t, r), on_turn=on_turn)
        view.finish()
        c.print(view.summary())
        win_report(c, res)
        text = c.export_text()
        self.assertTrue(seen)
        for want in ("playing game 6 of 30", "game 6 turn 2", "BLUE CLUE", "RED ",
                     "the game being played", "played 30 games", "How the estimate settled",
                     "How games ended", "red won: all its words found", "Game length",
                     "Game 1, turn by turn", "best clue per count"):
            self.assertIn(want, text)
