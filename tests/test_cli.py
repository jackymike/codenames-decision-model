"""Tests for the terminal interface. They use a stub solver, so the word
vectors don't need to be built.  Run:  python -m unittest discover tests"""
import io
import json
import os
import tempfile
import unittest

from codenames_solver.board import Board, BoardError, load_board
from codenames_solver.cli import Session
from codenames_solver.solver import Clue

WORDS = ["nurse", "hospital", "beach", "pilot", "plane",
         "bark", "tree", "dog", "spring", "apple",
         "cat", "bank", "river", "ship", "china",
         "ice cream", "knight", "bat", "ruler", "glass",
         "horn", "lemon", "snow", "bolt", "scuba diver"]
LETTERS = "rrrrr rrrrb bbbbb bbiii iiiix"


class StubSolver:
    def __init__(self):
        self.calls = []

    def solve(self, board, revealed, settings):
        self.calls.append((board, list(revealed), settings))
        live = [w for w in board["team"] if w not in revealed]
        return [Clue(word="stub", n=settings.n, targets=live[:settings.n], ev=1.0, p_all=0.5,
                     p_assassin=0.0, exp_correct=1.0, margin=0.1,
                     nearest_danger=board["assassin"][0])]


def run(text):
    out, stub = io.StringIO(), StubSolver()
    s = Session(stdin=io.StringIO(text), out=out, interactive=False,
                solver_factory=lambda: stub)
    code = s.run()
    return code, out.getvalue(), s, stub


NEW_BOARD = "/codenames new_board\n" + "\n".join(WORDS) + "\n" + LETTERS + "\n"


class NewBoard(unittest.TestCase):
    def test_one_per_line(self):
        code, out, s, _ = run(NEW_BOARD)
        self.assertEqual(code, 0, out)
        self.assertEqual(s.board.words, WORDS)
        self.assertEqual("".join(s.board.assignments), LETTERS.replace(" ", ""))

    def test_letters_one_per_line_with_comments_and_commas(self):
        text = ("# header\n/codenames new_board\n\n" + ", ".join(WORDS[:5]) + "\n"
                + "\n".join(WORDS[5:]) + "\n# now letters\n"
                + "\n".join(LETTERS.replace(" ", "")) + "\n")
        code, out, s, _ = run(text)
        self.assertEqual(code, 0, out)
        self.assertEqual(s.board.words, WORDS)

    def test_bad_letter_fails(self):
        code, out, s, _ = run("/codenames new_board\n" + "\n".join(WORDS) + "\nrrrrq\n")
        self.assertEqual(code, 1)
        self.assertIn("unknown assignment", out)
        self.assertIsNone(s.board)

    def test_early_eof_fails(self):
        code, out, s, _ = run("/codenames new_board\n" + "\n".join(WORDS[:10]) + "\n")
        self.assertEqual(code, 1)
        self.assertIn("10 of 25 words", out)

    def test_missing_word_is_caught_at_first_letter(self):
        code, out, s, _ = run("/codenames new_board\n" + "\n".join(WORDS[:24]) + "\n"
                              + "\n".join(LETTERS.replace(" ", "")) + "\n")
        self.assertEqual(code, 1)
        self.assertIn("only 24 of 25 words", out)
        self.assertIsNone(s.board)
        self.assertNotIn("unknown command", out)  # leftover letters are skipped

    def test_commands_after_failed_board_still_run(self):
        code, out, _, _ = run("/codenames new_board\nfoo\nbar\n/codenames help\n")
        self.assertEqual(code, 1)
        self.assertIn("board incomplete (2 words", out)
        self.assertIn("save_board", out)  # help still ran

    def test_leftover_lines_skipped_after_bad_board(self):
        code, out, _, _ = run("/codenames new_board\n" + "\n".join(WORDS[:24]) + "\nr\nb\nb\n"
                              "/codenames help\n")
        self.assertIn("skipped 2 leftover", out)
        self.assertIn("save_board", out)

    def test_two_assassins_fails(self):
        code, out, _, _ = run("/codenames new_board\n" + "\n".join(WORDS) + "\n"
                              + LETTERS.replace("b", "x", 1) + "\n")
        self.assertEqual(code, 1)
        self.assertIn("exactly 1 assassin", out)


class Guess(unittest.TestCase):
    def test_guess_red_default(self):
        code, out, _, stub = run(NEW_BOARD + "/codenames guess 3\n")
        self.assertEqual(code, 0, out)
        board, revealed, settings = stub.calls[0]
        self.assertEqual(settings.n, 3)
        self.assertEqual(board["team"], WORDS[:9])
        self.assertEqual(board["assassin"], ["scuba diver"])
        self.assertIn("STUB 3", out)

    def test_guess_blue_with_options(self):
        code, out, _, stub = run(NEW_BOARD + "guess 2 --team b --risk 20 --exclude sea,water --top 3\n")
        self.assertEqual(code, 0, out)
        board, _, settings = stub.calls[0]
        self.assertEqual(board["team"], WORDS[9:17])
        self.assertEqual(settings.assassin_penalty, 20)
        self.assertEqual(settings.exclude, {"sea", "water"})
        self.assertEqual(settings.top, 3)
        self.assertFalse(settings.rerank)

    def test_guess_rerank_flags(self):
        _, out, _, stub = run(NEW_BOARD + "guess 2 --rerank --rerank-top 5 --llm-weight 0.5\n")
        settings = stub.calls[0][2]
        self.assertTrue(settings.rerank)
        self.assertEqual((settings.rerank_top, settings.llm_weight), (5, 0.5))

    def test_team_command(self):
        _, _, _, stub = run(NEW_BOARD + "/codenames team b\n/codenames guess 1\n")
        self.assertEqual(stub.calls[0][0]["team"], WORDS[9:17])

    def test_reveal_passes_revealed(self):
        code, out, _, stub = run(NEW_BOARD + "/codenames reveal nurse, ice cream\n/codenames guess 2\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(sorted(stub.calls[0][1]), ["ice cream", "nurse"])

    def test_guess_without_board(self):
        code, out, _, _ = run("/codenames guess 2\n")
        self.assertEqual(code, 1)
        self.assertIn("no board yet", out)

    def test_errors_do_not_stop_later_commands(self):
        code, out, _, stub = run(NEW_BOARD + "/codenames guess two\n/codenames guess 2\n")
        self.assertEqual(code, 1)
        self.assertEqual(len(stub.calls), 1)


class SaveLoad(unittest.TestCase):
    def test_round_trip_txt_and_json(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("b.txt", "b.json"):
                p = os.path.join(d, name)
                code, out, s, _ = run(NEW_BOARD + "reveal dog\n" + f"/codenames save_board {p}\n")
                self.assertEqual(code, 0, out)
                b = load_board(p)
                self.assertEqual(b.words, WORDS)
                self.assertEqual(b.assignments, s.board.assignments)
                self.assertEqual(b.revealed, {"dog"})
                code, out, s, _ = run(f"/codenames load_board {p}\n/codenames show\n")
                self.assertEqual(code, 0, out)
                self.assertEqual(s.board.words, WORDS)

    def test_load_board_only_text_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.txt")
            with open(p, "w") as f:
                f.write("# a test board\n\n" + "\n".join(WORDS) + "\n\n"
                        + "\n".join(LETTERS.replace(" ", "")) + "\n")
            self.assertEqual(load_board(p).words, WORDS)

    def test_load_legacy_json(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        b = load_board(os.path.join(here, "examples", "board1.json"))
        self.assertEqual(b.for_team("red")["team"][0], "nurse")
        self.assertEqual(b.assignments.count("x"), 1)


class Misc(unittest.TestCase):
    def test_unknown_command(self):
        code, out, _, _ = run("/codenames dance\n")
        self.assertEqual(code, 1)
        self.assertIn("unknown command", out)

    def test_quit_stops_reading(self):
        _, _, _, stub = run(NEW_BOARD + "quit\nguess 2\n")
        self.assertEqual(stub.calls, [])

    def test_warning_for_unusual_counts(self):
        _, out, _, _ = run("/codenames new_board\n" + "\n".join(WORDS) + "\n"
                           + "rrrrrrrrrrbbbbbbbiiiiiiix\n")
        self.assertIn("unusual counts", out)


if __name__ == "__main__":
    unittest.main()
