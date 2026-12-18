"""Tests for the terminal interface. They use a stub solver, so the word
vectors don't need to be built.  Run:  python -m unittest discover tests"""
import io
import json
import os
import tempfile
import unittest

from codenames_solver.board import Board, BoardError, load_board
from codenames_solver.cli import Session

# keep the tests away from the real ~/.codenames_options.json
_OPTS_DIR = tempfile.mkdtemp()
os.environ["CODENAMES_OPTIONS"] = os.path.join(_OPTS_DIR, "options.json")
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
        n = settings.n or 2
        return [Clue(word="stub", n=n, targets=live[:n], ev=1.0, p_all=0.5,
                     p_assassin=0.0, exp_correct=1.0, margin=0.1,
                     nearest_danger=board["assassin"][0])]

    def evaluate(self, board, revealed, word, settings):
        self.calls.append(("evaluate", word, settings))
        live = [w for w in board["team"] if w not in revealed]
        counts = [settings.n] if settings.n else range(1, min(4, len(live)) + 1)
        return [Clue(word=word, n=n, targets=live[:n], ev=0.5 * n, p_all=0.5,
                     p_assassin=0.0, exp_correct=1.0, margin=0.1,
                     nearest_danger=board["assassin"][0]) for n in counts]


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

    def test_plain_guess_picks_the_count(self):
        code, out, _, stub = run(NEW_BOARD + "guess\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(stub.calls[0][2].n, 0)  # 0 = best EV over counts
        self.assertIn("best expected value", out)

    def test_guess_blue_with_options(self):
        code, out, _, stub = run(NEW_BOARD + "guess 2 --team b --risk 20 --exclude sea,water --top 3\n")
        self.assertEqual(code, 0, out)
        board, _, settings = stub.calls[0]
        self.assertEqual(board["team"], WORDS[9:17])
        self.assertEqual(settings.assassin_penalty, 20)
        self.assertEqual(settings.exclude, {"sea", "water"})
        self.assertEqual(settings.top, 3)

    def test_review_and_proposals_on_by_default(self):
        _, out, _, stub = run(NEW_BOARD + "guess 2\nguess 2 --no-propose\nguess 2 --no-rerank\n")
        on, no_propose, no_rerank = (c[2] for c in stub.calls)
        self.assertTrue(on.rerank and on.propose)
        self.assertTrue(no_propose.rerank)
        self.assertFalse(no_propose.propose)
        self.assertFalse(no_rerank.rerank or no_rerank.propose)  # proposals need the review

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


class EvaluateGuess(unittest.TestCase):
    def test_every_count_and_compare(self):
        code, out, _, stub = run(NEW_BOARD + "evaluate-guess medic\n")
        self.assertEqual(code, 0, out)
        _, word, settings = stub.calls[0]
        self.assertEqual((word, settings.n), ("medic", 0))
        self.assertFalse(settings.propose)
        compare = stub.calls[1][2]  # then guess's vector ranking, to compare against
        self.assertFalse(compare.rerank or compare.propose)
        self.assertIn("MEDIC 4", out)
        self.assertIn("best count: MEDIC 4", out)
        self.assertIn("top pick STUB", out)

    def test_count_and_flags(self):
        code, out, _, stub = run(NEW_BOARD + "eval medic 2 --team b --no-rerank --no-compare\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(len(stub.calls), 1)
        _, word, settings = stub.calls[0]
        self.assertEqual(settings.n, 2)
        self.assertFalse(settings.rerank)
        self.assertIn("MEDIC 2", out)
        self.assertNotIn("best count", out)

    def test_illegal_clue_warns_but_scores(self):
        code, out, _, stub = run(NEW_BOARD + "evaluate-guess nurses 2 --no-compare\n")
        self.assertEqual(code, 0, out)
        self.assertIn("breaks the clue rules", out)
        self.assertIn("NURSES 2", out)

    def test_needs_a_clue(self):
        code, out, _, _ = run(NEW_BOARD + "evaluate-guess\n")
        self.assertEqual(code, 1)
        self.assertIn("evaluate-guess TIDE 2", out)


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


class Edit(unittest.TestCase):
    def test_edit_word_by_index(self):
        code, out, s, _ = run(NEW_BOARD + "/codenames edit 12 sword\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(s.board.words[11], "sword")
        self.assertEqual(s.board.assignments[11], "b")
        self.assertIn("row 3, col 2: BANK (blue) -> SWORD (blue)", out)

    def test_edit_letter_by_row_col(self):
        code, out, s, _ = run(NEW_BOARD + "/codenames edit 3,2 r\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(s.board.words[11], "bank")
        self.assertEqual(s.board.assignments[11], "r")

    def test_edit_multiword_and_letter(self):
        code, out, s, _ = run(NEW_BOARD + "edit r1c1 ice skate i\nedit 1 \"hot dog\"\n")
        self.assertEqual(code, 0, out)
        self.assertEqual((s.board.words[0], s.board.assignments[0]), ("hot dog", "i"))

    def test_edit_swap_assassin(self):
        code, out, s, _ = run(NEW_BOARD + "edit 25 i\nedit 24 x\n")
        # first edit leaves no assassin, so it is refused and the board is unchanged
        self.assertEqual(code, 1)
        self.assertIn("exactly 1 assassin", out)
        self.assertEqual(s.board.assignments[24], "x")

    def test_bad_edits_leave_board_unchanged(self):
        for cmd, msg in (("edit 26 sword", "position"), ("edit 0,1 r", "position"),
                         ("edit 2 nurse", "duplicate"), ("edit 4", "usage")):
            code, out, s, _ = run(NEW_BOARD + cmd + "\n")
            self.assertEqual(code, 1, cmd)
            self.assertIn(msg, out, cmd)
            self.assertEqual(s.board.words, WORDS)

    def test_edit_drops_old_word_from_revealed(self):
        _, _, s, _ = run(NEW_BOARD + "reveal dog\nedit 8 wolf\n")
        self.assertEqual(s.board.revealed, set())

    def test_remove_cover_and_dash_remove_are_reveal(self):
        for cmd in ("/codenames remove knight, nurse", "/codenames --remove knight nurse",
                    "cover knight, nurse"):
            code, out, s, stub = run(NEW_BOARD + cmd + "\n/codenames guess 2\n")
            self.assertEqual(code, 0, out)
            self.assertEqual(sorted(stub.calls[0][1]), ["knight", "nurse"])


class Clear(unittest.TestCase):
    def test_clear_piped_prints_nothing(self):
        code, out, _, _ = run(NEW_BOARD + "/codenames clear\n")
        self.assertEqual(code, 0, out)
        self.assertNotIn("\033", out)
        self.assertEqual(out.count("SCUBA DIVER"), 1)

    def test_clear_interactive_sends_escape_codes(self):
        out = io.StringIO()
        s = Session(stdin=io.StringIO(""), out=out, interactive=True)
        s.cmd_clear([])
        self.assertIn("\033[2J", out.getvalue())


class RichLook(unittest.TestCase):
    """The interactive look draws without errors (needs `rich`)."""

    def test_board_clues_help_and_progress(self):
        try:
            from rich.console import Console
        except ImportError:
            self.skipTest("rich not installed")
        from codenames_solver.ui import RichUI
        from codenames_solver.solver import Settings
        ui = RichUI(io.StringIO())
        ui.c = Console(file=io.StringIO(), width=120, record=True)
        ui.animate = False
        b = Board(list(WORDS), list(LETTERS.replace(" ", "")))
        b.revealed = {"dog"}
        ui.banner({"version": "9.9", "status": "word vectors ready", "where": "~/x"})
        ui.board(b, "red")
        ui.clues(StubSolver().solve(b.for_team("red"), [], Settings(n=2)), "red", 2, 1.0)
        ui.help()
        text = ui.c.export_text()
        for want in ("C O D E N A M E S  v9.9", "word vectors ready", "▆▆",
                     "SCUBA DIVER", "STUB 2", "load_board", "<pos> [word] [r|b|x|i]"):
            self.assertIn(want, text)

    def test_thinking_view(self):
        try:
            from rich.console import Console
        except ImportError:
            self.skipTest("rich not installed")
        from codenames_solver.ui import ThinkingView
        from codenames_solver.solver import Settings, Step
        b = Board(list(WORDS), list(LETTERS.replace(" ", "")))
        b.revealed = {"dog"}
        c = Console(file=io.StringIO(), width=140, record=True)
        view = ThinkingView(Settings(n=2), b, "red", c)
        live = [w for w in WORDS if w != "dog"]
        view.update("screen", 10, 10, Step(words=live, shortlist=[("doctor", 0.2)]))
        c.print(view.render())
        clue = StubSolver().solve(b.for_team("red"), ["dog"], Settings(n=2))[0]
        sims = [0.5 if w in clue.targets else 0.05 for w in live]
        view.update("simulate", 1, 300, Step(words=live, clue=clue, best=clue, similarity=sims))
        view.update("rerank", 0, 20, Step(backend="kev"))
        c.print(view.render())
        rel = {w: (9 if w == "nurse" else 1) for w in live}
        view.update("rerank", 1, 20, Step(backend="kev", reviewed="stub",
                                          review={"legal": True, "note": "points at NURSE",
                                                  "relatedness": rel}))
        c.print(view.render())
        c.print(view.review_line())
        from dataclasses import replace
        moved = replace(clue, vector_rank=3)
        view.update("rescore", 1, 20, Step(words=live, clue=moved, best=moved, similarity=sims,
                                           review={"legal": True}, backend="kev"))
        c.print(view.render())
        c.print(view.summary())
        text = c.export_text()
        for want in ("front-runners", "DOCTOR", "pull of STUB", "◆ NURSE", "+0.50", "best so far",
                     "waiting for Kev to review the top 20", "Kev is reviewing",
                     "how Kev reads STUB", "reviewed 1/20", "NURSE 9", "points at NURSE",
                     "re-simulating", "after Kev's review", "↑2",
                     "screened 10 clues", "simulated 1", "1 reviewed by Kev"):
            self.assertIn(want, text)


class PinnedPanel(unittest.TestCase):
    def test_panel_lines(self):
        try:
            from rich.console import Console
        except ImportError:
            self.skipTest("rich not installed")
        from codenames_solver.ui import Pane, RichUI, ThinkingView, PANE_HEIGHT
        from codenames_solver.solver import Settings, Step
        ui = RichUI(io.StringIO())
        pane = Pane(ui)
        pane.info = {"version": "9.9", "status": "ready", "where": "~/x"}
        b = Board(list(WORDS), list(LETTERS.replace(" ", "")))
        pane.board, pane.team, pane.board_name = b, "blue", "game.txt"
        clue = StubSolver().solve(b.for_team("red"), [], Settings(n=2))[0]
        view = ThinkingView(Settings(n=2), b, "red", ui.c)
        view.update("simulate", 3, 300, Step(words=WORDS, clue=clue, best=clue,
                                             similarity=[0.4] * 25))
        pane.view = view
        pane.extra = ["win: red 58%"]
        c = Console(file=io.StringIO(), width=120, record=True)
        lines = pane.lines(120)
        self.assertEqual(len(lines), PANE_HEIGHT)
        for line in lines:
            c.print(line)
        text = c.export_text()
        for want in ("game.txt", "blue spymaster", "win: red 58%", "simulating", "3/300",
                     "testing STUB 2", "◆NURSE", "SCUBA DIV", "1 STUB"):
            self.assertIn(want, text)
        view.finish([clue])
        c2 = Console(file=io.StringIO(), width=120, record=True)
        for line in pane.lines(120):
            c2.print(line)
        self.assertIn("best STUB 2", c2.export_text())


class QuitAnimation(unittest.TestCase):
    def test_whole_panel_dissolves_then_clears(self):
        try:
            from rich.console import Console
        except ImportError:
            self.skipTest("rich not installed")
        import os
        from codenames_solver.ui import Pane, RichUI, _dissolve, PANE_HEIGHT
        out = io.StringIO()
        ui = RichUI(out)
        pane = Pane(ui)
        pane.info = {"version": "9.9"}
        pane.board = Board(list(WORDS), list(LETTERS.replace(" ", "")))
        pane.board_name = "game.txt"
        pane.size = os.terminal_size((120, 30))
        pane.active = True
        lines = pane.lines(120)
        cells = {(r, c) for r in range(PANE_HEIGHT) for c in range(120)}
        blank = _dissolve(lines, cells, 120)
        self.assertEqual(len(blank), PANE_HEIGHT)
        self.assertTrue(all(not t.plain.strip() for t in blank))
        self.assertIn("NURSE", _dissolve(lines, set(), 120)[4].plain)
        pane.farewell()
        text = out.getvalue()
        self.assertGreater(text.count("\033[1;1H"), 10)       # many full-panel frames
        self.assertTrue(text.endswith("\033[1;1H\033[0m\033[2K\0338"))  # rolled up to the top
        self.assertEqual(pane.logo_glyph[0][0], "  ")          # the cards are gone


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




class About(unittest.TestCase):
    def test_about_explains_each_stage(self):
        code, out, _, _ = run("about\n")
        self.assertEqual(code, 0, out)
        for heading in ("Word vectors", "Fast screen", "Simulated operatives",
                        "LLM review", "Win percentage"):
            self.assertIn(heading, out)
        self.assertIn("github @ jackymike + claude code", out)
        self.assertNotIn("\033", out)

    def test_about_uses_current_settings(self):
        from codenames_solver.solver import Settings
        code, out, _, _ = run("about\n")
        self.assertIn(f"The best {Settings().shortlist}", out.replace("\n  ", " ").replace("  ", " "))


class OptionsCmd(unittest.TestCase):
    def setUp(self):
        try:
            os.remove(os.environ["CODENAMES_OPTIONS"])
        except OSError:
            pass

    tearDown = setUp

    def test_list_set_and_apply(self):
        code, out, s, stub = run(NEW_BOARD + "options\noptions rare_penalty 1.5\n"
                                 "options homophones off\noptions top 3\nguess 2\n")
        self.assertEqual(code, 0, out)
        self.assertIn("rare_penalty", out)
        settings = stub.calls[0][2]
        self.assertEqual(settings.familiarity_weight, 1.5)
        self.assertFalse(settings.block_homophones)
        self.assertEqual(settings.top, 3)

    def test_saved_between_runs_and_flags_win(self):
        run("options risk 25\n")
        with open(os.environ["CODENAMES_OPTIONS"]) as f:
            self.assertEqual(json.load(f)["risk"], 25)
        _, out, s, stub = run(NEW_BOARD + "guess 2\nguess 2 --risk 5\n")
        self.assertEqual(stub.calls[0][2].assassin_penalty, 25)
        self.assertEqual(stub.calls[1][2].assassin_penalty, 5)

    def test_old_saved_file_does_not_turn_the_review_off(self):
        # files saved before version 2 stored review/propose as off by default
        with open(os.environ["CODENAMES_OPTIONS"], "w") as f:
            json.dump({"risk": 25, "review": False, "propose": False}, f)
        _, out, s, stub = run(NEW_BOARD + "guess 2\noptions review off\n")
        settings = stub.calls[0][2]
        self.assertEqual(settings.assassin_penalty, 25)
        self.assertTrue(settings.rerank and settings.propose)
        _, _, s, stub = run(NEW_BOARD + "guess 2\n")  # a choice saved now sticks
        self.assertFalse(stub.calls[0][2].rerank)

    def test_bad_values_and_reset(self):
        code, out, s, _ = run("options top lots\noptions nope 1\noptions top 999\n")
        self.assertIn("needs a number", out)
        self.assertIn("no option", out)
        self.assertEqual(s.options["top"], 30)  # clamped to the limit
        run("options reset\n")
        with open(os.environ["CODENAMES_OPTIONS"]) as f:
            self.assertEqual(json.load(f)["top"], 10)

    def test_homophone_rule_switch(self):
        from codenames_solver.rules import is_legal
        if is_legal("beech", ["beach"]):
            self.skipTest("cmudict not installed")
        self.assertTrue(is_legal("beech", ["beach"], homophones=False))


class Pager(unittest.TestCase):
    def test_keys_and_wheel(self):
        from codenames_solver.ui import pager_move, pager_tokens
        toks = pager_tokens("\x1b[B\x1b[6~ q\x1b[<64;3;4M\x1b[<65;3;4M")
        self.assertEqual(toks, ["\x1b[B", "\x1b[6~", " ", "q", "\x1b[<64;3;4M", "\x1b[<65;3;4M"])
        view, total = 20, 50
        self.assertEqual(pager_move("\x1b[B", 0, view, total), 1)
        self.assertEqual(pager_move("\x1b[A", 0, view, total), 0)
        self.assertEqual(pager_move(" ", 0, view, total), 19)
        self.assertEqual(pager_move("G", 0, view, total), 30)
        self.assertEqual(pager_move(" ", 25, view, total), 30)
        self.assertEqual(pager_move("\x1b[<64;3;4M", 10, view, total), 7)
        self.assertEqual(pager_move("\x1b[<65;3;4M", 10, view, total), 13)
        self.assertIsNone(pager_move("q", 10, view, total))
        self.assertIsNone(pager_move("\x1b", 10, view, total))


if __name__ == "__main__":
    unittest.main()
