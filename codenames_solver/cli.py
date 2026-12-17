"""Terminal interface: a prompt that takes /codenames commands.

    $ python -m codenames_solver
    codenames> /codenames new_board
    codenames> /codenames guess 3

Commands can be typed with or without the /codenames prefix. When stdin is
not a terminal (piped input), there are no prompts, blank lines and # comments
are skipped, and the exit code is 1 if any command failed.
"""
import argparse
import os
import shlex
import sys
import time

from .board import Board, BoardError, LETTERS, SIZE, load_board, parse_team, split_letters, split_words

HELP = """\
/codenames new_board              enter a board: 25 words (left to right, top to
                                  bottom), then 25 assignments (r b x i)
/codenames guess <num> [options]  suggest clues that aim at <num> words
      --team r|b                  spymaster's team (default: current team)
      --risk <float>              assassin penalty, higher is safer (default 10)
      --exclude word,word         never suggest these clue words
      --top <int>                 how many clues to list (default 10)
      --rerank                    have Claude review the best vector clues
      --backend claude|kev        who reviews them: Claude, or a local Kev server
      --kev-url <url>             where Kev listens (default http://127.0.0.1:8009)
      --rerank-top <int>          how many clues get reviewed (default 20)
      --llm-weight <float>        reviewer vs. vectors weight (default 0.7)
/codenames team r|b               set which team you are spymaster for (default r)
/codenames reveal <word>[, ...]   mark words as guessed: later guesses ignore them
                                  (remove and --remove do the same)
/codenames unreveal <word>[, ...] undo reveal
/codenames edit <pos> [word] [r|b|x|i]
                                  change one square; <pos> is 1-25 (left to right,
                                  top to bottom) or row,col like 3,2
/codenames show                   print the board
/codenames save_board [path]      save the board (default boards/board-<time>.txt;
                                  a .json path saves JSON)
/codenames load_board <path>      load a board saved by save_board (.txt or .json)
/codenames clear                  clear the screen, like the shell's clear
/codenames help                   this list
/codenames quit                   exit (Ctrl-D also works)"""


HISTORY_FILE = os.path.expanduser("~/.codenames_history")


class _Args(argparse.ArgumentParser):
    def error(self, message):
        raise BoardError(message)


def _guess_parser():
    from .solver import Settings
    p = _Args(prog="/codenames guess", add_help=False)
    p.add_argument("num", type=int)
    p.add_argument("--team")
    p.add_argument("--risk", type=float, default=Settings.assassin_penalty)
    p.add_argument("--temperature", type=float, default=Settings.temperature)
    p.add_argument("--exclude", default="")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--rerank-top", type=int, default=Settings.rerank_top)
    p.add_argument("--llm-weight", type=float, default=Settings.llm_weight)
    p.add_argument("--backend", choices=["claude", "kev"], default="claude")
    p.add_argument("--kev-url", default="http://127.0.0.1:8009")
    return p


class Session:
    def __init__(self, stdin=None, out=None, interactive=None, solver_factory=None):
        self.stdin = stdin or sys.stdin
        self.out = out or sys.stdout
        self.interactive = self.stdin.isatty() if interactive is None else interactive
        self._solver_factory = solver_factory
        self._solver = None
        self.board = None
        self.team = "red"
        self.errors = 0
        self._last_cmd = None
        self._pushback = []
        self._readline = None

    # ---- io
    def say(self, text=""):
        print(text, file=self.out, flush=True)

    def _lines(self, prompt):
        """Yield input lines, prompting when interactive and skipping blanks/comments."""
        while True:
            if self._pushback:
                yield self._pushback.pop()
                continue
            if self.interactive:
                try:
                    line = input(prompt() if callable(prompt) else prompt)
                except EOFError:
                    self.say()
                    return
            else:
                line = self.stdin.readline()
                if not line:
                    return
            line = line.strip()
            if line and not line.startswith("#"):
                yield line

    @property
    def solver(self):
        if self._solver is None:
            if self._solver_factory is None:
                from .solver import Solver
                self._solver_factory = Solver
            self.say("loading word vectors...")
            self._solver = self._solver_factory()
        return self._solver

    # ---- command history (up/down arrows)
    def _setup_history(self):
        try:
            import readline
        except ImportError:  # e.g. Windows without pyreadline
            return None
        try:
            readline.set_auto_history(False)  # only commands, not board entry lines
        except AttributeError:
            pass
        try:
            readline.read_history_file(HISTORY_FILE)
        except OSError:
            pass
        readline.set_history_length(1000)
        return readline

    def _remember(self, line):
        if self._readline is not None:
            n = self._readline.get_current_history_length()
            if n == 0 or self._readline.get_history_item(n) != line:
                self._readline.add_history(line)

    def _save_history(self):
        if self._readline is not None:
            try:
                self._readline.write_history_file(HISTORY_FILE)
            except OSError:
                pass

    # ---- main loop
    def run(self):
        self._readline = self._setup_history() if self.interactive else None
        try:
            return self._run()
        finally:
            self._save_history()

    def _run(self):
        if self.interactive:
            self.say("Codenames spymaster. Type /codenames help for commands.")
        skipping = 0
        for line in self._lines("codenames> "):
            self._remember(line)
            if skipping:
                # after a failed new_board in piped input, the rest of that board's
                # lines are not commands: skip to the next /codenames line
                if not line.lower().startswith("/codenames"):
                    skipping += 1
                    continue
                if skipping > 1:
                    self.say(f"(skipped {skipping - 1} leftover board lines)")
                skipping = 0
            if not self.interactive:
                self.say(f"> {line}")
            try:
                if self.dispatch(line) == "quit":
                    break
            except BoardError as e:
                self.errors += 1
                self.say(f"error: {e}")
                if not self.interactive and self._last_cmd == "new_board":
                    skipping = 1
        if skipping > 1:
            self.say(f"(skipped {skipping - 1} leftover board lines)")
        return 1 if self.errors and not self.interactive else 0

    def dispatch(self, line):
        try:
            parts = shlex.split(line)
        except ValueError as e:
            raise BoardError(str(e))
        if parts and parts[0].lower() in ("/codenames", "codenames"):
            parts = parts[1:]
        if not parts:
            self.say(HELP)
            return
        cmd, args = parts[0].lower().lstrip("/").lstrip("-"), parts[1:]
        self._last_cmd = cmd
        handler = getattr(self, "cmd_" + cmd, None)
        if handler is None:
            raise BoardError(f"unknown command {cmd!r}. Type /codenames help")
        return handler(args)

    # ---- commands
    def cmd_help(self, args):
        self.say(HELP)

    def cmd_quit(self, args):
        return "quit"

    cmd_exit = cmd_quit

    def cmd_new_board(self, args):
        if args:
            raise BoardError("new_board takes no arguments")
        state = {"n": 0}

        def prompt():
            n = state["n"]
            if n < SIZE:
                return f"  word {n + 1:>2}/{SIZE} (row {n // 5 + 1}, col {n % 5 + 1}): "
            return f"  assignments {n - SIZE + 1}-{SIZE} of {SIZE} (r/b/x/i): "

        if self.interactive:
            self.say(f"Enter the {SIZE} words left to right, top to bottom "
                     "(one per line, or several separated by commas).")
        words, letters = [], []
        lines = self._lines(prompt)
        for line in lines:
            if line.lower().startswith("/codenames"):
                self._pushback.append(line)  # run it after reporting the error
                raise BoardError(f"board incomplete ({len(words)} words, {len(letters)} "
                                 "assignments) when the next command started; board not changed")
            if len(words) < SIZE:
                got = split_words(line)
                short = [w for w in got if len(w) < 2]
                if short:
                    msg = (f"{short[0]!r} is not a word (only {len(words)} of {SIZE} words "
                           "so far; is this an assignment letter?)")
                    if not self.interactive:
                        raise BoardError(msg)
                    self.say(f"  {msg}; re-enter that line")
                    continue
                if len(words) + len(got) > SIZE:
                    if not self.interactive:
                        raise BoardError(f"too many words: expected {SIZE - len(words)} more")
                    self.say(f"  that's {len(got)} words but only {SIZE - len(words)} are left; "
                             "re-enter that line")
                    continue
                words += got
                state["n"] = len(words)
                if len(words) == SIZE and self.interactive:
                    self.say("Now the assignments in the same order: r red, b blue, "
                             "x assassin, i innocent (e.g. rbrib, or one per line).")
            else:
                try:
                    got = split_letters(line)
                    if len(letters) + len(got) > SIZE:
                        raise BoardError(f"too many assignments: expected "
                                         f"{SIZE - len(letters)} more, got {len(got)}")
                except BoardError as e:
                    if not self.interactive:
                        raise
                    self.say(f"  {e}; re-enter that line")
                    continue
                letters += got
                state["n"] = SIZE + len(letters)
            if len(letters) == SIZE:
                break
        else:
            have = f"{len(words)} of {SIZE} words" if len(words) < SIZE else \
                f"{len(letters)} of {SIZE} assignments"
            raise BoardError(f"input ended after {have}; board not changed")
        self.board = Board(words, letters)
        for w in self.board.warnings():
            self.say(f"warning: {w}")
        self.say(self.board.render())

    def _need_board(self):
        if self.board is None:
            raise BoardError("no board yet. Use /codenames new_board or /codenames load_board")
        return self.board

    def cmd_clear(self, args):
        # same as the shell's `clear`: wipe the screen and scrollback; no-op when piped
        if self.interactive:
            self.out.write("\033[H\033[2J\033[3J")
            self.out.flush()

    def cmd_show(self, args):
        self.say(self._need_board().render())

    def cmd_team(self, args):
        if len(args) != 1:
            self.say(f"spymaster team: {self.team}")
            return
        self.team = parse_team(args[0])
        self.say(f"spymaster team: {self.team}")

    def _words_arg(self, args):
        board = self._need_board()
        joined = " ".join(args)
        if "," in joined:
            words = split_words(joined)
        elif " ".join(joined.lower().split()) in board.words:
            words = [joined]  # a multi-word card like "ice cream"
        else:
            words = args
        if not words:
            raise BoardError("name at least one word")
        return [board.find(w) for w in words]

    def cmd_reveal(self, args):
        words = self._words_arg(args)
        self.board.revealed |= set(words)
        self.say(f"covered: {', '.join(w.upper() for w in words)}")

    cmd_remove = cmd_reveal

    def cmd_edit(self, args):
        board = self._need_board()
        if len(args) < 2:
            raise BoardError("usage: /codenames edit <pos> [word] [r|b|x|i], "
                             "e.g. edit 12 sword, edit 3,2 r, edit 25 ice cream b")
        k = _position(args[0])
        rest = args[1:]
        letter = None
        if rest[-1].lower() in LETTERS:
            letter = rest[-1].lower()
            rest = rest[:-1]
        word = " ".join(" ".join(rest).lower().split()) or None
        if word is not None and len(word) < 2:
            raise BoardError(f"{word!r} is not a word")
        old_word, old_letter = board.words[k], board.assignments[k]
        words, letters = list(board.words), list(board.assignments)
        if word is not None:
            words[k] = word
        if letter is not None:
            letters[k] = letter
        new = Board(words, letters, set(board.revealed))  # validates; raises on a bad edit
        if word is not None and word != old_word:
            new.revealed.discard(old_word)
        self.board = new
        cell = f"row {k // 5 + 1}, col {k % 5 + 1}"
        self.say(f"{cell}: {old_word.upper()} ({LETTERS[old_letter]}) -> "
                 f"{new.words[k].upper()} ({LETTERS[new.assignments[k]]})")
        for w in new.warnings():
            self.say(f"warning: {w}")
        self.say(new.render())

    def cmd_unreveal(self, args):
        words = self._words_arg(args)
        self.board.revealed -= set(words)
        self.say(f"uncovered: {', '.join(w.upper() for w in words)}")

    def cmd_save_board(self, args):
        board = self._need_board()
        if len(args) > 1:
            raise BoardError("save_board takes one path")
        path = args[0] if args else os.path.join(
            "boards", time.strftime("board-%Y%m%d-%H%M%S.txt"))
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf8") as f:
            f.write(board.to_json() if path.endswith(".json") else board.to_text())
        self.say(f"saved {path}")

    def cmd_load_board(self, args):
        if len(args) != 1:
            raise BoardError("load_board takes one path")
        try:
            self.board = load_board(args[0])
        except OSError as e:
            raise BoardError(f"can't read {args[0]}: {e.strerror}")
        for w in self.board.warnings():
            self.say(f"warning: {w}")
        self.say(self.board.render())

    def cmd_guess(self, args):
        from .solver import Settings
        a = _guess_parser().parse_args(args)
        board = self._need_board()
        team = parse_team(a.team) if a.team else self.team
        letter = team[0]
        left = board.remaining(letter)
        if left == 0:
            raise BoardError(f"{team} has no words left")
        if a.num < 1:
            raise BoardError("num must be at least 1")
        if a.num > left:
            self.say(f"note: {team} has only {left} words left, aiming at {left}")
        s = Settings(n=min(a.num, left), assassin_penalty=a.risk, temperature=a.temperature,
                     top=a.top, rerank=a.rerank, rerank_top=a.rerank_top,
                     llm_weight=a.llm_weight, rerank_backend=a.backend, kev_url=a.kev_url,
                     exclude={w.strip().lower() for w in a.exclude.split(",") if w.strip()})
        d = board.for_team(team)
        try:
            clues = self.solver.solve(d, d["revealed"], s)
        except FileNotFoundError as e:  # vectors not built yet
            raise BoardError(str(e))
        except KeyError as e:  # board word missing from the vectors
            raise BoardError(str(e.args[0]) if e.args else str(e))
        self.say(f"{team} spymaster, aiming at {s.n}:")
        for i, c in enumerate(clues, 1):
            self.say(f"{i:>2}. {c}")


def _position(text):
    """Board index 0-24 from '12' (1-25) or '3,2' / '3x2' / 'r3c2' (row, col)."""
    t = text.lower().replace("r", " ").replace("c", " ").replace("x", " ").replace(",", " ")
    nums = t.split()
    try:
        nums = [int(n) for n in nums]
    except ValueError:
        nums = []
    if len(nums) == 1 and 1 <= nums[0] <= SIZE:
        return nums[0] - 1
    if len(nums) == 2 and all(1 <= n <= 5 for n in nums):
        return (nums[0] - 1) * 5 + nums[1] - 1
    raise BoardError(f"position {text!r}: use 1-25, or row,col like 3,2")


def main(argv=None):
    try:
        return Session().run()
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
