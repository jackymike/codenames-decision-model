"""Terminal interface: a prompt that takes Codenames spymaster commands.

    $ python -m codenames_solver
    ❯ new_board
    ❯ guess        # the best clue at any count
    ❯ guess 3      # clues aimed at 3 words

Commands can be typed on their own or with the /codenames prefix. When stdin is
not a terminal (piped input), there are no prompts, blank lines and # comments
are skipped, and the exit code is 1 if any command failed.
"""
import argparse
import os
import shlex
import sys
import time

from .env import BACKENDS, default_backend, kev_url, llm_model, propose_model, ollama_model, ollama_url
from .ui import make_ui
from .board import Board, BoardError, LETTERS, SIZE, load_board, parse_team, split_letters, split_words

HISTORY_FILE = os.path.expanduser("~/.codenames_history")
ALIASES = {"new": "new_board", "load": "load_board", "save": "save_board",
           "remove": "reveal", "cover": "reveal",
           "evaluate-guess": "evaluate_guess", "evaluate": "evaluate_guess", "eval": "evaluate_guess",
           "settings": "options", "option": "options", "exit": "quit", "q": "quit", "board": "show"}


class _Args(argparse.ArgumentParser):
    def error(self, message):
        raise BoardError(message)


def _win_parser():
    from .solver import Settings
    p = _Args(prog="win", add_help=False)
    p.add_argument("--games", type=int, default=None)
    p.add_argument("--first")
    p.add_argument("--risk", type=float, default=None)
    p.add_argument("--temperature", type=float, default=Settings.temperature)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--watch", action="store_true")
    return p


def _guess_parser():
    from .solver import Settings
    p = _Args(prog="guess", add_help=False)
    p.add_argument("num", type=int, nargs="?")  # none: the best-EV count
    p.add_argument("--team")
    p.add_argument("--risk", type=float, default=None)
    p.add_argument("--temperature", type=float, default=Settings.temperature)
    p.add_argument("--exclude", default="")
    p.add_argument("--top", type=int, default=None)
    p.add_argument("--rerank", action="store_true", default=None)
    p.add_argument("--no-rerank", dest="rerank", action="store_false")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--rerank-top", type=int, default=Settings.rerank_top)
    p.add_argument("--propose", action="store_true", default=None)
    p.add_argument("--no-propose", dest="propose", action="store_false")
    p.add_argument("--llm-model", default=llm_model())
    p.add_argument("--propose-model", default=propose_model())
    p.add_argument("--llm-weight", type=float, default=Settings.llm_weight)
    p.add_argument("--backend", choices=BACKENDS, default=default_backend())
    p.add_argument("--kev-url", default=kev_url())
    p.add_argument("--ollama-url", default=ollama_url())
    p.add_argument("--ollama-model", default=ollama_model())
    return p


def _evaluate_parser():
    from .solver import Settings
    p = _Args(prog="evaluate-guess", add_help=False)
    p.add_argument("clue")
    p.add_argument("num", type=int, nargs="?")  # none: every count from 1 up
    p.add_argument("--team")
    p.add_argument("--risk", type=float, default=None)
    p.add_argument("--temperature", type=float, default=Settings.temperature)
    p.add_argument("--rerank", action="store_true", default=None)
    p.add_argument("--no-rerank", dest="rerank", action="store_false")
    p.add_argument("--no-compare", dest="compare", action="store_false")
    p.add_argument("--llm-model", default=llm_model())
    p.add_argument("--llm-weight", type=float, default=Settings.llm_weight)
    p.add_argument("--backend", choices=BACKENDS, default=default_backend())
    p.add_argument("--kev-url", default=kev_url())
    p.add_argument("--ollama-url", default=ollama_url())
    p.add_argument("--ollama-model", default=ollama_model())
    return p


class Session:
    def __init__(self, stdin=None, out=None, interactive=None, solver_factory=None):
        self.stdin = stdin or sys.stdin
        self.out = out or sys.stdout
        self.interactive = self.stdin.isatty() if interactive is None else interactive
        self._solver_factory = solver_factory
        self._solver = None
        self.board = None
        self._win_for = None  # the board the header's win estimate is for
        self.team = "red"
        self.errors = 0
        self._last_cmd = None
        self._pushback = []
        self._readline = None
        self.board_name = ""
        self.ui = make_ui(self.out, self.interactive)
        from .options import Options
        self.options = Options()
        self._apply_ui_options()

    # ---- io
    def say(self, text=""):
        self.ui.say(text)

    def _lines(self, prompt, ctrl_c_continues=True, boxed=False):
        """Yield input lines, prompting when interactive and skipping blanks/comments."""
        while True:
            if self._pushback:
                yield self._pushback.pop()
                continue
            if self.interactive:
                try:
                    if boxed and self.ui.read_command:
                        line = self.ui.read_command(self.team)
                    else:
                        line = input(prompt() if callable(prompt) else prompt)
                except EOFError:
                    self.say()
                    return
                except KeyboardInterrupt:
                    if not ctrl_c_continues:
                        raise
                    self.say()
                    continue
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
            with self.ui.loading("loading word vectors"):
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

    def _header_info(self):
        from rich.text import Text
        from .solver import DEFAULT_VECTORS
        try:
            from importlib.metadata import version
            v = version("codenames-solver")
        except Exception:
            v = "0.1.0"
        # only what needs attention, or is switched on
        notes = []
        if not os.path.exists(DEFAULT_VECTORS):
            notes.append("word vectors missing: run scripts/build_vectors.py")
        from .env import missing_packages_note
        if missing_packages_note():
            notes.append(missing_packages_note())
        backend = default_backend()
        if os.environ.get("ANTHROPIC_API_KEY") and backend == "claude":
            notes.append("Claude review + proposals on (guess --no-rerank for vectors only)")
        # Ollama: show it when it's the default reviewer, or when it's running
        from .rerank import ollama_status
        st = ollama_status(ollama_url(), ollama_model())
        if st == "ready":
            notes.append(f"Ollama review on: {ollama_model()}"
                         + ("" if backend == "ollama" else " (guess --backend ollama)"))
        elif backend == "ollama":
            notes.append(f"Ollama: pull {ollama_model()} first" if st == "no model"
                         else f"Ollama not running at {ollama_url()}")
        where = os.getcwd().replace(os.path.expanduser("~"), "~", 1)
        tip = (Text("Start with ", style="#8a8a8a") + Text("new", style="bold") +
               Text(" to enter a board or ", style="#8a8a8a") + Text("load", style="bold") +
               Text(" to open a saved one", style="#8a8a8a"))
        tip2 = Text("help", style="bold underline") + Text(" for all commands", style="#8a8a8a")
        from .about import CREDIT
        return {"version": v, "credit": CREDIT, "status": " · ".join(notes), "where": where,
                "tips": [tip, tip2]}

    # ---- main loop
    def run(self):
        self._readline = self._setup_history() if self.interactive else None
        try:
            return self._run()
        finally:
            self._save_history()
            if self.interactive:
                self.ui.close()

    def _run(self):
        if self.interactive:
            self.ui.start(self._header_info() if self.ui.rich else None)
        skipping = 0
        for line in self._lines(lambda: self.ui.prompt(self.team), boxed=True):
            self._remember(line)
            if skipping:
                # after a failed new_board in piped input, the rest of that board's
                # lines are not commands: skip to the next command line
                if not _is_command(line):
                    skipping += 1
                    continue
                if skipping > 1:
                    self.say(f"(skipped {skipping - 1} leftover board lines)")
                skipping = 0
            if not self.interactive:
                self.say(f"> {line}")
            try:
                result = self.dispatch(line)
                if self.interactive:
                    self._drop_stale_win()
                    self.ui.status(self.board, self.team, self.board_name)
                if result == "quit":
                    break
            except BoardError as e:
                self.errors += 1
                self.ui.error(str(e))
                if not self.interactive and self._last_cmd == "new_board":
                    skipping = 1
            except KeyboardInterrupt:
                if not self.interactive:
                    raise
                self.ui.say()
                self.ui.note("cancelled")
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
            self.ui.help()
            return
        cmd, args = parts[0].lower().lstrip("/").lstrip("-"), parts[1:]
        self._last_cmd = cmd
        cmd = ALIASES.get(cmd, cmd)
        handler = getattr(self, "cmd_" + cmd, None)
        if handler is None:
            raise BoardError(f"unknown command {cmd!r}. Type help")
        return handler(args)

    # ---- commands
    def cmd_help(self, args):
        self.ui.help()

    def cmd_options(self, args):
        """options                 open the menu (or list the values when piped)
        options <name> <value>  set one, e.g. options rare_penalty 1
        options reset           back to the defaults"""
        from .options import BY_KEY
        if not args:
            if self.interactive and self.ui.options_menu(self.options):
                self._apply_ui_options()
                return
            self.ui.options_table(self.options)
            return
        if args == ["reset"]:
            self.options.reset()
            self._apply_ui_options()
            self.ui.note("options reset to defaults")
            return
        if len(args) != 2:
            raise BoardError("usage: options, options <name> <value>, or options reset")
        key = args[0].lower().replace("-", "_")
        if key not in BY_KEY:
            raise BoardError(f"no option {args[0]!r}; options are: " + ", ".join(BY_KEY))
        try:
            self.options.set(key, args[1])
        except ValueError as e:
            raise BoardError(str(e))
        self._apply_ui_options()
        o = BY_KEY[key]
        self.ui.note(f"{o.label}: {o.show(self.options[key])}")

    def _apply_ui_options(self):
        if hasattr(self.ui, "animate"):
            self.ui.animate = self.options["animations"] and not os.environ.get("CODENAMES_NO_ANIM")

    def cmd_about(self, args):
        self.ui.about()

    def cmd_quit(self, args):
        if self.interactive:
            self.ui.goodbye()
        return "quit"

    cmd_exit = cmd_quit

    def cmd_new_board(self, args):
        if args:
            raise BoardError("new_board takes no arguments")
        state = {"n": 0}

        words, letters = [], []

        def prompt():
            n = state["n"]
            if n < SIZE:
                return self.ui.word_prompt(n)
            return self.ui.letter_prompt(n - SIZE, words[n - SIZE])

        if self.interactive:
            self.say(f"Enter the {SIZE} words left to right, top to bottom "
                     "(one per line, or several separated by commas). Type cancel or press "
                     "Ctrl-C to stop.")
        lines = self._lines(prompt, ctrl_c_continues=False)  # Ctrl-C cancels the board
        for line in lines:
            if self.interactive and line.lower() in ("cancel", "/codenames cancel"):
                raise BoardError("board entry cancelled; board not changed")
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
                    self.ui.error(f"{msg}; re-enter that line")
                    continue
                if len(words) + len(got) > SIZE:
                    if not self.interactive:
                        raise BoardError(f"too many words: expected {SIZE - len(words)} more")
                    self.ui.error(f"that's {len(got)} words but only {SIZE - len(words)} "
                                  "are left; re-enter that line")
                    continue
                words += got
                state["n"] = len(words)
                if len(words) == SIZE and self.interactive:
                    if self.ui.rich:
                        self.ui.word_grid(words)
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
                    self.ui.error(f"{e}; re-enter that line")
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
        self.board_name = "new board"
        for w in self.board.warnings():
            self.ui.warn(w)
        self.ui.board(self.board, self.team, auto=True)

    def _need_board(self):
        if self.board is None:
            raise BoardError("no board yet. Use new_board or load_board <file>")
        return self.board

    def cmd_clear(self, args):
        # same as the shell's `clear`: wipe the screen and scrollback; no-op when piped
        if self.interactive:
            self.ui.clear()

    def cmd_show(self, args):
        self.ui.board(self._need_board(), self.team)

    def cmd_team(self, args):
        if not args and self.interactive:
            teams = ["red", "blue"]
            k = self.ui.select("Which team are you spymaster for?",
                               ["Red", "Blue"], default=teams.index(self.team))
            if k is not None:
                args = [teams[k]]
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
        if self.ui.rich:
            self.ui.board(self.board, self.team, auto=True)

    cmd_remove = cmd_reveal

    def cmd_edit(self, args):
        board = self._need_board()
        if len(args) < 2:
            raise BoardError("usage: edit <pos> [word] [r|b|x|i], "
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
            self.ui.warn(w)
        self.ui.board(new, self.team, auto=True)

    def cmd_unreveal(self, args):
        words = self._words_arg(args)
        self.board.revealed -= set(words)
        self.say(f"uncovered: {', '.join(w.upper() for w in words)}")
        if self.ui.rich:
            self.ui.board(self.board, self.team, auto=True)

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
        self.board_name = os.path.basename(path)

    def cmd_load_board(self, args):
        if not args and self.interactive:
            files = _saved_boards()
            labels = [f"{os.path.basename(p):<28} {os.path.dirname(p)}" for p in files]
            k = self.ui.select("Load which board?", labels) if files else None
            if k is not None:
                args = [files[k]]
        if len(args) != 1:
            raise BoardError("load_board takes one path")
        try:
            self.board = load_board(args[0])
            self.board_name = os.path.basename(args[0])
        except OSError as e:
            raise BoardError(f"can't read {args[0]}: {e.strerror}")
        for w in self.board.warnings():
            self.ui.warn(w)
        self.ui.board(self.board, self.team, auto=True)

    def cmd_guess(self, args):
        from .solver import Settings
        a = _guess_parser().parse_args(args)
        board = self._need_board()
        team = parse_team(a.team) if a.team else self.team
        letter = team[0]
        left = board.remaining(letter)
        if left == 0:
            raise BoardError(f"{team} has no words left")
        if a.num is None:
            n = 0  # compare every count and pick the best expected value
        elif a.num < 1:
            raise BoardError("num must be at least 1")
        else:
            n = min(a.num, left)
            if a.num > left:
                self.ui.note(f"note: {team} has only {left} words left, aiming at {left}")
        from dataclasses import replace
        base = self.options.apply(Settings())  # the options menu's choices
        s = replace(base, n=n, temperature=a.temperature,
                    assassin_penalty=base.assassin_penalty if a.risk is None else a.risk,
                    top=base.top if a.top is None else a.top,
                    rerank=base.rerank if a.rerank is None else a.rerank,
                    rerank_top=a.rerank_top, llm_weight=a.llm_weight,
                    # proposals go through the review, so --no-rerank turns them off too
                    propose=a.rerank is not False and (base.propose if a.propose is None else a.propose),
                    llm_model=a.llm_model, propose_model=a.propose_model,
                    rerank_backend=a.backend, kev_url=a.kev_url,
                    ollama_url=a.ollama_url, ollama_model=a.ollama_model,
                    exclude={w.strip().lower() for w in a.exclude.split(",") if w.strip()})
        d = board.for_team(team)
        try:
            solver = self.solver
            start = time.time()
            with self.ui.solving(s, board, team, watch=a.watch) as progress:
                kw = {"progress": progress} if progress else {}
                clues = solver.solve(d, d["revealed"], s, **kw)
            elapsed = time.time() - start
        except FileNotFoundError as e:  # vectors not built yet
            raise BoardError(str(e))
        except KeyError as e:  # board word missing from the vectors
            raise BoardError(str(e.args[0]) if e.args else str(e))
        self.ui.clues(clues, team, s.n, elapsed)

    def cmd_evaluate_guess(self, args):
        """Score a clue you have in mind with the same EV as guess, and say how it
        compares to the best clue the vectors find."""
        from dataclasses import replace
        from .rules import is_legal
        from .solver import Settings
        if not args:
            raise BoardError("give a clue word and an optional count: evaluate-guess TIDE 2")
        a = _evaluate_parser().parse_args(args)
        board = self._need_board()
        team = parse_team(a.team) if a.team else self.team
        letter = team[0]
        left = board.remaining(letter)
        if left == 0:
            raise BoardError(f"{team} has no words left")
        word = a.clue.strip().lower()
        if a.num is None:
            n = 0
        elif a.num < 1:
            raise BoardError("num must be at least 1")
        else:
            n = min(a.num, left)
            if a.num > left:
                self.ui.note(f"note: {team} has only {left} words left, scoring it as {left}")
        visible = [w for w in board.words if w not in board.revealed]
        if not is_legal(word, visible):
            self.ui.warn(f"{word.upper()} breaks the clue rules on this board "
                         "(it matches or contains a visible word); scoring it anyway")
        base = self.options.apply(Settings())
        s = replace(base, n=n, temperature=a.temperature,
                    assassin_penalty=base.assassin_penalty if a.risk is None else a.risk,
                    rerank=base.rerank if a.rerank is None else a.rerank, propose=False,
                    llm_model=a.llm_model, llm_weight=a.llm_weight,
                    rerank_backend=a.backend, kev_url=a.kev_url,
                    ollama_url=a.ollama_url, ollama_model=a.ollama_model)
        d = board.for_team(team)
        try:
            solver = self.solver
            start = time.time()
            scored = solver.evaluate(d, d["revealed"], word, s)
            best, rank, ranked = None, None, None
            if a.compare:
                # the vector-only ranking guess would start from, at the same count(s)
                cmp = replace(s, rerank=False, propose=False, top=10 ** 6)
                with self.ui.solving(cmp, board, team) as progress:
                    kw = {"progress": progress} if progress else {}
                    ranked = solver.solve(d, d["revealed"], cmp, **kw)
            elapsed = time.time() - start
        except FileNotFoundError as e:
            raise BoardError(str(e))
        except KeyError as e:
            raise BoardError(str(e.args[0]) if e.args else str(e))
        if ranked:
            best = ranked[0]
            mine = next((i for i, c in enumerate(ranked, 1) if c.word == word), None)
            if mine is not None:
                rank = (mine, True)
            else:  # not on the shortlist: count the clues that beat its best vector score
                counts = {c.n for c in ranked}
                vs = [(c.vector_ev if c.vector_ev is not None else c.ev) - c.rarity
                      for c in scored if c.n in counts] or [-1e9]
                rank = (1 + sum(c.score > max(vs) for c in ranked), False)
        self.ui.evaluation(scored, team, n, best, rank, elapsed)

    def cmd_win(self, args):
        from .solver import Settings
        from .winprob import WinSettings, win_percentage
        from dataclasses import replace
        a = _win_parser().parse_args(args)
        board = self._need_board()
        if a.games is None:
            a.games = self.options["win_games"]
        if a.games < 1:
            raise BoardError("--games must be at least 1")
        base = self.options.apply(Settings(), skip=("top", "review", "propose"))
        if a.risk is not None:
            base = replace(base, assassin_penalty=a.risk)
        ws = WinSettings(games=a.games, seed=a.seed,
                         first=parse_team(a.first) if a.first else None,
                         base=replace(base, temperature=a.temperature))
        try:
            solver = self.solver
            with self.ui.playing(board, ws, watch=a.watch) as (progress, on_turn):
                res = win_percentage(solver, board.words, board.assignments, board.revealed,
                                     ws, progress, on_turn)
        except FileNotFoundError as e:
            raise BoardError(str(e))
        except KeyError as e:
            raise BoardError(str(e.args[0]) if e.args else str(e))
        except ValueError as e:
            raise BoardError(str(e))
        self.ui.win_odds(res)
        self.ui.set_header_items([f"win: red {res.pct('red'):.0%} · blue {res.pct('blue'):.0%}"])
        self._win_for = _board_key(board)

    def _drop_stale_win(self):
        """Take the win estimate off the header once the board it was for has changed."""
        if self._win_for is not None and \
                (self.board is None or _board_key(self.board) != self._win_for):
            self._win_for = None
            self.ui.set_header_items([])


def _saved_boards(limit=20):
    """Board files in boards/ and tests/boards/, newest first."""
    import glob
    files = []
    for d in ("boards", os.path.join("tests", "boards")):
        files += glob.glob(os.path.join(d, "*.txt")) + glob.glob(os.path.join(d, "*.json"))
    files.sort(key=lambda p: -os.path.getmtime(p))
    return files[:limit]


def _board_key(board):
    return (tuple(board.words), tuple(board.assignments), frozenset(board.revealed))


def _is_command(line):
    first = line.split()[0].lower()
    if first in ("/codenames", "codenames"):
        return True
    first = ALIASES.get(first.lstrip("/").lstrip("-"), first.lstrip("/").lstrip("-"))
    return hasattr(Session, "cmd_" + first)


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
    from .env import load_dotenv
    load_dotenv()  # API keys and settings from .env (see .env.example)
    try:
        return Session().run()
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
