"""How the terminal interface draws things.

PlainUI writes simple text. It is used for piped input (so test output stays
stable and easy to diff) and whenever `rich` isn't installed.

RichUI is the interactive look: a compact header, a ruled input box, pick lists,
a colored 5x5 board, a clue table, and a live view while the solver works. Set CODENAMES_PLAIN=1 to use
the plain look in a terminal too, or CODENAMES_NO_ANIM=1 to skip animations.
"""
import contextlib
import io
import os
import shutil
import sys
import time

from .board import SIZE
from .rerank import backend_label

# The logo: a 4x3 corner of a Codenames board (red, blue, innocent, assassin).
LOGO = ["rbir", "bxrb", "irbi"]

# (command, arguments, description); shown by `help`
COMMANDS = [
    ("new_board", "", "enter a board: 25 words (left to right, top to bottom), then 25 colors"),
    ("guess", "[num] [options]", "the best clue by expected value at any count from 2 up; "
              "with <num>, only clues aimed at <num> of your words"),
    ("", "--team r|b", "spymaster's team (default: current team)"),
    ("", "--risk <float>", "assassin penalty, higher is safer"),
    ("", "--exclude word,word", "never suggest these clue words"),
    ("", "--top <int>", "how many clues to list (default 10)"),
    ("", "--watch", "slow the live view down (about 8s) so you can follow the search"),
    ("", "--no-rerank", "skip the reviewer (on by default) and its proposals: vectors only, no LLM calls"),
    ("", "--backend claude|kev|ollama", "who reviews them (default CODENAMES_BACKEND, else claude)"),
    ("", "--kev-url <url>", "where Kev listens (default http://127.0.0.1:8009)"),
    ("", "--ollama-model <name>", "which Ollama model reviews (default qwen3:latest)"),
    ("", "--ollama-url <url>", "where Ollama listens (default http://localhost:11434)"),
    ("", "--rerank-top <int>", "how many clues get reviewed"),
    ("", "--no-propose", "keep the review, but skip the LLM's own clues (on by default)"),
    ("", "--llm-weight <float>", "reviewer vs. vectors weight"),
    ("evaluate-guess", "<clue> [num] [options]", "the EV of a clue you have in mind, at <num> or "
                       "at every count, and how it ranks against guess's picks (also: evaluate, eval)"),
    ("", "--no-compare", "skip the comparison with the best clues (faster)"),
    ("", "--no-rerank", "vectors only: no LLM review of your clue"),
    ("win", "[options]", "each team's chance of winning, from simulated games on this board"),
    ("", "--games <int>", "how many games to simulate (default 300)"),
    ("", "--first r|b", "who goes first (default: the team with more words)"),
    ("", "--watch", "play the first games slowly so you can follow them turn by turn"),
    ("team", "r|b", "set which team you are spymaster for (default r)"),
    ("reveal", "<word>[, ...]", "mark words as guessed: later guesses ignore them (also: remove, cover)"),
    ("unreveal", "<word>[, ...]", "undo reveal"),
    ("edit", "<pos> [word] [r|b|x|i]", "change one square; <pos> is 1-25 or row,col like 3,2"),
    ("show", "", "print the board"),
    ("save_board", "[path]", "save the board (default boards/board-<time>.txt; .json saves JSON)"),
    ("load_board", "<path>", "load a saved board (.txt or .json)"),
    ("clear", "", "clear the screen, like the shell's clear"),
    ("options", "", "settings menu: rare-word penalty, sound-alikes, defaults (also: settings)"),
    ("", "<name> <value>", "set one directly, e.g. options rare_penalty 1; options reset"),
    ("about", "", "how the model picks clues"),
    ("help", "", "this list"),
    ("quit", "", "exit (Ctrl-D also works)"),
]

HELP_FOOTER = ("Type commands on their own (guess 3). The /codenames prefix still works. "
               "Up and down arrows recall earlier commands.")


def plain_help():
    lines = []
    for cmd, args, desc in COMMANDS:
        left = f"{cmd} {args}".strip() if cmd else f"    {args}"
        lines.append(f"{left:<34}{desc}")
    lines.append(HELP_FOOTER)
    return "\n".join(lines)


def make_ui(out, interactive):
    if interactive and not os.environ.get("CODENAMES_PLAIN"):
        try:
            return RichUI(out)
        except ImportError:
            pass
    return PlainUI(out)


class PlainUI:
    rich = False

    def __init__(self, out):
        self.out = out

    def say(self, text=""):
        print(text, file=self.out, flush=True)

    def banner(self, info=None):
        self.say("Codenames spymaster. Type help for commands.")

    read_command = None  # plain look reads with input()

    def start(self, info=None):
        self.banner(info)

    def status(self, board, team, board_name=""):
        pass

    def close(self):
        pass

    def set_header_items(self, items):
        """Extra items for the pinned panel's top line (e.g. win chances)."""
        pass

    def select(self, title, options, **kw):
        return None

    def help(self):
        self.say(plain_help())

    def about(self):
        from .about import plain_about
        self.say(plain_about())

    def options_menu(self, options):
        return False  # no menu without a terminal: cmd_options lists the values instead

    def options_table(self, options):
        from .options import OPTIONS
        for o in OPTIONS:
            self.say(f"{o.key:<16}{o.show(options[o.key]):>8}   {o.label}")
        self.say("set one with: options <name> <value>   (options reset for defaults)")

    def error(self, text):
        self.say(f"error: {text}")

    def warn(self, text):
        self.say(f"warning: {text}")

    def note(self, text):
        self.say(text)

    def board(self, board, team=None, auto=False):
        self.say(board.render())

    def clues(self, clues, team, n, elapsed=None):
        self.say(f"{team} spymaster, {_aim(n)}:")
        for i, c in enumerate(clues, 1):
            self.say(f"{i:>2}. {c}")

    def evaluation(self, clues, team, n, best=None, rank=None, elapsed=None):
        self.say(f"{team} spymaster, your clue {clues[0].word.upper()}"
                 + (f" {n}:" if n else " at each count:"))
        top = _best_count(clues)
        for c in clues:
            self.say(("  * " if c is top and len(clues) > 1 else "    ") + str(c))
        for line in _evaluation_summary(clues, top, best, rank, n):
            self.say(line)

    def prompt(self, team):
        return "codenames> "

    def word_prompt(self, n):
        return f"  word {n + 1:>2}/{SIZE} (row {n // 5 + 1}, col {n % 5 + 1}): "

    def letter_prompt(self, k, word):
        return f"  assignments {k + 1}-{SIZE} of {SIZE} (r/b/x/i): "

    def clear(self):
        self.out.write("\033[H\033[2J\033[3J")
        self.out.flush()

    @contextlib.contextmanager
    def loading(self, label):
        self.say(label + "...")
        yield

    @contextlib.contextmanager
    def solving(self, settings, board=None, team=None, watch=False):
        yield None

    @contextlib.contextmanager
    def simulating(self, label, total):
        yield None

    @contextlib.contextmanager
    def playing(self, board, settings, watch=False):
        """A live view of the win simulation. Yields (progress, on_turn) callbacks
        for win_percentage, or (None, None) when there is nothing to draw."""
        yield None, None

    def win_odds(self, result):
        from .winprob import format_result
        self.say(format_result(result))

    def goodbye(self):
        pass


def _best_count(clues):
    return max(clues, key=lambda c: c.score)


def _evaluation_summary(clues, top, best, rank, n):
    """The lines under an evaluate-guess table: the best count, and how the clue
    compares to the top vector clue."""
    out = []
    if len(clues) > 1:
        out.append(f"best count: {top.word.upper()} {top.n} (EV {top.ev:+.2f})")
    if top.vector_ev is not None:
        out.append(f"(EV with the reviewer's reading blended in; vectors alone "
                   f"{top.vector_ev:+.2f}. The comparison uses vectors alone.)")
    if best is not None and rank is not None:
        mine = (top.vector_ev if top.vector_ev is not None else top.ev) - top.rarity
        place, listed = rank
        where = f"#{place}" if listed else f"about #{place} (it didn't make the shortlist)"
        if best.word == top.word:
            out.append(f"this is guess's top pick ({_aim(n)}, vectors only)")
        else:
            out.append(f"vs guess ({_aim(n)}, vectors only): top pick {best.word.upper()} "
                       f"{best.n} -> {', '.join(t.upper() for t in best.targets)} "
                       f"scores {best.score:+.2f}; yours {mine:+.2f} "
                       f"({mine - best.score:+.2f}), ranked {where}")
    return out


def _aim(n):
    """The clue table's heading: a fixed count, or the best-EV pick (n = 0)."""
    return f"aiming at {n}" if n else "best expected value at any count"


# ---- rich look

STYLE = {
    "r": "bold white on #b3261e",
    "b": "bold white on #1f5fa8",
    "i": "bold #2b2b2b on #d9c9a3",
    "x": "bold #f2f2f2 on #101010",
}
# guessed squares keep their color, darker, with the word struck through
COVERED = {
    "r": "strike #d9a29d on #4a1410",
    "b": "strike #a3bede on #12294a",
    "i": "strike #8c8574 on #3d382c",
    "x": "strike #9a9a9a on #101010",
}
LOGO_COLOR = {"r": "#d0453b", "b": "#3b7dd8", "i": "#d9c9a3", "x": "#5a5a5a"}
TEAM_COLOR = {"red": "#ff5a4e", "blue": "#4ea0ff"}
_ANSI_TEAM = {"red": "\033[1;38;5;203m", "blue": "\033[1;38;5;75m"}


def _rl(code):
    """Wrap an ANSI code so readline doesn't count it toward the prompt width."""
    return f"\001{code}\002"


class RichUI(PlainUI):
    rich = True

    def __init__(self, out):
        from rich.console import Console  # ImportError -> plain look
        super().__init__(out)
        self.c = Console(file=out, highlight=False)
        self.animate = not os.environ.get("CODENAMES_NO_ANIM")
        self.pane = None

    # ---- pinned panel
    def start(self, info=None):
        """Pin the panel to the top if the terminal is big enough, else print the header."""
        if (self.c.is_terminal and not os.environ.get("CODENAMES_NO_PIN")
                and Pane.fits()):
            self.pane = Pane(self)
            self.pane.info = info or {}
            self.pane.start()
        else:
            self.banner(info)

    def status(self, board, team, board_name=""):
        if self.pane is not None:
            p = self.pane
            if board is not p.board:
                p.view = None  # a different board: the last search no longer applies
            p.board, p.team, p.board_name = board, team, board_name
            p.check_resize()
            p.draw()

    def close(self):
        if self.pane is not None:
            self.pane.stop()

    def set_header_items(self, items):
        """Extra items for the pinned panel's top line, as strings or rich Text,
        e.g. [Text("win: red 58%")]. Shown after the team counts."""
        if self.pane is not None:
            self.pane.extra = list(items)
            self.pane.draw()

    def say(self, text=""):
        self.c.print(text, markup=False)

    def error(self, text):
        from rich.text import Text
        self.c.print(Text("✗ ", style="bold red") + Text(text, style="red"))

    def warn(self, text):
        from rich.text import Text
        self.c.print(Text("! ", style="bold yellow") + Text(text, style="yellow"))

    def note(self, text):
        self.c.print(text, style="#9a9a9a", markup=False)

    # ---- header (compact, like a CLI app's welcome screen)
    def banner(self, info=None):
        """A small Codenames logo beside a few status lines."""
        from rich.table import Table
        from rich.text import Text
        info = info or {}
        title = Text()
        for i, ch in enumerate("CODENAMES"):
            title.append(ch + (" " if i < 8 else ""), style=f"bold {TITLE_COLORS[i]}")
        lines = [
            title + Text(f"  v{info.get('version', '')}", style="#6a6a6a") +
            (Text("  ·  " + info["credit"], style="#6a6a6a") if info.get("credit") else Text()),
            Text(info.get("status", ""), style="#8a8a8a"),
            Text(info.get("where", ""), style="#8a8a8a"),
        ]

        def logo(n):
            """The first n tiles of a 4x3 mini board."""
            t = Text()
            for r, row in enumerate(LOGO):
                for c, letter in enumerate(row):
                    k = r * len(row) + c
                    t.append("▆▆" if k < n else "  ", style=LOGO_COLOR[letter])
                    t.append(" " if c < len(row) - 1 else "")
                if r < len(LOGO) - 1:
                    t.append("\n")
            return t

        def frame(n):
            g = Table.grid(padding=(0, 3))
            g.add_column(no_wrap=True)
            g.add_column(no_wrap=True)
            g.add_row(logo(n), Text("\n").join(lines))
            return g

        tiles = sum(len(r) for r in LOGO)
        self.c.print()
        if self.animate and self.c.is_terminal:
            from rich.live import Live
            with Live(frame(0), console=self.c, refresh_per_second=60) as live:
                for n in range(1, tiles + 1):
                    time.sleep(0.03)
                    live.update(frame(n))
        else:
            self.c.print(frame(tiles))
        self.c.print()
        for tip in info.get("tips", []):
            self.c.print(Text("  ") + tip)
        if info.get("tips"):
            self.c.print()

    # ---- the input box
    def read_command(self, team):
        """Read one command inside a ruled box with a hint line under it, then
        replace the box with the command echoed, so the scrollback stays tidy."""
        if self.pane is not None:
            self.pane.check_resize()
        w = max(20, shutil.get_terminal_size((80, 24)).columns)
        rule = f"\033[38;5;240m{'─' * w}\033[0m"
        hint = ("\033[38;5;244m  enter to run · ↑↓ history · help for commands · "
                "ctrl-d to quit\033[0m")
        out = self.c.file
        out.write(f"{rule}\n\n{rule}\n{hint}\033[2A\r")
        out.flush()
        prompt = (f"{_rl(_ANSI_TEAM.get(team, ''))}❯{_rl(chr(27) + '[0m')} ")
        try:
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            out.write("\r\033[1A\033[J")
            out.flush()
            raise
        out.write("\033[2A\r\033[J")  # back to the top rule, clear the box
        out.flush()
        if line.strip():
            from rich.text import Text
            self.c.print(Text("❯ ", style=f"bold {TEAM_COLOR.get(team, '#bdbdbd')}") +
                         Text(line.strip(), style="#d0d0d0"))
        return line

    # ---- pick lists
    def select(self, title, options, hint="↑↓ to move · enter to confirm · esc to close",
               default=0):
        """An arrow-key menu. Returns the chosen index, or None on esc/ctrl-c."""
        try:
            import termios
            import tty
        except ImportError:
            return None
        if not options or not sys.stdin.isatty():
            return None
        out = self.c.file
        k = default

        def draw(first):
            if not first:
                out.write(f"\033[{len(options) + 3}A\r")
            out.write("\033[J")
            out.write(f"\033[1;38;5;147m  {title}\033[0m\n\n")
            for i, opt in enumerate(options):
                if i == k:
                    out.write(f"\033[1;38;5;147m  ❯ {opt}\033[0m\n")
                else:
                    out.write(f"    {opt}\n")
            out.write(f"\033[38;5;244m\n  {hint}\033[0m")
            out.flush()

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        out.write("\033[?25l")  # hide the cursor while the menu is up
        draw(True)
        choice = None
        try:
            tty.setcbreak(fd)
            while True:
                ch = os.read(fd, 1)
                if ch in (b"\r", b"\n"):
                    choice = k
                    break
                if ch == b"\x1b":
                    import select as _sel
                    if _sel.select([fd], [], [], 0.05)[0]:
                        seq = os.read(fd, 2)
                        if seq in (b"[A", b"OA"):
                            k = (k - 1) % len(options)
                        elif seq in (b"[B", b"OB"):
                            k = (k + 1) % len(options)
                        draw(False)
                        continue
                    break  # a bare esc closes the menu
                if ch in (b"k",):
                    k = (k - 1) % len(options)
                elif ch in (b"j",):
                    k = (k + 1) % len(options)
                elif ch == b"\x03":
                    break
                draw(False)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            out.write(f"\r\033[{len(options) + 3}A\033[J\033[?25h")  # remove the menu
            out.flush()
        return choice

    def win_odds(self, result):
        from .winprob import format_result
        with self.paged("win odds"):
            self.say(format_result(result))

    # ---- help
    def help(self):
        with self.paged("help"):
            self._help()

    def _help(self):
        from rich.table import Table
        from rich.text import Text
        from rich import box
        t = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, header_style="bold")
        t.add_column("command", style="bold #e6e6e6", no_wrap=True)
        t.add_column("", style="#7fb3ff", no_wrap=True, min_width=24)
        t.add_column("what it does", style="#bdbdbd")
        for cmd, args, desc in COMMANDS:
            t.add_row(Text(cmd), Text(args if cmd else "  " + args), Text(desc))
        self.c.print(t)
        self.note(HELP_FOOTER)

    def about(self):
        with self.paged("about"):
            self._about()

    def _about(self):
        from rich.text import Text
        from rich.padding import Padding
        from .about import CREDIT, INTRO, sections
        steps = ["word vectors", "legal + familiar", "fast screen", "simulated operatives",
                 "review (optional)", "ranked clues"]
        flow = Text("  ")
        for i, name in enumerate(steps):
            flow.append(f" {name} ", style="bold #e6e6e6 on #2a2f3a")
            if i < len(steps) - 1:
                flow.append(" → ", style="#6a6a6a")
        self.c.print()
        self.c.print(Text("  How it works", style="bold"))
        self.c.print(Padding(Text(INTRO, style="#bdbdbd"), (0, 0, 0, 2)),
                     width=min(self.c.width, 100))
        self.c.print()
        self.c.print(flow)
        for head, paras in sections():
            self.c.print()
            self.c.print(Text("  " + head, style=f"bold {TITLE_COLORS[0]}"))
            for para in paras:
                self.c.print(Padding(Text(para, style="#bdbdbd"), (0, 0, 0, 4)),
                             width=min(self.c.width, 100))
        self.c.print()
        self.c.print(Text("  " + CREDIT, style="#6a6a6a"))

    # ---- options
    def options_table(self, options):
        with self.paged("options"):
            self._options_table(options)

    def _options_table(self, options):
        from rich.table import Table
        from rich.text import Text
        from rich import box
        from .options import OPTIONS
        t = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, header_style="bold")
        t.add_column("option", style="bold #e6e6e6", no_wrap=True)
        t.add_column("name", style="#7fb3ff", no_wrap=True)
        t.add_column("value", justify="right", no_wrap=True)
        t.add_column("what it does", style="#bdbdbd")
        for o in OPTIONS:
            v = options[o.key]
            t.add_row(Text(o.label), Text(o.key),
                      Text(o.show(v), style="bold" + (" #9a9a9a" if v == o.default else " #f0a35e")),
                      Text(o.help))
        self.c.print(t)
        self.note("Set one with: options <name> <value>. options reset restores the defaults.")

    def options_menu(self, options):
        """The interactive settings menu. Changes save as they are made.
        Returns False if there is no terminal to draw it in."""
        try:
            import termios
            import tty
        except ImportError:
            return False
        if not sys.stdin.isatty():
            return False
        from .options import OPTIONS
        out = self.c.file
        k = 0
        label_w = max(len(o.label) for o in OPTIONS)
        height = len(OPTIONS) + 5

        def row(i, o):
            v = options[o.key]
            sel = i == k
            if o.kind == "bool":
                val = ("\033[1;38;5;114m● on \033[0m" if v else "\033[38;5;244m○ off\033[0m")
            else:
                shown = o.show(v)
                val = (f"\033[38;5;244m◂\033[0m \033[1m{shown:>6}\033[0m \033[38;5;244m▸\033[0m"
                       if sel else f"  {shown:>6}  ")
            changed = "" if v == o.default else " \033[38;5;215m*\033[0m"
            name = f"{o.label:<{label_w}}"
            if sel:
                return f"\033[1;38;5;147m  ❯ {name}\033[0m   {val}{changed}"
            return f"    {name}   {val}{changed}"

        def draw(first):
            if not first:
                out.write(f"\033[{height - 1}A\r")
            out.write("\033[J")
            out.write("\033[1;38;5;147m  Options\033[0m\033[38;5;244m   saved to "
                      f"{options.path.replace(os.path.expanduser('~'), '~', 1)}\033[0m\n\n")
            for i, o in enumerate(OPTIONS):
                out.write(row(i, o) + "\n")
            out.write(f"\n\033[38;5;250m  {OPTIONS[k].help}\033[0m\n")
            out.write("\033[38;5;244m  ↑↓ choose · ←→ change · enter/space toggle · "
                      "d default · esc or q to close\033[0m")
            out.flush()

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        out.write("\033[?25l")
        draw(True)
        try:
            tty.setcbreak(fd)
            while True:
                ch = os.read(fd, 1)
                o = OPTIONS[k]
                step = 0
                if ch == b"\x1b":
                    import select as _sel
                    if not _sel.select([fd], [], [], 0.05)[0]:
                        break  # a bare esc closes the menu
                    seq = os.read(fd, 2)
                    if seq in (b"[A", b"OA"):
                        k = (k - 1) % len(OPTIONS)
                    elif seq in (b"[B", b"OB"):
                        k = (k + 1) % len(OPTIONS)
                    elif seq in (b"[C", b"OC"):
                        step = 1
                    elif seq in (b"[D", b"OD"):
                        step = -1
                elif ch in (b"q", b"\x03", b"\x04"):
                    break
                elif ch == b"k":
                    k = (k - 1) % len(OPTIONS)
                elif ch == b"j":
                    k = (k + 1) % len(OPTIONS)
                elif ch in (b"l", b"+", b"="):
                    step = 1
                elif ch in (b"h", b"-"):
                    step = -1
                elif ch in (b"\r", b"\n", b" ") and o.kind == "bool":
                    step = 1
                elif ch == b"d":
                    options.set(o.key, o.default)
                if step:
                    options.set(o.key, o.nudge(options[o.key], step))
                draw(False)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            out.write(f"\r\033[{height - 1}A\033[J\033[?25h")
            out.flush()
        changed = [o for o in OPTIONS if options[o.key] != o.default]
        if changed:
            self.note("options: " + " · ".join(f"{o.label.lower()} {o.show(options[o.key])}"
                                               for o in changed))
        else:
            self.note("options: all at defaults")
        return True

    # ---- pager for long output
    @contextlib.contextmanager
    def paged(self, title):
        """Print into a buffer, then show it in a pager if it is taller than the
        space under the pinned panel. Lines that scroll off the top of that space
        are gone for good (the terminal keeps no scrollback for a scroll region),
        so long output has to be paged rather than printed."""
        pane = self.pane
        if pane is None or not pane.active or not sys.stdin.isatty():
            yield
            return
        from rich.console import Console
        real = self.c
        buf = io.StringIO()
        self.c = Console(file=buf, width=real.width, force_terminal=True,
                         color_system=real.color_system or "256", highlight=False)
        try:
            yield
        finally:
            self.c = real
        lines = buf.getvalue().rstrip("\n").split("\n")
        _page(lines, title, pane, real.file)

    # ---- board
    def board(self, board, team=None, auto=False):
        if auto and self.pane is not None and self.pane.active:
            return  # the pinned panel already shows the board; `show` prints the full one
        with self.paged("board"):
            self._board(board, team)

    def _board(self, board, team=None):
        from rich.table import Table
        from rich.text import Text
        from rich.padding import Padding
        width = max(11, max(len(w) for w in board.words) + 3)
        t = Table.grid(padding=(0, 1))
        for _ in range(5):
            t.add_column(width=width + 2, no_wrap=True)
        for r in range(5):
            cells = []
            for c in range(5):
                k = r * 5 + c
                w, a = board.words[k], board.assignments[k]
                covered = w in board.revealed
                style = COVERED[a] if covered else STYLE[a]
                label = w.upper() + (" ☠" if a == "x" else "")
                cell = Text()
                cell.append(f"{k + 1:<{width}}\n", style=style.replace("strike ", "")
                            .replace("bold ", "") + " dim")
                cell.append(label.center(width) + "\n", style=style)
                cell.append(" " * width, style=style.replace("strike ", ""))
                cells.append(Padding(cell, (0, 1), style=style.replace("strike ", "")))
            t.add_row(*cells)
            if r < 4:
                t.add_row(*[""] * 5)
        head = Text()
        for letter, name in (("r", "red"), ("b", "blue")):
            head.append(f" {name.upper()} ", style=STYLE[letter])
            head.append(f" {board.remaining(letter)} left   ", style="bold")
        if team:
            head.append("you: ", style="#8a8a8a")
            head.append(f"{team} spymaster", style=f"bold {TEAM_COLOR[team]}")
        self.c.print(head)
        self.c.print(t)
        legend = Text("  ")
        for letter, name in (("r", "red"), ("b", "blue"), ("i", "innocent"), ("x", "assassin")):
            legend.append("  ", style=STYLE[letter])
            legend.append(f" {name}   ", style="#9a9a9a")
        legend.append(" WORD ", style=COVERED["r"])
        legend.append(" guessed", style="#9a9a9a")
        self.c.print(legend)

    # ---- clues
    def clues(self, clues, team, n, elapsed=None):
        from rich.table import Table
        from rich.text import Text
        from rich import box
        if self.pane is not None and self.pane.view is not None:
            self.pane.view.finish(clues)
            self.pane.draw()
        if not clues:
            self.warn("no clue found")
            return
        with self.paged("clues"):
            self._clues(clues, team, n)

    def _clues(self, clues, team, n):
        from rich.table import Table
        from rich.text import Text
        from rich import box
        tc = TEAM_COLOR[team]
        self.c.print()
        t = Table(box=box.SIMPLE_HEAVY, header_style="bold #bdbdbd", pad_edge=False,
                  title=Text(f"{team.upper()} spymaster · {_aim(n)}", style=f"bold {tc}"),
                  title_justify="left")
        t.add_column("#", justify="right", style="#8a8a8a")
        t.add_column("clue", no_wrap=True)
        t.add_column("targets")
        t.add_column("EV", justify="right")
        t.add_column(f"all {n}" if n else "all", justify="right")
        t.add_column("assassin", justify="right")
        t.add_column("watch out", style="#c9a26b")
        for i, c in enumerate(clues, 1):
            risk = c.p_assassin
            rstyle = "green" if risk < 0.01 else "yellow" if risk < 0.03 else "bold red"
            clue = Text(f"{c.word.upper()} {c.n}", style=f"bold {tc}" if i == 1 else "bold")
            if i == 1:
                clue = Text("★ ", style="bold yellow") + clue
            ev = f"{c.ev:+.2f}"
            if c.rarity > 0.005:
                ev += f" (-{c.rarity:.2f} rare)"
            t.add_row(str(i), clue, ", ".join(w.upper() for w in c.targets), ev,
                      f"{c.p_all:.0%}", Text(f"{risk:.1%}", style=rstyle),
                      c.nearest_danger.upper())
            if c.vector_ev is not None and c.note:
                was = ""
                if c.vector_rank is not None and c.vector_rank != i:
                    was = (f" · {'up' if c.vector_rank > i else 'down'} from #{c.vector_rank}")
                t.add_row("", "", Text(f"vectors EV {c.vector_ev:+.2f}{was} · {c.note}",
                                       style="italic #8a8a8a"), "", "", "", "")
        self.c.print(t)

    def evaluation(self, clues, team, n, best=None, rank=None, elapsed=None):
        from rich.table import Table
        from rich.text import Text
        from rich import box
        if self.pane is not None and self.pane.view is not None:
            self.pane.view.finish([best] if best else [])
            self.pane.draw()
        tc = TEAM_COLOR[team]
        top = _best_count(clues)
        self.c.print()
        t = Table(box=box.SIMPLE_HEAVY, header_style="bold #bdbdbd", pad_edge=False,
                  title=Text(f"{team.upper()} spymaster · your clue {clues[0].word.upper()}",
                             style=f"bold {tc}"), title_justify="left")
        t.add_column("clue", no_wrap=True)
        t.add_column("targets")
        t.add_column("EV", justify="right")
        t.add_column("all", justify="right")
        t.add_column("assassin", justify="right")
        t.add_column("avg correct", justify="right")
        t.add_column("watch out", style="#c9a26b")
        for c in clues:
            risk = c.p_assassin
            rstyle = "green" if risk < 0.01 else "yellow" if risk < 0.03 else "bold red"
            label = Text(f"{c.word.upper()} {c.n}", style=f"bold {tc}" if c is top else "bold")
            if c is top and len(clues) > 1:
                label = Text("★ ", style="bold yellow") + label
            ev = f"{c.ev:+.2f}"
            if c.rarity > 0.005:
                ev += f" (-{c.rarity:.2f} rare)"
            t.add_row(label, ", ".join(w.upper() for w in c.targets), ev, f"{c.p_all:.0%}",
                      Text(f"{risk:.1%}", style=rstyle), f"{c.exp_correct:.2f}",
                      c.nearest_danger.upper())
            if c.note:
                t.add_row("", Text((f"vectors EV {c.vector_ev:+.2f} · " if c.vector_ev is not None
                                    else "") + c.note, style="italic #8a8a8a"), "", "", "", "", "")
        self.c.print(t)
        for line in _evaluation_summary(clues, top, best, rank, n):
            self.c.print(Text(line, style="#bdbdbd"))

    # ---- prompts (plain strings with ANSI codes, since input() draws them)
    def prompt(self, team):
        color = _ANSI_TEAM.get(team, "")
        return (f"{_rl(color)}{team}{_rl(chr(27) + '[0m')} "
                f"{_rl(chr(27) + '[1m')}codenames ❯{_rl(chr(27) + '[0m')} ")

    def word_prompt(self, n):
        return (f"  {_rl(chr(27) + '[2m')}word{_rl(chr(27) + '[0m')} "
                f"{_rl(chr(27) + '[1m')}{n + 1:>2}/{SIZE}{_rl(chr(27) + '[0m')} "
                f"{_rl(chr(27) + '[2m')}(row {n // 5 + 1}, col {n % 5 + 1}){_rl(chr(27) + '[0m')} ❯ ")

    def letter_prompt(self, k, word):
        return (f"  {_rl(chr(27) + '[2m')}color{_rl(chr(27) + '[0m')} "
                f"{_rl(chr(27) + '[1m')}{k + 1:>2}/{SIZE}{_rl(chr(27) + '[0m')} "
                f"{_rl(chr(27) + '[1;97m')}{word.upper():<12}{_rl(chr(27) + '[0m')}"
                f"{_rl(chr(27) + '[2m')}r/b/x/i{_rl(chr(27) + '[0m')} ❯ ")

    def word_grid(self, words):
        """The words entered so far, before colors are known."""
        from rich.table import Table
        from rich.text import Text
        from rich import box
        t = Table(show_header=False, box=box.SIMPLE, pad_edge=False, show_edge=False)
        for _ in range(5):
            t.add_column(no_wrap=True)
        for r in range(5):
            t.add_row(*(Text(f"{r * 5 + c + 1:>2} ", style="dim") + Text(words[r * 5 + c].upper())
                        for c in range(5)))
        self.c.print(t)

    def clear(self):
        if self.pane is not None and self.pane.active:
            self.pane.clear_below()
            return
        self.c.file.write("\033[H\033[2J\033[3J")
        self.c.file.flush()

    # ---- the solver at work
    @contextlib.contextmanager
    def loading(self, label):
        start = time.time()
        with self.c.status(f"[bold]{label}[/bold] [dim](first guess only)[/dim]",
                           spinner="dots12", spinner_style="#4ea0ff"):
            yield
        self.c.print(f"[green]✓[/green] {label} [dim]{time.time() - start:.1f}s[/dim]")

    @contextlib.contextmanager
    def solving(self, settings, board=None, team=None, watch=False):
        """A live view of the solver at work, cleared once the clues are ready."""
        view = ThinkingView(settings, board, team, self.c)
        if self.pane is not None and self.pane.active:
            self.pane.view = view

            def update(stage, done, total, step):
                view.update(stage, done, total, step)
                if view.due():
                    self.pane.draw()
                if watch and stage == "simulate" and total:
                    time.sleep(WATCH_SECONDS / total)
            try:
                yield update
            finally:
                if view.stage != "done":
                    view.finish()
                self.pane.draw()
            self.c.print(view.summary())
            return
        from rich.live import Live
        with Live(view.render(), console=self.c, transient=True, refresh_per_second=20,
                  auto_refresh=True) as live:
            def update(stage, done, total, step):
                view.update(stage, done, total, step)
                if view.due():
                    live.update(view.render())
                if watch and stage == "simulate" and total:
                    time.sleep(WATCH_SECONDS / total)
            yield update
        self.c.print(view.summary())

    @contextlib.contextmanager
    def simulating(self, label, total):
        from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeElapsedColumn
        with Progress("{task.description}", BarColumn(bar_width=28), MofNCompleteColumn(),
                      TimeElapsedColumn(), console=self.c, transient=True) as prog:
            task = prog.add_task(label, total=total)
            yield lambda done, total, res: prog.update(task, completed=done)

    @contextlib.contextmanager
    def playing(self, board, settings, watch=False):
        """The win simulation as it runs: the game being played, the clue just
        given and where the operatives went, and the running tally."""
        view = WinView(board, settings, self.c, watch)
        pinned = self.pane is not None and self.pane.active
        if pinned:
            self.pane.view = view
            draw = self.pane.draw
            live = None
        else:
            from rich.live import Live
            live = Live(view.render(), console=self.c, transient=True,
                        refresh_per_second=20, auto_refresh=False)
            live.start()

            def draw():
                live.update(view.render(), refresh=True)

        def progress(done, total, res):
            view.progress(done, total, res)
            if view.due():
                draw()

        def on_turn(ev):
            view.turn(ev)
            pause = view.pause()
            if pause or view.due():
                draw()
            if pause:
                time.sleep(pause)
        try:
            yield progress, on_turn
        finally:
            view.finish()
            if live is not None:
                live.stop()
            else:
                draw()
        self.c.print(view.summary())

    def win_odds(self, result):
        with self.paged("win"):
            win_report(self.c, result)

    def goodbye(self):
        animate = self.animate and self.c.is_terminal
        if animate and self.pane is not None and self.pane.active:
            self.pane.farewell()
        msg = "Good luck, spymaster."
        if animate:
            from rich.live import Live
            from rich.text import Text
            with Live(Text(""), console=self.c, refresh_per_second=60, transient=False) as live:
                for i in range(1, len(msg) + 1):
                    live.update(Text(msg[:i] + ("▌" if i < len(msg) else ""), style="dim"))
                    time.sleep(0.025)
        else:
            self.c.print("[dim]Good luck, spymaster.[/dim]")
        self.close()


# ---- the live "thinking" view

WATCH_SECONDS = 8.0           # how long `guess --watch` spreads the simulation over
BAR_COLOR = {"r": "#ff5a4e", "b": "#4ea0ff", "i": "#c9b88f", "x": "#e6e6e6"}
SIM_FULL = 0.35               # smallest similarity drawn as a full bar


def _bar(value, full=SIM_FULL, width=8):
    """A horizontal bar for a similarity in [0, full], with eighth-block precision."""
    v = max(0.0, min(1.0, value / full)) * width
    full, part = int(v), int((v - int(v)) * 8)
    return "█" * full + ("▏▎▍▌▋▊▉"[part - 1] if part else "") + " " * (width - full - (1 if part else 0))


class ThinkingView:
    """What the solver is doing right now: the clue it is testing, that clue's
    pull on every board word, and the best clues so far."""

    def __init__(self, settings, board, team, console):
        self.s, self.board, self.team, self.c = settings, board, team, console
        self.stage, self.done, self.total = "load", 0, 0
        self.candidates = 0
        self.step = None
        self.shortlist = []
        self.top = []            # best clues so far, best first
        self.scored = 0
        self.backend = None
        self.start = time.time()
        self.end = None
        self._last = 0.0
        self._sims = {}            # clue word -> {board word: similarity}, for the top clues
        self.final_similarity = None
        self.reviews = []          # [(clue word, judgment)] in the order the reviewer answered
        self.review = None         # the latest (clue word, judgment)
        self.rescored = []         # clues simulated again with the reviewer's ratings
        self.dropped = []          # clues the review left out
        self.vector_top = []       # the vector leaderboard, kept for comparison

    def update(self, stage, done, total, step):
        self.stage, self.done, self.total = stage, done, total
        if stage == "screen":
            self.candidates = total
            if step is not None and step.shortlist:
                self.shortlist = step.shortlist
        elif stage == "simulate" and step is not None:
            self.step = step
            self.scored = done
            if step.clue is not None:
                # one row per clue word: with several counts in play, its best one
                same = next((c for c in self.top if c.word == step.clue.word), None)
                if same is None or step.clue.score > same.score:
                    self.top = [c for c in self.top if c is not same] + [step.clue]
                self.top.sort(key=lambda c: -c.score)
                del self.top[8:]
                if step.similarity is not None and step.clue in self.top:
                    self._sims[step.clue.word] = dict(zip(step.words, step.similarity))
                    keep = {c.word for c in self.top}
                    self._sims = {w: d for w, d in self._sims.items() if w in keep}
        elif stage == "propose" and step is not None:
            self.backend = step.backend
        elif stage == "rerank" and step is not None:
            self.backend = step.backend
            if step.review is not None:
                self.review = (step.reviewed, step.review)
                self.reviews.append(self.review)
                if not step.review.get("legal", True):
                    self.dropped.append(step.reviewed)
        elif stage == "rescore" and step is not None:
            if not self.vector_top:
                self.vector_top = list(self.top)
            if step.dropped and step.dropped not in self.dropped:
                self.dropped.append(step.dropped)
            if step.clue is not None:
                self.step = step
                self.rescored.append(step.clue)
                self.rescored.sort(key=lambda c: -c.score)
                self.top = self.rescored[:8]
                self._sims[step.clue.word] = dict(zip(step.words, step.similarity))

    def finish(self, clues=None):
        """The search is over: the final ranking replaces the running leaderboard."""
        self.stage = "done"
        self.end = time.time()
        if clues:
            self.top = list(clues)[:8]
        if self.top:
            self.final_similarity = self._sims.get(self.top[0].word)

    def status_line(self, width=24):
        """One line: spinner, stage, a text progress bar, count and time."""
        from rich.text import Text
        labels = {
            "load": "getting ready",
            "screen": f"screening {self.candidates:,} candidate clues",
            "simulate": f"simulating operatives · {self.s.simulations:,} games per clue",
            "propose": f"{backend_label(self.backend, self.s)} is suggesting clues of its own",
            "rerank": self._rerank_label(),
            "rescore": f"re-simulating with {backend_label(self.backend, self.s)}'s ratings",
        }
        spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.time() * 12) % 10]
        t = Text(f"{spin} ", style="bold #4ea0ff") + Text(labels.get(self.stage, self.stage),
                                                          style="bold") + Text("  ")
        if self.total:
            n = int(width * self.done / self.total)
            t.append("━" * n, style="#4ea0ff")
            t.append("━" * (width - n), style="#3a3a3a")
            t.append(f" {self.done:,}/{self.total:,}", style="#8a8a8a")
        t.append(f"  {time.time() - self.start:.1f}s", style="#6a6a6a")
        return t

    def summary_text(self):
        from rich.text import Text
        bits = []
        if self.candidates:
            bits.append(f"screened {self.candidates:,} clues")
        if self.scored:
            bits.append(f"simulated {self.scored} × {self.s.simulations:,} games")
        if self.backend:
            r = f"reviewed by {backend_label(self.backend, self.s)}"
            if self.reviews:
                r = f"{len(self.reviews)} reviewed by {backend_label(self.backend, self.s)}"
            if self.dropped:
                r += f" ({len(self.dropped)} dropped)"
            bits.append(r)
        took = (self.end or time.time()) - self.start
        return Text(" · ".join(bits) or "done", style="#9a9a9a") + \
            Text(f"  {took:.1f}s", style="#6a6a6a")

    def _rerank_label(self):
        who = backend_label(self.backend, self.s)
        if self.reviews:
            return f"{who} is reviewing the top {self.total} clues"
        return f"waiting for {who} to review the top {self.total} clues"

    def review_line(self):
        """One line on the clue the reviewer just answered for."""
        from rich.text import Text
        word, j = self.review
        fair = j.get("legal", True)
        t = Text("reviewed ", style="#8a8a8a") + Text(word.upper(), style="bold") + Text("  ")
        t += Text("✓ fair  " if fair else "✗ unfair  ", style="green" if fair else "bold red")
        rel = j.get("relatedness", {})
        for w in [x for x in sorted(rel, key=rel.get, reverse=True) if rel[x] > 0][:3]:
            t += Text(f"{w.upper()} {rel[w]:.0f}  ", style="bold yellow")
        if j.get("note"):
            t += Text(j["note"], style="italic #8a8a8a")
        return t

    def moved(self, c):
        """How far a clue moved from its vector rank: Text like ↑3, or None."""
        from rich.text import Text
        if c.vector_rank is None or c not in self.top:
            return None
        d = c.vector_rank - (self.top.index(c) + 1)
        if d > 0:
            return Text(f"↑{d}", style="bold green")
        if d < 0:
            return Text(f"↓{-d}", style="#ff8c42")
        return Text("=", style="#6a6a6a")

    def due(self):
        """Throttle redraws: the solver can report hundreds of steps a second."""
        now = time.time()
        if now - self._last >= 0.05 or self.done == self.total:
            self._last = now
            return True
        return False

    # ---- pieces
    def _header(self):
        from rich.text import Text
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        labels = {
            "load": "getting ready",
            "screen": f"screening {self.candidates:,} candidate clues in vector space",
            "simulate": f"simulating operatives · {self.s.simulations:,} games per clue",
            "propose": f"{backend_label(self.backend, self.s)} is suggesting clues of its own",
            "rerank": self._rerank_label(),
            "rescore": f"re-simulating operatives with {backend_label(self.backend, self.s)}'s "
                       "ratings blended in",
        }
        spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.time() * 12) % 10]
        t = Table.grid(padding=(0, 1))
        t.add_column(no_wrap=True)
        t.add_column(width=30)
        t.add_column(no_wrap=True)
        bar = ProgressBar(total=self.total or None, completed=self.done, width=30,
                          complete_style="#4ea0ff", finished_style="green")
        count = f"{self.done:,}/{self.total:,}" if self.total else ""
        t.add_row(Text(f"{spin} THINKING ", style="bold #4ea0ff") +
                  Text(labels.get(self.stage, self.stage), style="bold"),
                  bar, Text(f"{count}  {time.time() - self.start:4.1f}s", style="#8a8a8a"))
        return t

    def _similarity_map(self):
        """The 5x5 board, each word with a bar for how strongly the current clue pulls it."""
        from rich.table import Table
        from rich.text import Text
        from rich.panel import Panel
        if self.stage == "rerank" and self.review is not None and self.board is not None:
            return self._review_map()
        step = self.step
        b = self.board
        if b is None or step is None or step.similarity is None:
            return None
        sim = dict(zip(step.words, step.similarity))
        targets = set(step.clue.targets) if step.clue else set()
        danger = step.clue.nearest_danger if step.clue else None
        full = max(SIM_FULL, max(step.similarity))  # scale bars to this clue's strongest pull
        g = Table.grid(padding=(0, 2))
        for _ in range(5):
            g.add_column(no_wrap=True)
        for r in range(5):
            row = []
            for c in range(5):
                k = r * 5 + c
                w, a = b.words[k], b.assignments[k]
                cell = Text()
                if w not in sim:  # already guessed
                    cell.append(f"  {w.upper()[:12]:<12}\n", style="strike #5a5a5a")
                    cell.append(" " * 14, style="")
                else:
                    mark, ms = ("◆ ", "bold yellow") if w in targets else \
                        ("⚠ ", "bold #ff8c42") if w == danger else ("  ", "")
                    cell.append(mark, style=ms)
                    cell.append(f"{w.upper()[:12]:<12}\n", style=f"bold {BAR_COLOR[a]}")
                    v = sim[w]
                    cell.append(_bar(v, full), style=BAR_COLOR[a])
                    cell.append(f" {v:+.2f}", style="#8a8a8a")
                row.append(cell)
            g.add_row(*row)
        title = Text("pull of ", style="#bdbdbd") + \
            Text(f"{step.clue.word.upper()}", style="bold") + \
            Text(" on each word (vector similarity)" if self.stage != "rescore" else
                 f" on each word ({backend_label(self.backend, self.s)} blended with vectors)",
                 style="#bdbdbd")
        return Panel(g, title=title, title_align="left", border_style="#3a3a3a",
                     subtitle=Text("◆ targets  ⚠ biggest danger  bar = similarity, colored by "
                                   "the word's team",
                                   style="#6a6a6a"), subtitle_align="left")

    def _review_map(self):
        """The board as the reviewer reads the clue it just answered for: a bar
        per word for its 0-10 rating, and the vectors' similarity beside it."""
        from rich.table import Table
        from rich.text import Text
        from rich.panel import Panel
        word, j = self.review
        rel = j.get("relatedness", {})
        b = self.board
        g = Table.grid(padding=(0, 2))
        for _ in range(5):
            g.add_column(no_wrap=True)
        for r in range(5):
            row = []
            for c in range(5):
                k = r * 5 + c
                w, a = b.words[k], b.assignments[k]
                cell = Text()
                if w in b.revealed:
                    cell.append(f" {w.upper()[:10]:<10}\n", style="strike #5a5a5a")
                    cell.append(" " * 11)
                else:
                    v = float(rel.get(w, 0))
                    cell.append("◆" if v >= 7 else " ", style="bold yellow")
                    cell.append(f"{w.upper()[:10]:<10}\n", style=f"bold {BAR_COLOR[a]}")
                    cell.append(_bar(v, 10.0, 7), style=BAR_COLOR[a])
                    cell.append(f" {v:>3.0f}" if v == int(v) else f" {v:>3.1f}", style="#8a8a8a")
                row.append(cell)
            g.add_row(*row)
        who = backend_label(self.backend, self.s)
        fair = j.get("legal", True)
        title = Text(f"how {who} reads ", style="#bdbdbd") + Text(word.upper(), style="bold") + \
            Text("  ✓ fair" if fair else "  ✗ unfair, dropped", style="green" if fair else "bold red")
        sub = Text(j.get("note", "") or "bar = how strongly a person links the word (0-10)",
                   style="italic #8a8a8a")
        return Panel(g, title=title, title_align="left", border_style="#3a3a3a",
                     subtitle=sub, subtitle_align="left")

    def _reviewed_board(self):
        """The clues reviewed so far, with the words the reviewer links most."""
        from rich.table import Table
        from rich.text import Text
        from rich.panel import Panel
        from rich import box
        t = Table(box=box.SIMPLE, pad_edge=False, show_edge=False, header_style="#8a8a8a")
        t.add_column("clue", no_wrap=True)
        t.add_column("", no_wrap=True)
        t.add_column("strongest links", no_wrap=True)
        for word, j in self.reviews[-8:]:
            rel = j.get("relatedness", {})
            top = [x for x in sorted(rel, key=rel.get, reverse=True) if rel[x] > 0][:3]
            fair = j.get("legal", True)
            t.add_row(Text(word.upper(), style="bold"),
                      Text("✓" if fair else "✗", style="green" if fair else "bold red"),
                      Text("  ".join(f"{w.upper()} {rel[w]:.0f}" for w in top), style="#d0d0d0"))
        return Panel(t, title=Text(f"reviewed {len(self.reviews)}/{self.total}", style="#bdbdbd"),
                     title_align="left", border_style="#3a3a3a")

    def _leaderboard(self):
        from rich.table import Table
        from rich.text import Text
        from rich.panel import Panel
        from rich import box
        if self.stage == "rerank" and self.reviews:
            return self._reviewed_board()
        t = Table(box=box.SIMPLE, pad_edge=False, show_edge=False, header_style="#8a8a8a")
        if self.top:
            rescore = self.stage == "rescore" or any(c.vector_rank for c in self.top)
            t.add_column("#", justify="right", style="#6a6a6a")
            t.add_column("clue", no_wrap=True)
            t.add_column("score", justify="right")
            ns = {c.n for c in self.top}
            t.add_column(f"all {ns.pop()}" if len(ns) == 1 else "all", justify="right")
            t.add_column("assassin", justify="right")
            if rescore:
                t.add_column("vs vectors", justify="right")
            for i, c in enumerate(self.top, 1):
                risk = c.p_assassin
                rs = "green" if risk < 0.01 else "yellow" if risk < 0.03 else "bold red"
                cells = [str(i), Text(f"{c.word.upper()} {c.n}", style="bold" if i > 1 else
                                      "bold yellow"),
                         f"{c.score:+.2f}", f"{c.p_all:.0%}", Text(f"{risk:.1%}", style=rs)]
                if rescore:
                    cells.append(self.moved(c) or Text(""))
                t.add_row(*cells)
            title = "best so far" if not rescore else \
                f"after {backend_label(self.backend, self.s)}'s review"
        elif self.shortlist:
            t.add_column("#", justify="right", style="#6a6a6a")
            t.add_column("clue", no_wrap=True)
            t.add_column("margin", justify="right")
            for i, (w, m) in enumerate(self.shortlist[:8], 1):
                t.add_row(str(i), Text(w.upper(), style="bold"), f"{m:+.3f}")
            title = "front-runners from the screen"
        else:
            return None
        return Panel(t, title=Text(title, style="#bdbdbd"), title_align="left",
                     border_style="#3a3a3a")

    def render(self):
        from rich.console import Group
        from rich.table import Table
        parts = [self._header()]
        sim, lead = self._similarity_map(), self._leaderboard()
        if sim is not None and lead is not None and self.c.width >= 125:
            row = Table.grid(padding=(0, 1))
            row.add_column()
            row.add_column()
            row.add_row(sim, lead)
            parts.append(row)
        else:
            parts += [p for p in (sim, lead) if p is not None]
        return Group(*parts)

    def summary(self):
        from rich.text import Text
        return Text("✓ ", style="green") + self.summary_text()


# ---- the win simulation, live

OUTCOME_MARK = {"hit": ("✓", "bold #6fd08c"), "opponent": ("✗", "bold #ff8c42"),
                "neutral": ("✗", "#c9b88f"), "assassin": ("☠", "bold #ff4040")}
WATCH_TURN = (0.9, 0.3)       # win --watch: seconds per turn in game 1, then games 2-3
WATCH_WIN_GAMES = 3
SPARK = "▁▂▃▄▅▆▇█"


def _spark(values, width, lo=0.0, hi=1.0):
    """A one-line chart of `values`, resampled to `width` columns."""
    if not values:
        return ""
    out = []
    for i in range(width):
        v = values[min(len(values) - 1, int((i + 1) * len(values) / width) - 1)]
        f = (v - lo) / (hi - lo) if hi > lo else 0.5
        out.append(SPARK[max(0, min(7, int(round(f * 7))))])
    return "".join(out)


def _hbar(frac, width):
    """A horizontal bar for a fraction in [0, 1], with eighth-block precision."""
    return _bar(frac, 1.0, width)


def _pick_text(picks, passed, winner=None, reason=""):
    from rich.text import Text
    t = Text()
    for i, p in enumerate(picks):
        mark, ms = OUTCOME_MARK[p.outcome]
        t.append(("  " if i else "") + p.word.upper(), style=f"bold {BAR_COLOR[p.letter]}")
        t.append(" " + mark, style=ms)
    if passed:
        t.append(("  " if picks else "") + "pass", style="italic #8a8a8a")
    if winner:
        why = {"cleared": "found its last word", "assassin": "other team hit the assassin",
               }.get(reason, reason)
        t.append(f"   → {winner.upper()} wins", style=f"bold {TEAM_COLOR[winner]}")
        t.append(f" ({why})", style="#8a8a8a")
    elif reason == "turn limit":
        t.append("   → draw (turn limit)", style="#8a8a8a")
    return t


class WinView:
    """What the win simulation is doing right now: the game being played, the
    clue just given and where the operatives went, and the running tally."""
    kind = "win"

    def __init__(self, board, settings, console, watch=False):
        self.board, self.ws, self.c, self.watch = board, settings, console, watch
        self.stage = "play"
        self.done, self.total = 0, settings.games
        self.res = None
        self.event = None          # the latest turn
        self.log = []              # this game's turns so far
        self.turns = 0
        self.start = time.time()
        self.end = None
        self._last = 0.0
        self.step = None           # the pinned panel looks for this on guess views

    # ---- feeding it
    def turn(self, ev):
        if self.event is None or ev.game != self.event.game:
            self.log = []
        self.log.append(ev)
        self.event = ev
        self.turns += 1

    def progress(self, done, total, res):
        self.done, self.total, self.res = done, total, res

    def finish(self):
        self.stage = "done"
        self.end = time.time()

    def pause(self):
        """Seconds to hold this turn on screen (only with --watch)."""
        if not self.watch or self.event is None or self.event.game >= WATCH_WIN_GAMES:
            return 0.0
        return WATCH_TURN[0] if self.event.game == 0 else WATCH_TURN[1]

    def due(self):
        now = time.time()
        if now - self._last >= 0.05 or self.done == self.total:
            self._last = now
            return True
        return False

    # ---- text pieces
    def tally(self):
        from rich.text import Text
        r = self.res
        if r is None or not r.games:
            return Text("")
        return (Text("red ", style=TEAM_COLOR["red"]) + Text(f"{r.pct('red'):.0%}", style="bold") +
                Text(" · ", style="#6a6a6a") + Text("blue ", style=TEAM_COLOR["blue"]) +
                Text(f"{r.pct('blue'):.0%}", style="bold"))

    def status_line(self, width=24):
        from rich.text import Text
        spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.time() * 12) % 10]
        game = min(self.done + 1, self.total)
        t = Text(f"{spin} ", style="bold #4ea0ff") + \
            Text(f"playing game {game:,} of {self.total:,}", style="bold")
        if self.event is not None:
            t += Text(f" · {self.event.team}'s turn", style=TEAM_COLOR[self.event.team])
        t.append("  ")
        n = int(width * self.done / self.total) if self.total else 0
        t.append("━" * n, style="#4ea0ff")
        t.append("━" * (width - n), style="#3a3a3a")
        t.append("  ")
        t += self.tally()
        t.append(f"  {time.time() - self.start:.1f}s", style="#6a6a6a")
        return t

    def summary_text(self):
        from rich.text import Text
        r = self.res
        bits = [f"played {self.done:,} games", f"{self.turns:,} turns"]
        if r is not None and r.decisions:
            bits.append(f"{r.reused / r.decisions:.0%} of clues reused from earlier games")
        took = (self.end or time.time()) - self.start
        return Text(" · ".join(bits), style="#9a9a9a") + Text(f"  {took:.1f}s", style="#6a6a6a")

    def summary(self):
        from rich.text import Text
        return Text("✓ ", style="green") + self.summary_text()

    def focus_line(self):
        """The clue just given and where the operatives went."""
        from rich.text import Text
        ev = self.event
        if self.stage == "done" and self.res is not None:
            r = self.res
            t = Text("openers  ", style="#8a8a8a")
            for team in (r.first, "blue" if r.first == "red" else "red"):
                t += Text(f"{team.upper()} ", style=f"bold {TEAM_COLOR[team]}") + \
                    Text(f"{r.team(team).opening or '-'}   ", style="bold")
            fav = r.favourite()
            return t + Text(f"{fav.capitalize()} is favoured" if fav else "too close to call",
                            style="#bdbdbd")
        if ev is None:
            return Text("setting up the board", style="#8a8a8a")
        t = Text(f"game {ev.game + 1} turn {ev.turn + 1}  ", style="#8a8a8a")
        t += Text(f"{ev.team.upper()} ", style=f"bold {TEAM_COLOR[ev.team]}")
        t += Text(f"{ev.decision.word.upper()} {ev.decision.n}", style="bold")
        t += Text("  → ", style="#6a6a6a")
        return t + _pick_text(ev.picks, ev.passed, ev.winner, ev.reason)

    def map_rows(self, board):
        """The board as it stands in the game being played: words already
        guessed are struck through, this turn's guesses are marked, and a bar
        shows how strongly the clue just given pulls each word."""
        from rich.text import Text
        ev = None if self.stage == "done" else self.event
        gone = set(ev.revealed) if ev else set()
        picked = {p.word: p for p in ev.picks} if ev else {}
        row = ev.decision.row if ev is not None else None
        full = max(SIM_FULL, float(max(row))) if row is not None else SIM_FULL
        rows = []
        for r in range(5):
            t = Text()
            for c in range(5):
                k = r * 5 + c
                w, a = board.words[k], board.assignments[k]
                before = w in board.revealed
                if w in picked:
                    mark, ms = OUTCOME_MARK[picked[w].outcome]
                    t.append(mark, style=ms)
                    t.append(f"{w.upper()[:9]:<9} ", style=f"bold reverse {BAR_COLOR[a]}")
                else:
                    t.append(" ")
                    style = "strike #5a5a5a" if before or w in gone else f"bold {BAR_COLOR[a]}"
                    t.append(f"{w.upper()[:9]:<9} ", style=style)
                if row is not None and not before and (w not in gone or w in picked):
                    t.append(_bar(float(row[k]), full, width=4), style=BAR_COLOR[a])
                else:
                    t.append("    ")
                t.append(" " if c < 4 else "")
            rows.append(t)
        return rows

    def side_rows(self, width=34):
        """Five short lines: each team's win share so far, how the estimate
        has moved, how games end, and how often the spymaster reused a clue."""
        from rich.text import Text
        r = self.res
        if r is None or not r.games:
            return [Text("")] * 5
        bar_w = max(6, width - 16)
        rows = []
        for team in ("red", "blue"):
            p = r.pct(team)
            t = Text(f"{team.upper():<5}", style=f"bold {TEAM_COLOR[team]}")
            t.append(_hbar(p, bar_w), style=TEAM_COLOR[team])
            t.append(f" {p:>4.0%}", style="bold")
            t.append(f" ±{r.margin(team) * 100:.0f}", style="#6a6a6a")
            rows.append(t)
        rows.append(Text("red% ", style="#8a8a8a") +
                    Text(_spark(r.running, bar_w), style=TEAM_COLOR["red"]) +
                    Text(" over games", style="#6a6a6a"))
        assassin = sum(v for (w, why), v in r.endings.items() if why == "assassin")
        rows.append(Text(f"assassin ended {assassin / r.games:.0%} of games", style="#9a9a9a"))
        reused = r.reused / r.decisions if r.decisions else 0
        rows.append(Text(f"{r.avg_turns:.1f} turns/game · {reused:.0%} clues reused",
                         style="#9a9a9a"))
        return rows

    def render(self):
        """The full view, for terminals without the pinned panel."""
        from rich.console import Group
        from rich.panel import Panel
        from rich.text import Text
        title = Text("the game being played", style="#bdbdbd")
        sub = Text("✓ own word  ✗ wrong word  ☠ assassin  bar = pull of the clue just given",
                   style="#6a6a6a")
        board = Panel(Text("\n").join(self.map_rows(self.board)), title=title,
                      title_align="left", subtitle=sub, subtitle_align="left",
                      border_style="#3a3a3a")
        log = Text("\n").join(
            Text(f"{e.turn + 1:>2} ", style="#6a6a6a") +
            Text(f"{e.team.upper():<5}", style=f"bold {TEAM_COLOR[e.team]}") +
            Text(f"{e.decision.word.upper()} {e.decision.n:<3}", style="bold") +
            _pick_text(e.picks, e.passed, e.winner, e.reason)
            for e in self.log[-6:]) if self.log else Text("")
        side = Text("\n").join(self.side_rows(40))
        return Group(self.status_line(), self.focus_line(), board,
                     Panel(Group(side, Text(""), log) if self.log else side,
                           title=Text("tally so far · this game", style="#bdbdbd"),
                           title_align="left", border_style="#3a3a3a"))


def _settle_chart(running, width, height=10):
    """Lines of a chart of the running estimate (0-100%) over the games, one
    column per slice of games: the estimate as a dot, its 95% band shaded,
    and a dotted line at 50%."""
    import math
    from rich.text import Text
    soft, red = "#6a6a6a", TEAM_COLOR["red"]
    n = len(running)
    cols = []
    for i in range(width):
        k = min(n, int((i + 1) * n / width))   # games played at this column
        p = running[k - 1]
        m = 1.96 * math.sqrt(max(p * (1 - p), 0.25 / k) / k)  # never a zero-width band
        cols.append((p, max(0.0, p - m), min(1.0, p + m)))
    lines = []
    for r in range(height - 1, -1, -1):
        lo, hi = r / height, (r + 1) / height
        label = {height - 1: "100%", height // 2: " 50%", 0: "  0%"}.get(r, "")
        t = Text(f"  {label:>4} {'┤' if label else '│'}", style=soft)
        for p, blo, bhi in cols:
            if lo <= p < hi or (r == height - 1 and p >= hi):
                t.append("▁▂▃▄▅▆▇█"[min(7, int((p - lo) * height * 8))], style=f"bold {red}")
            elif blo < hi and bhi > lo:
                t.append("░", style="#7a3a36")
            elif r == height // 2:
                t.append("┄", style="#3a3a3a")
            else:
                t.append(" ")
        lines.append(t)
    lines.append(Text("       └" + "─" * width, style=soft))
    lines.append(Text(f"        game 1{'':{max(1, width - 6 - len(str(n)))}}{n}", style=soft))
    return lines


def win_report(con, res):
    """The win estimate, drawn: each team's chance, how the estimate settled,
    how games ended, how long they ran, and one game turn by turn."""
    from rich.text import Text
    from rich.padding import Padding
    soft, dim = "#6a6a6a", "#9a9a9a"
    order = (res.first, "blue" if res.first == "red" else "red")
    w = min(con.width, 100)

    def head(text):
        con.print()
        con.print(Text("  " + text, style=f"bold {TITLE_COLORS[0]}"))

    def note(text):
        con.print(Padding(Text(text, style=soft), (0, 0, 0, 4)), width=w)

    con.print()
    con.print(Text(f"  Win chances over {res.games:,} simulated games ", style="bold") +
              Text(f"({res.first} goes first)", style=dim))
    con.print()
    for name in order:
        t = res.team(name)
        p = res.pct(name)
        row = Text(f"  {name.upper():<5} ", style=f"bold {TEAM_COLOR[name]}")
        row.append(_hbar(p, 30), style=TEAM_COLOR[name])
        row.append(f" {p:>4.0%}", style="bold")
        row.append(f" ±{res.margin(name):.0%}", style=soft)
        row.append(f"   {t.words} words · {t.per_turn:.2f} found per turn · "
                   f"assassin {t.assassin_losses / res.games:.0%} · opens ", style=dim)
        row.append(t.opening or "-", style="bold")
        con.print(row, no_wrap=True, overflow="ellipsis")
    fav = res.favourite()
    con.print(Text(f"  about {res.avg_turns:.1f} turns per game. ", style=dim) +
              (Text(f"{fav.capitalize()} is favoured.", style=f"bold {TEAM_COLOR[fav]}")
               if fav else Text("Too close to call.", style="bold")))

    # how the running estimate settled
    if res.games >= 10:
        head("How the estimate settled")
        for line in _settle_chart(res.running, min(60, res.games, w - 14)):
            con.print(line, no_wrap=True)
        note("Red's share of wins after each game, with the shaded band for the 95% margin "
             "at that point. Every game is one random sample, so the estimate swings early "
             "and settles as games add up: the band shrinks with the square root of the "
             "number of games (4x the games, half the band).")

    # how games ended
    head("How games ended")
    labels = []
    for (winner, why), n in sorted(res.endings.items(), key=lambda kv: -kv[1]):
        if winner is None:
            text, color = "draw: still going at the turn limit", dim
        elif why == "assassin":
            loser = "blue" if winner == "red" else "red"
            text, color = f"{winner} won: {loser} touched the assassin", TEAM_COLOR[winner]
        else:
            text, color = f"{winner} won: all its words found", TEAM_COLOR[winner]
        labels.append((text, color, n))
    lw = max(len(x[0]) for x in labels)
    for text, color, n in labels:
        con.print(Text(f"    {text:<{lw}}  ", style=color) +
                  Text(_hbar(n / res.games, 24), style=color) +
                  Text(f" {n / res.games:>4.0%}", style="bold"), no_wrap=True)

    # game length
    if res.lengths:
        head("Game length")
        counts = {}
        for n in res.lengths:
            counts[n] = counts.get(n, 0) + 1
        lo, hi = min(counts), max(counts)
        peak = max(counts.values())
        span = list(range(lo, hi + 1))
        for level in range(4, 0, -1):
            line = Text("    ")
            for n in span:
                f = counts.get(n, 0) / peak * 4 - (level - 1)
                line.append(("██" if f >= 1 else (" ▁▂▃▄▅▆▇"[int(f * 8)] * 2) if f > 0 else "  ")
                            + " ", style="#7fa6ec")
            con.print(line, no_wrap=True)
        con.print(Text("    " + "".join(f"{n:<3}" for n in span), style=soft), no_wrap=True)
        note("Turns per game (both teams). A team that can link its words clears the board in "
             "fewer turns.")

    # one game, turn by turn
    if res.sample:
        head("Game 1, turn by turn")
        for e in res.sample:
            con.print(Text(f"    {e.turn + 1:>2} ", style=soft) +
                      Text(f"{e.team.upper():<5}", style=f"bold {TEAM_COLOR[e.team]}") +
                      Text(f"{e.decision.word.upper() + ' ' + str(e.decision.n):<14}",
                           style="bold") +
                      Text("→ ", style=soft) +
                      _pick_text(e.picks, e.passed, e.winner, e.reason))
        note("✓ the operatives found their own word, ✗ they touched a neutral or the other "
             "team's word and the turn ended, ☠ the assassin. Each turn the spymaster gives "
             "the clue and count with the best expected payoff.")
        seen = []
        for e in res.sample:
            if e.team not in seen and e.decision.options:
                seen.append(e.team)
                line = Text(f"    {e.team.upper():<5}", style=f"bold {TEAM_COLOR[e.team]}") + \
                    Text("opening, best clue per count: ", style=dim)
                for i, (n, word, score) in enumerate(e.decision.options):
                    chosen = n == e.decision.n
                    line.append(("  " if i else "") + f"{word.upper()} {n}",
                                style="bold yellow" if chosen else "bold")
                    line.append(f" {score:+.2f}", style=soft)
                con.print(line)
        note("Aiming at more words is worth more if it lands, but the operatives are more "
             "likely to stray. The spymaster weighs each count and takes the best score.")
    con.print()
    note("The simulated operatives read the board through the same word vectors as the "
         "spymaster, so they guess better than people and the absolute numbers run high. "
         "The gap between the teams is the useful part.")


# ---- pager

PAGER_KEYS = {
    "\x1b[A": -1, "k": -1, "\x1bOA": -1,
    "\x1b[B": 1, "j": 1, "\r": 1, "\n": 1, "\x1bOB": 1,
    "\x1b[5~": "-page", "b": "-page", "\x1b[6~": "page", " ": "page", "f": "page",
    "\x1b[H": "home", "\x1b[1~": "home", "g": "home", "\x1bOH": "home",
    "\x1b[F": "end", "\x1b[4~": "end", "G": "end", "\x1bOF": "end",
    "q": "quit", "Q": "quit", "\x1b": "quit", "\x03": "quit", "\x04": "quit",
}


def pager_tokens(data):
    """Split raw keyboard input into keys and mouse events."""
    import re
    return re.findall(r"\x1b\[<\d+;\d+;\d+[mM]|\x1b\[[0-9;]*[~A-Za-z]|\x1bO[A-Za-z]|.",
                      data, re.S)


def pager_move(token, top, view, total):
    """Where the page starts after one key or mouse event, or None to close."""
    last = max(0, total - view)
    if token.startswith("\x1b[<"):
        button = int(token[3:].split(";")[0])
        step = -3 if button == 64 else 3 if button == 65 else 0
        return max(0, min(last, top + step))
    act = PAGER_KEYS.get(token, 0)
    if act == "quit":
        return None
    if act == "page":
        return min(last, top + view - 1)
    if act == "-page":
        return max(0, top - view + 1)
    if act == "home":
        return 0
    if act == "end":
        return last
    return max(0, min(last, top + act))


def _page(lines, title, pane, out):
    import termios
    import tty
    rows = shutil.get_terminal_size((80, 24)).lines
    first = PANE_HEIGHT + 1
    keep = rows - PANE_HEIGHT - 4          # room left above the input box
    if len(lines) <= keep:
        out.write("\n".join(lines) + "\n")
        out.flush()
        return
    view = rows - PANE_HEIGHT - 1          # the last row is the pager's status line
    total, top = len(lines), 0

    def write(text):
        with pane.lock:
            out.write(text)
            out.flush()

    def draw():
        chunk = []
        for i in range(view):
            j = top + i
            chunk.append(f"\033[{first + i};1H\033[2K" + (lines[j] if j < total else ""))
        end = min(total, top + view)
        pct = 100 if end >= total else int(100 * end / total)
        status = (f"  {title} · lines {top + 1}-{end} of {total} ({pct}%) · "
                  "↑↓ or wheel to scroll · space/b page · q to close")
        chunk.append(f"\033[{rows};1H\033[2K\033[7m{status}\033[0m")
        write("".join(chunk))

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    write("\033[?25l\033[?1000h\033[?1006h")     # hide cursor, report the mouse wheel
    try:
        tty.setcbreak(fd)
        draw()
        while True:
            data = os.read(fd, 64).decode("utf-8", "replace")
            if not data:
                break
            moved, done = top, False
            for tok in pager_tokens(data):
                nxt = pager_move(tok, moved, view, total)
                if nxt is None:
                    done = True
                    break
                moved = nxt
            if done:
                break
            if moved != top:
                top = moved
                draw()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        # leave the page that was showing, trimmed to fit above the input box
        shown = lines[top:top + keep]
        write("\033[?1006l\033[?1000l\033[?25h"
              f"\033[{first};1H\033[J" + "\n".join(shown) + "\n")


# ---- the pinned top panel


def _dissolve(lines, gone, cols):
    """The panel's lines with the characters at the (row, col) cells in `gone`
    blanked, keeping the band's background so the shading stays whole."""
    from rich.text import Text
    out = []
    for r, line in enumerate(lines):
        drop = {c for (rr, c) in gone if rr == r}
        if not drop:
            out.append(line)
            continue
        t = Text(style=line.style)
        plain = line.plain
        last = r == len(lines) - 1          # the half-block edge has no band under it
        for c in range(min(cols, len(plain))):
            if c in drop:
                t.append(" ", style="" if last else f"on {BAND}")
            else:
                t.append_text(line[c:c + 1])
        out.append(t)
    return out


PANE_HEIGHT = 10              # pad (1) + logo/info (3) + board map and leaderboard (5) + edge (1)
BAND = "#1b1e25"              # the panel's background, a shade darker than most terminals
BAND_RGB = (0x1b, 0x1e, 0x25)
TITLE_COLORS = ["#ff5a4e", "#ff7a52", "#f0a35e", "#d9c9a3", "#a8b9d8", "#7fa6ec",
                "#5b93f2", "#4e86ff", "#4e7dff"]  # red sweeping to blue across the title
PANE_MIN_COLS, PANE_MIN_ROWS = 84, 24
LEADER_COLS = 118             # show the leaderboard beside the map from this width


class Pane:
    """A panel pinned to the top of the terminal: the board as the model sees it,
    what the model is doing, and the best clues. Everything else scrolls under it
    (a terminal scroll region), so the panel is always in view."""

    def __init__(self, ui):
        self.ui = ui
        self.out = ui.c.file
        self.info = {}
        self.board = None
        self.team = "red"
        self.board_name = ""
        self.view = None          # the latest ThinkingView (live or finished)
        self.extra = []           # more header items, e.g. a win-percentage estimate
        self.size = None
        self.active = False
        import threading
        self.lock = threading.Lock()
        self.logo = [list(r) for r in LOGO]   # current tile colors
        self.logo_glyph = [["▆▆"] * len(r) for r in LOGO]
        self._anim = None
        self.closing = False

    @staticmethod
    def fits():
        cols, rows = shutil.get_terminal_size((80, 24))
        return cols >= PANE_MIN_COLS and rows >= PANE_MIN_ROWS

    # ---- terminal plumbing
    def start(self):
        self.size = shutil.get_terminal_size((80, 24))
        rows = self.size.lines
        self.out.write("\033[2J\033[H")                         # clear
        self.out.write(f"\033[{PANE_HEIGHT + 1};{rows}r")       # scroll region below
        self.out.write(f"\033[{PANE_HEIGHT + 1};1H")            # cursor into it
        self.out.flush()
        self.active = True
        self.draw()
        if self.ui.animate:
            import threading
            self._anim = threading.Thread(target=self._animate, daemon=True)
            self._anim.start()

    def stop(self):
        if not self.active:
            return
        with self.lock:
            self.active = False
        rows = shutil.get_terminal_size((80, 24)).lines
        self.out.write(f"\033[r\033[{rows};1H\n")               # whole screen scrolls again
        self.out.flush()
        self.active = False

    def check_resize(self):
        if self.active and shutil.get_terminal_size((80, 24)) != self.size:
            if not self.fits():
                self.stop()
                return
            self.size = shutil.get_terminal_size((80, 24))
            self.out.write("\0337")
            self.out.write(f"\033[{PANE_HEIGHT + 1};{self.size.lines}r")
            self.out.write("\0338")
            self.draw()

    def clear_below(self):
        self.out.write(f"\033[{PANE_HEIGHT + 1};1H\033[J")
        self.out.flush()
        self.draw()

    def draw(self, lines=None):
        """Draw the panel, or the given Text lines in its place."""
        if not self.active:
            return
        from rich.console import Console
        cols = self.size.columns
        buf = io.StringIO()
        con = Console(file=buf, width=cols, force_terminal=True,
                      color_system=self.ui.c.color_system or "256", highlight=False)
        lines = self.lines(cols) if lines is None else lines
        for line in lines:
            line.truncate(cols)
            con.print(line, end="\n", soft_wrap=False, overflow="crop", no_wrap=True)
        rendered = buf.getvalue().split("\n")[:PANE_HEIGHT]
        chunk = ["\0337"]  # save the cursor (it is in the scroll region)
        for i in range(PANE_HEIGHT):
            text = rendered[i] if i < len(rendered) else ""
            chunk.append(f"\033[{i + 1};1H\033[2K{text}")
        chunk.append("\0338")  # and put it back
        with self.lock:
            if self.active:
                self.out.write("".join(chunk))
                self.out.flush()

    # ---- content
    def lines(self, cols):
        from rich.text import Text
        dim, soft = "#8a8a8a", "#6a6a6a"
        logo = []
        for r, row in enumerate(self.logo):
            t = Text(" ")
            for c, letter in enumerate(row):
                t.append(self.logo_glyph[r][c], style=LOGO_COLOR[letter])
                t.append(" " if c < len(row) - 1 else "")
            logo.append(t + Text("    "))
        v, b = self.view, self.board

        # line 1: the title, then what is loaded
        l1 = Text()
        for i, ch in enumerate("CODENAMES"):
            l1.append(ch, style=f"bold {TITLE_COLORS[i]}")
            if i < 8:
                l1.append(" ")
        l1 += Text(f"  v{self.info.get('version', '')}", style=soft)
        if b is not None:
            l1 += Text("  ·  ", style=soft) + Text(self.board_name or "board", style="#bdbdbd")
            l1 += Text("  ·  ", style=soft) + Text(f"{self.team} spymaster",
                                                    style=f"bold {TEAM_COLOR[self.team]}")
            for letter, name in (("r", "RED"), ("b", "BLUE")):
                l1 += Text("  ") + Text(f" {name} {b.remaining(letter)} ", style=STYLE[letter])
        for item in self.extra:
            l1 += Text("  ·  ", style=soft) + (item if isinstance(item, Text) else Text(str(item)))
        credit = self.info.get("credit", "")
        room = cols - logo[0].cell_len - l1.cell_len - 2
        credit_on_edge = False
        if credit and room >= len(credit) + 4:
            l1 += Text(" " * (room - len(credit))) + Text(credit, style=soft)
        elif credit:
            credit_on_edge = True  # no room up top: it goes on the panel's bottom edge

        win = v is not None and getattr(v, "kind", "") == "win"

        # line 2: what the model is doing
        if v is not None and v.stage != "done":
            l2 = v.status_line(width=24)
        elif v is not None:
            l2 = Text("✓ ", style="green") + v.summary_text()
        else:
            l2 = Text(self.info.get("status", ""), style=dim)

        # line 3: the clue in focus
        if win:
            l3 = v.focus_line()
        elif v is not None and v.stage == "rerank" and v.review is not None:
            l3 = v.review_line()
        elif v is not None and v.step is not None and v.step.clue is not None:
            c = v.step.clue if v.stage != "done" else (v.top[0] if v.top else v.step.clue)
            lead = "testing " if v.stage != "done" else "best "
            l3 = Text(lead, style=dim) + Text(f"{c.word.upper()} {c.n}", style="bold") + \
                Text("  → ", style=soft) + Text(", ".join(w.upper() for w in c.targets),
                                                 style="bold yellow")
            if c.nearest_danger and c.nearest_danger != "-":
                l3 += Text("   ⚠ ", style="bold #ff8c42") + Text(c.nearest_danger.upper(),
                                                                 style="#ff8c42")
        else:
            l3 = Text(self.info.get("where", ""), style=dim)

        out = [Text(""), logo[0] + l1, logo[1] + l2, logo[2] + l3]

        # lines 4-8: the board as the model sees it, and the leaderboard
        if b is not None and win:
            grid = v.map_rows(b)
        else:
            grid = self.map_rows() if b is not None else self.tip_rows()
        board_rows = [Text(" ")] * 5
        if win and cols >= LEADER_COLS:
            board_rows = v.side_rows(max(24, min(44, cols - 86)))
        elif v is not None and not win and v.stage == "rerank" and v.reviews \
                and cols >= LEADER_COLS:
            board_rows = self.review_rows(v)
        elif v is not None and not win and v.top and cols >= LEADER_COLS:
            board_rows = self.leader_rows(v)
        for r in range(5):
            out.append(Text(" ") + grid[r] + Text("   ") + board_rows[r])
        # every line sits on the panel's shaded band; a half-block edge closes it off
        banded = []
        for line in out:
            t = Text(style=f"on {BAND}")
            t.append_text(line)
            if len(t) < cols:
                t.append(" " * (cols - len(t)))
            banded.append(t)
        if credit_on_edge and cols >= len(credit) + 12:
            tail = 3
            edge = Text("▀" * (cols - len(credit) - 2 - tail), style=BAND)
            edge += Text(" " + credit + " ", style=soft) + Text("▀" * tail, style=BAND)
            banded.append(edge)
        else:
            banded.append(Text("▀" * cols, style=BAND))
        return banded

    # ---- the logo's tiles flip now and then, and faster while the model thinks
    def farewell(self):
        """Quit animation: the logo's cards flip face down while everything
        else in the panel dissolves, then the panel rolls up off the screen."""
        import random as _r
        self.closing = True
        if getattr(self, "_anim", None) is not None:
            self._anim.join(timeout=1.0)
        if not self.active:
            return
        cols = self.size.columns
        n_rows, n_cols = len(self.logo), len(self.logo[0])
        tiles = n_rows * n_cols
        flips = ("▄▄", "▂▂", "▁▁", "  ")
        logo_w = 1 + n_cols * 3 - 1          # where the text beside the logo starts
        cells = [(r, c) for r in range(PANE_HEIGHT) for c in range(cols)
                 if not (1 <= r <= n_rows and c < logo_w)]
        _r.shuffle(cells)
        frames = 22
        gone = set()
        for f in range(1, frames + 1):
            # the logo: tiles flip face down one after another, last to first
            for k in range(tiles):
                stage = f - (tiles - 1 - k) * frames // (tiles + 4)
                if stage >= 1:
                    r, c = divmod(k, n_cols)
                    i = min(len(flips) - 1, (stage - 1) // 2)
                    if i >= 1:
                        self.logo[r][c] = "x"
                    self.logo_glyph[r][c] = flips[i]
            # everything else: a growing share of characters drops out
            gone.update(cells[len(gone):len(cells) * f // frames])
            self.draw(_dissolve(self.lines(cols), gone, cols))
            if not self.active:
                return
            time.sleep(0.022)
        # the empty band rolls up, bottom line first
        for i in range(PANE_HEIGHT, 0, -1):
            with self.lock:
                if not self.active:
                    return
                self.out.write(f"\0337\033[{i};1H\033[0m\033[2K\0338")
                self.out.flush()
            time.sleep(0.018)

    def _animate(self):
        import random as _r
        n_rows, n_cols = len(self.logo), len(self.logo[0])
        flip = ["▆▆", "▄▄", "▂▂", "▁▁", "▂▂", "▄▄", "▆▆"]
        # opening: tiles appear one by one
        for r in range(n_rows):
            for c in range(n_cols):
                self.logo_glyph[r][c] = "  "
        for k in range(n_rows * n_cols):
            self.logo_glyph[k // n_cols][k % n_cols] = "▆▆"
            if not self._draw_logo():
                return
            time.sleep(0.04)
        wait = 0.0
        while self.active and not self.closing:
            busy = self.view is not None and self.view.stage != "done"
            time.sleep(0.06)
            wait -= 0.06
            if wait > 0:
                continue
            wait = _r.uniform(0.15, 0.4) if busy else _r.uniform(1.5, 3.5)
            r, c = _r.randrange(n_rows), _r.randrange(n_cols)
            new = _r.choice([x for x in "rbix" if x != self.logo[r][c]])
            for i, g in enumerate(flip):
                if self.closing:
                    return
                if i == 3:
                    self.logo[r][c] = new  # turn the card over at its thinnest
                self.logo_glyph[r][c] = g
                if not self._draw_logo():
                    return
                time.sleep(0.035)

    def _draw_logo(self):
        """Redraw only the logo's tiles, as one write, so it can run beside typing
        (the cursor is saved and restored around it)."""
        bg = "\033[48;2;%d;%d;%dm" % BAND_RGB
        chunk = ["\0337"]
        for r, row in enumerate(self.logo):
            parts = [f"\033[{r + 2};2H{bg}"]
            for c, letter in enumerate(row):
                h = LOGO_COLOR[letter].lstrip("#")
                rgb = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
                parts.append("\033[38;2;%d;%d;%dm%s" % (rgb + (self.logo_glyph[r][c],)))
                if c < len(row) - 1:
                    parts.append(" ")
            parts.append("\033[0m")
            chunk.append("".join(parts))
        chunk.append("\0338")
        with self.lock:
            if not self.active:
                return False
            try:
                # one write() call: Python keeps it whole next to other threads' writes
                self.out.write("".join(chunk))
                self.out.flush()
            except (OSError, ValueError):
                return False
        return True

    def tip_rows(self):
        from rich.text import Text
        tips = self.info.get("tips", [])
        rows = [Text("")]
        rows += [Text("  ") + t for t in tips]
        return (rows + [Text("")] * 5)[:5]

    def map_rows(self):
        """One line per board row: each word colored by team, with a bar for how
        strongly the clue in focus pulls it."""
        from rich.text import Text
        b, v = self.board, self.view
        sim, targets, danger, full = {}, set(), None, SIM_FULL
        step = v.step if v is not None else None
        if v is not None and v.stage == "rerank" and v.review is not None:
            word, j = v.review
            rel = j.get("relatedness", {})
            sim = {w: x / 10 for w, x in rel.items()}
            targets = {w for w, x in rel.items() if x >= 7}
            full = 1.0
            step = None
        if step is not None and step.similarity is not None:
            clue = step.clue if v.stage != "done" else None
            if v.stage == "done" and v.top:
                clue = v.top[0]
                sim = v.final_similarity or {}
            else:
                sim = dict(zip(step.words, step.similarity))
            if clue is not None:
                targets, danger = set(clue.targets), clue.nearest_danger
            if sim:
                full = max(SIM_FULL, max(sim.values()))
        rows = []
        for r in range(5):
            t = Text()
            for c in range(5):
                k = r * 5 + c
                w, a = b.words[k], b.assignments[k]
                covered = w in b.revealed
                mark, ms = ("◆", "bold yellow") if w in targets else \
                    ("⚠", "bold #ff8c42") if w == danger else (" ", "")
                t.append(mark, style=ms)
                t.append(f"{w.upper()[:9]:<9} ", style=("strike #5a5a5a" if covered
                                                         else f"bold {BAR_COLOR[a]}"))
                if w in sim and not covered:
                    t.append(_bar(sim[w], full, width=4), style=BAR_COLOR[a])
                else:
                    t.append("    ")
                t.append(" " if c < 4 else "")
            rows.append(t)
        return rows

    def leader_rows(self, v):
        from rich.text import Text
        rows = []
        for i, c in enumerate(v.top[:5], 1):
            risk = c.p_assassin
            rs = "green" if risk < 0.01 else "yellow" if risk < 0.03 else "bold red"
            t = Text(f"{i} ", style="#6a6a6a")
            t.append(f"{c.word.upper()[:11]:<11} {c.n} ", style="bold yellow" if i == 1 else "bold")
            t.append(f"{c.score:+.2f} ", style="#d0d0d0")
            t.append(f"{c.p_all:>4.0%} ", style="#9a9a9a")
            t.append(f"{risk:>5.1%}", style=rs)
            m = v.moved(c) if hasattr(v, "moved") else None
            if m is not None:
                t.append(" ")
                t.append_text(m)
            rows.append(t)
        return (rows + [Text("")] * 5)[:5]

    def review_rows(self, v):
        """During the review: the clues answered so far and their top links."""
        from rich.text import Text
        rows = []
        for word, j in v.reviews[-5:]:
            rel = j.get("relatedness", {})
            fair = j.get("legal", True)
            t = Text("✓ " if fair else "✗ ", style="green" if fair else "bold red")
            t.append(f"{word.upper()[:11]:<11} ", style="bold")
            for w in [x for x in sorted(rel, key=rel.get, reverse=True) if rel[x] > 0][:2]:
                t.append(f"{w.upper()[:9]} {rel[w]:.0f} ", style="#bdbdbd")
            rows.append(t)
        return (rows + [Text("")] * 5)[:5]
