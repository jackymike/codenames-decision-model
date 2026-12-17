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
    ("guess", "<num> [options]", "suggest clues aimed at <num> of your words"),
    ("", "--team r|b", "spymaster's team (default: current team)"),
    ("", "--risk <float>", "assassin penalty, higher is safer"),
    ("", "--exclude word,word", "never suggest these clue words"),
    ("", "--top <int>", "how many clues to list (default 10)"),
    ("", "--watch", "slow the live view down (about 8s) so you can follow the search"),
    ("", "--rerank", "have a reviewer (Claude, Kev or Ollama) check the best vector clues"),
    ("", "--backend claude|kev|ollama", "who reviews them (default CODENAMES_BACKEND, else claude)"),
    ("", "--kev-url <url>", "where Kev listens (default http://127.0.0.1:8009)"),
    ("", "--ollama-model <name>", "which Ollama model reviews (default qwen3:latest)"),
    ("", "--ollama-url <url>", "where Ollama listens (default http://localhost:11434)"),
    ("", "--rerank-top <int>", "how many clues get reviewed"),
    ("", "--llm-weight <float>", "reviewer vs. vectors weight"),
    ("win", "[options]", "each team's chance of winning, from simulated games on this board"),
    ("", "--games <int>", "how many games to simulate (default 300)"),
    ("", "--first r|b", "who goes first (default: the team with more words)"),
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
        self.say(f"{team} spymaster, aiming at {n}:")
        for i, c in enumerate(clues, 1):
            self.say(f"{i:>2}. {c}")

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

    def win_odds(self, result):
        from .winprob import format_result
        self.say(format_result(result))

    def goodbye(self):
        pass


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
                  title=Text(f"{team.upper()} spymaster · aiming at {n}", style=f"bold {tc}"),
                  title_justify="left")
        t.add_column("#", justify="right", style="#8a8a8a")
        t.add_column("clue", no_wrap=True)
        t.add_column("targets")
        t.add_column("EV", justify="right")
        t.add_column(f"all {n}", justify="right")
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
                t.add_row("", "", Text(f"vectors EV {c.vector_ev:+.2f} · {c.note}",
                                       style="italic #8a8a8a"), "", "", "", "")
        self.c.print(t)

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
                self.top.append(step.clue)
                self.top.sort(key=lambda c: -c.score)
                del self.top[8:]
                if step.similarity is not None and step.clue in self.top:
                    self._sims[step.clue.word] = dict(zip(step.words, step.similarity))
                    keep = {c.word for c in self.top}
                    self._sims = {w: d for w, d in self._sims.items() if w in keep}
        elif stage == "rerank" and step is not None:
            self.backend = step.backend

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
            "rerank": f"{backend_label(self.backend, self.s)} is reviewing "
                      f"the top {self.total} clues",
        }
        spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.time() * 12) % 10]
        t = Text(f"{spin} ", style="bold #4ea0ff") + Text(labels.get(self.stage, self.stage),
                                                          style="bold") + Text("  ")
        if self.total and self.stage != "rerank":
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
            bits.append(f"reviewed by {backend_label(self.backend, self.s)}")
        took = (self.end or time.time()) - self.start
        return Text(" · ".join(bits) or "done", style="#9a9a9a") + \
            Text(f"  {took:.1f}s", style="#6a6a6a")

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
            "rerank": f"{backend_label(self.backend, self.s)} is reviewing "
                      f"the top {self.total} clues",
        }
        spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.time() * 12) % 10]
        t = Table.grid(padding=(0, 1))
        t.add_column(no_wrap=True)
        t.add_column(width=30)
        t.add_column(no_wrap=True)
        bar = ProgressBar(total=self.total or None, completed=self.done, width=30,
                          complete_style="#4ea0ff", finished_style="green")
        count = f"{self.done:,}/{self.total:,}" if self.total and self.stage != "rerank" else ""
        t.add_row(Text(f"{spin} THINKING ", style="bold #4ea0ff") +
                  Text(labels.get(self.stage, self.stage), style="bold"),
                  bar, Text(f"{count}  {time.time() - self.start:4.1f}s", style="#8a8a8a"))
        return t

    def _similarity_map(self):
        """The 5x5 board, each word with a bar for how strongly the current clue pulls it."""
        from rich.table import Table
        from rich.text import Text
        from rich.panel import Panel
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
            Text(" on each word (vector similarity)", style="#bdbdbd")
        return Panel(g, title=title, title_align="left", border_style="#3a3a3a",
                     subtitle=Text("◆ targets  ⚠ biggest danger  bar = similarity, colored by "
                                   "the word's team",
                                   style="#6a6a6a"), subtitle_align="left")

    def _leaderboard(self):
        from rich.table import Table
        from rich.text import Text
        from rich.panel import Panel
        from rich import box
        t = Table(box=box.SIMPLE, pad_edge=False, show_edge=False, header_style="#8a8a8a")
        if self.top:
            t.add_column("#", justify="right", style="#6a6a6a")
            t.add_column("clue", no_wrap=True)
            t.add_column("score", justify="right")
            t.add_column(f"all {self.top[0].n}", justify="right")
            t.add_column("assassin", justify="right")
            for i, c in enumerate(self.top, 1):
                risk = c.p_assassin
                rs = "green" if risk < 0.01 else "yellow" if risk < 0.03 else "bold red"
                t.add_row(str(i), Text(f"{c.word.upper()} {c.n}", style="bold" if i > 1 else
                                       "bold yellow"),
                          f"{c.score:+.2f}", f"{c.p_all:.0%}", Text(f"{risk:.1%}", style=rs))
            title = "best so far"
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

    def draw(self):
        if not self.active:
            return
        from rich.console import Console
        cols = self.size.columns
        buf = io.StringIO()
        con = Console(file=buf, width=cols, force_terminal=True,
                      color_system=self.ui.c.color_system or "256", highlight=False)
        for line in self.lines(cols):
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

        # line 2: what the model is doing
        if v is not None and v.stage != "done":
            l2 = v.status_line(width=24)
        elif v is not None:
            l2 = Text("✓ ", style="green") + v.summary_text()
        else:
            l2 = Text(self.info.get("status", ""), style=dim)

        # line 3: the clue in focus
        if v is not None and v.step is not None and v.step.clue is not None:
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
        grid = self.map_rows() if b is not None else self.tip_rows()
        board_rows = [Text(" ")] * 5
        if v is not None and v.top and cols >= LEADER_COLS:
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
        """Quit animation: the logo's cards flip face down and vanish, last to first."""
        self.closing = True
        if getattr(self, "_anim", None) is not None:
            self._anim.join(timeout=1.0)
        n_rows, n_cols = len(self.logo), len(self.logo[0])
        for k in reversed(range(n_rows * n_cols)):
            r, c = divmod(k, n_cols)
            for i, g in enumerate(("▄▄", "▂▂", "▁▁", "  ")):
                if i == 1:
                    self.logo[r][c] = "x"  # face down
                self.logo_glyph[r][c] = g
                if not self._draw_logo():
                    return
                time.sleep(0.012)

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
            rows.append(t)
        return (rows + [Text("")] * 5)[:5]
