"""How the terminal interface draws things.

PlainUI writes simple text. It is used for piped input (so test output stays
stable and easy to diff) and whenever `rich` isn't installed.

RichUI is the interactive look: a compact header, a ruled input box, pick lists,
a colored 5x5 board, a clue table, and a live view while the solver works. Set CODENAMES_PLAIN=1 to use
the plain look in a terminal too, or CODENAMES_NO_ANIM=1 to skip animations.
"""
import contextlib
import os
import shutil
import sys
import time

from .board import SIZE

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
    ("", "--rerank", "have a reviewer (Claude or Kev) check the best vector clues"),
    ("", "--backend claude|kev", "who reviews them"),
    ("", "--kev-url <url>", "where Kev listens (default http://127.0.0.1:8009)"),
    ("", "--rerank-top <int>", "how many clues get reviewed"),
    ("", "--llm-weight <float>", "reviewer vs. vectors weight"),
    ("team", "r|b", "set which team you are spymaster for (default r)"),
    ("reveal", "<word>[, ...]", "mark words as guessed: later guesses ignore them (also: remove)"),
    ("unreveal", "<word>[, ...]", "undo reveal"),
    ("edit", "<pos> [word] [r|b|x|i]", "change one square; <pos> is 1-25 or row,col like 3,2"),
    ("show", "", "print the board"),
    ("save_board", "[path]", "save the board (default boards/board-<time>.txt; .json saves JSON)"),
    ("load_board", "<path>", "load a saved board (.txt or .json)"),
    ("clear", "", "clear the screen, like the shell's clear"),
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

    def select(self, title, options, **kw):
        return None

    def help(self):
        self.say(plain_help())

    def error(self, text):
        self.say(f"error: {text}")

    def warn(self, text):
        self.say(f"warning: {text}")

    def note(self, text):
        self.say(text)

    def board(self, board, team=None):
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
        pass

    @contextlib.contextmanager
    def loading(self, label):
        self.say(label + "...")
        yield

    @contextlib.contextmanager
    def solving(self, settings, board=None, team=None, watch=False):
        yield None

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
        lines = [
            Text("Codenames", style="bold #f2f2f2") + Text(f" v{info.get('version', '')}",
                                                          style="#8a8a8a"),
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

    # ---- help
    def help(self):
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

    # ---- board
    def board(self, board, team=None):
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
        if not clues:
            self.warn("no clue found")
            return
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
        from rich.live import Live
        view = ThinkingView(settings, board, team, self.c)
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

    def goodbye(self):
        self.c.print("[dim]Good luck, spymaster.[/dim]")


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
        self._last = 0.0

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
        elif stage == "rerank" and step is not None:
            self.backend = step.backend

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
            "rerank": f"{'Claude' if self.backend == 'claude' else 'Kev'} is reviewing "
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
        t = Text("✓ ", style="green")
        bits = []
        if self.candidates:
            bits.append(f"screened {self.candidates:,} clues")
        if self.scored:
            bits.append(f"simulated {self.scored} × {self.s.simulations:,} games")
        if self.backend:
            bits.append(f"reviewed by {'Claude' if self.backend == 'claude' else 'Kev'}")
        t.append(" · ".join(bits) or "done", style="#9a9a9a")
        t.append(f"  {time.time() - self.start:.1f}s", style="#6a6a6a")
        return t
