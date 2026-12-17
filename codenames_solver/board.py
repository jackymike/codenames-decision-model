"""The 5x5 board as the spymaster sees it, plus reading and writing board files.

A board is 25 words in grid order (left to right, top to bottom) and 25
assignment letters in the same order:

    r  red agent        b  blue agent
    i  innocent         x  assassin

Board text format (what new_board reads and save_board writes):

    # comment lines and blank lines are ignored
    word one per line (or several per line, separated by commas)
    ...25 words...
    r                   (one letter per line, or all 25 on one line)
    ...25 letters...
    revealed: word, word     (optional, words already covered)
"""
from dataclasses import dataclass, field
import json

SIZE = 25
LETTERS = {"r": "red", "b": "blue", "i": "innocent", "x": "assassin"}
TEAMS = {"r": "red", "b": "blue", "red": "red", "blue": "blue"}


class BoardError(ValueError):
    pass


def parse_team(s):
    t = TEAMS.get(s.strip().lower())
    if t is None:
        raise BoardError(f"team must be r or b, not {s!r}")
    return t


def split_words(line):
    """Words on one input line: comma separated, or the whole line as one word."""
    parts = line.split(",") if "," in line else [line]
    return [" ".join(p.split()).lower() for p in parts if p.strip()]


def split_letters(line):
    """Assignment letters on one input line; spaces and commas are ignored."""
    letters = [c for c in line.lower() if not c.isspace() and c != ","]
    bad = sorted({c for c in letters if c not in LETTERS})
    if bad:
        raise BoardError(f"unknown assignment {', '.join(map(repr, bad))}: "
                         "use r (red), b (blue), x (assassin) or i (innocent)")
    return letters


@dataclass
class Board:
    words: list
    assignments: list
    revealed: set = field(default_factory=set)

    def __post_init__(self):
        if len(self.words) != SIZE:
            raise BoardError(f"need {SIZE} words, got {len(self.words)}")
        if len(self.assignments) != SIZE:
            raise BoardError(f"need {SIZE} assignments, got {len(self.assignments)}")
        dupes = sorted({w for w in self.words if self.words.count(w) > 1})
        if dupes:
            raise BoardError(f"duplicate words: {', '.join(dupes)}")
        if self.assignments.count("x") != 1:
            raise BoardError(f"need exactly 1 assassin (x), got {self.assignments.count('x')}")

    def warnings(self):
        """Counts that differ from a standard 9/8/7/1 board (allowed, but probably a typo)."""
        c = {k: self.assignments.count(k) for k in LETTERS}
        if sorted((c["r"], c["b"])) == [8, 9] and c["i"] == 7:
            return []
        return [f"unusual counts: {c['r']} red, {c['b']} blue, {c['i']} innocent, "
                f"{c['x']} assassin (standard is 9/8/7/1)"]

    def find(self, word):
        w = " ".join(word.split()).lower()
        if w not in self.words:
            raise BoardError(f"{word!r} is not on the board")
        return w

    def for_team(self, team):
        """The solver's board dict from `team`'s point of view."""
        mine, theirs = ("r", "b") if team == "red" else ("b", "r")
        roles = {mine: "team", theirs: "opponent", "i": "neutral", "x": "assassin"}
        out = {"team": [], "opponent": [], "neutral": [], "assassin": []}
        for w, a in zip(self.words, self.assignments):
            out[roles[a]].append(w)
        out["revealed"] = sorted(self.revealed)
        return out

    def remaining(self, letter):
        return sum(1 for w, a in zip(self.words, self.assignments)
                   if a == letter and w not in self.revealed)

    def render(self):
        width = max(len(w) for w in self.words) + 4
        rows = []
        for r in range(5):
            cells = []
            for c in range(5):
                k = r * 5 + c
                w = self.words[k].upper()
                tag = self.assignments[k]
                cell = f"[{w}]" if self.words[k] in self.revealed else f" {w} "
                cells.append(f"{tag} {cell}".ljust(width + 2))
            rows.append("  ".join(cells).rstrip())
        rows.append(f"left: {self.remaining('r')} red, {self.remaining('b')} blue  "
                     "(r red, b blue, i innocent, x assassin, [covered])")
        return "\n".join(rows)

    # ---- files
    def to_text(self):
        lines = ["# Codenames board: 25 words left to right, top to bottom, then assignments"]
        lines += self.words
        lines += [" ".join(self.assignments[i:i + 5]) for i in range(0, SIZE, 5)]
        if self.revealed:
            lines.append("revealed: " + ", ".join(w for w in self.words if w in self.revealed))
        return "\n".join(lines) + "\n"

    def to_json(self):
        return json.dumps({"words": self.words, "assignments": "".join(self.assignments),
                           "revealed": [w for w in self.words if w in self.revealed]},
                          indent=1) + "\n"


def read_board(lines):
    """Build a Board from an iterator of text lines (board text format).

    Reads exactly as many lines as it needs, so the same iterator can carry
    more commands afterwards. Raises BoardError on bad input or early EOF."""
    words, letters = [], []
    for line in lines:
        if words_needed := SIZE - len(words):
            got = split_words(line)
            if len(got) > words_needed:
                raise BoardError(f"too many words: expected {words_needed} more, got {len(got)}")
            words += got
        else:
            letters += split_letters(line)
            if len(letters) > SIZE:
                raise BoardError(f"too many assignments: got {len(letters)}, expected {SIZE}")
        if len(letters) == SIZE:
            return Board(words, letters)
    if len(words) < SIZE:
        raise BoardError(f"input ended after {len(words)} of {SIZE} words")
    raise BoardError(f"input ended after {len(letters)} of {SIZE} assignments")


def _content_lines(text):
    for raw in text.splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            yield line


def load_board(path):
    with open(path, encoding="utf8") as f:
        text = f.read()
    if path.endswith(".json"):
        return _from_json(json.loads(text))
    lines = list(_content_lines(text))
    it = iter(lines)
    board = read_board(it)
    for line in it:
        key, _, rest = line.partition(":")
        if key.strip().lower() != "revealed":
            raise BoardError(f"unexpected line after the board: {line!r}")
        board.revealed |= {board.find(w) for w in split_words(rest)}
    return board


def _from_json(d):
    if "words" in d:
        b = Board([w.lower() for w in d["words"]], split_letters(d["assignments"]))
    else:
        # the solver's original role-list format; team is red, opponent blue.
        # It has no grid order, so words are laid out in role order.
        words, letters = [], []
        for role, letter in (("team", "r"), ("opponent", "b"), ("neutral", "i"),
                             ("assassin", "x")):
            for w in d.get(role, []):
                words.append(w.lower())
                letters.append(letter)
        b = Board(words, letters)
    b.revealed = {b.find(w) for w in d.get("revealed", [])}
    return b
