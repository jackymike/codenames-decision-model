"""User options: the `options` menu, saved between runs.

Each Option names a value, how to show and change it, and what it sets.  To
add one, append to OPTIONS and use the value where it applies: most go
straight onto a solver Settings field (`field`); the rest are read by name
(see cli.py).  Values are saved as JSON in ~/.codenames_options.json, or in
the file named by CODENAMES_OPTIONS.
"""
from dataclasses import dataclass, replace
import json
import os

from .solver import Settings


@dataclass(frozen=True)
class Option:
    key: str            # name in the saved file and in `options <key> <value>`
    label: str          # shown in the menu
    kind: str           # "bool", "float" or "int"
    default: object
    help: str
    field: str = ""     # Settings field this sets, if any
    step: float = 1
    lo: float = 0
    hi: float = 0
    fmt: str = "{}"

    def show(self, value):
        if self.kind == "bool":
            return "on" if value else "off"
        return self.fmt.format(value)

    def parse(self, text):
        t = str(text).strip().lower()
        if self.kind == "bool":
            if t in ("on", "yes", "true", "1", "y"):
                return True
            if t in ("off", "no", "false", "0", "n"):
                return False
            raise ValueError(f"{self.key} is on or off")
        try:
            v = float(t) if self.kind == "float" else int(t)
        except ValueError:
            raise ValueError(f"{self.key} needs a number from {self.show(self.lo)} "
                             f"to {self.show(self.hi)}")
        return self.clamp(v)

    def clamp(self, v):
        v = max(self.lo, min(self.hi, v))
        return round(v, 4) if self.kind == "float" else int(v)

    def nudge(self, value, direction):
        """One step up (+1) or down (-1); a switch just flips."""
        if self.kind == "bool":
            return not value
        return self.clamp(value + direction * self.step)


OPTIONS = [
    Option("rare_penalty", "Rare-word penalty", "float", Settings.familiarity_weight,
           "score a clue loses per step of rarity below everyday words; higher = plainer clues",
           field="familiarity_weight", step=0.25, lo=0.0, hi=3.0, fmt="{:.2f}"),
    Option("homophones", "Block sound-alike clues", "bool", Settings.block_homophones,
           "drop clues that sound like a board word (BEECH while BEACH is showing)",
           field="block_homophones"),
    Option("min_commonness", "Rarest clue allowed", "float", Settings.min_zipf,
           "word-frequency floor (Zipf scale): 2 allows uncommon words, 4 only everyday ones",
           field="min_zipf", step=0.5, lo=1.0, hi=5.0, fmt="{:.1f}"),
    Option("risk", "Assassin caution", "float", Settings.assassin_penalty,
           "default for --risk: how much a clue is marked down for the assassin",
           field="assassin_penalty", step=5, lo=1, hi=100, fmt="{:g}"),
    Option("top", "Clues to list", "int", Settings.top,
           "default for --top: how many clues guess shows", field="top", step=1, lo=1, hi=30),
    Option("review", "Review clues by default", "bool", True,
           "run every guess with the LLM review (needs an API key, a Kev server, or Ollama); "
           "off is the same as guess --no-rerank",
           field="rerank"),
    Option("propose", "LLM suggests clues by default", "bool", True,
           "the reviewer's model also suggests its own clues (needs the review on); "
           "off is the same as guess --no-propose",
           field="propose"),
    Option("win_games", "Games per win estimate", "int", 300,
           "default for win --games: more is steadier but slower", step=100, lo=100, hi=5000),
    Option("animations", "Animations", "bool", True,
           "logo, title and quit animations"),
]
BY_KEY = {o.key: o for o in OPTIONS}

# Saved files carry a version.  Before version 2 the LLM review and proposals
# were off by default, and every file saved then stored them as off whether or
# not anyone chose that, so those two values are not read from older files.
VERSION = 2
DEFAULT_ON_IN_V2 = ("review", "propose")


def options_path():
    return os.environ.get("CODENAMES_OPTIONS") or os.path.expanduser("~/.codenames_options.json")


class Options:
    def __init__(self, path=None):
        self.path = path or options_path()
        self.values = {o.key: o.default for o in OPTIONS}
        self.load()

    def __getitem__(self, key):
        return self.values[key]

    def load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                saved = json.load(f)
        except (OSError, ValueError):
            return
        old = saved.get("_version", 1) < VERSION
        for k, v in saved.items():
            if old and k in DEFAULT_ON_IN_V2:
                continue
            o = BY_KEY.get(k)
            if o is None:
                continue
            try:
                self.values[k] = o.parse(v if o.kind != "bool" else ("on" if v else "off"))
            except ValueError:
                pass

    def save(self):
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"_version": VERSION, **self.values}, f, indent=2)
                f.write("\n")
        except OSError:
            pass  # options still apply for this session

    def set(self, key, value):
        o = BY_KEY.get(key)
        if o is None:
            raise KeyError(key)
        self.values[key] = o.parse(value) if isinstance(value, str) else (
            bool(value) if o.kind == "bool" else o.clamp(value))
        self.save()

    def reset(self):
        self.values = {o.key: o.default for o in OPTIONS}
        self.save()

    def apply(self, settings, skip=()):
        """`settings` with every option that maps onto a Settings field applied,
        except those in `skip` (e.g. ones given on the command line)."""
        changes = {o.field: self.values[o.key] for o in OPTIONS
                   if o.field and o.key not in skip}
        return replace(settings, **changes)
