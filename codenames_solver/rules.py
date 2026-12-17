"""Clue legality checks based on the standard Codenames clue rules.

A clue must be one word, must not be a word on the board, and must not be
part of a board word or a form of one (e.g. "fishing" when FISH is showing,
or "fire" when FIREWORK is showing). Rhymes, made-up compounds and obscure
words are handled by only drawing clues from a frequency-limited vocabulary
of real words (see solver.py), so the guesser will know them.

Sound-alikes are blocked too: a clue that is pronounced exactly like a board
word (BEECH while BEACH is showing, KNIGHT with NIGHT) is heard as that board
word, so it misleads the guessers whatever it means.  Pronunciations come from
the CMU Pronouncing Dictionary (the `cmudict` package); without it the check
is skipped.
"""
from functools import lru_cache

from nltk.stem.porter import PorterStemmer

_stem = lru_cache(maxsize=None)(PorterStemmer().stem)


@lru_cache(maxsize=1)
def _cmu():
    try:
        import cmudict
        return cmudict.dict()
    except Exception:  # package missing or data unreadable: skip the check
        return {}


def _strip_stress(phones):
    return tuple(p.rstrip("012") for p in phones)


@lru_cache(maxsize=None)
def pronunciations(word):
    """Set of pronunciations (stress removed) for a word, empty if unknown."""
    return {_strip_stress(p) for p in _cmu().get(word.lower(), [])}


@lru_cache(maxsize=64)
def _board_sounds(board_words):
    """{pronunciation: board word} for every board word and its parts."""
    out = {}
    for bw in board_words:
        toks = board_tokens(bw)
        for t in toks + ["".join(toks)]:
            for p in pronunciations(t):
                out.setdefault(p, (t, bw))
    return out


def sounds_like(clue, board_words):
    """The board word `clue` is a homophone of, or None."""
    c = clue.lower()
    sounds = _board_sounds(tuple(board_words))
    for p in pronunciations(c):
        hit = sounds.get(p)
        if hit and hit[0] != c:
            return hit[1]
    return None


STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been
before being below between both but by can could did do does doing down during each
even ever few for from further get got had has have having he her here hers herself
him himself his how however i if in into is it its itself just let like made make many
may me might more most much must my myself never no nor not now of off often on once
one only or other our ours ourselves out over own perhaps put rather really said same
say says see seen she should since so some still such take than that the their theirs
them themselves then there these they this those though through thus to too under
until up upon us use used very via was we well were what when where whether which while
who whom whose why will with within without would yet you your yours yourself yourselves
two three four five six seven eight nine ten first second third new old another back
around way going went come came goes told tell says saying made thing things something
anything nothing everything someone anyone everyone percent per mr mrs ms inc ltd co
""".split())


# Irregular plurals the stemmer can't join to their singular (MICE for MOUSE).
IRREGULAR = {"mice": "mouse", "geese": "goose", "men": "man", "women": "woman",
             "feet": "foot", "teeth": "tooth", "children": "child", "people": "person",
             "dice": "die", "oxen": "ox", "lice": "louse", "wolves": "wolf",
             "knives": "knife", "leaves": "leaf", "loaves": "loaf", "wives": "wife",
             "halves": "half", "shelves": "shelf", "thieves": "thief", "calves": "calf",
             "elves": "elf", "cacti": "cactus", "fungi": "fungus", "octopi": "octopus"}


def _base(word):
    return IRREGULAR.get(word, word)


def board_tokens(word):
    """Split a board entry like 'ice cream' or 'ice_cream' into tokens."""
    return [t for t in word.lower().replace("_", " ").replace("-", " ").split() if t]


@lru_cache(maxsize=64)
def _board_forms(board_words):
    """For each board word: its letters joined, and (token, stem) per token."""
    return [("".join(board_tokens(bw)), [(t, _stem(_base(t))) for t in board_tokens(bw)])
            for bw in board_words]


def is_legal(clue, board_words, homophones=True):
    """True if `clue` may be given while `board_words` are visible.  With
    homophones=False, clues that only sound like a board word are allowed."""
    c = clue.lower()
    if not c.isalpha() or len(c) < 3 or c in STOPWORDS:
        return False
    cs = _stem(_base(c))
    board_words = tuple(board_words)
    for joined, toks in _board_forms(board_words):
        if c in joined or joined in c:
            return False
        for t, ts in toks:
            if len(t) >= 3 and (t in c or c in t):
                return False
            if ts == cs:
                return False
    if homophones and sounds_like(c, board_words):
        return False
    return True
