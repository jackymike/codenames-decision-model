"""Clue legality checks based on the standard Codenames clue rules.

A clue must be one word, must not be a word on the board, and must not be
part of a board word or a form of one (e.g. "fishing" when FISH is showing,
or "fire" when FIREWORK is showing). Rhymes, made-up compounds and obscure
words are handled by only drawing clues from a frequency-limited vocabulary
of real words (see solver.py), so the guesser will know them.
"""
from nltk.stem.porter import PorterStemmer

_stem = PorterStemmer().stem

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


def board_tokens(word):
    """Split a board entry like 'ice cream' or 'ice_cream' into tokens."""
    return [t for t in word.lower().replace("_", " ").replace("-", " ").split() if t]


def is_legal(clue, board_words):
    """True if `clue` may be given while `board_words` are visible."""
    c = clue.lower()
    if not c.isalpha() or len(c) < 3 or c in STOPWORDS:
        return False
    cs = _stem(c)
    for bw in board_words:
        joined = "".join(board_tokens(bw))
        if c in joined or joined in c:
            return False
        for t in board_tokens(bw):
            if len(t) >= 3 and (t in c or c in t):
                return False
            if _stem(t) == cs:
                return False
    return True
