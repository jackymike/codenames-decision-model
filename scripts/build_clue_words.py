"""Build wordlists/clue_words.txt, the dictionary of words the solver may give as clues.

House rule: a clue may be any real English word, and that includes one-word
proper nouns (PARIS, EINSTEIN, NIKE, JUPITER, MONDAY).  Proper nouns that are
only ever part of a longer name (the ANGELES of Los Angeles, the KONG of Hong
Kong) are not one-word clues, so they stay out.

A word from the vectors vocabulary makes the list when:

1. A dictionary lists it.  It must be accepted in lowercase by one of the
   SCOWL-based Hunspell dictionaries (US, GB, CA, AU English), or be a lowercase
   lemma in WordNet: that is a common word (TABLE, TURKEY).  Or it must be
   accepted capitalized by one of those Hunspell dictionaries, be a
   capitalized one-word lemma in WordNet, or be in wordlists/wiki_names.txt
   (one-word Wikipedia titles and surnames, from scripts/build_wiki_names.py):
   that is a one-word proper noun (PARIS, EINSTEIN, YOUTUBE, MERKEL).  Slang, abbreviations, acronyms and misspellings that no
   dictionary lists (LOL, DONT, IPHONE, NASA) drop out here.

2. A proper noun that is not also a common word must stand on its own.  In
   about 6 million words of edited English (NLTK's Brown, Reuters, Gutenberg,
   ABC, State of the Union and inaugural corpora) we look at the capitalized
   words right before and after each capitalized use of it.  When one
   neighbour accounts for at least 75% of its uses (Los ANGELES, HONG Kong,
   Sri LANKA), it is a piece of a multi-word name and is dropped, unless WordNet
   lists it as a name on its own (WHITMAN, GUTENBERG).  Words seen fewer than 10
   times are kept.

3. wordlists/clue_overrides.txt has the last word: "+word" keeps a word the
   rules dropped (NIGEL, HARLEY), "-word" removes one they kept (abbreviations like
   LTD, slurs).  Edit that file and rerun to change the list.

Only words with a wordfreq Zipf frequency of at least --min-zipf (default 2.0)
are written; the solver then applies its own, stricter min_zipf at run time.

Needs data/vectors.npz built from the full GloVe vocabulary
(`python scripts/build_vectors.py --vocab 400000`, so rarer words are checked
too), and for building only, `pip install spylls nltk wordfreq`.  Hunspell files
are downloaded from github.com/wooorm/dictionaries (SCOWL, MIT/BSD-style
license) into data/raw/.

Usage:
  python scripts/build_vectors.py --vocab 400000
  python scripts/build_clue_words.py [--min-zipf 2.0] [--report]
  python scripts/build_vectors.py          # back to the smaller everyday file
"""
import argparse
import os
import sys
import urllib.request
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from codenames_solver.rules import STOPWORDS  # noqa: E402
from codenames_solver.solver import Vectors  # noqa: E402

HUNSPELL_URL = "https://raw.githubusercontent.com/wooorm/dictionaries/main/dictionaries/{lang}/index.{ext}"
HUNSPELL_LANGS = ("en", "en-GB", "en-CA", "en-AU")
CACHE = os.path.join(ROOT, "data", "raw", "hunspell")
OUT = os.path.join(ROOT, "wordlists", "clue_words.txt")
OVERRIDES = os.path.join(ROOT, "wordlists", "clue_overrides.txt")
WIKI_NAMES = os.path.join(ROOT, "wordlists", "wiki_names.txt")
NLTK_PACKAGES = ("corpora/wordnet", "corpora/brown", "corpora/reuters", "corpora/gutenberg",
                 "corpora/abc", "corpora/state_union", "corpora/inaugural",
                 "tokenizers/punkt_tab")  # punkt splits the plain-text corpora into sentences
CORPORA = ("brown", "reuters", "gutenberg", "abc", "state_union", "inaugural")

FRAGMENT_SHARE = 0.75  # one neighbour this share of a proper noun's uses -> part of a longer name
MIN_EVIDENCE = 10      # capitalized corpus uses needed to call a word a fragment


def hunspell_dicts():
    from spylls.hunspell import Dictionary
    out = []
    for lang in HUNSPELL_LANGS:
        base = os.path.join(CACHE, lang, "index")
        for ext in ("dic", "aff"):
            path = f"{base}.{ext}"
            if not os.path.exists(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                url = HUNSPELL_URL.format(lang=lang, ext=ext)
                print(f"downloading {url}")
                urllib.request.urlretrieve(url, path)
        out.append(Dictionary.from_files(base))
    return out


def hunspell_names():
    """Stems the Hunspell files list in title case (Paris, Einstein): names, not
    acronyms, whose plurals Hunspell would also accept capitalized (Pms, Cds).
    Two-letter stems (Pt, Sm: element symbols) don't count."""
    names = set()
    for lang in HUNSPELL_LANGS:
        with open(os.path.join(CACHE, lang, "index.dic"), encoding="utf8") as f:
            next(f)  # entry count
            for line in f:
                stem = line.split("/")[0].strip()
                if stem[:1].isupper() and stem[1:].islower():
                    names.add(stem.lower())
    return names


def is_hunspell_name(word, dicts, names):
    if not any(d.lookup(word.capitalize()) for d in dicts):
        return False
    forms = {word}
    for end in ("'s", "es", "s"):
        if word.endswith(end) and len(word) - len(end) >= 3:  # not Pt+s, Sm+s
            forms.add(word[:-len(end)])
    return bool(forms & names)


def ensure_nltk():
    import nltk
    for pkg in NLTK_PACKAGES:
        try:
            nltk.data.find(pkg)
        except LookupError:
            nltk.download(pkg.split("/")[1], quiet=True)


def wordnet_cases(word):
    """(has a lowercase lemma, has a capitalized lemma) for `word` in WordNet."""
    from nltk.corpus import wordnet as wn
    lower = upper = False
    for pos in "nvar":
        for base in set(wn._morphy(word, pos)) | {word}:
            for syn in wn.synsets(base, pos):
                for lemma in syn.lemma_names():
                    if lemma.lower() == base:
                        if lemma.islower():
                            lower = True
                        elif lemma[1:].islower() and len(base) >= 3:  # not NASA, ddC, Pt
                            upper = True
    return lower, upper


def corpus_neighbours():
    """For each capitalized word: its number of capitalized uses, and the count of
    its most frequent capitalized neighbour (the word right before or after)."""
    import nltk.corpus
    uses, pairs = Counter(), Counter()
    title = lambda t: t.isalpha() and t[:1].isupper() and t[1:].islower()
    for name in CORPORA:
        for sent in getattr(nltk.corpus, name).sents():
            for j, t in enumerate(sent):
                if not title(t):
                    continue
                w = t.lower()
                uses[w] += 1
                if j > 0 and title(sent[j - 1]):
                    pairs[w, "<", sent[j - 1].lower()] += 1
                if j + 1 < len(sent) and title(sent[j + 1]):
                    pairs[w, ">", sent[j + 1].lower()] += 1
    top = Counter()
    for (w, _, _), n in pairs.items():
        top[w] = max(top[w], n)
    return uses, top


def read_overrides(path):
    keep, drop = set(), set()
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip().lower()
                if line[:1] == "+":
                    keep.add(line[1:].strip())
                elif line[:1] == "-":
                    drop.add(line[1:].strip())
    return keep, drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-zipf", type=float, default=2.0,
                    help="leave out words rarer than this (wordfreq Zipf scale)")
    ap.add_argument("--report", action="store_true",
                    help="print the proper nouns that were kept and the name fragments dropped")
    a = ap.parse_args()

    from wordfreq import zipf_frequency
    ensure_nltk()
    dicts = hunspell_dicts()
    names = hunspell_names()
    wiki = set()
    if os.path.exists(WIKI_NAMES):
        with open(WIKI_NAMES, encoding="utf8") as f:
            wiki = {l.strip() for l in f if l.strip() and not l.startswith("#")}
    v = Vectors()
    if len(v.words) < 300_000:
        print(f"warning: data/vectors.npz has only {len(v.words)} words; build it with "
              "`python scripts/build_vectors.py --vocab 400000` first for the reference list")
    keep_over, drop_over = read_overrides(OVERRIDES)
    uses, top = corpus_neighbours()

    words, proper, fragments = [], [], []
    n_checked = 0
    for i, w in enumerate(v.words):
        if not v.has_nb[i] or len(w) < 3 or not w.isalpha() or w in STOPWORDS:
            continue
        z = zipf_frequency(w, "en")
        if z < a.min_zipf:
            continue
        n_checked += 1
        wn_low, wn_cap = wordnet_cases(w)
        common = wn_low or any(d.lookup(w) for d in dicts)
        ok = common
        if not common and (wn_cap or w in wiki or is_hunspell_name(w, dicts, names)):
            share = top[w] / uses[w] if uses[w] >= MIN_EVIDENCE else 0.0
            ok = wn_cap or share < FRAGMENT_SHARE  # WordNet lists it as a name on its own
            (proper if ok else fragments).append((w, z, uses[w], share))
        if w in keep_over:
            ok = True
        if w in drop_over:
            ok = False
        if ok:
            words.append(w)

    with open(OUT, "w", encoding="utf8") as f:
        f.write("# Clue words the solver may use: English words, including one-word proper nouns.\n")
        f.write("# Generated by scripts/build_clue_words.py; edit wordlists/clue_overrides.txt\n")
        f.write("# and rerun rather than editing this file.\n")
        for w in sorted(words):
            f.write(w + "\n")
    print(f"{n_checked} vectors words checked, {len(words)} clue words written to {OUT}")
    print(f"one-word proper nouns kept: {len(proper)}; name fragments dropped: {len(fragments)}; "
          f"overrides: +{len(keep_over)} -{len(drop_over)}")
    if a.report:
        for title, items in (("FRAGMENTS (dropped)", fragments), ("PROPER NOUNS (kept)", proper)):
            print(f"\n{title}  word  zipf  capitalized uses  top neighbour share")
            for w, z, n, sh in sorted(items, key=lambda r: -r[1]):
                print(f"  {w:<16}{z:5.2f}  {n:6d}  {sh:5.2f}")


if __name__ == "__main__":
    main()
