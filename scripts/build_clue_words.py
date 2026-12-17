"""Build wordlists/clue_words.txt, the dictionary of words the solver may give as clues.

House rule: a clue may be any real English word except a proper noun (names of
people, places, brands, teams, days, months, nationalities and so on).

A word from the vectors vocabulary makes the list when:

1. It is a common word in a dictionary.  It must be accepted in lowercase by one
   of the SCOWL-based Hunspell dictionaries (US, GB, CA, AU English), or be a
   lowercase lemma in WordNet.  Hunspell only accepts proper nouns capitalized
   ("paris" fails, "Paris" passes), so this alone removes words like PARIS,
   MONDAY, GOOGLE and AMERICAN.  Slang, abbreviations and misspellings that no
   dictionary lists (LOL, DONT, IPHONE) drop out here too.

2. It is not mostly used as a name.  Some words are both: JOHN (a toilet),
   CHINA (porcelain), AMAZON (a strong woman).  The embeddings learned the name,
   so a clue like CHINA would really be a proper noun clue.  For every word that
   has both a lowercase and a capitalized dictionary entry, two signals decide:
     - a classifier on the word's vectors, trained on words that are only ever
       proper (PARIS) versus only ever common (TABLE), gives P(name);
     - in about 6 million words of edited English (NLTK's Brown, Reuters,
       Gutenberg, ABC, State of the Union and inaugural corpora) we count how
       often the word is written lowercase versus capitalized mid-sentence.
   The word is dropped when P(name) >= 0.9 and fewer than 30% of its corpus
   uses are lowercase (or the corpus has under 5 uses).  This keeps TURKEY,
   APPLE, BILL and ROSE, and drops JOHN, CHINA, AMAZON and FRENCH.

3. wordlists/clue_overrides.txt has the last word: "+word" keeps a word the
   rules dropped (MARCH, JACK, KELVIN), "-word" removes one they kept (BOB,
   TRUMP).  Edit that file and rerun to change the list.

Only words with a wordfreq Zipf frequency of at least --min-zipf (default 2.0)
are written; the solver then applies its own, stricter min_zipf at run time.

Needs data/vectors.npz built from the full GloVe vocabulary
(`python scripts/build_vectors.py --vocab 400000`; the name classifier is trained
on that vocabulary, so a smaller one shifts a few borderline words), and for building
only, `pip install spylls nltk wordfreq`.  Hunspell files are downloaded from
github.com/wooorm/dictionaries (SCOWL, MIT/BSD-style license) into data/raw/.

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

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from codenames_solver.rules import STOPWORDS  # noqa: E402
from codenames_solver.solver import Vectors  # noqa: E402

HUNSPELL_URL = "https://raw.githubusercontent.com/wooorm/dictionaries/main/dictionaries/{lang}/index.{ext}"
HUNSPELL_LANGS = ("en", "en-GB", "en-CA", "en-AU")
CACHE = os.path.join(ROOT, "data", "raw", "hunspell")
OUT = os.path.join(ROOT, "wordlists", "clue_words.txt")
OVERRIDES = os.path.join(ROOT, "wordlists", "clue_overrides.txt")
NLTK_PACKAGES = ("wordnet", "brown", "reuters", "gutenberg", "abc", "state_union", "inaugural")
CORPORA = ("brown", "reuters", "gutenberg", "abc", "state_union", "inaugural")

NAME_P = 0.9          # classifier P(name) at or above which an ambiguous word may be dropped
LOWER_SHARE = 0.3     # ...if fewer than this share of its corpus uses are lowercase
MIN_EVIDENCE = 5      # corpus uses needed to trust the lowercase share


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
        caps = set()
        with open(base + ".dic", encoding="utf8") as f:
            next(f)  # entry count
            for line in f:
                stem = line.split("/")[0].strip()
                if stem[:1].isupper() and not stem.isupper():
                    caps.add(stem.lower())
        out.append((Dictionary.from_files(base), caps))
    return out


def ensure_nltk():
    import nltk
    for pkg in NLTK_PACKAGES:
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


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
                        else:
                            upper = True
    return lower, upper


def corpus_case_counts():
    """Lowercase uses and capitalized mid-sentence uses of each word."""
    import nltk.corpus
    low, cap = Counter(), Counter()
    openers = {".", '"', "``", "''", ":", "?", "!", "(", "--"}
    for name in CORPORA:
        for sent in getattr(nltk.corpus, name).sents():
            for j, t in enumerate(sent):
                if not t.isalpha() or (t.isupper() and len(t) > 1):
                    continue  # skip punctuation and ALL-CAPS headlines
                if t.islower():
                    low[t] += 1
                elif j > 0 and t[1:].islower() and sent[j - 1] not in openers:
                    cap[t.lower()] += 1
    return low, cap


def has_capitalized_stem(word, caps):
    forms = {word}
    if word.endswith("'s"):
        forms.add(word[:-2])
    if word.endswith("s"):
        forms.add(word[:-1])
    if word.endswith("es"):
        forms.add(word[:-2])
    return any(f in caps for f in forms)


def fit_name_classifier(X, y, l2=1.0, steps=25):
    """Class-balanced L2 logistic regression by Newton's method (numpy only)."""
    Xb = np.hstack([X, np.ones((len(X), 1), X.dtype)])
    sw = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)
    w = np.zeros(Xb.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (sw * (p - y)) + l2 * w
        H = (Xb * (sw * p * (1 - p))[:, None]).T @ Xb + l2 * np.eye(Xb.shape[1])
        w -= np.linalg.solve(H, g)
    return lambda F: 1 / (1 + np.exp(-(np.hstack([F, np.ones((len(F), 1), F.dtype)]) @ w)))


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
                    help="print the ambiguous words that were dropped and kept")
    a = ap.parse_args()

    from wordfreq import zipf_frequency
    ensure_nltk()
    dicts = hunspell_dicts()
    v = Vectors()
    if len(v.words) < 300_000:
        print(f"warning: data/vectors.npz has only {len(v.words)} words; build it with "
              "`python scripts/build_vectors.py --vocab 400000` first for the reference list")
    keep_over, drop_over = read_overrides(OVERRIDES)

    # 1. dictionary check
    rows = []  # (index, word, zipf, common, ambiguous)
    for i, w in enumerate(v.words):
        if not v.has_nb[i] or len(w) < 3 or not w.isalpha() or w in STOPWORDS:
            continue
        z = zipf_frequency(w, "en")
        if z < min(1.8, a.min_zipf):
            continue
        hun = any(d.lookup(w) for d, _ in dicts)
        wn_low, wn_cap = wordnet_cases(w)
        capital = wn_cap or any(has_capitalized_stem(w, caps) for _, caps in dicts)
        rows.append((i, w, z, hun or wn_low, capital))

    # 2. name-dominance check for words that are both
    feats = lambda ids: np.hstack([v.glove[ids], v.nb[ids]]).astype(np.float64)
    pos = [i for i, w, z, common, capital in rows if not common and capital]
    neg = [i for i, w, z, common, capital in rows if common and not capital]
    clf = fit_name_classifier(feats(pos + neg), np.r_[np.ones(len(pos)), np.zeros(len(neg))])
    amb = [(i, w, z) for i, w, z, common, capital in rows if common and capital]
    p_name = dict(zip((w for _, w, _ in amb), clf(feats([i for i, _, _ in amb]))))
    low, cap = corpus_case_counts()

    words, dropped, kept_amb = [], [], []
    for i, w, z, common, capital in rows:
        if z < a.min_zipf:
            continue
        ok = common
        if common and capital:
            n = low[w] + cap[w]
            share = low[w] / n if n >= MIN_EVIDENCE else None
            name_like = p_name[w] >= NAME_P and (share is None or share < LOWER_SHARE)
            ok = not name_like
            (dropped if name_like else kept_amb).append((w, z, p_name[w], low[w], cap[w]))
        if w in keep_over:
            ok = True
        if w in drop_over:
            ok = False
        if ok:
            words.append(w)

    with open(OUT, "w", encoding="utf8") as f:
        f.write("# Clue words the solver may use: common English words, no proper nouns.\n")
        f.write("# Generated by scripts/build_clue_words.py; edit wordlists/clue_overrides.txt\n")
        f.write("# and rerun rather than editing this file.\n")
        for w in sorted(words):
            f.write(w + "\n")
    print(f"{len(rows)} vectors words checked, {len(words)} clue words written to {OUT}")
    print(f"dropped as mostly names: {len(dropped)}; ambiguous but kept: {len(kept_amb)}; "
          f"overrides: +{len(keep_over)} -{len(drop_over)}")
    if a.report:
        for title, items in (("DROPPED (mostly a name)", dropped), ("KEPT (also a name)", kept_amb)):
            print(f"\n{title}  word  zipf  P(name)  lowercase  capitalized")
            for w, z, p, lo, ca in sorted(items, key=lambda r: -r[1]):
                print(f"  {w:<16}{z:5.2f}  {p:5.2f}  {lo:6d}  {ca:6d}")


if __name__ == "__main__":
    main()
