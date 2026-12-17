"""Download word vectors and build the compact file the solver loads.

Sources (both free, downloaded once):
  * GloVe 100d, Wikipedia + Gigaword (via the gensim-data GitHub release)
  * ConceptNet Numberbatch 19.08, English

Output: data/vectors.npz containing
  words      : vocabulary (lowercase, single tokens, GloVe frequency order): the
               --vocab most frequent GloVe words plus every word in
               wordlists/clue_words.txt, so rarer clue words still get vectors
  glove      : float16 unit vectors, 100d
  nb         : float16 unit vectors, 300d (zeros where Numberbatch has no entry)
  has_nb     : bool mask
  phrases    : Numberbatch multi-word entries (e.g. "ice_cream") for board words
  phrase_nb  : their float16 unit vectors

Usage:  python scripts/build_vectors.py [--vocab 100000]
"""
import argparse
import gzip
import os
import urllib.request

import numpy as np

GLOVE_URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
             "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz")
NB_URL = ("https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/"
          "numberbatch-en-19.08.txt.gz")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "vectors.npz")
CLUE_WORDS = os.path.join(ROOT, "wordlists", "clue_words.txt")


def fetch(url, name):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


def unit(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=100_000,
                    help="keep the N most frequent GloVe words")
    ap.add_argument("--glove", help="local path to glove-wiki-gigaword-100.gz")
    ap.add_argument("--numberbatch", help="local path to numberbatch-en-19.08.txt.gz")
    a = ap.parse_args()

    gpath = a.glove or fetch(GLOVE_URL, "glove-wiki-gigaword-100.gz")
    npath = a.numberbatch or fetch(NB_URL, "numberbatch-en-19.08.txt.gz")

    extra = set()
    if os.path.exists(CLUE_WORDS):
        with open(CLUE_WORDS, encoding="utf8") as f:
            extra = {l.strip() for l in f if l.strip() and not l.startswith("#")}

    words, gvecs = [], []
    with gzip.open(gpath, "rt", encoding="utf8") as f:
        next(f)  # header
        for line in f:
            w = line.split(" ", 1)[0]
            if not w.isalpha() or not w.isascii():
                continue
            if len(words) < a.vocab or w in extra:
                words.append(w)
                gvecs.append(np.asarray(line.rstrip().split(" ")[1:], dtype=np.float32))
    index = {w: i for i, w in enumerate(words)}
    glove = unit(np.vstack(gvecs))
    print(f"glove: {len(words)} words")

    nb = np.zeros((len(words), 300), dtype=np.float32)
    has_nb = np.zeros(len(words), dtype=bool)
    phrases, pvecs = [], []
    with gzip.open(npath, "rt", encoding="utf8") as f:
        next(f)
        for line in f:
            w, rest = line.split(" ", 1)
            if w in index:
                nb[index[w]] = np.asarray(rest.split(), dtype=np.float32)
                has_nb[index[w]] = True
            elif "_" in w and w.count("_") <= 2 and w.replace("_", "").isalpha():
                phrases.append(w)
                pvecs.append(np.asarray(rest.split(), dtype=np.float32))
    nb = unit(nb)
    print(f"numberbatch: {has_nb.sum()} matched words, {len(phrases)} phrases")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(
        OUT,
        words=np.array(words),
        glove=glove.astype(np.float16),
        nb=nb.astype(np.float16),
        has_nb=has_nb,
        phrases=np.array(phrases),
        phrase_nb=unit(np.vstack(pvecs)).astype(np.float16),
    )
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
