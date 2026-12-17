"""Build the independent guesser's word vectors for scripts/crossplay.py.

The solver picks clues with GloVe + ConceptNet Numberbatch.  Scoring those
clues with the same vectors is circular: the solver is graded by its own
mind.  crossplay.py instead has the clues guessed by a model the solver never
sees, word2vec trained on Google News (Mikolov et al. 2013), which learned
from a different corpus with a different method.

This keeps only the words crossplay needs (every allowed clue word and every
board word in wordlists/codenames_base.txt, including phrases like ice_cream)
and writes data/w2v.npz, about 30 MB.  The download is about 1.7 GB, once.

Usage:  python scripts/build_guesser_vectors.py [--w2v path/to/word2vec-google-news-300.gz]
"""
import argparse
import gzip
import os
import urllib.request

import numpy as np

URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
       "word2vec-google-news-300/word2vec-google-news-300.gz")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "word2vec-google-news-300.gz")
OUT = os.path.join(ROOT, "data", "w2v.npz")


def wanted_words():
    want = set()
    for name in ("clue_words.txt", "codenames_base.txt"):
        with open(os.path.join(ROOT, "wordlists", name), encoding="utf8") as f:
            for line in f:
                w = line.split("#", 1)[0].strip().lower()
                if w:
                    want.add(w.replace(" ", "_"))
                    want.update(w.split())
    return want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w2v", help="local path to word2vec-google-news-300.gz")
    a = ap.parse_args()
    path = a.w2v or RAW
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading {URL} (1.7 GB)")
        urllib.request.urlretrieve(URL, path)

    want = wanted_words()
    found = {}   # lowercase word -> (is_exact_case, vector)
    with gzip.open(path, "rb") as f:
        count, dim = map(int, f.readline().split())
        width = 4 * dim
        for i in range(count):
            chars = []
            while True:
                c = f.read(1)
                if c == b" ":
                    break
                if c != b"\n":
                    chars.append(c)
            raw = f.read(width)
            try:
                word = b"".join(chars).decode("utf8")
            except UnicodeDecodeError:
                continue
            low = word.lower()
            if low not in want:
                continue
            exact = word == low
            if low in found and (found[low][0] or not exact):
                continue  # keep the lowercase entry, else the first (most frequent) casing
            found[low] = (exact, np.frombuffer(raw, dtype="<f4").copy())
            if (i + 1) % 500_000 == 0:
                print(f"  {i + 1:,} read, {len(found):,} kept")
    words = sorted(found)
    vecs = np.vstack([found[w][1] for w in words])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True).clip(1e-9)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, words=np.array(words), vecs=vecs.astype(np.float16))
    print(f"kept {len(words):,} of {len(want):,} wanted words; wrote {OUT}")


if __name__ == "__main__":
    main()
