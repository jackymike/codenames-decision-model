"""Score the solver's clues on the test boards in tests/boards/.

Each board's header lists hand-picked good clues (with their number) and clues
to avoid.  For every board and every n in 1, 2, 3 this asks the solver for its
top 10 clues and measures:

  good   share of (board, n) pairs with a good clue for that n where one of the
         good clues is in the top 10, and the mean reciprocal rank (MRR) of
         the best one (1.0 = top pick, 0.5 = second, 0 = not in the top 10)
  avoid  share of top-3 clues that are on the board's avoid list
  obscure  share of top-3 clues an ordinary player may not know (wordfreq
         Zipf below 3.0, about once per million words)
  stretch  share of top-3 clues (n >= 2) whose weakest target is barely linked:
         similarity below 0.25 in a fixed 50/50 Numberbatch/GloVe blend, so
         tuning nb_weight can't move the yardstick
  soundalike  share of top-10 clues that sound exactly like a board word

score = good + MRR - avoid - obscure - stretch - soundalike (higher is better).

The labels are a few judgments per board, so treat small differences as
noise; the per-board table shows what changed.

Usage:
  python scripts/benchmark.py                       current defaults
  python scripts/benchmark.py --set temperature=0.05 --set stop_sim=0
  python scripts/benchmark.py --grid temperature=0.05,0.08 stop_sim=0,0.25
  python scripts/benchmark.py --baseline            the settings before tuning
  python scripts/benchmark.py --rerank              with Claude's review (20 clues)
  python scripts/benchmark.py --deep                with --deep (120 reviewed + 30 proposed)

--rerank and --deep call Claude (`ant auth login` or ANTHROPIC_API_KEY): about 30
solves of 1 to 9 calls each.  Answers are cached in data/llm_cache.json, so a
rerun, or a sweep of --set llm_weight=..., only pays for clues it has not seen.
"""
import argparse
import glob
import itertools
import os
import re
import sys
from dataclasses import fields, replace

import numpy as np
from wordfreq import zipf_frequency

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from codenames_solver.board import load_board  # noqa: E402
from codenames_solver.rules import _base, _stem, sounds_like  # noqa: E402
from codenames_solver.solver import DEEP, Settings, Solver  # noqa: E402

# Settings as they were before the weight tuning, for comparison.
BASELINE = dict(temperature=0.05, stop_sim=-1.0, vocab_size=40_000, min_zipf=0.0, clue_words="",
                familiarity_weight=0.0)

OBSCURE_ZIPF = 3.0
STRETCH_SIM = 0.25
NS = (1, 2, 3)


def zipf(word):
    return zipf_frequency(word, "en")


def norm(word):
    return _stem(_base(word.lower()))


def read_labels(path):
    text = open(path).read()
    team = re.search(r"^# team: (\w+)", text, re.M).group(1)
    good = []  # (stem, n)
    for m in re.finditer(r"^# good: ([A-Za-z]+) (\d+)", text, re.M):
        good.append((norm(m.group(1)), int(m.group(2))))
    avoid = set()
    for m in re.finditer(r"^# avoid: ([^(\n]*)", text, re.M):
        for w in m.group(1).split("/"):
            w = re.sub(r"\d", "", w).strip()
            if w:
                avoid.add(norm(w))
    return team, good, avoid


CACHE = os.path.join(ROOT, "data", "llm_cache.json")


def cache_llm_calls(path=CACHE):
    """Wrap rerank.judge and rerank.generate so answers are kept on disk and reused."""
    import json
    from codenames_solver import rerank as R

    store = json.load(open(path)) if os.path.exists(path) else {}

    def save():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(store, open(path, "w"))

    real_judge, real_generate = R.judge, R.generate

    def judge(clues, board_words, model, client=None):
        board = "|".join(sorted(board_words))
        keys = {c: f"judge|{model}|{board}|{c}" for c in clues}
        todo = [c for c in clues if keys[c] not in store]
        if todo:
            for c, j in real_judge(todo, board_words, model, client).items():
                if c in keys:
                    store[keys[c]] = j
            save()
        return {c: store[keys[c]] for c in clues if keys[c] in store}

    def generate(ctx, count, model, client=None):
        key = (f"generate|{model}|{count}|{ctx.n}|"
               + "|".join(f"{w}:{r}" for w, r in sorted(zip(ctx.words, map(str, ctx.roles)))))
        if key not in store:
            store[key] = real_generate(ctx, count, model, client)
            save()
        return store[key]

    R.judge, R.generate = judge, generate


def run(solver, settings, boards, verbose=False):
    tot = dict(good=[], mrr=[], avoid=[], obscure=[], stretch=[], soundalike=[])
    rows = []
    for path in boards:
        team, good, avoid = read_labels(path)
        board = load_board(path)
        d = board.for_team(team)
        visible = [w for w in board.words if w not in board.revealed]
        team_words = [w.lower() for w in d["team"] if w not in d["revealed"]]
        for n in NS:
            clues = solver.solve(d, d["revealed"], replace(settings, n=n, top=10))
            words = [c.word for c in clues]
            stems = [norm(w) for w in words]
            want = {g for g, gn in good if gn == n}
            if want:
                rank = next((i + 1 for i, s in enumerate(stems) if s in want), None)
                tot["good"].append(rank is not None)
                tot["mrr"].append(1 / rank if rank else 0.0)
            top3 = clues[:3]
            tot["avoid"] += [norm(c.word) in avoid for c in top3]
            tot["obscure"] += [zipf(c.word) < OBSCURE_ZIPF for c in top3]
            if n >= 2:
                for c in top3:
                    if c.word not in solver.v.index:  # a Claude proposal the vectors lack
                        continue
                    sims = solver.similarity(np.array([solver.v.index[c.word]]), c.targets, 0.5)[0]
                    tot["stretch"].append(float(sims.min()) < STRETCH_SIM)
            tot["soundalike"] += [sounds_like(w, visible) is not None for w in words]
            rows.append((os.path.basename(path)[:-4], n, clues[:3], want, avoid))
    m = {k: float(np.mean(v)) if v else 0.0 for k, v in tot.items()}
    m["score"] = (m["good"] + m["mrr"] - m["avoid"] - m["obscure"] - m["stretch"]
                  - m["soundalike"])
    if verbose:
        for name, n, top3, want, avoid in rows:
            cells = []
            for c in top3:
                tag = ("+" if norm(c.word) in want else "!" if norm(c.word) in avoid
                       else "?" if zipf(c.word) < OBSCURE_ZIPF else "")
                cells.append(f"{tag}{c.word.upper()} ({', '.join(c.targets)})")
            print(f"{name:<20} {n}  " + " | ".join(cells))
        print("(+ good clue, ! avoid-list clue, ? obscure word)\n")
    return m


def fmt(m):
    return (f"score {m['score']:+.3f} | good {m['good']:.0%} MRR {m['mrr']:.2f} | "
            f"avoid {m['avoid']:.0%} | obscure {m['obscure']:.0%} | "
            f"stretch {m['stretch']:.0%} | soundalike {m['soundalike']:.0%}")


def parse_value(name, text):
    kind = {f.name: f.type for f in fields(Settings)}[name]
    kind = {"int": int, "float": float, "bool": bool, "str": str}.get(
        getattr(kind, "__name__", kind), float)
    return kind(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a Settings field")
    ap.add_argument("--grid", nargs="+", default=[], metavar="NAME=V1,V2",
                    help="try every combination of these values")
    ap.add_argument("--baseline", action="store_true", help="use the pre-tuning settings")
    ap.add_argument("--boards", default=os.path.join(ROOT, "tests", "boards", "*.txt"))
    ap.add_argument("--rerank", action="store_true", help="include Claude's review (calls the API)")
    ap.add_argument("--deep", action="store_true", help="use the --deep settings (calls the API)")
    ap.add_argument("-q", "--quiet", action="store_true", help="skip the per-board table")
    a = ap.parse_args()

    base = Settings(**BASELINE) if a.baseline else Settings()
    if a.deep:
        base = replace(base, **DEEP)
    elif a.rerank:
        base = replace(base, rerank=True)
    if base.rerank:
        cache_llm_calls()
    for kv in a.set:
        k, v = kv.split("=", 1)
        base = replace(base, **{k: parse_value(k, v)})
    boards = sorted(glob.glob(a.boards))
    solver = Solver()

    if not a.grid:
        print(fmt(run(solver, base, boards, verbose=not a.quiet)))
        return
    names, values = [], []
    for g in a.grid:
        k, vs = g.split("=", 1)
        names.append(k)
        values.append([parse_value(k, v) for v in vs.split(",")])
    results = []
    for combo in itertools.product(*values):
        s = replace(base, **dict(zip(names, combo)))
        m = run(solver, s, boards)
        label = " ".join(f"{k}={v}" for k, v in zip(names, combo))
        results.append((m["score"], label, m))
        print(f"{label:<50} {fmt(m)}", flush=True)
    print("\nbest:")
    for _, label, m in sorted(results, key=lambda r: -r[0])[:5]:
        print(f"{label:<50} {fmt(m)}")


if __name__ == "__main__":
    main()
