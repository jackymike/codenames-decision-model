"""Grade clue strategies with a guesser the solver has never seen.

The solver's own EV says how well a clue works for a guesser that thinks in
GloVe + Numberbatch, which is the solver itself.  That is why a clue can
score well and still lose a human.  This script plays each clue against an
independent guesser instead, so a strategy only scores if its clues carry
over to a different mind:

  w2v      word2vec trained on Google News (build it once with
           scripts/build_guesser_vectors.py).  Fast and free, so it runs on
           hundreds of boards.  A smoke test: it is still a computer and
           accepts clues people miss (AIRPORT 3, HITTER 3).
  ollama   a local chat model playing operative (default qwen3:latest).
  claude   Claude playing operative (needs ANTHROPIC_API_KEY, see .env.example).

Give several, comma separated (--guesser claude,ollama), to grade against a
panel: each strategy's clues are found once and played against every guesser,
and the mean row is what to compare.  LLM players cope with partners other
than themselves far better than embedding players do (arXiv 2412.11373), so a
panel of LLMs is the closest stand-in for people this script has.

The guesser sees the unrevealed board words and the clue with its number.  As
in that paper, it guesses one word at a time and may pass after any correct
guess: an LLM guesser lists its guesses in order and says how many it would
actually commit to (at least one, as the rules require).  The turn ends at the
first word that is not the team's, at a pass, or after n guesses.

Boards are the 10 labelled boards in tests/boards plus `--random` boards
dealt from wordlists/codenames_base.txt (9 team, 8 opponent, 7 neutral, 1
assassin), the same for every strategy.

  python scripts/crossplay.py                          # all built-in strategies, w2v guesser
  python scripts/crossplay.py --random 300 --ns 2,3
  python scripts/crossplay.py --strategy baseline --strategy robust --guesser ollama --random 30
  python scripts/crossplay.py --strategy hot:temperature=0.2   # any Settings fields
  python scripts/crossplay.py --validate               # does the guesser agree with the hand labels?

Metrics (per clue, averaged):
  hits     team words found before the turn ended (out of n)
  all      the guesser found all n
  first    its first guess was a team word
  wrong    the turn ended on an opponent or assassin word (neutrals are not counted)
  assassin it touched the assassin
  passed   it stopped early without a miss: the clue left it unsure (LLM guessers)
  llm      share of the clues that came from the LLM's own proposals (--strategy propose)

Strategies that call an LLM (rerank, propose) use --backend, the same choice
as the terminal's --backend: claude (default) or ollama.
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from codenames_solver.board import load_board  # noqa: E402
from codenames_solver.rules import board_tokens  # noqa: E402
from codenames_solver.solver import ROLES, Settings, Solver  # noqa: E402

STRATEGIES = {
    "baseline": {},
    "temp0.10": {"temperature": 0.10},
    "temp0.20": {"temperature": 0.20},
    "robust": {"robust": True},
    "rerank": {"rerank": True},               # needs an LLM (--backend)
    "propose": {"propose": True},             # LLM suggests clues too; needs an LLM
}
DEFAULT_STRATEGIES = ["baseline", "temp0.10", "temp0.20", "robust"]
CACHE = os.path.join(ROOT, "data", "crossplay_cache.json")


# ---------------------------------------------------------------- guessers
class W2VGuesser:
    name = "w2v"

    def __init__(self, path=os.path.join(ROOT, "data", "w2v.npz")):
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found. Run `python scripts/build_guesser_vectors.py` first.")
        z = np.load(path)
        self.index = {str(w): i for i, w in enumerate(z["words"])}
        self.vecs = z["vecs"].astype(np.float32)

    def vec(self, word):
        key = "_".join(board_tokens(word))
        if key in self.index:
            return self.vecs[self.index[key]]
        ids = [self.index[t] for t in board_tokens(word) if t in self.index]
        if not ids:
            return None
        v = self.vecs[ids].mean(0)
        return v / (np.linalg.norm(v) or 1)

    def guess(self, clue, n, words):
        c = self.vec(clue)
        if c is None:
            return []
        sims = [float(c @ v) if (v := self.vec(w)) is not None else -1.0 for w in words]
        return [words[i] for i in np.argsort(sims)[::-1][:n]]


OPERATIVE = """You are a field operative in the board game Codenames. Your spymaster gave a
one-word clue and a number. You guess one word at a time; a wrong guess ends
your turn, and after any correct guess you may pass instead of guessing on.

List the board words you would guess, in the order you would guess them, as
many as the number. Then give commit: how many of them you would actually
guess before passing (at least 1). Play like an ordinary player: go with the
links people actually make, and pass rather than guess a word you can't
connect to the clue."""


def _guess_schema(words, n):
    return {"type": "object",
            "properties": {"guesses": {"type": "array", "items": {"type": "string", "enum": words}},
                           "commit": {"type": "integer"}},
            "required": ["guesses", "commit"], "additionalProperties": False}


def committed(answer, n, words):
    """The guesses an LLM answer commits to: board words, no repeats, at most n,
    and `commit` of them (at least one, as the rules require)."""
    out = []
    for g in answer.get("guesses", []):
        g = str(g).strip().lower()
        if g in words and g not in out:
            out.append(g)
    try:
        k = int(answer.get("commit", n))
    except (TypeError, ValueError):
        k = n
    return out[: max(1, min(k, n))]


class LLMGuesser:
    """Asks an LLM operative; answers are cached in data/crossplay_cache.json."""

    def __init__(self, backend, model=None, url=None):
        self.backend = backend
        from codenames_solver.env import llm_model, ollama_model
        self.model = model or (ollama_model() if backend == "ollama" else llm_model())
        self.url = url or os.environ.get("CODENAMES_OLLAMA_URL", "http://localhost:11434")
        self.name = f"{backend}:{self.model}"
        self.cache_path = CACHE
        self.lock = threading.Lock()  # guesses run in parallel (see evaluate)
        self.cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
        if backend == "claude":
            from codenames_solver.env import load_dotenv
            load_dotenv()
            import anthropic
            self.client = anthropic.Anthropic()

    def guess(self, clue, n, words):
        words = sorted(words)  # order-free prompt, so the cache key is stable
        key = f"{self.name}|{clue}|{n}|{','.join(words)}"
        if key not in self.cache or not isinstance(self.cache[key], dict):
            user = (f"Board words: {', '.join(w.upper() for w in words)}\n\n"
                    f"Clue: {clue.upper()} {n}")
            schema = _guess_schema([w.upper() for w in words], n)
            if self.backend == "ollama":
                from codenames_solver.rerank import _post_json
                resp = _post_json(self.url.rstrip("/") + "/api/chat", {
                    "model": self.model, "stream": False, "think": False, "format": schema,
                    "options": {"temperature": 0, "num_ctx": 4096},
                    "messages": [{"role": "system", "content": OPERATIVE},
                                 {"role": "user", "content": user}]}, 300)
                text = resp["message"]["content"]
            else:
                resp = self.client.messages.create(
                    model=self.model, max_tokens=2000, system=OPERATIVE,
                    messages=[{"role": "user", "content": user}],
                    output_config={"effort": "low",
                                   "format": {"type": "json_schema", "schema": schema}})
                text = next(b.text for b in resp.content if b.type == "text")
            with self.lock:
                self._store(key, json.loads(text))
        return committed(self.cache[key], n, words)

    def _store(self, key, answer):
        self.cache[key] = answer
        if self.cache_path:  # merge with what other guessers wrote since we loaded it
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            on_disk = json.load(open(self.cache_path)) if os.path.exists(self.cache_path) else {}
            on_disk.update(self.cache)
            self.cache = on_disk
            json.dump(self.cache, open(self.cache_path, "w"))


def make_guessers(specs):
    return [make_guesser(x.strip()) for x in specs.split(",") if x.strip()]


def make_guesser(spec):
    if spec == "w2v":
        return W2VGuesser()
    backend, _, model = spec.partition(":")
    if backend not in ("ollama", "claude"):
        raise SystemExit(f"unknown guesser {spec!r}: use w2v, ollama[:model] or claude[:model]")
    return LLMGuesser(backend, model or None)


# ---------------------------------------------------------------- boards
def labelled_boards():
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "tests", "boards", "*.txt"))):
        text = open(path).read()
        team = re.search(r"^# team: (\w+)", text, re.M).group(1)
        b = load_board(path)
        out.append((os.path.basename(path)[:-4], b.for_team(team), text))
    return out


def random_boards(k, seed):
    with open(os.path.join(ROOT, "wordlists", "codenames_base.txt")) as f:
        pool = [w.strip().lower() for w in f if w.strip() and not w.startswith("#")]
    rng = random.Random(seed)
    out = []
    for i in range(k):
        w = rng.sample(pool, 25)
        out.append((f"random{i:03d}", {"team": w[:9], "opponent": w[9:17], "neutral": w[17:24],
                                      "assassin": w[24:], "revealed": []}, ""))
    return out


def roles_of(board):
    """The unrevealed board words and their roles (covered words can't be guessed)."""
    covered = {w.lower() for w in board.get("revealed", [])}
    return {w.lower(): r for r in ROLES for w in board.get(r, []) if w.lower() not in covered}


def play(guesser, clue, n, board):
    """Run one turn; returns (hits, ended_on): the role of the word that ended
    it, "pass" if the guesser stopped early without a miss, or None."""
    role = roles_of(board)
    words = list(role)
    hits = 0
    for g in guesser.guess(clue, n, words):
        if role.get(g) != "team":
            return hits, role.get(g, "neutral")
        hits += 1
    return hits, ("pass" if hits < n else None)


# ---------------------------------------------------------------- main
def parse_strategy(spec):
    name, _, rest = spec.partition(":")
    if not rest:
        if name not in STRATEGIES:
            raise SystemExit(f"unknown strategy {name!r}; built in: {', '.join(STRATEGIES)}")
        return name, STRATEGIES[name]
    kinds = {f.name: f.type for f in fields(Settings)}
    over = {}
    for kv in rest.split(","):
        k, v = kv.split("=", 1)
        t = kinds[k] if isinstance(kinds[k], str) else getattr(kinds[k], "__name__", "float")
        over[k] = (v.lower() in ("1", "true", "yes")) if t == "bool" else {"int": int, "str": str}.get(t, float)(v)
    return name, over


WORKERS = 8  # LLM calls in flight at once; the API answers them in parallel


def find_clues(solver, settings, boards, ns):
    """Each board's top clue at each n: [(board name, board, n, Clue)].
    Strategies that call an LLM solve several boards at once."""
    jobs = [(name, board, n) for name, board, _ in boards for n in ns]

    def one(job):
        name, board, n = job
        try:
            c = solver.solve(board, board.get("revealed", []), replace(settings, n=n, top=1))[0]
        except Exception as e:  # a board the vectors can't read
            print(f"  skip {name} n={n}: {e}", file=sys.stderr)
            return None
        return (name, board, n, c)

    uses_llm = settings.rerank or settings.propose
    with ThreadPoolExecutor(max_workers=WORKERS if uses_llm else 1) as ex:
        return [r for r in ex.map(one, jobs) if r is not None]


def evaluate(solver, guesser, found):
    if isinstance(guesser, LLMGuesser):  # fill the cache in parallel; the loop below reads it
        def ask(item):
            name, board, n, c = item
            try:
                guesser.guess(c.word, n, list(roles_of(board)))
            except Exception:
                pass  # the loop below asks again and reports it
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(ask, found))
    rows, clues, failed = [], [], 0
    for name, board, n, c in found:
        try:
            hits, miss = play(guesser, c.word, n, board)
            failed = 0
        except Exception as e:  # one failed LLM call shouldn't sink the run
            print(f"  {guesser.name} skipped {c.word.upper()} on {name}: {e}", file=sys.stderr)
            failed += 1
            if failed == 3 and not rows:
                raise SystemExit(f"{guesser.name} failed 3 times in a row; check that it is running "
                                 "or that ANTHROPIC_API_KEY is set (see .env.example)")
            continue
        rows.append(dict(hits=hits / n, all=hits == n, first=hits > 0,
                         wrong=miss in ("opponent", "assassin"), assassin=miss == "assassin",
                         passed=miss == "pass", own_ev=c.ev, zipf=solver.zipf(c.word),
                         llm=c.proposed))
        clues.append((name, n, c.word, c.targets, hits, c.note))
    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}
    m["count"] = len(rows)
    return m, clues


def validate(solver, guesser):
    """How often the guesser gets each board's hand-picked good clues vs its avoid clues."""
    good, bad = [], []
    for name, board, text in labelled_boards():
        role = roles_of(board)
        for m in re.finditer(r"^# good: ([A-Za-z]+) (\d+) \(([^)]*)\)", text, re.M):
            clue, n = m.group(1).lower(), int(m.group(2))
            hits, miss = play(guesser, clue, n, board)
            good.append((name, clue, n, hits, miss))
        for m in re.finditer(r"^# avoid: ([A-Za-z]+)(?: (\d+))?", text, re.M):
            clue, n = m.group(1).lower(), int(m.group(2) or 2)
            hits, miss = play(guesser, clue, n, board)
            bad.append((name, clue, n, hits, miss))
    for label, rows in (("good clues", good), ("avoid clues", bad)):
        print(f"{label:<12} n={len(rows):<3} hits {np.mean([h / n for _, _, n, h, _ in rows]):.0%}"
              f" | all {np.mean([h == n for _, _, n, h, _ in rows]):.0%}"
              f" | wrong/assassin {np.mean([m in ('opponent', 'assassin') for *_, m in rows]):.0%}")
    print("\nper clue (hits/n, how the turn ended):")
    for label, rows in (("+", good), ("!", bad)):
        for name, clue, n, h, miss in rows:
            print(f"  {label} {name:<20} {clue.upper():<12} {h}/{n} {miss or ''}")


def row(label, m):
    if not m.get("count"):
        return f"{label:<26} (no clues played)"
    return (f"{label:<26} {m['hits']:>5.0%} {m['all']:>5.0%} {m['first']:>6.0%} {m['wrong']:>6.0%} "
            f"{m['assassin']:>9.1%} {m['passed']:>7.0%} {m['llm']:>5.0%} {m['own_ev']:>+7.2f} "
            f"{m['zipf']:>5.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", action="append", default=[],
                    help="built-in name, or name:field=value,... (repeatable)")
    ap.add_argument("--guesser", default="w2v",
                    help="w2v, ollama[:model] or claude[:model]; comma separated for a panel")
    ap.add_argument("--backend", choices=("claude", "ollama"), default=None,
                    help="LLM for the rerank and propose strategies (default: .env's CODENAMES_BACKEND, else claude)")
    ap.add_argument("--ollama-model", default=None, help="Ollama model for --backend ollama")
    ap.add_argument("--llm-model", default=None,
                    help="Claude model for the review and proposals (default: CODENAMES_LLM_MODEL, else Sonnet 5.5)")
    ap.add_argument("--propose-model", default=None,
                    help="Claude model for the proposals (default: CODENAMES_PROPOSE_MODEL, else the review model)")
    ap.add_argument("--propose-effort", default=Settings.propose_effort, choices=("low", "medium", "high"),
                    help="effort for the proposals (default: the review effort)")
    ap.add_argument("--llm-effort", default=Settings.llm_effort, choices=("low", "medium", "high"),
                    help="effort for the review and proposals (lower is cheaper and faster)")
    ap.add_argument("--random", type=int, default=100, help="random boards on top of the 10 labelled ones")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ns", default="2,3", help="clue numbers to test")
    ap.add_argument("--validate", action="store_true",
                    help="play the hand-labelled good and avoid clues instead")
    ap.add_argument("--show", type=int, default=0, help="print this many example clues per strategy")
    a = ap.parse_args()

    from codenames_solver.env import default_backend, llm_model, load_dotenv, propose_model, ollama_model, ollama_url
    load_dotenv()
    solver = Solver()
    guessers = make_guessers(a.guesser)
    if a.validate:
        for g in guessers:
            print(f"guesser {g.name}")
            validate(solver, g)
        return
    base = Settings(rerank_backend=a.backend or ("ollama" if default_backend() == "ollama" else "claude"),
                    ollama_url=ollama_url(), ollama_model=a.ollama_model or ollama_model(),
                    llm_model=a.llm_model or llm_model(), llm_effort=a.llm_effort,
                    propose_model=a.propose_model or propose_model(), propose_effort=a.propose_effort,
                    llm_cache=os.path.join(ROOT, "data", "llm_cache.json"))
    boards = labelled_boards() + random_boards(a.random, a.seed)
    ns = [int(x) for x in a.ns.split(",")]
    specs = [parse_strategy(s) for s in (a.strategy or DEFAULT_STRATEGIES)]
    print(f"guessers {', '.join(g.name for g in guessers)} | {len(boards)} boards x n={ns}\n")
    print(f"{'strategy':<26} {'hits':>5} {'all':>5} {'first':>6} {'wrong':>6} {'assassin':>9} "
          f"{'passed':>7} {'llm':>5} {'own EV':>7} {'zipf':>5}")
    for name, over in specs:
        found = find_clues(solver, replace(base, **over), boards, ns)
        results = []
        for g in guessers:
            m, clues = evaluate(solver, g, found)
            results.append(m)
            print(row(name if len(guessers) == 1 else f"{name} / {g.name}", m), flush=True)
        if len(guessers) > 1:
            ok = [m for m in results if m.get("count")]
            mean = {k: float(np.mean([m[k] for m in ok])) for k in ok[0]} if ok else {}
            print(row(f"{name} / mean", mean), flush=True)
        for b, n, w, t, h, note in clues[: a.show]:
            print(f"    {b:<20} {w.upper()} {n} -> {', '.join(t)}  [{h}/{n}]"
                  + (f"  {note[:90]}" if note else ""))


if __name__ == "__main__":
    main()
