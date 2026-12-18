"""Spymaster clue solver.

Decision model
--------------
For each candidate clue word c we model how a field operative would guess:

1. Similarity.  s(c, w) is a blend of cosine similarities from two embedding
   models: ConceptNet Numberbatch (good at "associated with" links such as
   NURSE -> HOSPITAL) and GloVe (good at words that co-occur in text).

2. Guesser model.  The operative guesses unrevealed board words one at a time,
   each time picking word w with probability proportional to exp(s(c, w) / T),
   where T (temperature) is how noisy the guesser is.  They stop when they hit a
   word that is not theirs, or after `n` correct guesses.  They can also pass:
   a "stop" option sits in the draw with similarity `stop_sim`, so when the
   remaining words are only weakly linked to the clue the guesser often ends
   the turn instead of guessing.  That is what makes a stretched last target
   (CLINICAL for PILOT) cost expected payoff.

3. Payoff.  +1 per own-team word revealed (including lucky hits on team words
   the clue was not aimed at), -1 for revealing an opponent word (it helps
   them), 0 for a neutral, and -assassin_penalty for the assassin (default
   large, because it loses the game).

4. Vocabulary.  Clue words come from wordlists/clue_words.txt: English words,
   including one-word proper nouns (PARIS, EINSTEIN) but not pieces of
   multi-word names (ANGELES, HONG), built by scripts/build_clue_words.py.

5. Familiarity.  Clue words must be common enough for an ordinary player to
   know (word frequency on the Zipf scale from the `wordfreq` package, at
   least `min_zipf`).  Below `common_zipf` the clue's ranking score loses
   `familiarity_weight` per Zipf point, so KATYUSHA loses to MISSILE.

The clue's expected payoff under that model is estimated by Monte Carlo, and
clues are ranked by that payoff minus the familiarity penalty.  Sampling guess orders uses the Gumbel-top-k trick, which produces
exactly the "pick proportionally, without replacement" sequence above.

To keep this fast, a cheap screen runs first over the whole vocabulary: for
each clue, the margin between its n-th best team word and its most dangerous
non-team word (with extra caution added for the assassin and opponent
words).  Only the best `shortlist` clues go on to the Monte Carlo step.
"""
from dataclasses import dataclass, field, replace
import os

import numpy as np

from .rules import STOPWORDS, board_tokens, is_legal

ROLES = ("team", "opponent", "neutral", "assassin")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_VECTORS = os.path.join(_ROOT, "data", "vectors.npz")
DEFAULT_CLUE_WORDS = os.path.join(_ROOT, "wordlists", "clue_words.txt")


@dataclass
class Settings:
    n: int = 2                     # how many of our words the clue should aim at; 0 = best EV
                                   # over every count from 2 (1 with one word left) to max_n
    max_n: int = 4                 # the largest count tried when n is 0
    temperature: float = 0.05      # guesser noise; lower = more literal guesser
    stop_sim: float = 0.35         # the guesser passes rather than guess a word linked less than this
    assassin_penalty: float = 10.0
    opponent_penalty: float = 1.0
    neutral_penalty: float = 0.0
    # extra caution used in the fast screen (similarity units)
    assassin_margin: float = 0.10
    opponent_margin: float = 0.04
    neutral_margin: float = 0.0
    min_target_sim: float = 0.15   # a target must be at least this related to the clue
    vocab_size: int = 400_000      # only consider the N most frequent GloVe words (400k = all)
    clue_words: str = DEFAULT_CLUE_WORDS  # dictionary of allowed clue words ("" = any vectors word)
    min_zipf: float = 2.0          # clue words must be at least this common (wordfreq Zipf scale)
    common_zipf: float = 3.5       # below this, a clue pays familiarity_weight per Zipf point
    familiarity_weight: float = 0.5
    block_homophones: bool = True  # drop clues that sound like a board word (KNIGHT with NIGHT)
    shortlist: int = 300
    simulations: int = 4000
    nb_weight: float = 0.65        # weight of Numberbatch vs GloVe in the blend
    # Two-minds check: also score each shortlisted clue with GloVe alone and with
    # Numberbatch alone, and rank by the worst of the three payoffs.  A clue then
    # has to work for two models that learned words in different ways, which
    # weeds out links that only one of them makes (see scripts/crossplay.py).
    robust: bool = False
    exclude: set = field(default_factory=set)  # clue words to never suggest
    top: int = 10
    seed: int = 0
    # LLM rerank (see rerank.py): Claude judges how a human operative would read
    # the best vector clues, and the guesser model is re-run on its judgments.
    rerank: bool = False
    rerank_top: int = 20           # how many of the best vector clues Claude reviews
    # LLM proposals (see propose.py): the LLM also suggests clues of its own, with a
    # reason per target.  They join the reviewed pool, so this turns the rerank on.
    propose: bool = False
    propose_count: int = 15
    llm_weight: float = 0.7        # weight of Claude's relatedness vs. vector similarity
    llm_model: str = "claude-sonnet-5-5"  # Claude model for review and proposals (CODENAMES_LLM_MODEL)
    llm_effort: str = "medium"     # its effort: lower is cheaper and faster, but may judge worse
    # The proposal step can use its own model. On 31 boards Opus 5.5 at low
    # effort did no better than Sonnet (81% vs 84% of targets) and cost more,
    # so by default the proposer is the review's model.
    propose_model: str = ""   # "" = use llm_model (CODENAMES_PROPOSE_MODEL)
    propose_effort: str = ""  # "" = use llm_effort
    llm_cache: str = ""            # file to cache reviews and proposals in (llmcache.py); "" = off
    rerank_backend: str = "claude"  # "claude", "kev" (local Kev server) or "ollama" (local Ollama model)
    kev_url: str = "http://127.0.0.1:8009"
    kev_model: str = "kev-latest"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:latest"


@dataclass
class Clue:
    word: str
    n: int
    targets: list
    ev: float            # expected payoff of the turn
    p_all: float         # chance the operatives get all n targets
    p_assassin: float    # chance they touch the assassin
    exp_correct: float   # expected own-team words revealed
    margin: float        # screen margin (n-th target sim minus worst danger)
    nearest_danger: str  # board word that most threatens this clue
    vector_ev: float = None  # EV from vectors alone, kept when the LLM rerank rescored it
    note: str = ""           # the LLM's one-line reading of the clue, if reranked
    rarity: float = 0.0      # familiarity penalty taken off the EV for ranking
    vector_rank: int = None  # its place in the vector ranking, when the rerank moved it
    proposed: bool = False   # the LLM suggested it (propose.py) rather than the vectors

    @property
    def score(self):
        """What clues are ranked by: expected payoff minus the familiarity penalty."""
        return self.ev - self.rarity

    def __str__(self):
        return (f"{self.word.upper()} {self.n}  -> {', '.join(t.upper() for t in self.targets)}"
                f"   EV {self.ev:+.2f} | all {self.p_all:.0%} | assassin {self.p_assassin:.1%}"
                f" | avg correct {self.exp_correct:.2f} | watch out: {self.nearest_danger.upper()}"
                + (f" | uncommon word -{self.rarity:.2f}" if self.rarity > 0.005 else "")
                + (f"\n      vectors EV {self.vector_ev:+.2f} | {self.note}"
                   if self.vector_ev is not None else ""))


@dataclass
class Step:
    """What `Solver.solve` reports to its `progress` callback as it works.

    Every field is optional; a stage fills in what it has. Front ends should
    ignore fields they don't use, so new solver stages can add more."""
    words: list = None        # unrevealed board words, in the order of `similarity`
    roles: list = None        # their roles (team, opponent, neutral, assassin)
    clue: "Clue" = None       # the clue just scored
    similarity: list = None   # that clue's similarity to each word in `words`
    best: "Clue" = None       # best clue so far
    shortlist: list = None    # [(clue word, screen margin)] best first, after the screen
    backend: str = None       # who is reviewing, for the rerank stage
    reviewed: str = None      # rerank: the clue the reviewer just answered for
    review: dict = None       # rerank: that answer {"legal", "note", "relatedness"}
    vector_similarity: list = None  # rescore: the clue's vector-only similarity
    dropped: str = None       # rescore: a clue left out (unfair or unanswered)


@dataclass
class _Board:
    """The unrevealed board as the guesser model sees it."""
    words: list
    roles: np.ndarray
    team: np.ndarray
    n: int
    bump: np.ndarray     # extra caution per board word, used for nearest_danger
    payoff: np.ndarray   # payoff of revealing each board word
    counts: tuple = ()   # every count this solve compares (just (n,) for a fixed count)


def auto_counts(left, max_n=4):
    """The counts plain `guess` compares: 2 up to max_n, or just 1 when the team
    has one word left (the rules don't stop a 1, but it is rarely the best play)."""
    if left < 1:
        return ()
    if left == 1:
        return (1,)
    return tuple(range(2, min(max_n, left) + 1))


def load_clue_words(path=DEFAULT_CLUE_WORDS):
    """The set of allowed clue words in a word list (one per line, # comments)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/build_clue_words.py`, or set "
            "clue_words to \"\" to allow any word in the vectors.")
    with open(path, encoding="utf8") as f:
        return {w for w in (line.split("#", 1)[0].strip().lower() for line in f) if w}


class Vectors:
    def __init__(self, path=DEFAULT_VECTORS):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run `python scripts/build_vectors.py` first.")
        z = np.load(path)
        self.words = [str(w) for w in z["words"]]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.glove = z["glove"].astype(np.float32)
        self.nb = z["nb"].astype(np.float32)
        self.has_nb = z["has_nb"]
        self.phrase_index = {str(p): i for i, p in enumerate(z["phrases"])}
        self.phrase_nb = z["phrase_nb"].astype(np.float32)

    def board_vec(self, word):
        """(glove_vec, nb_vec) for a board entry, handling multi-word entries."""
        toks = board_tokens(word)
        key = "_".join(toks)
        ids = [self.index[t] for t in toks if t in self.index]
        if not ids:
            raise KeyError(f"board word not in vocabulary: {word!r}")
        g = self.glove[ids].mean(0)
        if len(toks) == 1 and self.has_nb[ids[0]]:
            n = self.nb[ids[0]]
        elif key in self.phrase_index:
            n = self.phrase_nb[self.phrase_index[key]]
        else:
            have = [i for i in ids if self.has_nb[i]]
            n = self.nb[have].mean(0) if have else np.zeros(self.nb.shape[1], np.float32)
        return g / (np.linalg.norm(g) or 1), n / (np.linalg.norm(n) or 1)


class Solver:
    def __init__(self, vectors=None):
        self.v = vectors or Vectors()
        self._cand_cache = {}
        self._zipf_cache = {}

    def zipf(self, word):
        """How common a word is (wordfreq Zipf scale: 3 = once per million words).
        Without wordfreq every word counts as common, so nothing is filtered."""
        if word not in self._zipf_cache:
            try:
                from wordfreq import zipf_frequency
                self._zipf_cache[word] = zipf_frequency(word, "en")
            except ImportError:
                self._zipf_cache[word] = 8.0
        return self._zipf_cache[word]

    def rarity(self, word, s):
        return s.familiarity_weight * max(0.0, s.common_zipf - self.zipf(word))

    def _candidates(self, vocab_size, min_zipf, clue_words=""):
        key = (vocab_size, min_zipf, clue_words)
        if key not in self._cand_cache:
            allowed = load_clue_words(clue_words) if clue_words else None
            ids = np.array([i for i in range(min(vocab_size, len(self.v.words)))
                            if self.v.has_nb[i] and len(self.v.words[i]) >= 3
                            and self.v.words[i] not in STOPWORDS
                            and (allowed is None or self.v.words[i] in allowed)
                            and self.zipf(self.v.words[i]) >= min_zipf])
            self._cand_cache[key] = ids
        return self._cand_cache[key]

    def similarity(self, clue_ids, board_words, nb_weight):
        G, N = zip(*(self.v.board_vec(w) for w in board_words))
        G, N = np.stack(G), np.stack(N)
        return (nb_weight * (self.v.nb[clue_ids] @ N.T)
                + (1 - nb_weight) * (self.v.glove[clue_ids] @ G.T))

    def solve(self, board, revealed=(), settings=None, progress=None):
        """board: dict role -> list of words (roles: team, opponent, neutral, assassin).
        revealed: words already covered (ignored for guessing, still checked for rules).
        progress: optional callback(stage, done, total, step) for showing work as it
        happens; stages are "screen", "simulate" and "rerank", and `step` is a Step."""
        s = settings or Settings()
        report = progress or (lambda *a: None)
        words, roles, team, counts = self._unrevealed(board, revealed, s)

        all_visible = words  # rules: clue may not match a visible board word
        cand = self._candidates(s.vocab_size, s.min_zipf, s.clue_words)
        legal = np.array([is_legal(self.v.words[i], all_visible)
                          and self.v.words[i] not in s.exclude for i in cand])
        cand = cand[legal]
        report("screen", 0, len(cand), Step(words=words, roles=list(roles)))
        S = self.similarity(cand, words, s.nb_weight)          # clues x board

        # ---- fast screen, once per count
        team_sorted = np.sort(S[:, team], axis=1)[:, ::-1]
        bump = np.select([roles == "assassin", roles == "opponent", roles == "neutral"],
                         [s.assassin_margin, s.opponent_margin, s.neutral_margin], 0.0)
        danger = S[:, ~team] + bump[~team] if (~team).any() else np.full((len(cand), 1), -1.0)
        worst = danger.max(axis=1)
        screens = []
        for n in counts:
            nth = team_sorted[:, n - 1]
            margin = nth - worst
            margin[nth < s.min_target_sim] -= 1.0  # weak links are a last resort
            screens.append((n, margin, np.argsort(-margin)[: s.shortlist]))

        # ---- Monte Carlo guesser on each count's shortlist
        payoff = self._payoff(roles, s)
        ctx = _Board(words, roles, team, counts[-1], bump, payoff, counts)
        rng = np.random.default_rng(s.seed)
        role_list = list(roles)
        _, margin0, order0 = screens[-1]
        report("screen", len(cand), len(cand), Step(
            words=words, roles=role_list,
            shortlist=[(self.v.words[cand[ci]], float(margin0[ci])) for ci in order0[:20]]))
        total = sum(len(order) for _, _, order in screens)
        by_word, best, done = {}, None, 0
        for n, margin, order in screens:
            ctx_n = replace(ctx, n=n)
            if s.robust:
                per_model = [self.similarity(cand[order], words, w) for w in (0.0, 1.0)]
            for i, ci in enumerate(order):
                c = self._score(self.v.words[cand[ci]], S[ci], float(margin[ci]), ctx_n, s, rng)
                if s.robust:  # rank by the worst payoff across the two models alone
                    for Sm in per_model:
                        alt = self._score(c.word, Sm[i], c.margin, ctx_n, s, rng)
                        if alt.ev < c.ev:
                            c = replace(c, ev=alt.ev, p_all=alt.p_all, p_assassin=max(
                                c.p_assassin, alt.p_assassin), exp_correct=alt.exp_correct)
                # one row per clue word: the count that scores best
                old = by_word.get(c.word)
                if old is None or c.score > old.score:
                    by_word[c.word] = c
                if best is None or c.score > best.score:
                    best = c
                done += 1
                if progress:
                    report("simulate", done, total, Step(
                        words=words, roles=role_list, clue=c, best=best,
                        similarity=[float(x) for x in S[ci]]))
        results = sorted(by_word.values(), key=lambda c: (-c.score, -c.margin))
        extra = []
        if s.propose:
            who = "ollama" if s.rerank_backend == "ollama" else "claude"  # Kev can't propose
            report("propose", 0, 1, Step(backend=who))
            extra = self._proposals(words, roles, ctx, s, rng)
            report("propose", 1, 1, Step(backend=who))
        if s.rerank or s.propose:
            from .rerank import rerank
            report("rerank", 0, min(s.rerank_top, len(results)) + len(extra),
                   Step(backend=s.rerank_backend))
            results = rerank(self, results, ctx, s, report=report, extra=extra)
        return results[: s.top]

    @staticmethod
    def _unrevealed(board, revealed, s):
        """The unrevealed words, their roles, the team mask and the counts to try."""
        revealed = {w.lower() for w in revealed}
        words, roles = [], []
        for role in ROLES:
            for w in board.get(role, []):
                if w.lower() not in revealed:
                    words.append(w.lower())
                    roles.append(role)
        roles = np.array(roles)
        team = roles == "team"
        left = int(team.sum())
        if left < 1:
            raise ValueError("no unrevealed team words left")
        counts = auto_counts(left, s.max_n) if not s.n else (min(s.n, left),)
        return words, roles, team, counts

    def evaluate(self, board, revealed, word, settings=None, progress=None):
        """Score one clue the spymaster already has in mind, with the same guesser
        model and payoff as `solve`.

        With `settings.n` set, the clue is scored at that count; with n = 0 it is
        scored at every count from 1 to max_n (capped at the words left).  Returns
        a list of Clue, one per count, in count order.  The clue is assumed to be
        legal: the rules are not checked here (see rules.is_legal).  With
        `settings.rerank` on, the reviewer reads the clue and each count is
        scored again on the blended similarities, as `guess` does."""
        s = settings or Settings()
        word = word.strip().lower()
        if word not in self.v.index:
            raise KeyError(f"{word.upper()} is not in the word vectors, so it can't be scored")
        words, roles, team, _ = self._unrevealed(board, revealed, s)
        left = int(team.sum())
        counts = (min(s.n, left),) if s.n else tuple(range(1, min(s.max_n, left) + 1))
        row = self.similarity(np.array([self.v.index[word]]), words, s.nb_weight)[0]
        bump = np.select([roles == "assassin", roles == "opponent", roles == "neutral"],
                         [s.assassin_margin, s.opponent_margin, s.neutral_margin], 0.0)
        ctx = _Board(words, roles, team, counts[-1], bump, self._payoff(roles, s), counts)
        target_sims = np.sort(row[team])[::-1]
        danger = (row[~team] + bump[~team]).max() if (~team).any() else -1.0
        rng = np.random.default_rng(s.seed)
        out, judgments, review = [], None, s.rerank
        for n in counts:
            margin = float(target_sims[n - 1] - danger)
            c = self._score(word, row, margin, replace(ctx, n=n), s, rng)
            if review:
                from .rerank import rerank
                heard = {}

                def keep(stage, done, total, step):  # the reviewer's answer, asked once
                    if stage == "rerank" and step.review is not None:
                        heard[step.reviewed] = step.review
                    if progress:
                        progress(stage, done, total, step)
                rescored = rerank(self, [c], replace(ctx, n=n, counts=(n,)),
                                  replace(s, rerank_top=1), judgments=judgments, report=keep)
                if judgments is None:
                    judgments = heard
                    review = bool(heard)  # the review failed: don't ask again per count
                if rescored and rescored[0] is not c:
                    c = rescored[0]
                elif judgments and not judgments.get(word, {}).get("legal", True):
                    c = replace(c, note="the reviewer called this clue unfair; vector EV shown")
            out.append(c)
        return out

    def _proposals(self, words, roles, ctx, s, rng):
        """The LLM's own clues (propose.py), checked by the rules and scored with
        the vectors like any other clue, so the reviewer can rescore them."""
        import sys
        from .propose import note, propose
        board = {r: [w for w, wr in zip(words, roles) if wr == r] for r in ROLES}
        try:
            props = propose(board, s)
        except Exception as e:  # keep the solver usable offline or without a key
            print(f"warning: clue proposals skipped ({type(e).__name__}: {e})", file=sys.stderr)
            return []
        out, skipped = [], []
        for p in props:
            w = p["clue"]
            if (w not in self.v.index or not is_legal(w, words, homophones=s.block_homophones)
                    or w in s.exclude):
                skipped.append(w)
                continue
            row = self.similarity(np.array([self.v.index[w]]), words, s.nb_weight)[0]
            c = max((self._score(w, row, 0.0, replace(ctx, n=n), s, rng)
                     for n in (ctx.counts or (ctx.n,))), key=lambda c: c.score)
            out.append(replace(c, note=note(p), proposed=True))
        if skipped:
            print("note: proposed clues dropped by the rules or missing from the vectors: "
                  + ", ".join(x.upper() for x in skipped), file=sys.stderr)
        return out

    @staticmethod
    def _payoff(roles, s):
        return np.select([roles == "team", roles == "opponent", roles == "neutral",
                          roles == "assassin"],
                         [1.0, -s.opponent_penalty, -s.neutral_penalty, -s.assassin_penalty])

    def _score(self, word, row, margin, ctx, s, rng, temperature=None):
        """Run the Monte Carlo guesser for one clue whose similarity to each board
        word is `row`, and return a Clue with its expected payoff and risks."""
        T = temperature or s.temperature
        n, team, roles = ctx.n, ctx.team, ctx.roles
        # the last column is "stop": drawing it ends the turn with no payoff
        ext_row = np.append(row, s.stop_sim)
        ext_team = np.append(team, False)
        ext_roles = np.append(roles, "stop")
        ext_payoff = np.append(ctx.payoff, 0.0)
        gumbel = rng.gumbel(size=(s.simulations, len(ext_row)))
        seq = np.argsort(-(ext_row / T + gumbel), axis=1)[:, :n]  # guess order
        is_team = ext_team[seq]
        # a guess happens only if every earlier guess was a team word
        alive = np.cumprod(np.concatenate([np.ones((s.simulations, 1), bool),
                                           is_team[:, :-1]], axis=1), axis=1).astype(bool)
        got = (ext_payoff[seq] * alive).sum(1)
        correct = (is_team & alive).sum(1)
        assassin = ((ext_roles[seq] == "assassin") & alive).any(1)
        team_idx = np.where(team)[0]
        targets = team_idx[np.argsort(-row[team_idx])[:n]]
        dz = np.where(~team)[0]
        worst = dz[np.argmax(row[dz] + ctx.bump[dz])] if len(dz) else None
        return Clue(
            word=word, n=n,
            targets=[ctx.words[t] for t in targets],
            ev=float(got.mean()), p_all=float((correct == n).mean()),
            p_assassin=float(assassin.mean()), exp_correct=float(correct.mean()),
            margin=margin,
            nearest_danger=ctx.words[worst] if worst is not None else "-",
            rarity=self.rarity(word, s),
        )
