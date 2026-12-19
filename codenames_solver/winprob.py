"""Win percentage: who is favoured on this board, and by how much.

Some boards split unevenly.  If one team's words fall into tight groups (PILOT,
PLANE, FLIGHT) its spymaster can clear two or three a turn, while a team whose
words have nothing in common has to go one at a time.  This module plays the
board out many times with the solver as spymaster for both teams and counts
who wins.

Game model
----------
Each turn the active team's spymaster gives the clue with the best ranking
score (expected payoff minus the familiarity penalty, as in `Solver.solve`)
over every clue word and every count from 1 to `max_n`.  The search is a
lighter version of `solve`: the same similarity blend, the same fast screen,
then a short Monte Carlo run on the best `shortlist` clues for each count.

The operatives use the same guesser model as the solver (see solver.py): they
pick unrevealed words in proportion to exp(similarity / T), may pass when the
best remaining link is weak, and stop at the first word that is not theirs or
after `n` correct guesses.  Unlike the solver's scoring, the first guess of a
turn is compulsory, as in the rules.

A team wins when all its words are revealed (by either team), and loses at
once if its operatives reveal the assassin.  The team with more words starts,
as in a standard 9/8 game, unless `first` says otherwise.

Spymaster choices depend only on which words are still covered, so they are
cached; many games share their first few turns, which keeps this fast.

The guesser reads the board through the same word vectors the spymaster
uses, so absolute win rates are optimistic about how often clues land.  The
comparison between the two teams is the useful part.
"""
from collections import Counter
from dataclasses import dataclass, field, replace
import math

import numpy as np

from .rules import is_legal
from .solver import Settings, Solver

TEAMS = ("red", "blue")
LETTER = {"red": "r", "blue": "b"}


@dataclass
class WinSettings:
    games: int = 300               # games to simulate
    first: str = None              # "red" or "blue"; None = the team with more words
    max_n: int = 4                 # most words a clue may aim at
    shortlist: int = 8             # clues per count that get the Monte Carlo step
    simulations: int = 300         # guesser runs per shortlisted clue
    max_turns: int = 60            # a game still running after this many turns is a draw
    seed: int = 0
    base: Settings = field(default_factory=Settings)   # similarity, guesser and payoff settings


@dataclass
class TeamStats:
    team: str
    words: int            # covered words the team had at the start
    wins: int = 0
    assassin_losses: int = 0   # games this team lost by touching the assassin
    turns: int = 0             # turns played, over all games
    found: int = 0             # own words its operatives revealed, over all games
    opening: str = ""          # the spymaster's first clue, e.g. "FLIGHT 3"

    @property
    def per_turn(self):
        return self.found / self.turns if self.turns else 0.0


@dataclass
class Decision:
    """One spymaster choice: the clue given, and the best clue it weighed for
    each count (so you can see why it went for 3 rather than 2)."""
    word: str
    n: int
    row: object = None          # the clue's similarity to all 25 board words
    options: list = field(default_factory=list)   # [(n, word, score)], one per count
    cached: bool = False        # this position came up in an earlier game


@dataclass
class Pick:
    word: str
    letter: str            # r, b, i or x: whose word it really was
    outcome: str           # "hit", "opponent", "neutral" or "assassin"


@dataclass
class TurnEvent:
    """What happened on one turn of one simulated game, for live views."""
    game: int              # 0-based
    turn: int              # 0-based, both teams counted
    team: str
    decision: Decision
    picks: list            # [Pick], in the order the operatives touched them
    passed: bool           # the operatives stopped by choice before reaching n
    revealed: list         # every board word face up after this turn, in this game
    winner: str = None     # set on a game's last turn
    reason: str = ""       # "cleared", "assassin" or "turn limit"


@dataclass
class WinResult:
    games: int
    first: str
    red: TeamStats
    blue: TeamStats
    draws: int = 0
    avg_turns: float = 0.0     # turns per game, both teams together
    running: list = field(default_factory=list)   # red's win share after each game
    lengths: list = field(default_factory=list)   # turns in each game
    endings: Counter = field(default_factory=Counter)  # (winner, reason) -> games
    sample: list = field(default_factory=list)    # the first game, as TurnEvents
    decisions: int = 0         # spymaster choices made, over all games
    reused: int = 0            # of those, positions already worked out in an earlier game
    similarity: "BoardSimilarity" = None   # word-to-word scores, set by the win command

    def team(self, name):
        return self.red if name == "red" else self.blue

    def pct(self, name):
        return self.team(name).wins / self.games if self.games else 0.0

    def margin(self, name):
        """Half-width of a 95% interval on `pct(name)` (sampling noise only)."""
        p = self.pct(name)
        return 1.96 * math.sqrt(p * (1 - p) / self.games) if self.games else 0.0

    def favourite(self):
        r, b = self.pct("red"), self.pct("blue")
        if abs(r - b) <= self.margin("red"):
            return None  # too close to call at this many games
        return "red" if r > b else "blue"


class _Game:
    """Shared, precomputed state for simulating one board many times."""

    def __init__(self, solver, words, letters, ws):
        self.solver, self.ws, self.s = solver, ws, ws.base
        self.words = list(words)
        self.letters = np.array(letters)
        cand = solver._candidates(self.s.vocab_size, self.s.min_zipf)
        legal = np.array([is_legal(solver.v.words[i], self.words, self.s.block_homophones)
                          and solver.v.words[i] not in self.s.exclude for i in cand])
        self.cand = cand[legal]
        if not len(self.cand):
            raise ValueError("no legal clue words for this board")
        self.S = solver.similarity(self.cand, self.words, self.s.nb_weight).astype(np.float32)
        self.rarity = np.array([solver.rarity(solver.v.words[i], self.s) for i in self.cand])
        self.cache = {}

    def roles(self, team):
        mine = LETTER[team]
        theirs = "b" if mine == "r" else "r"
        return np.select([self.letters == mine, self.letters == theirs, self.letters == "i"],
                         ["team", "opponent", "neutral"], "assassin")

    def choose(self, covered, team, rng):
        """The spymaster's clue for `team` with `covered` (bool mask) still face down.
        Returns a Decision."""
        key = (covered.tobytes(), team)
        if key in self.cache:
            return replace(self.cache[key], cached=True)
        s, ws = self.s, self.ws
        roles = self.roles(team)
        live = np.where(covered)[0]
        r = roles[live]
        team_m = r == "team"
        S = self.S[:, live]
        payoff = Solver._payoff(r, s)
        bump = np.select([r == "assassin", r == "opponent", r == "neutral"],
                         [s.assassin_margin, s.opponent_margin, s.neutral_margin], 0.0)
        danger = (S[:, ~team_m] + bump[~team_m]).max(1) if (~team_m).any() \
            else np.full(len(S), -1.0)
        team_sorted = -np.sort(-S[:, team_m], axis=1)
        best = None
        options = []
        for n in range(1, min(ws.max_n, int(team_m.sum())) + 1):
            nth = team_sorted[:, n - 1]
            margin = nth - danger
            margin[nth < s.min_target_sim] -= 1.0
            k = min(ws.shortlist, len(margin))
            top = np.argpartition(-margin, k - 1)[:k]
            ev = _turn_ev(S[top], team_m, payoff, n, s, ws.simulations, rng)
            score = ev - self.rarity[top]
            j = int(np.argmax(score))
            options.append((n, self.solver.v.words[self.cand[top[j]]], float(score[j])))
            if best is None or score[j] > best[0]:
                best = (score[j], top[j], n)
        _, ci, n = best
        out = Decision(self.solver.v.words[self.cand[ci]], n, self.S[ci], options)
        self.cache[key] = out
        return out


def _turn_ev(rows, team, payoff, n, s, sims, rng):
    """Expected payoff of a turn for each clue row (clues x live words), with a
    compulsory first guess and an optional stop after that."""
    k, m = rows.shape
    T = s.temperature
    g = rng.gumbel(size=(k, sims, m + 1)).astype(np.float32)
    keys = np.concatenate([rows, np.full((k, 1), s.stop_sim, np.float32)], 1)[:, None, :] / T + g
    keys_first = keys.copy()
    keys_first[:, :, m] = -np.inf          # the first guess is compulsory
    first = np.argmax(keys_first, axis=2)  # (k, sims)
    ext_team = np.append(team, False)
    ext_pay = np.append(payoff, 0.0)
    if n == 1:
        return ext_pay[first].mean(1)
    # the rest of the order: the remaining columns sorted by key, stop included
    np.put_along_axis(keys, first[..., None], np.inf, axis=2)
    seq = np.argsort(-keys, axis=2)[:, :, :n]  # seq[..., 0] == first
    is_team = ext_team[seq]
    alive = np.cumprod(np.concatenate([np.ones((k, sims, 1), bool), is_team[..., :-1]],
                                      axis=2), axis=2).astype(bool)
    return (ext_pay[seq] * alive).sum(2).mean(1)


@dataclass
class TeamSimilarity:
    team: str
    words: list            # the team's covered words
    matrix: np.ndarray     # cosine similarity between each pair of them (words x words)
    assassin: list         # [(word, similarity to the assassin)], highest first

    @property
    def mean(self):
        """Average similarity over every pair of the team's words."""
        k = len(self.words)
        if k < 2:
            return float("nan")
        return float((self.matrix.sum() - np.trace(self.matrix)) / (k * (k - 1)))

    def word_means(self):
        """[(word, average similarity to its teammates)], highest first."""
        k = len(self.words)
        if k < 2:
            return [(w, float("nan")) for w in self.words]
        m = (self.matrix.sum(1) - np.diag(self.matrix)) / (k - 1)
        return sorted(zip(self.words, map(float, m)), key=lambda x: -x[1])


@dataclass
class BoardSimilarity:
    assassin: str          # the assassin word, or None if it is face up
    red: TeamSimilarity
    blue: TeamSimilarity

    def team(self, name):
        return self.red if name == "red" else self.blue


def board_similarity(solver, words, letters, revealed=(), nb_weight=0.65):
    """Cosine similarity between each team's covered words, and from each of them
    to the assassin, in the solver's vector blend.  Returns a BoardSimilarity."""
    words = [w.lower() for w in words]
    revealed = {w.lower() for w in revealed}
    letters = list(letters)
    M = np.asarray(solver.board_similarity(words, nb_weight), dtype=float)
    x = next((i for i, a in enumerate(letters) if a == "x"), None)
    out = {}
    for team in TEAMS:
        idx = [i for i, a in enumerate(letters)
               if a == LETTER[team] and words[i] not in revealed]
        to_x = [] if x is None else sorted(((words[i], float(M[i, x])) for i in idx),
                                           key=lambda p: -p[1])
        out[team] = TeamSimilarity(team, [words[i] for i in idx], M[np.ix_(idx, idx)], to_x)
    return BoardSimilarity(None if x is None else words[x], out["red"], out["blue"])


def format_similarity(sim):
    """Plain-text tables for a BoardSimilarity."""
    lines = ["cosine similarity between each team's covered words:"]
    for name in TEAMS:
        t = sim.team(name)
        lines.append(f"  {name}: {len(t.words)} word{'s' if len(t.words) != 1 else ''}, average over all pairs "
                     + (f"{t.mean:.2f}" if len(t.words) > 1 else "-"))
        if len(t.words) > 1:
            w = max(len(x) for x in t.words)
            lines.append("    " + " " * w + " " + " ".join(f"{x[:5].upper():>5}" for x in t.words))
            for i, a in enumerate(t.words):
                cells = " ".join("    -" if i == j else f"{t.matrix[i, j]:>5.2f}"
                                 for j in range(len(t.words)))
                lines.append(f"    {a.upper():<{w}} {cells}")
    if sim.assassin:
        lines.append(f"cosine similarity to the assassin ({sim.assassin.upper()}):")
        for name in TEAMS:
            t = sim.team(name)
            lines.append(f"  {name:<5} " + ", ".join(f"{w.upper()} {v:.2f}" for w, v in t.assassin))
    return "\n".join(lines)


def win_percentage(solver, words, letters, revealed=(), settings=None, progress=None,
                   on_turn=None):
    """Simulate the board `settings.games` times and return a WinResult.

    words, letters: the 25 board words and their r/b/i/x assignments, in any order.
    revealed: words already face up; the games start from the current position.
    progress: optional callback(done, total, result_so_far), once per game.
    on_turn: optional callback(TurnEvent), once per turn of every game, for
    views that show the games being played."""
    ws = settings or WinSettings()
    report = progress or (lambda *a: None)
    words = [w.lower() for w in words]
    revealed = {w.lower() for w in revealed}
    game = _Game(solver, words, letters, ws)
    letters = game.letters
    start_cov = np.array([w not in revealed for w in words])
    left = {t: int((start_cov & (letters == LETTER[t])).sum()) for t in TEAMS}
    if min(left.values()) == 0:
        raise ValueError("a team has no covered words left; the game is over")
    first = ws.first or ("blue" if left["blue"] > left["red"] else "red")
    res = WinResult(games=0, first=first,
                    red=TeamStats("red", left["red"]), blue=TeamStats("blue", left["blue"]))
    rng = np.random.default_rng(ws.seed)
    s = ws.base
    total_turns = 0
    outcome = {"i": "neutral", "x": "assassin"}
    for gi in range(ws.games):
        covered = start_cov.copy()
        team, winner, reason = first, None, ""
        for turn in range(ws.max_turns):
            d = game.choose(covered, team, rng)
            res.decisions += 1
            res.reused += d.cached
            if gi == 0 and not res.team(team).opening:
                res.team(team).opening = f"{d.word.upper()} {d.n}"
            stats = res.team(team)
            stats.turns += 1
            other = "blue" if team == "red" else "red"
            live = np.where(covered)[0]
            keys = np.append(d.row[live], s.stop_sim) / s.temperature
            keys = keys + rng.gumbel(size=len(keys))
            first_pick = int(np.argmax(keys[:-1]))
            keys[first_pick] = np.inf
            order = np.argsort(-keys)
            picks, passed = [], False
            for pick in order[:d.n]:
                if pick == len(live):          # stop
                    passed = True
                    break
                w = live[pick]
                covered[w] = False
                a = letters[w]
                picks.append(Pick(words[w], str(a), "hit" if a == LETTER[team] else
                                  outcome.get(a, "opponent")))
                if a == "x":
                    winner, reason = other, "assassin"
                    stats.assassin_losses += 1
                    break
                if a == LETTER[team]:
                    stats.found += 1
                for t in (team, other):  # a team wins once its last word is revealed
                    if not (covered & (letters == LETTER[t])).any():
                        winner, reason = t, "cleared"
                        break
                if winner or a != LETTER[team]:
                    break
            last = winner is not None or turn == ws.max_turns - 1
            if on_turn is not None or gi == 0:
                ev = TurnEvent(gi, turn, team, d, picks, passed,
                               [words[k] for k in np.where(~covered)[0]],
                               winner, reason or ("turn limit" if last else ""))
                if gi == 0:
                    res.sample.append(ev)
                if on_turn is not None:
                    on_turn(ev)
            if winner:
                break
            team = other
        total_turns += turn + 1
        res.games += 1
        res.lengths.append(turn + 1)
        res.endings[(winner, reason or "turn limit")] += 1
        if winner:
            res.team(winner).wins += 1
        else:
            res.draws += 1
        res.avg_turns = total_turns / res.games
        res.running.append(res.red.wins / res.games)
        report(res.games, ws.games, res)
    return res


def format_result(res):
    """Plain-text summary of a WinResult."""
    lines = [f"win percentage over {res.games} simulated games ({res.first} goes first):"]
    for name in (res.first, "blue" if res.first == "red" else "red"):
        t = res.team(name)
        lines.append(
            f"  {name:<5} {res.pct(name):>4.0%} ±{res.margin(name):.0%}   "
            f"{t.words} words | {t.per_turn:.2f} found per turn | "
            f"assassin {t.assassin_losses / res.games:.0%} | opens {t.opening or '-'}")
    if res.draws:
        lines.append(f"  draws {res.draws / res.games:.0%} (games over the turn limit)")
    fav = res.favourite()
    lines.append(f"  about {res.avg_turns:.1f} turns per game. "
                 + (f"{fav.capitalize()} is favoured." if fav else "Too close to call."))
    if res.similarity is not None:
        lines.append(format_similarity(res.similarity))
    return "\n".join(lines)
