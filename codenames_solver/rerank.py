"""LLM rerank: let Claude judge how a human operative would read each clue.

Word vectors find candidate clues fast, but they pick up links no person would
make (AIRPORT is "close" to HOSPITAL because both words show up in news about
buildings and travel).  This step takes the best `rerank_top` vector clues and
asks Claude, playing a typical field operative who cannot see the colors, two
things per clue:

1. Is it a legal, fair clue?  This catches what rules.py cannot: rhymes,
   homonym tricks, forms of a board word the stemmer missed, and obscure words.
2. For every unrevealed board word, how strongly would a person link it to the
   clue (0 = no link, 10 = the obvious first guess)?

Those scores are blended with vector similarity (`llm_weight`) and fed back
into the same Monte Carlo guesser, so the reranked list still carries expected
payoff, the chance of getting all n, and assassin risk.  Illegal clues are
dropped.  If the API call fails, the vector ranking is returned unchanged with
a warning.

Two backends judge the clues (`Settings.rerank_backend`):

- "claude" (default): one Claude call per solve.  Credentials come from the
  environment: ANTHROPIC_API_KEY (set in the shell or in .env; see .env.example),
  or `ant auth login`.
- "kev": a local Kev server (github.com/jaredpalmer/kev), a small decision
  model that answers yes/no and rating questions with probabilities.  See
  kev_judge() below.  Nothing leaves your machine and no key is needed.

Spending more compute for better clues (`--deep`, Claude backend):

- Review more clues.  On the test boards a hand-picked good clue is in the
  vector top 20 for 10 of 15 boards, the top 100 for 11 and the top 200 for
  13, so a wider review reaches clues the default 20 never shows Claude.  The
  review is split into batches of `rerank_batch` clues judged in parallel.
- Let Claude propose clues.  Vectors never rank some natural clues highly
  (ROAR for LION and TIGER, BREAKFAST for TOASTER and KETTLE).  With
  `llm_candidates` > 0 Claude, playing the spymaster who sees the colors,
  proposes that many clues; they go through the same rules, the same blind
  review and the same guesser simulation as the vector clues.
- Judge more than once.  `judge_samples` > 1 asks for independent reviews
  of every batch and averages the relatedness scores (a clue is dropped only
  if most reviews call it illegal), which smooths out one-off misreadings.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

# One point on Claude's 0-10 scale, in vector-similarity units.  A 10 maps to
# 0.6, about what Numberbatch gives a strong link (PHYSICIAN-NURSE).
LLM_SIM_PER_POINT = 0.06

SYSTEM = """You help a Codenames spymaster bot by playing a typical field operative.

You see the unrevealed board words but not their colors. For each candidate clue:

- legal: false if the clue breaks the Codenames clue rules or is unfair: it is a
  board word, part of one, or a form of one (plural, tense, compound, same root);
  it only works as a rhyme or by spelling; it is a proper noun (a person, place,
  brand, team, day or month) or only links to the board through one (this table's
  house rule); or it is too obscure for an ordinary adult player to know.
  Otherwise true.
- relatedness: for EVERY board word, an integer 0-10 for how strongly an ordinary
  player would connect that word to the clue. 10 = the obvious first guess,
  7 = a clear link most players see, 4 = a stretch some players would try,
  0 = no link. Judge the way people actually play, not dictionary trivia or
  word co-occurrence. Give the same word the same score whatever the other words.
- note: one short line on how a player would read the clue, naming the words it
  points to and any trap.

Return one entry per clue, in the order given."""


def _schema(board_words):
    rel = {"type": "object",
           "properties": {w: {"type": "integer"} for w in board_words},
           "required": list(board_words),
           "additionalProperties": False}
    entry = {"type": "object",
             "properties": {"clue": {"type": "string"},
                            "legal": {"type": "boolean"},
                            "note": {"type": "string"},
                            "relatedness": rel},
             "required": ["clue", "legal", "note", "relatedness"],
             "additionalProperties": False}
    return {"type": "object",
            "properties": {"clues": {"type": "array", "items": entry}},
            "required": ["clues"],
            "additionalProperties": False}


def judge(clues, board_words, model, client=None):
    """Ask Claude about each clue.  Returns {clue: {"legal", "note", "relatedness"}}
    with relatedness as {board_word: 0-10}."""
    import anthropic

    client = client or anthropic.Anthropic()
    user = ("Board words: " + ", ".join(w.upper() for w in board_words)
            + "\n\nCandidate clues: " + ", ".join(c.upper() for c in clues))
    resp = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "medium",
                       "format": {"type": "json_schema", "schema": _schema(board_words)}},
        # If a safety classifier declines, retry on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"LLM stopped early: {resp.stop_reason}")
    text = next(b.text for b in resp.content if b.type == "text")
    out = {}
    for e in json.loads(text)["clues"]:
        rel = {w.lower(): max(0, min(10, int(v))) for w, v in e["relatedness"].items()}
        out[e["clue"].lower()] = {"legal": e["legal"], "note": e["note"], "relatedness": rel}
    return out


GEN_SYSTEM = """You are an expert Codenames spymaster.

You see the whole board with its colors. Propose one-word clues for your team.
A clue must be a single ordinary English word that an ordinary adult player knows.
It may not be a board word, part of one, a form of one (plural, tense, compound,
same root), or work only as a rhyme or by spelling.

Aim each clue at exactly the number of your team's words you are asked for, chosen
so a typical player would guess those words first. Stay well away from the
assassin, then the opponent's words, then the neutral words. Think the way people
play: shared categories, common phrases, well-known associations. Give varied
clues aimed at different groups of your words, best first."""


def _gen_schema():
    entry = {"type": "object",
             "properties": {"clue": {"type": "string"},
                            "targets": {"type": "array", "items": {"type": "string"}}},
             "required": ["clue", "targets"],
             "additionalProperties": False}
    return {"type": "object",
            "properties": {"clues": {"type": "array", "items": entry}},
            "required": ["clues"],
            "additionalProperties": False}


def generate(ctx, count, model, client=None):
    """Ask Claude, as the spymaster, for `count` clue words aimed at `ctx.n` team words.
    Returns a list of lowercase words (best first, as Claude ordered them)."""
    import anthropic

    client = client or anthropic.Anthropic()
    groups = {"your team": [], "opponent": [], "neutral": [], "assassin": []}
    names = {"team": "your team", "opponent": "opponent", "neutral": "neutral",
             "assassin": "assassin"}
    for w, r in zip(ctx.words, ctx.roles):
        groups[names[str(r)]].append(w.upper())
    user = ("\n".join(f"{k}: {', '.join(v) if v else '-'}" for k, v in groups.items())
            + f"\n\nPropose {count} different clues, each aimed at {ctx.n} of your team's words.")
    resp = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=GEN_SYSTEM,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": _gen_schema()}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"LLM stopped early: {resp.stop_reason}")
    text = next(b.text for b in resp.content if b.type == "text")
    out = []
    for e in json.loads(text)["clues"]:
        w = e["clue"].strip().lower()
        if w and w not in out:
            out.append(w)
    return out


def judge_many(clues, board_words, s, judge_fn=None):
    """Judge `clues` in parallel batches of `s.rerank_batch`, `s.judge_samples` times
    each, and merge the answers: relatedness is averaged, a clue is legal if most
    reviews say so, and the note comes from the first review."""
    judge_fn = judge_fn or (lambda batch: judge(batch, board_words, s.llm_model))
    size = max(1, s.rerank_batch)
    batches = [clues[i:i + size] for i in range(0, len(clues), size)]
    jobs = [b for b in batches for _ in range(max(1, s.judge_samples))]
    with ThreadPoolExecutor(max_workers=max(1, min(s.parallel_calls, len(jobs)))) as ex:
        answers = list(ex.map(judge_fn, jobs))
    merged = {}
    for ans in answers:
        for clue, j in ans.items():
            merged.setdefault(clue, []).append(j)
    out = {}
    for clue, js in merged.items():
        rel = {w: float(np.mean([j["relatedness"].get(w, 0) for j in js]))
               for w in js[0]["relatedness"]}
        legal = sum(bool(j["legal"]) for j in js) * 2 > len(js)
        out[clue] = {"legal": legal, "note": js[0]["note"], "relatedness": rel}
    return out


# Kev answers a rating question with a probability for each level.  These are
# the levels it picks from, and where each sits on the 0-10 scale Claude uses.
# They are the anchors of Claude's rubric above, so both backends mean the same
# thing by a 7.
KEV_LEVELS = [
    (0, "No link: an ordinary player would not connect the two"),
    (4, "A stretch: some players would try it"),
    (7, "A clear link most players see"),
    (10, "The obvious first guess for this clue"),
]

KEV_LEGAL = ("Is {clue} a legal, fair Codenames clue for this board? It is NOT fair if it "
             "is a board word, part of one, or a form of one (plural, tense, compound, same "
             "root); if it only works as a rhyme or by spelling; if it is a proper noun or "
             "only links to the board through one; or if it is too obscure for an ordinary "
             "adult player to know.")
KEV_REL = ("The spymaster says {clue}. How strongly would an ordinary Codenames player "
           "connect the board word {word} to that clue? Judge the way people actually play, "
           "not dictionary trivia or word co-occurrence.")


def kev_judge(clues, board_words, url="http://127.0.0.1:8009", model="kev-latest",
              timeout=120, post=None):
    """Ask a local Kev server about each clue.  Same return shape as judge().

    One request per clue.  The state is the board (Kev caches it, so later
    clues only pay for their questions); the questions are one yes/no on
    legality and one rating per board word.  Relatedness is the expected value
    of KEV_LEVELS under Kev's probabilities, so an unsure 4-or-7 lands near 5.5
    instead of being rounded to one side.  Kev's legality probability goes in
    the note only; it does not drop clues (see below).  The note lists the words Kev links
    most strongly, since Kev does not write free text."""
    post = post or _post_json
    state = {"game": "Codenames. The operatives see these board words but not their colors.",
             "board words": [w.upper() for w in board_words]}
    criteria = [desc for _, desc in KEV_LEVELS]
    values = np.array([v for v, _ in KEV_LEVELS], float)
    out = {}
    for clue in clues:
        C = clue.upper()
        qs = {"legal": {"type": "noul", "instructions": KEV_LEGAL.format(clue=C)}}
        for i, w in enumerate(board_words):
            qs[f"w{i}"] = {"type": "score", "criteria": criteria,
                           "instructions": KEV_REL.format(clue=C, word=w.upper())}
        resp = post(url.rstrip("/") + "/v1/systemone",
                    {"state": state, "model": model, "questions": qs}, timeout)
        ans = resp["answers"]
        rel = {}
        for i, w in enumerate(board_words):
            probs = ans[f"w{i}"]["probabilities"]  # {"0": p, "1": p, ...} by level index
            p = np.array([probs[str(k)] for k in range(len(KEV_LEVELS))], float)
            rel[w.lower()] = float(p @ values / p.sum())
        p_legal = float(ans["legal"]["noul"])
        top = sorted(rel, key=rel.get, reverse=True)[:3]
        note = (f"kev: legal {p_legal:.0%}; links "
                + ", ".join(f"{w.upper()} {rel[w]:.1f}" for w in top))
        # Kev's legality answer is shown but not used as a gate: on a real board
        # it scored all 20 clues 27-49%, and rated illegal PLANES (53%) above fair FOREST (35%),
        # so it can't separate the two.  rules.py still blocks board words and
        # their forms before the rerank ever sees a clue.
        out[clue.lower()] = {"legal": True, "note": note, "relatedness": rel}
    return out


def _post_json(url, body, timeout):
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def rerank(solver, results, ctx, s, judgments=None, proposals=None, progress=None):
    """Rescore the best `s.rerank_top` vector clues with Claude's judgments.

    With `s.llm_candidates` > 0 (Claude backend), Claude's own proposals join the
    pool first.  `judgments` (same shape as `judge()` returns) and `proposals` (a
    list of words) can be passed in for tests or caching; otherwise the backend in
    `s.rerank_backend` is asked.  `progress(stage, done, total, info)` is called
    with stages "generate" and "rerank"."""
    from .rules import is_legal
    from .solver import Step

    report = progress or (lambda *a: None)
    pool = list(results[: s.rerank_top])
    have = {c.word for c in pool}
    proposed = set()
    want = s.llm_candidates if s.rerank_backend == "claude" else 0
    if want > 0 or proposals is not None:
        if proposals is None:
            report("generate", 0, want, Step(backend=s.rerank_backend))
            try:
                proposals = generate(ctx, want, s.llm_model)
            except Exception as e:
                print(f"warning: clue proposals skipped ({type(e).__name__}: {e})", file=sys.stderr)
                proposals = []
        rng = np.random.default_rng(s.seed + 1)
        by_word = {c.word: c for c in results}
        for w in proposals:
            if w in have or w in s.exclude or not is_legal(w, ctx.words):
                continue
            if w in by_word:  # the vectors found it too, just not near the top
                pool.append(by_word[w])
            else:
                pool.append(_vector_clue(solver, w, ctx, s, rng))
            have.add(w)
            proposed.add(w)

    if judgments is None:
        try:
            clues = [c.word for c in pool]
            report("rerank", 0, len(clues), Step(backend=s.rerank_backend))
            if s.rerank_backend == "kev":
                judgments = kev_judge(clues, ctx.words, s.kev_url, s.kev_model)
            else:
                judgments = judge_many(clues, ctx.words, s)
        except Exception as e:  # keep the solver usable offline or without a key
            print(f"warning: {s.rerank_backend} rerank skipped ({type(e).__name__}: {e})", file=sys.stderr)
            return results

    rng = np.random.default_rng(s.seed)
    out = []
    for c in pool:
        j = judgments.get(c.word)
        if j is None or not j["legal"]:
            continue
        llm = np.array([j["relatedness"].get(w, 0) for w in ctx.words], float) * LLM_SIM_PER_POINT
        if c.word in solver.v.index:
            vec = solver.similarity(np.array([solver.v.index[c.word]]), ctx.words, s.nb_weight)[0]
            row = s.llm_weight * llm + (1 - s.llm_weight) * vec
        else:  # a proposal the vectors don't know: Claude's reading alone
            row = llm
        rescored = solver._score(c.word, row, c.margin, ctx, s, rng)
        note = ("proposed by Claude; " if c.word in proposed else "") + j["note"]
        out.append(replace(rescored, vector_ev=c.ev, note=note))
    if not out:
        print(f"warning: {s.rerank_backend} rerank judged every clue illegal; "
              "showing the vector ranking", file=sys.stderr)
        return results
    out.sort(key=lambda c: (-c.score, -c.vector_ev))
    return out


def _vector_clue(solver, word, ctx, s, rng):
    """A Clue for a word Claude proposed, scored by the vector guesser like the
    rest (EV 0 and margin 0 if the vectors don't know the word)."""
    from .solver import Clue

    if word not in solver.v.index:
        return Clue(word=word, n=ctx.n, targets=[], ev=0.0, p_all=0.0, p_assassin=0.0,
                    exp_correct=0.0, margin=0.0, nearest_danger="-",
                    rarity=solver.rarity(word, s))
    row = solver.similarity(np.array([solver.v.index[word]]), ctx.words, s.nb_weight)[0]
    team = ctx.team
    nth = np.sort(row[team])[::-1][ctx.n - 1]
    danger = (row[~team] + ctx.bump[~team]).max() if (~team).any() else -1.0
    return solver._score(word, row, float(nth - danger), ctx, s, rng)
