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
"""
import json
import sys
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


def rerank(solver, results, ctx, s, judgments=None):
    """Rescore the best `s.rerank_top` vector clues with Claude's judgments.

    `judgments` can be passed in (same shape as `judge()` returns) for tests or
    caching; otherwise the backend in `s.rerank_backend` is asked."""
    pool = results[: s.rerank_top]
    if judgments is None:
        try:
            clues = [c.word for c in pool]
            if s.rerank_backend == "kev":
                judgments = kev_judge(clues, ctx.words, s.kev_url, s.kev_model)
            else:
                judgments = judge(clues, ctx.words, s.llm_model)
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
        vec = solver.similarity(np.array([solver.v.index[c.word]]), ctx.words, s.nb_weight)[0]
        row = s.llm_weight * llm + (1 - s.llm_weight) * vec
        rescored = solver._score(c.word, row, c.margin, ctx, s, rng)
        out.append(replace(rescored, vector_ev=c.ev, note=j["note"]))
    if not out:
        print(f"warning: {s.rerank_backend} rerank judged every clue illegal; "
              "showing the vector ranking", file=sys.stderr)
        return results
    out.sort(key=lambda c: (-c.score, -c.vector_ev))
    return out
