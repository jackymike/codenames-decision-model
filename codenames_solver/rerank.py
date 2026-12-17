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

Credentials come from the environment: `ant auth login`, or ANTHROPIC_API_KEY.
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
  it only works as a rhyme or by spelling; or it is too obscure for an ordinary
  adult player to know. Otherwise true.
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


def rerank(solver, results, ctx, s, judgments=None):
    """Rescore the best `s.rerank_top` vector clues with Claude's judgments.

    `judgments` can be passed in (same shape as `judge()` returns) for tests or
    caching; otherwise Claude is called."""
    pool = results[: s.rerank_top]
    if judgments is None:
        try:
            judgments = judge([c.word for c in pool], ctx.words, s.llm_model)
        except Exception as e:  # keep the solver usable offline or without a key
            print(f"warning: LLM rerank skipped ({type(e).__name__}: {e})", file=sys.stderr)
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
    out.sort(key=lambda c: (-c.ev, -c.vector_ev))
    return out
