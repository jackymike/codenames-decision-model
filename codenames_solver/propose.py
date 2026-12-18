"""LLM clue proposals: let the language model suggest clues of its own.

The rerank (rerank.py) can only reorder clues the word vectors found.  When
the vectors never surface a clue a person would give (FLIGHT for PILOT and
PLANE, say), no amount of reviewing brings it back.  This step asks the LLM,
as spymaster, for clues of its own, each with the team words it aims at and
a short reason per target ("pilots fly planes").

A proposal is never trusted as is.  Two failure modes from LLM spymasters in
Codenames benchmarks (arXiv 2412.11373) are leaning on one word (PICNIC 2 for
PLATE, TRUNK and BEACH) and drifting close to the assassin (SPARK 2 with BOLT
as the assassin).  So every proposal goes through:

1. rules.py, like any clue (board words, their forms, sound-alikes);
2. the reason check: a target the model gives no real reason for is dropped,
   and the clue's count is how many targets are left;
3. the rerank reviewer, a separate call that plays an operative who cannot
   see the colors and rates every board word, so a trap near the assassin
   shows up even when the proposer missed it;
4. the same Monte Carlo guesser as every other clue, so it carries EV,
   all-n odds and assassin risk.

Backends match the rerank: "claude" (needs ANTHROPIC_API_KEY or
`ant auth login`) and "ollama" (any local model, default qwen3:latest).  Kev
only answers yes/no and rating questions, so it can't propose; with Kev as the
backend proposals come from Claude.
"""
import json

PROPOSE_SYSTEM = """You are the spymaster in the board game Codenames.

You see which words are your team's, the opponent's, neutral, and the
assassin. Suggest one-word clues that ordinary players would follow.

For each clue give:
- clue: one English word. Not a board word, not part of one, not a form of
  one (plural, tense, compound, same root). A well-known one-word name
  (a person, place, brand or title) is allowed; part of a longer name is
  not (ANGELES). A word most adults know.
- targets: the team words it points to, strongest first, each with a short
  reason a player would see ("pilots fly planes"). Only include a target if
  most players would make that link on their own. 1 to 4 targets.
- risk: the non-team word most likely to be guessed by mistake, or "none".

Look past plain meaning too. Players also follow second-order links: a common
phrase or compound (FOUNTAIN for PEN, SPELLING for BEE), a brand or product
(KLEENEX for NOSE and BOX, through the tissue box), an idiom (BUCKET for
KICK), a person (NEWTON for APPLE and FORCE), or a film or book title. These
are often the only way to join words that mean nothing alike.

Before choosing, go through the pairs of your team words one by one, and for
each pair ask what single thing connects both: a brand, a product, a phrase,
an idiom, a person, a title. Keep the bridges most players would see. For such
a target, say the bridge in the reason ("Kleenex comes in a box"). Include a
few of these whenever the board allows.

Prefer clues where every target is a clear, everyday link over clues that
cover more words with weak links. Stay well away from the assassin: if the
clue could make a player think of it at all, choose another clue. Give a
mix: some safe one- and two-word clues and some bolder three-word clues.
Give different clue words, not variations of one."""

MAX_REASON_WORDS = 12
PROMPT_VERSION = "bridges-1"  # part of the cache key: a new prompt asks again
MAX_PAIRS = 15  # 6 team words; with more, the model picks the pairs to look at


def team_pairs(team):
    """Every pair of team words, or None when there are too many to list."""
    from itertools import combinations
    pairs = list(combinations([w.upper() for w in team], 2))
    return pairs if len(pairs) <= MAX_PAIRS else None


def _schema(team_words):
    target = {"type": "object",
              "properties": {"word": {"type": "string", "enum": team_words},
                             "why": {"type": "string"}},
              "required": ["word", "why"], "additionalProperties": False}
    entry = {"type": "object",
             "properties": {"clue": {"type": "string"},
                            "targets": {"type": "array", "items": target},
                            "risk": {"type": "string"}},
             "required": ["clue", "targets", "risk"], "additionalProperties": False}
    # bridges come first, so the model looks at each pair before writing clues
    bridge = {"type": "object",
              "properties": {"pair": {"type": "string"},
                             "bridge": {"type": "string"},
                             "why": {"type": "string"}},
              "required": ["pair", "bridge", "why"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"bridges": {"type": "array", "items": bridge},
                           "clues": {"type": "array", "items": entry}},
            "required": ["bridges", "clues"], "additionalProperties": False}


def _prompt(board, count):
    def line(label, role):
        return f"{label}: " + (", ".join(w.upper() for w in board.get(role, [])) or "(none)")
    pairs = team_pairs(board.get("team", []))
    if pairs:
        ask = ("First, for each of these pairs of your team words, give one bridge most"
               " players would see (a brand, product, phrase, idiom, person or title"
               " that connects both), or \"none\":\n"
               + "\n".join(f"- {a} + {b}" for a, b in pairs))
    else:
        ask = (f"First, pick the {MAX_PAIRS} most promising pairs of your team words and"
               " give one bridge most players would see for each (a brand, product,"
               " phrase, idiom, person or title that connects both), or \"none\".")
    return "\n".join([line("Your team", "team"), line("Opponent", "opponent"),
                      line("Neutral", "neutral"), line("Assassin", "assassin"),
                      "", ask, "", f"Then suggest {count} clues, using the good bridges."])


def parse(entries, board):
    """Clean the model's proposals: [{"clue", "targets": [(word, why)], "risk"}].

    Targets must be unrevealed team words, each at most once, with a reason
    of at least two words (a bare "yes" or a repeat of the clue is not a
    reason).  A clue left with no targets, or a repeat of an earlier clue, is
    dropped.  The rules check happens in the solver, which knows the board."""
    team = {w.lower() for w in board.get("team", [])}
    out, seen = [], set()
    for e in entries:
        clue = str(e.get("clue", "")).strip().lower()
        if not clue or " " in clue or clue in seen:
            continue
        targets, used = [], set()
        for t in e.get("targets", []):
            w = str(t.get("word", "")).strip().lower()
            why = " ".join(str(t.get("why", "")).split())
            words = why.lower().replace(clue, "").split()
            if w in team and w not in used and len(words) >= 2:
                targets.append((w, " ".join(why.split()[:MAX_REASON_WORDS])))
                used.add(w)
        if not targets:
            continue
        seen.add(clue)
        out.append({"clue": clue, "targets": targets[:4],
                    "risk": str(e.get("risk", "")).strip().lower()})
    return out


def propose_claude(board, count, model, client=None, effort="medium"):
    import anthropic
    client = client or anthropic.Anthropic()
    team = [w.upper() for w in board["team"]]
    resp = client.messages.create(
        model=model, max_tokens=8000, system=PROPOSE_SYSTEM,
        messages=[{"role": "user", "content": _prompt(board, count)}],
        output_config={"effort": effort,
                       "format": {"type": "json_schema", "schema": _schema(team)}})
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"LLM stopped early: {resp.stop_reason}")
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)["clues"]


def propose_ollama(board, count, url, model, post=None, timeout=600):
    from .rerank import _post_json
    post = post or _post_json
    team = [w.upper() for w in board["team"]]
    body = {"model": model, "stream": False, "think": False, "format": _schema(team),
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": PROPOSE_SYSTEM},
                         {"role": "user", "content": _prompt(board, count)}]}
    resp = post(url.rstrip("/") + "/api/chat", body, timeout)
    if resp.get("error"):
        raise RuntimeError(resp["error"])
    return json.loads(resp["message"]["content"])["clues"]


def propose(board, s, client=None, post=None):
    """Ask the backend in `s.rerank_backend` for `s.propose_count` clues; returns parse()'s list.
    `board` is the solver's board dict with only unrevealed words in it."""
    from . import llmcache
    backend = "ollama" if s.rerank_backend == "ollama" else "claude"
    model = s.ollama_model if backend == "ollama" else (s.propose_model or s.llm_model)
    effort = s.propose_effort or s.llm_effort
    k = llmcache.key("propose", PROMPT_VERSION, backend, model, effort, s.propose_count,
                     *(",".join(sorted(board.get(r, []))) for r in ("team", "opponent", "neutral", "assassin")))
    raw = llmcache.get(s.llm_cache, k)
    if raw is None:
        if backend == "ollama":
            raw = propose_ollama(board, s.propose_count, s.ollama_url, s.ollama_model, post=post)
        else:
            raw = propose_claude(board, s.propose_count, model, client=client, effort=effort)
        llmcache.put(s.llm_cache, {k: raw})
    return parse(raw, board)


def note(p):
    """One line for the clue table: the proposer's reasons."""
    return "proposed: " + "; ".join(f"{w.upper()} ({why})" for w, why in p["targets"])
