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

Three backends judge the clues (`Settings.rerank_backend`):

- "claude" (default): one Claude call per solve.  Credentials come from the
  environment: ANTHROPIC_API_KEY (set in the shell or in .env; see .env.example),
  or `ant auth login`.
- "kev": a local Kev server (github.com/jaredpalmer/kev), a small decision
  model that answers yes/no and rating questions with probabilities.  See
  kev_judge() below.  Nothing leaves your machine and no key is needed.
- "ollama": any chat model you run with Ollama (default qwen3:latest).  It gets
  the same prompt as Claude, one clue per request; see ollama_judge() below.  Also
  local and keyless.
"""
import json
import sys
from dataclasses import replace

import numpy as np

# One point on Claude's 0-10 scale, in vector-similarity units.  A 10 maps to
# 0.6, about what Numberbatch gives a strong link (PHYSICIAN-NURSE).
LLM_SIM_PER_POINT = 0.06

SYSTEM_FULL = """You help a Codenames spymaster bot by playing a typical field operative.

You see the unrevealed board words but not their colors. For each candidate clue:

- legal: false if the clue breaks the Codenames clue rules or is unfair: it is a
  board word, part of one, or a form of one (plural, tense, compound, same root);
  it only works as a rhyme or by spelling; it is part of a multi-word name (ANGELES
  for Los Angeles, YORK for New York); or it is too obscure for an ordinary adult
  player to know. One-word proper nouns (PARIS, EINSTEIN, NIKE) are legal.
  Otherwise true.
- relatedness: for EVERY board word, an integer 0-10 for how strongly an ordinary
  player would connect that word to the clue. 10 = the obvious first guess,
  7 = a clear link most players see, 4 = a stretch some players would try,
  0 = no link. Judge the way people actually play, not dictionary trivia or
  word co-occurrence. Give the same word the same score whatever the other words.
- note: one short line on how a player would read the clue, naming the words it
  points to and any trap.

Return one entry per clue, in the order given."""

# Claude lists only the words it links (most of a board scores 0), which cuts
# its output several times; the local backends keep the full per-word scores.
SYSTEM = """You help a Codenames spymaster bot by playing a typical field operative.

You see the unrevealed board words but not their colors. For each candidate clue:

- legal: false if the clue breaks the Codenames clue rules or is unfair: it is a
  board word, part of one, or a form of one (plural, tense, compound, same root);
  it only works as a rhyme or by spelling; it is part of a multi-word name (ANGELES
  for Los Angeles, YORK for New York); or it is too obscure for an ordinary adult
  player to know. One-word proper nouns (PARIS, EINSTEIN, NIKE) are legal.
  Otherwise true.
- links: the board words an ordinary player would connect to the clue, each
  with an integer score: 10 = the obvious first guess, 7 = a clear link most
  players see, 4 = a stretch some players would try. List only words scoring 3
  or more; every word you leave out counts as 0 (no link). Judge the way people
  actually play, not dictionary trivia or word co-occurrence. Give the same word
  the same score whatever the other words.
- note: one short line on how a player would read the clue, naming the words it
  points to and any trap.

Return one entry per clue, in the order given."""


def _schema(board_words):
    link = {"type": "object",
            "properties": {"word": {"type": "string", "enum": list(board_words)},
                           "score": {"type": "integer"}},
            "required": ["word", "score"], "additionalProperties": False}
    entry = {"type": "object",
             "properties": {"clue": {"type": "string"},
                            "legal": {"type": "boolean"},
                            "note": {"type": "string"},
                            "links": {"type": "array", "items": link}},
             "required": ["clue", "legal", "note", "links"],
             "additionalProperties": False}
    return {"type": "object",
            "properties": {"clues": {"type": "array", "items": entry}},
            "required": ["clues"],
            "additionalProperties": False}


def _parse_entry(e):
    """One clue's answer as {"legal", "note", "relatedness": {word: 0-10}}.  Claude
    answers with "links" (only the words it links; the rest are 0), older or
    local answers with a full "relatedness" map."""
    if "links" in e:
        pairs = [(l["word"], l["score"]) for l in e["links"]]
    else:
        pairs = e["relatedness"].items()
    rel = {}
    for w, v in pairs:
        w = str(w).lower()
        rel[w] = max(rel.get(w, 0), max(0, min(10, int(v))))
    return {"legal": e["legal"], "note": e["note"], "relatedness": rel}


def complete_entries(text):
    """The clue entries already complete in a partial JSON answer
    ({"clues": [{...}, {...}, ...), for showing progress while it streams."""
    i = text.find("[")
    if i < 0:
        return []
    dec, out, i = json.JSONDecoder(), [], i + 1
    while True:
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        try:
            e, i = dec.raw_decode(text, i)
        except ValueError:
            return out
        if isinstance(e, dict) and "clue" in e:
            out.append(e)


def judge(clues, board_words, model, client=None, on_clue=None, effort="medium"):
    """Ask Claude about each clue.  Returns {clue: {"legal", "note", "relatedness"}}
    with relatedness as {board_word: 0-10}.

    The answer is streamed; on_clue(clue, judgment) is called as each clue's
    entry completes, so a front end can show the review as it happens.  The
    returned judgments come from the final message, not the partial stream."""
    import anthropic

    client = client or anthropic.Anthropic()
    user = ("Board words: " + ", ".join(w.upper() for w in board_words)
            + "\n\nCandidate clues: " + ", ".join(c.upper() for c in clues))
    seen = 0
    with client.beta.messages.stream(
        model=model,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort,
                       "format": {"type": "json_schema", "schema": _schema(board_words)}},
        # If a safety classifier declines, retry on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    ) as stream:
        text = ""
        for chunk in stream.text_stream:
            text += chunk
            if on_clue is None or "}" not in chunk:
                continue
            done = complete_entries(text)
            for e in done[seen:len(clues)]:
                try:
                    on_clue(e["clue"].lower(), _parse_entry(e))
                except (KeyError, TypeError, ValueError):
                    pass  # a malformed partial entry; the final message decides
            seen = max(seen, min(len(done), len(clues)))
        resp = stream.get_final_message()
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"LLM stopped early: {resp.stop_reason}")
    text = next(b.text for b in resp.content if b.type == "text")
    out = {}
    for e in json.loads(text)["clues"]:
        out[e["clue"].lower()] = _parse_entry(e)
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
             "root); if it only works as a rhyme or by spelling; if it is part of a multi-word "
             "name (ANGELES for Los Angeles); or if it is too obscure for an ordinary adult "
             "player to know. One-word proper nouns like PARIS or EINSTEIN are fair.")
KEV_REL = ("The spymaster says {clue}. How strongly would an ordinary Codenames player "
           "connect the board word {word} to that clue? Judge the way people actually play, "
           "not dictionary trivia or word co-occurrence.")


def kev_judge(clues, board_words, url="http://127.0.0.1:8009", model="kev-latest",
              timeout=120, post=None, on_clue=None):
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
        if on_clue is not None:
            on_clue(clue.lower(), out[clue.lower()])
    return out


BACKEND_NAMES = {"claude": "Claude", "kev": "Kev", "ollama": "Ollama"}


def backend_label(backend, s=None):
    """How the UI names a reviewer: "Claude", "Kev", or "Ollama (qwen3:latest)"."""
    name = BACKEND_NAMES.get(backend, backend or "")
    if backend == "ollama" and s is not None:
        return f"{name} ({s.ollama_model})"
    return name


OLLAMA_NOTE = ("\n\nKeep the note under 15 words. Judge only the one clue you are "
               "given; its scores must not depend on any other clue.")


def _clue_schema(board_words):
    rel = {"type": "object",
           "properties": {w: {"type": "integer"} for w in board_words},
           "required": list(board_words),
           "additionalProperties": False}
    return {"type": "object",
            "properties": {"legal": {"type": "boolean"},
                           "note": {"type": "string"},
                           "relatedness": rel},
            "required": ["legal", "note", "relatedness"],
            "additionalProperties": False}


def ollama_judge(clues, board_words, url="http://localhost:11434", model="qwen3:latest",
                 workers=4, timeout=600, post=None, warn=None, on_clue=None):
    """Ask a local Ollama model about each clue.  Same return shape as judge().

    Uses Ollama's /api/chat with the Claude prompt (SYSTEM_FULL) and a JSON schema
    passed as `format`, so the model is held to valid output.  One clue per
    request: on board 1, qwen3 given 5 clues at once copied scores between
    neighbours (SURGEON got TREE 10 from CARE) and sometimes skipped a clue.
    Up to `workers` requests run at once, which Ollama serves in parallel
    when OLLAMA_NUM_PARALLEL allows (its default on a Mac with enough memory).
    Thinking is off and temperature 0, so scores repeat run to run.

    The model's legality call goes in the note, not used as a gate: qwen3
    passed NURSING with NURSE on the board and rejected fair clues like SURGEON.
    rules.py still blocks board words, their forms and sound-alikes.

    A clue whose request fails is left out with a warning; if every request
    fails the error is raised.  The Ollama server must be running: the Ollama
    app, `ollama serve`, or an open `ollama run <model>` all start it."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    post = post or _post_json
    warn = warn or (lambda m: print(f"warning: {m}", file=sys.stderr))
    words = list(board_words)
    schema = _clue_schema(words)
    board = "Board words: " + ", ".join(w.upper() for w in words)

    def ask(clue):
        body = {"model": model, "stream": False, "think": False, "format": schema,
                "options": {"temperature": 0, "num_ctx": 4096},
                "messages": [{"role": "system", "content": SYSTEM_FULL + OLLAMA_NOTE},
                             {"role": "user", "content": f"{board}\n\nCandidate clue: {clue.upper()}"}]}
        resp = post(url.rstrip("/") + "/api/chat", body, timeout)
        if resp.get("error"):
            raise RuntimeError(resp["error"])
        e = json.loads(resp["message"]["content"])
        rel = {}
        for w, v in e.get("relatedness", {}).items():
            try:
                rel[w.lower()] = max(0, min(10, int(round(float(v)))))
            except (TypeError, ValueError):
                pass
        note = str(e.get("note", "")).strip()
        if e.get("legal") is False:
            note = "[model calls it unfair] " + note
        return {"legal": True, "note": note, "relatedness": rel}

    out, errors = {}, []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {ex.submit(ask, c): c for c in clues}
        for f in as_completed(futures):  # as each answer arrives, for live views
            c = futures[f]
            try:
                out[c.lower()] = f.result()
            except Exception as err:
                errors.append((c, err))
                continue
            if on_clue is not None:
                on_clue(c.lower(), out[c.lower()])
    out = {c.lower(): out[c.lower()] for c in clues if c.lower() in out}  # keep clue order
    if errors and not out:
        raise errors[0][1]
    if errors:
        warn(f"Ollama gave no usable answer for {len(errors)} clue(s), left out: "
             + ", ".join(c.upper() for c, _ in errors))
    return out


def ollama_status(url="http://localhost:11434", model="qwen3:latest", timeout=0.3):
    """For the header: "ready", "no model" (server up, model not pulled) or None (no server)."""
    import urllib.request
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=timeout) as r:
            tags = json.loads(r.read())
    except Exception:
        return None
    names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
    want = model if ":" in model else model + ":latest"
    return "ready" if want in names or model in names else "no model"


def _post_json(url, body, timeout):
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:  # surface the server's own message
        try:
            msg = json.loads(e.read()).get("error") or e.reason
        except Exception:
            msg = e.reason
        raise RuntimeError(f"HTTP {e.code} from {url}: {msg}") from None


def rerank(solver, results, ctx, s, judgments=None, report=None, extra=()):
    """Rescore the best `s.rerank_top` vector clues with Claude's judgments.

    `judgments` can be passed in (same shape as `judge()` returns) for tests or
    caching; otherwise the backend in `s.rerank_backend` is asked.
    report: optional progress callback(stage, done, total, step), as in
    Solver.solve: "rerank" once per clue the reviewer has answered, then
    "rescore" once per clue simulated again with the blended scores.
    extra: clues the LLM proposed (propose.py); they are reviewed whatever
    their vector rank.  One the vectors also found keeps the proposer's note."""
    from .solver import Step
    report = report or (lambda *a: None)
    pool = list(results[: s.rerank_top])
    for p in extra:
        same = next((i for i, c in enumerate(pool) if c.word == p.word), None)
        if same is None:
            pool.append(p)
        else:
            pool[same] = replace(pool[same], note=p.note, proposed=True)
    reviewed = []

    def on_clue(word, j):
        reviewed.append(word)
        report("rerank", len(reviewed), len(pool), Step(
            words=ctx.words, roles=list(ctx.roles), backend=s.rerank_backend,
            reviewed=word, review=j))

    if judgments is None:
        from . import llmcache
        board_key = ",".join(sorted(ctx.words))

        def ckey(word):
            model = {"kev": s.kev_model, "ollama": s.ollama_model}.get(s.rerank_backend, s.llm_model)
            return llmcache.key("review", s.rerank_backend, model, s.llm_effort, board_key, word)

        cached = {}
        for c in pool:
            j = llmcache.get(s.llm_cache, ckey(c.word))
            if j is not None:
                cached[c.word] = j
                on_clue(c.word, j)
        try:
            clues = [c.word for c in pool if c.word not in cached]
            if not clues:
                judgments = {}
            elif s.rerank_backend == "kev":
                judgments = kev_judge(clues, ctx.words, s.kev_url, s.kev_model,
                                      on_clue=on_clue)
            elif s.rerank_backend == "ollama":
                judgments = ollama_judge(clues, ctx.words, s.ollama_url, s.ollama_model,
                                         on_clue=on_clue)
            else:
                judgments = judge(clues, ctx.words, s.llm_model, on_clue=on_clue,
                                  effort=s.llm_effort)
        except Exception as e:  # keep the solver usable offline or without a key
            print(f"warning: {s.rerank_backend} rerank skipped ({type(e).__name__}: {e})", file=sys.stderr)
            return results
        llmcache.put(s.llm_cache, {ckey(w): j for w, j in judgments.items()})
        judgments = {**cached, **judgments}

    rng = np.random.default_rng(s.seed)
    out = []
    skipped = [c.word for c in pool if c.word not in judgments]
    if skipped:
        print(f"warning: the {s.rerank_backend} review left out "
              + ", ".join(w.upper() for w in skipped) + "; they are dropped", file=sys.stderr)
    for k, c in enumerate(pool):  # judgments passed in: show them as reviewed too
        if c.word in judgments and c.word not in reviewed:
            on_clue(c.word, judgments[c.word])
    best = None
    for k, c in enumerate(pool):
        j = judgments.get(c.word)
        if j is None or not j["legal"]:
            report("rescore", k + 1, len(pool), Step(words=ctx.words, dropped=c.word))
            continue
        llm = np.array([j["relatedness"].get(w, 0) for w in ctx.words], float) * LLM_SIM_PER_POINT
        vec = solver.similarity(np.array([solver.v.index[c.word]]), ctx.words, s.nb_weight)[0]
        row = s.llm_weight * llm + (1 - s.llm_weight) * vec
        # with several counts in play, the reviewer's reading can change which
        # count is best for this clue, so score it at each and keep the best
        rescored = max((solver._score(c.word, row, c.margin, replace(ctx, n=n), s, rng)
                        for n in (ctx.counts or (c.n,))), key=lambda r: r.score)
        rescored = replace(rescored, vector_ev=c.ev, proposed=c.proposed,
                           note=(c.note + " | " if c.note else "") + j["note"],
                           vector_rank=k + 1 if not c.proposed or k < s.rerank_top else None)
        out.append(rescored)
        if best is None or rescored.score > best.score:
            best = rescored
        report("rescore", k + 1, len(pool), Step(
            words=ctx.words, roles=list(ctx.roles), clue=rescored, best=best,
            similarity=[float(x) for x in row], vector_similarity=[float(x) for x in vec],
            review=j, backend=s.rerank_backend))
    if not out:
        print(f"warning: {s.rerank_backend} rerank judged every clue illegal; "
              "showing the vector ranking", file=sys.stderr)
        return results
    out.sort(key=lambda c: (-c.score, -c.vector_ev))
    return out
