# Codenames decision model

A clue-giving bot for the board game [Codenames](https://officialgamerules.org/game-rules/codenames/). It plays the spymaster, not the guesser.

## Goal

Given the full board (every word and its assignment), produce the best possible one-word clue.

Game theory decisions are inputs, not something the bot works out. The main one is how many words to target this turn.

## Status

Early prototype. It scores clues with word vectors and a simulated guesser. Some suggestions are still weak.

## Usage

Install the dependencies, then build the word vectors. This downloads GloVe and ConceptNet Numberbatch once and writes a file of about 142 MB to `data/`, which is not committed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_vectors.py
```

### Terminal interface

Start it with `python -m codenames_solver` (or `codenames` after `pip install -e .`). It is terminal only. Type commands with or without the `/codenames` prefix:

```text
codenames> /codenames new_board          # 25 words left to right, top to bottom, then 25 letters
codenames> /codenames guess 3            # clues aimed at 3 of your words
codenames> /codenames guess 2 --team b --risk 20 --exclude sea,water
codenames> /codenames guess 3 --rerank   # have Claude review the clues (see LLM rerank below)
codenames> /codenames guess 3 --rerank --backend kev   # same, with a local Kev server
codenames> /codenames team b             # be the blue spymaster from now on (default red)
codenames> /codenames reveal nurse, dog  # mark words as covered
codenames> /codenames save_board boards/game1.txt
codenames> /codenames load_board boards/game1.txt
codenames> /codenames help
```

Assignments are `r` (red), `b` (blue), `x` (assassin) and `i` (innocent). Enter them one per line or several on a line (`rrbix`, `r r b i x`).

Piped input works the same way, with no prompts. Blank lines and lines starting with `#` are skipped, and the exit code is 1 if any command failed:

```bash
python -m codenames_solver < tests/sessions/01_prototype.txt
```

The word vectors load on the first `guess`, which takes about 20 seconds.

Run the interface tests (no word vectors needed) with `python -m unittest discover tests`.

### One-off clue from a JSON board

Ask for a clue that targets three words:

```bash
python -m codenames_solver examples/board1.json --n 3
```

`--risk` sets the assassin penalty (higher is safer), and `--exclude` skips clue words.

### LLM rerank

Word vectors sometimes link words no person would (AIRPORT for PLANE, PILOT and HOSPITAL). Add `--rerank` to have Claude review the 20 best vector clues:

```bash
ant auth login   # or set ANTHROPIC_API_KEY
python -m codenames_solver examples/board1.json --n 3 --rerank
```

Claude plays an operative who can't see the colors. For each clue it says whether the clue is legal and fair (catching rhymes, homonym tricks and obscure words), and scores how strongly a person would link it to every board word, 0 to 10. Those scores are blended with vector similarity (`--llm-weight`, default 0.7) and run through the same guesser simulation, so the reranked clues still show expected payoff and assassin risk. Each clue also shows its vectors-only EV and Claude's one-line reading. `--rerank-top` sets how many clues Claude reviews. If the API call fails, the vector ranking prints with a warning. It makes one Claude Opus 5.5 call per solve.

#### Run the rerank locally with Kev

[Kev](https://github.com/jaredpalmer/kev) is a family of small open decision models that answer yes/no and rating questions with calibrated probabilities. `--backend kev` sends the rerank to a Kev server on your own machine instead of Claude, so it needs no API key and nothing leaves your computer.

Start Kev in its own terminal (Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/); on Apple Silicon it runs on MLX). Don't `pip install kev`: that name on PyPI is an unrelated package.

```bash
git clone https://github.com/jaredpalmer/kev.git && cd kev
uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

Kev-4B wants a 32 GB Mac. On a smaller one use `jaredpalmer/kev-0.8b`, which is faster but much less accurate. The first run downloads the weights. Then, in this repo:

```bash
python -m codenames_solver examples/board1.json --n 3 --rerank --backend kev
```

`--kev-url` points at a server elsewhere (default `http://127.0.0.1:8009`). Kev gets the same two questions Claude does, asked one at a time: a yes/no on whether the clue is legal and fair, and for each board word a rating on Claude's 0-10 rubric (no link 0, a stretch 4, a clear link 7, the obvious guess 10). Relatedness is the expected rating under Kev's probabilities. Kev's legality answer is shown in each clue's note but doesn't drop clues: on board 1 it gave all 20 reviewed clues between 27% and 49%, and in a separate check it rated the illegal PLANES (53%) above the fair FOREST (35%), so the built-in rules in `rules.py` do the filtering. That means Kev won't catch rhymes or obscure words the way Claude does. Kev doesn't write free text, so the note shows the legality probability and the three words Kev links most strongly. If a rerank ever drops every clue, the vector ranking prints with a warning. It makes one request per reviewed clue; Kev caches the board, so later clues only pay for their questions.
