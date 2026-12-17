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
