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

Ask for a clue that targets three words:

```bash
python -m codenames_solver examples/board1.json --n 3
```

`--risk` sets the assassin penalty (higher is safer), and `--exclude` skips clue words.
