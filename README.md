# Codenames decision model

A clue-giving bot for the board game [Codenames](https://officialgamerules.org/game-rules/codenames/).

## Goal

Given the full board (every word and its assignment), produce the best possible one-word clue.

Game theory decisions are inputs, not something the bot works out. The main one is how many words to target this turn.

## Status

Early prototype. It scores clues with word vectors and a simulated guesser, and its weights are tuned on the test boards (see Measuring clue quality). Some suggestions are still weak.

## Usage

Install the dependencies, then build the word vectors. This downloads GloVe and ConceptNet Numberbatch once and writes a file of about 146 MB to `data/`, which is not committed. If you built it before the clue dictionary was added, rebuild it so the rarer dictionary words get vectors.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_vectors.py
```

### Terminal interface

Start it with `python -m codenames_solver` (or `codenames` after `pip install -e .`). It runs entirely in the terminal. A panel is pinned to the top of the screen: a small Codenames logo beside the loaded board, your team and the words left, what the model is doing right now, and the board itself with a bar under each word for how strongly the clue in focus pulls it, next to the best clues so far. Commands and their output scroll underneath it, in a ruled input box with a hint line. On terminals smaller than 84x24 (or with `CODENAMES_NO_PIN=1`) the panel becomes a one-time header and the live view shows below the command instead. `load` with no file opens an arrow-key list of saved boards, and `team` with no argument opens a red/blue picker.

![The start screen](docs/start.svg)

![The terminal interface: a colored 5x5 board and a ranked clue table](docs/screenshot.svg)

While a `guess` runs, a live view shows the model thinking: the clue it is testing right now, a bar for how strongly that clue pulls each board word (vector similarity, colored by the word's team, with the targets and the biggest danger marked), and a leaderboard of the best clues so far. It clears once the final clues print. Add `--watch` to spread the search over about 8 seconds so you can follow it.

![The live view while the solver thinks](docs/thinking.svg)

Type commands on their own. The `/codenames` prefix still works if you prefer it.

```text
❯ new_board               # 25 words left to right, top to bottom, then 25 colors (alias: new)
❯ guess 3                 # clues aimed at 3 of your words
❯ guess 2 --team b --risk 20 --exclude sea,water
❯ guess 3 --watch         # slow the live view down so you can follow the search
❯ guess 3 --rerank        # have Claude review the clues (see LLM rerank below)
❯ guess 3 --rerank --backend kev   # same, with a local Kev server
❯ win                     # each team's chance of winning this board
❯ win --games 1000 --first b
❯ team b                  # be the blue spymaster from now on (default red)
❯ reveal nurse, dog       # mark words as guessed (alias: remove, cover)
❯ edit 12 sword           # change the word at square 12 (1-25, left to right, top to bottom)
❯ edit 3,2 b              # change the color at row 3, col 2
❯ edit 25 ice cream r     # change both
❯ save_board boards/game1.txt   # (alias: save)
❯ load_board boards/game1.txt   # (alias: load; with no file, pick from a list)
❯ show                    # print the board
❯ clear                   # clear the screen, like the shell's clear
❯ about                   # how the model picks clues, step by step
❯ help
```

While entering a board, type `cancel` or press Ctrl-C to stop. Ctrl-C during a `guess` cancels that search, and Ctrl-D or `quit` exits.

Assignments are `r` (red), `b` (blue), `x` (assassin) and `i` (innocent). Enter them one per line or several on a line (`rrbix`, `r r b i x`).

Piped input works the same way, with no prompts. Blank lines and lines starting with `#` are skipped, and the exit code is 1 if any command failed:

```bash
python -m codenames_solver < tests/sessions/01_prototype.txt
```

Piped runs use a plain text look so the output is easy to diff. To get the plain look in a terminal too, set `CODENAMES_PLAIN=1`; to skip the logo animation, set `CODENAMES_NO_ANIM=1`.

Up and down arrows bring back earlier commands, including from past sessions (saved in `~/.codenames_history`).

The word vectors load on the first `guess`, which takes about 20 seconds.

Run the interface and clue-rule tests (no word vectors needed) with `python -m unittest discover tests`.

### Win percentage

`win` estimates each team's chance of winning from the current board. When one team's words fall into tight groups (PILOT, PLANE, FLIGHT) its spymaster can clear two or three a turn, and the other team has to go one at a time, so the board itself favors a side.

It plays the board out 300 times (`--games`) with the solver as spymaster for both teams. Each turn the spymaster gives the clue and count (1 to 4) with the best expected payoff, using the same vectors, guesser model and familiarity penalty as `guess`, and simulated operatives guess until they miss, pass or reach the count. Their first guess each turn is compulsory, as in the rules. A team wins when its last word is revealed and loses if it reveals the assassin. The team with more words goes first unless you set `--first r|b`; `--risk` and `--temperature` work as in `guess`. It starts from the current position, so revealed words stay revealed.

```text
win percentage over 300 simulated games (red goes first):
  red    63% ±5%   9 words | 1.47 found per turn | assassin 1% | opens AIRPORT 4
  blue   37% ±5%   8 words | 1.32 found per turn | assassin 0% | opens YANGTZE 2
  about 10.8 turns per game. Red is favoured.
```

"found per turn" is the grouping signal: how many of its own words a team reveals per clue on average. The ± is sampling noise at 95%, not model error. The simulated operatives read the board through the same word vectors as the spymaster, so they are better at guessing than people and the absolute numbers run high; the gap between the teams is the useful part. It takes about 10 seconds after the vectors load. The code is in `codenames_solver/winprob.py`.

### One-off clue from a JSON board

Ask for a clue that targets three words:

```bash
python -m codenames_solver examples/board1.json --n 3
```

`--risk` sets the assassin penalty (higher is safer), and `--exclude` skips clue words.

### Measuring clue quality

`scripts/benchmark.py` runs the solver on the 10 boards in `tests/boards/` at 1, 2 and 3 targets and scores the top clues against each board's hand-picked good clues and avoid list. It also counts obscure clue words, stretched targets and sound-alikes. It takes about 40 seconds:

```bash
python scripts/benchmark.py                                   # current settings, with a per-board table
python scripts/benchmark.py --baseline -q                     # the weights before tuning
python scripts/benchmark.py --grid temperature=0.04,0.05 stop_sim=0.3,0.35   # try combinations
```

| Metric | What it counts | Before tuning | Now |
|---|---|---|---|
| good | boards where a hand-picked good clue is in the top 10 | 27% | 53% |
| MRR | how high that good clue ranks (1 = top pick) | 0.12 | 0.24 |
| avoid | top-3 clues on the board's avoid list | 4% | 4% |
| obscure | top-3 clues most players may not know (KATYUSHA, MINKE) | 30% | 1% |
| stretch | top-3 clues with a barely linked target | 2% | 3% |
| soundalike | clues that sound like a board word (BEECH for BEACH) | 0% | 0% |

"Before tuning" runs the old weights with the new legality rules, so sound-alikes are already blocked there. The labels are a few judgments per board, so small differences are noise.

What the solver does now:

- **Sound-alikes are illegal.** A clue pronounced exactly like a board word or part of one (BEECH with BEACH, KNIGHT with NIGHT) is dropped, using the CMU Pronouncing Dictionary. Irregular plurals (MICE for MOUSE) are caught as forms of the board word.
- **No proper nouns, and a bigger dictionary.** Clue words come from [`wordlists/clue_words.txt`](wordlists/clue_words.txt), 49,449 common English words: real dictionary words (Hunspell US/GB/CA/AU English or WordNet, in lowercase) with names, places, brands, days, months and nationalities removed. Words that are both a name and a common word are kept only when the common sense holds up: TURKEY, APPLE, BILL and MARCH stay, JOHN, CHINA and AMAZON go. Before this, about 8,700 of the 38,600 candidate clues were proper nouns, and MARS, JUPITER, YANKEES and CNN reached the top 10 on the test boards. `scripts/build_clue_words.py` rebuilds the list and explains the rules; [`wordlists/clue_overrides.txt`](wordlists/clue_overrides.txt) holds hand fixes (`+word` to keep, `-word` to drop).
- **Familiar words win.** Clue words must have a [wordfreq](https://github.com/rspeer/wordfreq) Zipf frequency of at least 2.0 (it was 2.7; the benchmark scores the same at both, and 2.0 makes room for words like FLAPJACK, WOODCHUCK and HABERDASHERY). Below 3.5 a clue loses 0.5 EV per Zipf point when ranking, shown as `uncommon word` in the output. That keeps KATYUSHA and MINKE out and pushes rarer words below everyday ones. The old 40,000-word cutoff used news-text frequency, so it let those in while shutting out everyday words like WOOF.
- **The guesser can pass.** The simulated operative now has a "stop" option at similarity 0.35, so a clue whose last target is only weakly linked often ends the turn early instead of scoring as a sure hit. That pushes stretched targets down.
- **A more literal guesser.** Temperature stays at 0.05; the sweep found noisier guessers (0.08, 0.12) made the ranking worse.

The vector blend (Numberbatch 0.65) and the opponent penalty (1.0) were swept too and kept. The rerank blend (`--llm-weight 0.7`) wasn't tuned, because it needs a Claude or Kev call per board.

Two weak spots remain on the test boards, and both come from the word vectors, so `--rerank` is the fix for them: AIRPORT is still the top 3-clue on board 1 (vectors put HOSPITAL close to it), and BURN and BURNING still lead the fire cluster on board 6 even though VOLCANO is the assassin.

### LLM rerank

Word vectors sometimes link words no person would (AIRPORT for PLANE, PILOT and HOSPITAL). Add `--rerank` to have Claude review the 20 best vector clues:

```bash
cp .env.example .env    # then put your key after ANTHROPIC_API_KEY= in .env
python -m codenames_solver examples/board1.json --n 3 --rerank
```

The solver reads `.env` at startup, from the current directory or the repo root. `.env` is gitignored, so the key stays out of the repo; `.env.example` is the committed template. A variable already set in your shell wins over the file, and `ant auth login` also works if you leave the key empty.

Claude plays an operative who can't see the colors. For each clue it says whether the clue is legal and fair (catching rhymes, homonym tricks and obscure words), and scores how strongly a person would link it to every board word, 0 to 10. Those scores are blended with vector similarity (`--llm-weight`, default 0.7) and run through the same guesser simulation, so the reranked clues still show expected payoff and assassin risk. Each clue also shows its vectors-only EV and Claude's one-line reading. `--rerank-top` sets how many clues Claude reviews. If the API call fails, the vector ranking prints with a warning. It makes one Claude Opus 5.5 call per solve.

#### Deep mode: more Claude calls for better clues

`--deep` (on `guess` or a one-off solve) trades speed and API cost for clue quality:

```bash
red codenames ❯ guess 2 --deep
python -m codenames_solver examples/board1.json --n 2 --deep
```

- **Claude reviews 120 vector clues instead of 20.** On the test boards a hand-picked good clue is in the vector top 20 for 10 of 15 boards, the top 100 for 11, and the top 200 for 13. The review runs in parallel batches of 20 (`rerank_batch`).
- **Claude proposes 30 clues of its own.** As the spymaster who sees the colors, it can suggest clues the vectors rank too low: on the test boards ROAR (LION, TIGER) ranks 237th and BREAKFAST (TOASTER, KETTLE) 350th. They go through the same legality rules, the same blind review and the same guesser simulation, and show `proposed by Claude` in the note.
- `--judge-samples 2` asks for independent reviews of every batch and averages them. `--rerank-top` and `--propose` override the deep defaults.

A deep solve makes up to 8 review calls and 1 proposal call to Claude Opus 5.5, in parallel, so it takes about as long as the slowest call. Deep mode needs the Claude backend; with `--backend kev` it only widens the review.

`python scripts/benchmark.py --deep` scores deep mode on the test boards. It calls Claude for about 30 solves and keeps the answers in `data/llm_cache.json`, so reruns and `--set llm_weight=...` sweeps only pay for new clues.

#### What didn't help

Spending more compute on the word vectors did not find better clues on the test boards (score +0.68 now; differences under about 0.06 are noise, since 20,000 simulations instead of 4,000 alone moves it by that much):

| Tried | Score |
|---|---|
| shortlist 1,000 clues instead of 300 | +0.68 (same top 10) |
| 20,000 simulations per clue instead of 4,000 | +0.62 |
| adding fastText, word2vec (Google News) or GloVe-300 to the blend | +0.49 to +0.68 |
| scoring each clue against 6 guessers (one per embedding) and averaging | +0.43 |
| the same, keeping the worst guesser's EV | +0.17 |
| hubness correction (CSLS) on similarities | +0.10 to +0.68 |

The vectors already rank the good clue first or near it when they know the link, and when they don't, no blend of vectors does either. That's why the extra compute goes to Claude.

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

`--kev-url` points at a server elsewhere (default `CODENAMES_KEV_URL` from `.env`, else `http://127.0.0.1:8009`). Kev gets the same two questions Claude does, asked one at a time: a yes/no on whether the clue is legal and fair, and for each board word a rating on Claude's 0-10 rubric (no link 0, a stretch 4, a clear link 7, the obvious guess 10). Relatedness is the expected rating under Kev's probabilities. Kev's legality answer is shown in each clue's note but doesn't drop clues: on board 1 it gave all 20 reviewed clues between 27% and 49%, and in a separate check it rated the illegal PLANES (53%) above the fair FOREST (35%), so the built-in rules in `rules.py` do the filtering. That means Kev won't catch rhymes or obscure words the way Claude does. Kev doesn't write free text, so the note shows the legality probability and the three words Kev links most strongly. If a rerank ever drops every clue, the vector ranking prints with a warning. It makes one request per reviewed clue; Kev caches the board, so later clues only pay for their questions.
