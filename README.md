# Codenames decision model

A clue-giving bot for the board game [Codenames](https://officialgamerules.org/game-rules/codenames/).

## Goal

Given the full board (every word and its assignment), produce the best possible one-word clue.

How many words to target this turn is worked out too: plain `guess` compares every count by expected value and plays the best one. You can still fix the count yourself (`guess 3`).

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
❯ guess                   # the best clue by expected value, at any count from 2 to 4
❯ guess 3                 # clues aimed at 3 of your words
❯ guess 2 --team b --risk 20 --exclude sea,water
❯ guess 3 --watch         # slow the live view down so you can follow the search
❯ guess 3 --no-propose    # keep the LLM review, skip the LLM's own clue suggestions
❯ guess 3 --no-rerank     # word vectors only: no LLM calls, instant and free
❯ guess 3 --backend kev   # review with a local Kev server (see LLM rerank below)
❯ guess 3 --backend ollama   # review with a model you run in Ollama (qwen3 by default)
❯ evaluate-guess tide      # the EV of your own clue at every count, and how it ranks
❯ evaluate-guess tide 2    # at one count (aliases: evaluate, eval)
❯ win                     # each team's chance of winning this board
❯ win --games 1000 --first b
❯ win --watch             # play the first games slowly so you can follow them
❯ team b                  # be the blue spymaster from now on (default red)
❯ reveal nurse, dog       # mark words as guessed (alias: remove, cover)
❯ edit 12 sword           # change the word at square 12 (1-25, left to right, top to bottom)
❯ edit 3,2 b              # change the color at row 3, col 2
❯ edit 25 ice cream r     # change both
❯ save_board boards/game1.txt   # (alias: save)
❯ load_board boards/game1.txt   # (alias: load; with no file, pick from a list)
❯ show                    # print the board
❯ clear                   # clear the screen, like the shell's clear
❯ options                 # settings menu: rare-word penalty, sound-alikes, defaults (saved)
❯ options rare_penalty 1  # or set one directly; options reset for defaults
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

With the review on (the default), the live view keeps going through the review. While the reviewer answers, the board shows how it reads the clue it just answered for (a bar per word for its 0-10 rating, the words it links at 7 or more marked ◆, and its one-line note), and a side list grows with each clue reviewed, marked fair or unfair, with its strongest links. Claude's answer is streamed so each clue shows as soon as its part arrives; Kev and Ollama report each clue as it comes back. Then the clues are simulated again with the ratings blended in, and the leaderboard shows how far each one moved from its vector rank (↑3, ↓1). The final table says when a clue moved ("up from #5").

### Picking the count

Plain `guess` (no number) tries every count from 2 to 4 and ranks all the clues together by expected value: the average number of your words the operatives turn over, minus what wrong guesses cost, minus the rare-word penalty. A 4 the operatives mostly get beats a 2 they always get (on the assassin-bait test board, BURNING 4 scores +3.87 against +2.95 for BURNING 3). Each clue word shows once, at its best count. When your team has one word left it gives a 1. A count that doesn't pay off loses on its own: the simulated operatives stop on a weak last link, or guess a wrong word, so a stretched 4 scores no better than the 2 inside it.

`guess` with the review works the same way: the reviewer's reading of each clue is scored at every count, and the best one is kept.

It takes about twice as long as `guess 3`, a few seconds after the vectors load.

### Scoring your own clue

`evaluate-guess <clue> [num]` takes a clue you have in mind and scores it with the same model as `guess`: the simulated operatives, the payoff and the rare-word penalty. With a count it scores that count; without one it scores every count from 1 to 4 (capped at the words you have left) and stars the best. With the review on (the default, like `guess`), the reviewer reads your clue once and each count is scored on the blended reading, with the vectors-only EV shown under it.

It then runs `guess`'s vector ranking at the same count(s) and says how your clue compares: the top pick and its score, your gap to it, and where your clue ranks. A clue outside the shortlist gets an approximate rank. The clue is assumed legal, but you get a warning if it matches or contains a visible board word. `--no-compare` skips the ranking, and `--no-rerank`, `--team`, `--risk` and `--backend` work as in `guess`.

```text
> evaluate-guess quill 2 --no-rerank
red spymaster, your clue QUILL 2:
    QUILL 2  -> PEN, BEE   EV +0.98 | all 6% | assassin 0.0% | avg correct 1.03 | watch out: LEPRECHAUN | uncommon word -0.20
vs guess (aiming at 2, vectors only): top pick TOILET 2 -> LAUNDRY, PEN scores +0.89; yours +0.78 (-0.11), ranked #2
```

### Win percentage

`win` estimates each team's chance of winning from the current board. When one team's words fall into tight groups (PILOT, PLANE, FLIGHT) its spymaster can clear two or three a turn, and the other team has to go one at a time, so the board itself favors a side.

It plays the board out 300 times (`--games`) with the solver as spymaster for both teams. Each turn the spymaster gives the clue and count (1 to 4) with the best expected payoff, using the same vectors, guesser model and familiarity penalty as `guess`, and simulated operatives guess until they miss, pass or reach the count. Their first guess each turn is compulsory, as in the rules. A team wins when its last word is revealed and loses if it reveals the assassin. The team with more words goes first unless you set `--first r|b`; `--risk` and `--temperature` work as in `guess`. It starts from the current position, so revealed words stay revealed.

```text
win percentage over 300 simulated games (red goes first):
  red    63% ±5%   9 words | 1.47 found per turn | assassin 1% | opens AIRPORT 4
  blue   37% ±5%   8 words | 1.32 found per turn | assassin 0% | opens YANGTZE 2
  about 10.8 turns per game. Red is favoured.
```

While it runs, the pinned panel shows the game being played: the clue just given, where the operatives went (✓ their own word, ✗ a wrong word, ☠ the assassin), the words already turned over in that game struck through, a bar for how strongly the clue pulls each word, and the running tally with a sparkline of the estimate. Add `--watch` to play the first game at about a second per turn, and the next two a bit faster, before the rest run at full speed.

When it finishes, the interactive look also draws how the estimate settled (red's share after each game, with its shrinking 95% band), how games ended, a histogram of game lengths, and game 1 turn by turn, including the best clue the spymaster weighed for each count on each team's opening turn.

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
- **One-word proper nouns are allowed, multi-word names are not.** Clue words come from [`wordlists/clue_words.txt`](wordlists/clue_words.txt), 62,552 English words: real dictionary words (Hunspell US/GB/CA/AU English or WordNet), including one-word proper nouns like PARIS, EINSTEIN, NIKE, JUPITER and MONDAY, plus names from well-known Wikipedia articles that dictionaries miss (YOUTUBE, RIHANNA, PLAYSTATION, MERKEL, FEDERER). Names that only make sense as part of a longer one (the ANGELES of Los Angeles, HONG and KONG, the YORK of New York) are left out, and so are abbreviations (FEB, CALIF, SGT) and acronyms (NASA, CNN). `scripts/build_clue_words.py` rebuilds the list and explains the rules; [`wordlists/clue_overrides.txt`](wordlists/clue_overrides.txt) holds hand fixes (`+word` to keep, `-word` to drop).
- **Familiar words win.** Clue words must have a [wordfreq](https://github.com/rspeer/wordfreq) Zipf frequency of at least 2.0 (it was 2.7; the benchmark scores the same at both, and 2.0 makes room for words like FLAPJACK, WOODCHUCK and HABERDASHERY). Below 3.5 a clue loses 0.5 EV per Zipf point when ranking, shown as `uncommon word` in the output. That keeps KATYUSHA and MINKE out and pushes rarer words below everyday ones. The old 40,000-word cutoff used news-text frequency, so it let those in while shutting out everyday words like WOOF.
- **The guesser can pass.** The simulated operative now has a "stop" option at similarity 0.35, so a clue whose last target is only weakly linked often ends the turn early instead of scoring as a sure hit. That pushes stretched targets down.
- **A more literal guesser.** Temperature stays at 0.05; the sweep found noisier guessers (0.08, 0.12) made the ranking worse.

The vector blend (Numberbatch 0.65) and the opponent penalty (1.0) were swept too and kept. The rerank blend (`--llm-weight 0.7`) wasn't tuned, because it needs a Claude or Kev call per board.

Two weak spots remain on the test boards, and both come from the word vectors, so `--rerank` is the fix for them: AIRPORT is still the top 3-clue on board 1 (vectors put HOSPITAL close to it), and BURN and BURNING still lead the fire cluster on board 6 even though VOLCANO is the assassin.

### Grading clues with a guesser the solver hasn't seen

The solver's own EV grades a clue against a guesser that thinks in the same vectors it picked the clue with, so a clue can score well and still lose a person. `scripts/crossplay.py` plays each strategy's top clue against an independent operative instead and counts how many targets it finds before the turn ends:

```bash
python scripts/build_guesser_vectors.py          # once: word2vec (Google News), about 1.7 GB download, 30 MB kept
python scripts/crossplay.py --random 40          # built-in strategies, 10 labelled + 40 random boards, n = 2 and 3
python scripts/crossplay.py --validate           # does the guesser agree with the hand labels?
python scripts/crossplay.py --guesser ollama --random 30 --strategy baseline --strategy robust
python scripts/crossplay.py --guesser claude --random 30   # needs ANTHROPIC_API_KEY
python scripts/crossplay.py --strategy hot:temperature=0.2,assassin_penalty=20   # any Settings fields
```

`--guesser` is `w2v` (free and fast, so it runs on hundreds of boards), `ollama[:model]` or `claude[:model]`, or several comma separated (`--guesser claude,ollama`) to grade against a panel: each strategy's clues are found once, played against every guesser, and a mean row follows. LLM answers are cached in `data/crossplay_cache.json`, so a rerun only pays for new clues.

The LLM guesser plays the way the [Codenames LLM benchmark](https://arxiv.org/abs/2412.11373) has it play: one word at a time, with the option to pass after a correct guess. It lists its guesses in order and says how many it would commit to, and the `passed` column counts turns it ended early without a miss, which is what a clue people can't follow tends to cause. That paper also found LLM players cope with partners other than themselves far better than embedding players do, which is why an LLM panel is the closest stand-in for people here.

The `rerank` and `propose` strategies call an LLM to find clues; `--backend claude|ollama` picks which (default: your `.env`). To compare the vectors alone, the reviewer, and the reviewer plus the LLM's own clues, graded by Claude and your local model:

```bash
python scripts/crossplay.py --guesser claude,ollama --backend ollama --random 40 \
    --strategy baseline --strategy rerank --strategy propose --show 10
```

The word2vec operative finds 77% of the hand-picked good clues in full and 30% of the avoid-list clues, so it has some signal. But it still accepts computer-style clues people struggle with (AIRPORT 3, HITTER 3 for PITCHER, BAT, GLOVE, PRACTITIONER 3 for DOCTOR, NURSE, TEACHER), so treat it as a cheap smoke test and use an LLM operative for decisions. Results on 50 boards at n = 2 and 3:

| strategy | hits | all n | wrong-team end |
|---|---|---|---|
| baseline (current defaults) | 85% | 73% | 15% |
| guesser temperature 0.10 | 83% | 68% | 16% |
| guesser temperature 0.20 | 82% | 66% | 16% |
| `robust` (clue must work for GloVe and Numberbatch separately) | 83% | 66% | 20% |
| only common clue words (Zipf 4.0) | 83% | 65% | 15% |
| safer (assassin 30, opponent 2) | 85% | 70% | 17% |

None of the knobs beat the defaults. `robust` stays in `Settings` (off by default) so the comparison can be rerun with an LLM operative.

### LLM rerank

Word vectors sometimes link words no person would (AIRPORT for PLANE, PILOT and HOSPITAL), so by default Claude reviews the 20 best vector clues, and also suggests clues of its own (below). `--no-rerank` turns both off and uses the word vectors alone; `--no-propose` keeps the review and skips the suggestions. Both can be turned off for every guess in `options` (`options review off`, `options propose off`).

```bash
cp .env.example .env    # then put your key after ANTHROPIC_API_KEY= in .env
python -m codenames_solver examples/board1.json --n 3               # review + proposals
python -m codenames_solver examples/board1.json --n 3 --no-rerank   # vectors only
```

The solver reads `.env` at startup, from the current directory or the repo root. `.env` is gitignored, so the key stays out of the repo; `.env.example` is the committed template. A variable already set in your shell wins over the file, and `ant auth login` also works if you leave the key empty.

Claude plays an operative who can't see the colors. For each clue it says whether the clue is legal and fair (catching rhymes, homonym tricks and obscure words), and lists the board words a person would link to it, each scored 0 to 10; words it leaves out count as 0. (Listing only the linked words, rather than a score for all 25, cuts its answer several times.) Those scores are blended with vector similarity (`--llm-weight`, default 0.7) and run through the same guesser simulation, so the reranked clues still show expected payoff and assassin risk. Each clue also shows its vectors-only EV and Claude's one-line reading. `--rerank-top` sets how many clues Claude reviews. If the API call fails, the vector ranking prints with a warning. It makes one Claude call per solve, with Sonnet 5.5 by default: half Opus's price and quicker. `--llm-model claude-opus-5-5` (or `CODENAMES_LLM_MODEL` in `.env`) switches the review's model; `claude-haiku-5-5` is the cheapest. The proposals use the same model unless `--propose-model` (or `CODENAMES_PROPOSE_MODEL`) names another. On 31 boards, Opus 5.5 at low effort as the proposer did no better than Sonnet (81% vs 84% of targets found) and neither reliably finds TIDE on the TIDE test board (LAUNDRY and PEN, through Tide detergent and the Tide to Go pen). The proposal prompt asks the model to go through pairs of team words and name a bridge for each (a brand, phrase, idiom, person or title).

#### The LLM suggests clues too (on by default; `--no-propose` to skip)

The rerank can only reorder clues the vectors found, so a clue a person would give but the vectors never rank highly (FLIGHT for PILOT and PLANE) can't come back. So the solver also asks the LLM, as spymaster, for 15 clues of its own, each with the team words it aims at and a short reason per target ("pilots fly planes"). A target without a real reason is dropped. The proposals then go through everything a vector clue does: the rules in `rules.py`, the reviewer (a separate call that can't see the colors and rates every board word, so a trap near the assassin shows up even if the proposer missed it), and the guesser simulation. In the table they show `proposed:` and the reasons in their note.

```bash
python -m codenames_solver examples/board1.json --n 2
python -m codenames_solver examples/board1.json --n 2 --backend ollama
python -m codenames_solver examples/board1.json --n 2 --no-propose   # review only
```

In the terminal it is `guess 2 --no-propose` to skip it once, or `options propose off` for every guess. Proposals need the review, so `--no-rerank` turns them off too. Proposals come from Claude or Ollama; with `--backend kev` they come from Claude, since Kev only rates. The code is in `codenames_solver/propose.py`.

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
python -m codenames_solver examples/board1.json --n 3 --backend kev
```

`--kev-url` points at a server elsewhere (default `CODENAMES_KEV_URL` from `.env`, else `http://127.0.0.1:8009`). Kev gets the same two questions Claude does, asked one at a time: a yes/no on whether the clue is legal and fair, and for each board word a rating on Claude's 0-10 rubric (no link 0, a stretch 4, a clear link 7, the obvious guess 10). Relatedness is the expected rating under Kev's probabilities. Kev's legality answer is shown in each clue's note but doesn't drop clues: on board 1 it gave all 20 reviewed clues between 27% and 49%, and in a separate check it rated the illegal PLANES (53%) above the fair FOREST (35%), so the built-in rules in `rules.py` do the filtering. That means Kev won't catch rhymes or obscure words the way Claude does. Kev doesn't write free text, so the note shows the legality probability and the three words Kev links most strongly. If a rerank ever drops every clue, the vector ranking prints with a warning. It makes one request per reviewed clue; Kev caches the board, so later clues only pay for their questions.

#### Run the rerank locally with Ollama

If you already run models with [Ollama](https://ollama.com), `--backend ollama` sends the rerank to one of them. It defaults to `qwen3:latest`. The model gets the same prompt as Claude, and Ollama holds it to a JSON schema, so each clue gets 0-10 link scores for every board word and a one-line note. Nothing leaves your machine.

Ollama just has to be running: the Ollama app, `ollama serve`, or an open `ollama run qwen3:latest` in another terminal all work, since they all start the same local server. Then:

```bash
python -m codenames_solver examples/board1.json --n 3 --backend ollama
python -m codenames_solver examples/board1.json --n 3 --backend ollama --ollama-model qwen3:14b
```

To make it the default reviewer and skip `--backend`, set it in `.env`:

```bash
CODENAMES_BACKEND=ollama
CODENAMES_OLLAMA_MODEL=qwen3:latest          # any model from `ollama list`
CODENAMES_OLLAMA_URL=http://localhost:11434  # the default
```

The terminal header shows `Ollama review on: <model>` when Ollama is up with that model pulled. It warns you if Ollama is your default reviewer but isn't running. Each clue is its own request, with up to 4 running at once, thinking off and temperature 0, so scores repeat from run to run and qwen3 skips its long chain of thought. Sending 5 clues per request was faster, but on board 1 qwen3 copied scores between neighbouring clues (SURGEON got TREE 10, just like CARE) and sometimes skipped a clue. Ollama answers the parallel requests at the same time when `OLLAMA_NUM_PARALLEL` allows it, and its automatic setting does on a Mac with enough memory. On an M5 Pro with qwen3:latest, the 5-at-a-time version took about 90 seconds for 20 clues.

As with Kev, the model's legality call doesn't drop clues. qwen3 passed NURSING with NURSE on the board and rejected fair clues like SURGEON. When the model calls a clue unfair, its note starts with `[model calls it unfair]`, and the built-in rules do the filtering. If one clue's request fails, that clue is left out with a warning. If Ollama isn't running or the model isn't pulled, the vector ranking prints with a warning that says which.

The rare-word filter and the sound-alike check need `wordfreq` and `cmudict` from requirements.txt. If either is missing, the header and the one-off command both say so, rather than quietly turning the filter off.
