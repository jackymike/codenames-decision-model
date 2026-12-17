# Test boards

Plain-text boards to pipe into the `/codenames` CLI. Regenerate with
`python scripts/make_boards.py` after editing the board list in that script.

## Layout

- `boards/` board-only files: 25 words (one per line, left to right then top to
  bottom on the 5x5 grid), then 25 assignments (`r` red, `b` blue, `x` assassin,
  `i` innocent). Load with `/codenames load_board tests/boards/03_kitchen.txt`.
- `sessions/` full command streams: `/codenames new_board`, the board, then
  `guess 1`, `guess 2`, `guess 3` (plus `team b` where blue is the spymaster's team).
  Run with `python -m codenames_solver < tests/sessions/03_kitchen.txt`.
- `invalid/` boards the CLI should reject (wrong count, bad letter, duplicate
  word, two assassins). Piped runs should exit 1.

Lines starting with `#` are comments. Each board's header lists its team, a few
good clues, and clues to avoid, plus the grid with roles so you can read it at a glance.

## Boards

| Board | Team | What it tests | Good clues |
|---|---|---|---|
| 01_prototype | red | the original example board; AIRPORT 3 was the bad pick | FLIGHT 2, WOOF 2, MEDICAL 2 |
| 02_space_trap | red | space words split across teams, STAR is the assassin | BAND 3, ROAR 2, LAUNCH 2 |
| 03_kitchen | red | easy single-theme board, KNIFE is the assassin | COOK 3, BREAKFAST 2 |
| 04_blue_team | blue | spymaster on blue; SUBMARINE assassin next to sea words | MAMMAL 2, BOAT 2, REEF 2 |
| 05_double_meanings | red | bank, bat, crane, mouse used in different senses | COMPUTER 3, BASEBALL 3 |
| 06_assassin_bait | red | fire cluster right next to VOLCANO | BIRTHDAY 2, BARBECUE 2 |
| 07_sparse_endgame | red | no real clusters; should prefer safe 1-clues | RAIN 1, RINGS 1 |
| 08_people_jobs | red | job/workplace pairs, POLICE assassin near law words | HOSPITAL 2, VERDICT 2 |
| 09_compound_rules | red | compound words that make FIRE/ICE/SUN/etc. illegal clues | DESSERT 2, COLORS 1 |
| 10_mixed_hard | red | chess cluster with QUEEN as assassin | EIFFEL 2, CARNIVAL 2 |

The "good clues" are hand-picked judgments, not exact expected output. A useful
check is whether the solver's top suggestions avoid the "avoid" list and land
near the good ones.
