"""Entry point.

    python -m codenames_solver                  terminal interface (/codenames commands)
    python -m codenames_solver board.json --n 3 one-off clue for a JSON board

board.json: {"team": [...], "opponent": [...], "neutral": [...], "assassin": [...],
             "revealed": [...]}   (revealed is optional)
"""
import argparse, json, sys


def legacy(argv):
    from .solver import Solver, Settings
    ap = argparse.ArgumentParser(prog="codenames_solver")
    ap.add_argument("board")
    ap.add_argument("--n", type=int, default=2, help="how many team words to aim the clue at")
    ap.add_argument("--risk", type=float, default=10.0, help="assassin penalty (higher = safer)")
    ap.add_argument("--temperature", type=float, default=0.05, help="guesser noise")
    ap.add_argument("--exclude", default="", help="comma-separated clue words to skip")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args(argv)
    board = json.load(open(a.board))
    s = Settings(n=a.n, assassin_penalty=a.risk, temperature=a.temperature, top=a.top,
                 exclude={w.strip().lower() for w in a.exclude.split(",") if w.strip()})
    for c in Solver().solve(board, board.get("revealed", []), s):
        print(c)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        legacy(sys.argv[1:])
    else:
        from .cli import main
        sys.exit(main())
