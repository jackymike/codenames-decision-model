"""Entry point.

    python -m codenames_solver                  terminal interface (/codenames commands)
    python -m codenames_solver board.json --n 3 [--rerank [--backend kev]]  one-off clue for a JSON board

board.json: {"team": [...], "opponent": [...], "neutral": [...], "assassin": [...],
             "revealed": [...]}   (revealed is optional)
"""
import argparse, json, sys

from .env import kev_url, load_dotenv


def legacy(argv):
    from .solver import DEEP, Solver, Settings, llm_effort
    ap = argparse.ArgumentParser(prog="codenames_solver")
    ap.add_argument("board")
    ap.add_argument("--n", type=int, default=2, help="how many team words to aim the clue at")
    ap.add_argument("--risk", type=float, default=Settings.assassin_penalty, help="assassin penalty (higher = safer)")
    ap.add_argument("--temperature", type=float, default=Settings.temperature, help="guesser noise")
    ap.add_argument("--exclude", default="", help="comma-separated clue words to skip")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--rerank", action="store_true",
                    help="have Claude review the best vector clues (needs `ant auth login` or ANTHROPIC_API_KEY)")
    ap.add_argument("--rerank-top", type=int, default=None,
                    help=f"how many vector clues the reranker reviews (default {Settings.rerank_top}, {DEEP['rerank_top']} with --deep)")
    ap.add_argument("--deep", action="store_true",
                    help="spend more Claude calls for better clues: review more clues and let Claude propose its own (implies --rerank)")
    ap.add_argument("--propose", type=int, default=None,
                    help=f"how many clues Claude proposes itself (default 0, {DEEP['llm_candidates']} with --deep)")
    ap.add_argument("--judge-samples", type=int, default=None,
                    help="independent Claude reviews per clue, averaged (default 1)")
    ap.add_argument("--llm-weight", type=float, default=Settings.llm_weight,
                    help="weight of the LLM's judgment vs. word vectors in the guesser model")
    ap.add_argument("--backend", choices=["claude", "kev"], default="claude",
                    help="who judges the clues in --rerank: Claude, or a local Kev server")
    ap.add_argument("--kev-url", default=kev_url(), help="where the Kev server listens")
    a = ap.parse_args(argv)
    board = json.load(open(a.board))
    s = Settings(n=a.n, assassin_penalty=a.risk, temperature=a.temperature, top=a.top,
                 llm_weight=a.llm_weight, rerank_backend=a.backend, kev_url=a.kev_url,
                 **llm_effort(a),
                 exclude={w.strip().lower() for w in a.exclude.split(",") if w.strip()})
    for c in Solver().solve(board, board.get("revealed", []), s):
        print(c)


if __name__ == "__main__":
    load_dotenv()  # API keys and settings from .env (see .env.example)
    if len(sys.argv) > 1:
        legacy(sys.argv[1:])
    else:
        from .cli import main
        sys.exit(main())
