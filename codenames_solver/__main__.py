"""Entry point.

    python -m codenames_solver                  terminal interface (/codenames commands)
    python -m codenames_solver board.json --n 3 [--rerank [--backend kev|ollama]]  one-off clue for a JSON board

board.json: {"team": [...], "opponent": [...], "neutral": [...], "assassin": [...],
             "revealed": [...]}   (revealed is optional)
"""
import argparse, json, sys

from .env import BACKENDS, default_backend, kev_url, llm_model, propose_model, load_dotenv, ollama_model, ollama_url


def legacy(argv):
    from .solver import Solver, Settings
    ap = argparse.ArgumentParser(prog="codenames_solver")
    ap.add_argument("board")
    ap.add_argument("--n", type=int, default=2, help="how many team words to aim the clue at")
    ap.add_argument("--risk", type=float, default=Settings.assassin_penalty, help="assassin penalty (higher = safer)")
    ap.add_argument("--temperature", type=float, default=Settings.temperature, help="guesser noise")
    ap.add_argument("--exclude", default="", help="comma-separated clue words to skip")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True,
                    help="have the LLM review the best vector clues (on by default; needs `ant auth login` "
                         "or ANTHROPIC_API_KEY). --no-rerank uses the word vectors alone, and turns off --propose")
    ap.add_argument("--rerank-top", type=int, default=Settings.rerank_top, help="how many vector clues the reranker reviews")
    ap.add_argument("--propose", action=argparse.BooleanOptionalAction, default=True,
                    help="also have the LLM suggest clues of its own, with a reason per target "
                         "(on by default; --no-propose keeps the review but skips the proposals)")
    ap.add_argument("--llm-weight", type=float, default=Settings.llm_weight,
                    help="weight of the LLM's judgment vs. word vectors in the guesser model")
    ap.add_argument("--backend", choices=BACKENDS, default=default_backend(),
                    help="who judges the clues in --rerank: Claude, a local Kev server, or a local Ollama model")
    ap.add_argument("--llm-model", default=llm_model(),
                    help="Claude model for --rerank and --propose (default Sonnet 5.5, or CODENAMES_LLM_MODEL)")
    ap.add_argument("--propose-model", default=propose_model(),
                    help="Claude model that suggests clues (default Opus 5.5 at low effort, or CODENAMES_PROPOSE_MODEL)")
    ap.add_argument("--kev-url", default=kev_url(), help="where the Kev server listens")
    ap.add_argument("--ollama-url", default=ollama_url(), help="where Ollama listens")
    ap.add_argument("--ollama-model", default=ollama_model(), help="which Ollama model reviews the clues")
    a = ap.parse_args(argv)
    board = json.load(open(a.board))
    s = Settings(n=a.n, assassin_penalty=a.risk, temperature=a.temperature, top=a.top,
                 rerank=a.rerank, rerank_top=a.rerank_top, propose=a.rerank and a.propose, llm_model=a.llm_model, propose_model=a.propose_model, llm_weight=a.llm_weight,
                 rerank_backend=a.backend, kev_url=a.kev_url,
                 ollama_url=a.ollama_url, ollama_model=a.ollama_model,
                 exclude={w.strip().lower() for w in a.exclude.split(",") if w.strip()})
    for c in Solver().solve(board, board.get("revealed", []), s):
        print(c)


if __name__ == "__main__":
    load_dotenv()  # API keys and settings from .env (see .env.example)
    from .env import missing_packages_note
    if missing_packages_note():  # the rich header says so too, but not the plain one
        print("warning: " + missing_packages_note(), file=sys.stderr)
    if len(sys.argv) > 1:
        legacy(sys.argv[1:])
    else:
        from .cli import main
        sys.exit(main())
