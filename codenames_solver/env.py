"""Load settings such as API keys from a .env file.

Copy .env.example to .env and fill it in. .env is gitignored, so keys stay
out of the repo. Variables already set in the shell win over the file.

Looks in the current directory first, then the repository root.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_dotenv():
    for d in (os.getcwd(), ROOT):
        p = os.path.join(d, ".env")
        if os.path.isfile(p):
            return p
    return None


def parse(text):
    """KEY=VALUE lines; blank lines, # comments and a leading `export` are allowed.
    Values may be wrapped in single or double quotes."""
    out = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key.replace("_", "").isalnum():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:  # inline comment after an unquoted value
            value = value.split(" #", 1)[0].rstrip()
        out[key] = value
    return out


def load_dotenv(path=None):
    """Set variables from .env that aren't already set. Returns the path used, or None."""
    path = path or find_dotenv()
    if not path:
        return None
    with open(path, encoding="utf8") as f:
        values = parse(f.read())
    for k, v in values.items():
        if v and k not in os.environ:  # empty placeholders don't count
            os.environ[k] = v
    return path


def kev_url():
    return os.environ.get("CODENAMES_KEV_URL") or "http://127.0.0.1:8009"


def ollama_url():
    return os.environ.get("CODENAMES_OLLAMA_URL") or "http://localhost:11434"


def ollama_model():
    return os.environ.get("CODENAMES_OLLAMA_MODEL") or "qwen3:latest"


def llm_model():
    """The Claude model for the review, the proposals and crossplay's guesser.
    Sonnet 5.5 by default: half Opus's price and quicker to answer."""
    return os.environ.get("CODENAMES_LLM_MODEL") or "claude-sonnet-5-5"


def propose_model():
    """The Claude model that suggests clues. Opus 5.5 (at low effort) by default:
    it finds bridges like TIDE for LAUNDRY and PEN that Sonnet misses."""
    return os.environ.get("CODENAMES_PROPOSE_MODEL") or "claude-opus-5-5"


BACKENDS = ("claude", "kev", "ollama")


def default_backend():
    """Which reviewer --rerank uses when --backend isn't given."""
    b = (os.environ.get("CODENAMES_BACKEND") or "claude").strip().lower()
    return b if b in BACKENDS else "claude"


# Optional at import time, but without them the solver quietly skips a filter.
FILTER_PACKAGES = {"wordfreq": "rare-word filter", "cmudict": "sound-alike check"}


def missing_packages():
    """Names of FILTER_PACKAGES that aren't installed."""
    import importlib.util
    return [p for p in FILTER_PACKAGES if importlib.util.find_spec(p) is None]


def missing_packages_note():
    miss = missing_packages()
    if not miss:
        return None
    what = ", ".join(FILTER_PACKAGES[p] for p in miss)
    return (f"{', '.join(miss)} not installed, so the {what} is off: "
            "pip install -r requirements.txt")
