"""A small on-disk cache for LLM answers (reviews and clue proposals).

Off unless Settings.llm_cache names a file; scripts/crossplay.py turns it on
(data/llm_cache.json).  With it, a run that stops part way (a spending cap, a
sleeping laptop) picks up where it left off, a rerun pays nothing for answers
it already has, and a review of a clue is shared between strategies that
review the same clue on the same board.  Keys include the backend, model and
effort, so changing any of them asks again.

Safe to use from several threads: reads and writes go through one lock, and a
write merges with whatever another process saved since this one loaded."""
import json
import os
import threading

_lock = threading.Lock()
_loaded = {}  # path -> dict


def _load(path):
    if path not in _loaded:
        _loaded[path] = json.load(open(path)) if os.path.exists(path) else {}
    return _loaded[path]


def get(path, key):
    if not path:
        return None
    with _lock:
        return _load(path).get(key)


def put(path, items):
    """Store {key: answer} and save."""
    if not path or not items:
        return
    with _lock:
        mem = _load(path)
        mem.update(items)
        on_disk = json.load(open(path)) if os.path.exists(path) else {}
        on_disk.update(mem)
        _loaded[path] = on_disk
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(on_disk, f)
        os.replace(tmp, path)


def key(*parts):
    return "|".join(str(p) for p in parts)
