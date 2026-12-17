"""Ollama backend for the rerank: request shape, parsing and the header probe,
against a stand-in server (no Ollama needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from codenames_solver.rerank import backend_label, ollama_judge, ollama_status
from codenames_solver.solver import Settings


class _Fake(BaseHTTPRequestHandler):
    requests = []
    models = ["qwen3:latest"]

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(200, {"models": [{"name": m, "model": m} for m in self.models]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        type(self).requests.append(body)
        if body["model"] not in self.models:
            return self._send(404, {"error": f"model '{body['model']}' not found"})
        user = body["messages"][1]["content"]
        c = user.split("Candidate clue: ")[1]
        if c == "BROKEN":
            return self._send(200, {"message": {"role": "assistant", "content": "not json"}})
        words = body["format"]["properties"]["relatedness"]["required"]
        answer = {"legal": c != "PLANES", "note": f"{c} reads as medical",
                  "relatedness": {w: (9 if w == "nurse" else 1) for w in words}}
        self._send(200, {"model": body["model"], "done": True,
                         "message": {"role": "assistant", "content": json.dumps(answer)}})

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    _Fake.requests = []
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_judge_one_clue_per_request(server):
    clues = ["doctor", "planes", "clinic", "ward", "scrubs", "medic", "care"]
    out = ollama_judge(clues, ["nurse", "plane", "tree"], url=server, model="qwen3:latest")
    assert set(out) == set(clues)
    assert out["doctor"]["relatedness"] == {"nurse": 9, "plane": 1, "tree": 1}
    # the model's legality call is shown, not used to drop the clue
    assert out["planes"]["legal"] is True
    assert out["planes"]["note"].startswith("[model calls it unfair]")
    assert not out["doctor"]["note"].startswith("[")
    assert len(_Fake.requests) == len(clues)
    r = _Fake.requests[0]
    assert r["stream"] is False and r["think"] is False
    assert r["format"]["required"] == ["legal", "note", "relatedness"]


def test_judge_warns_about_a_failed_clue(server):
    warned = []
    out = ollama_judge(["doctor", "broken"], ["nurse"], url=server, warn=warned.append)
    assert set(out) == {"doctor"}
    assert warned and "BROKEN" in warned[0]


def test_judge_missing_model_says_so(server):
    with pytest.raises(RuntimeError, match="not found"):
        ollama_judge(["doctor"], ["nurse"], url=server, model="llama9")


def test_status(server):
    assert ollama_status(server, "qwen3:latest") == "ready"
    assert ollama_status(server, "qwen3") == "ready"
    assert ollama_status(server, "llama9") == "no model"
    assert ollama_status("http://127.0.0.1:9", "qwen3:latest") is None


def test_label():
    assert backend_label("ollama", Settings(ollama_model="qwen3:8b")) == "Ollama (qwen3:8b)"
    assert backend_label("kev") == "Kev"


def test_missing_packages_note(monkeypatch):
    import importlib.util
    from codenames_solver import env
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda n, *a: None if n == "cmudict" else real(n, *a))
    assert env.missing_packages() == ["cmudict"] or "cmudict" in env.missing_packages()
    assert "sound-alike check is off" in env.missing_packages_note()
