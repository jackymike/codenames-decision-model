"""The rerank reports each clue as the reviewer answers it, then each rescored
clue.  Fake Claude client and fake vectors, so no key or vectors are needed.
Run:  python -m unittest discover tests"""
import json
import types
import unittest

import numpy as np

from codenames_solver.rerank import complete_entries, judge, rerank
from codenames_solver.solver import Clue, Settings, Solver, _Board

WORDS = ["nurse", "hospital", "plane", "pilot", "bank"]


def answer(clues):
    return json.dumps({"clues": [
        {"clue": c, "legal": c != "bad", "note": f"{c} note",
         "relatedness": {w: (9 if i == k else 1) for i, w in enumerate(WORDS)}}
        for k, c in enumerate(clues)]})


class FakeStream:
    def __init__(self, text):
        self.text = text

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    @property
    def text_stream(self):
        for i in range(0, len(self.text), 7):  # small chunks, like a real stream
            yield self.text[i:i + 7]

    def get_final_message(self):
        return types.SimpleNamespace(stop_reason="end_turn",
                                     content=[types.SimpleNamespace(type="text", text=self.text)])


class FakeClient:
    def __init__(self, text):
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(
            stream=lambda **kw: FakeStream(text)))


class StreamedJudge(unittest.TestCase):
    def test_partial_entries(self):
        text = answer(["doctor", "flight"])
        self.assertEqual(complete_entries(text[:len(text) // 3]), [])
        self.assertEqual([e["clue"] for e in complete_entries(text)], ["doctor", "flight"])

    def test_each_clue_reported_as_it_completes(self):
        seen = []
        out = judge(["doctor", "flight"], WORDS, "m", client=FakeClient(answer(["doctor", "flight"])),
                    on_clue=lambda c, j: seen.append((c, j["relatedness"][WORDS[len(seen)]])))
        self.assertEqual(seen, [("doctor", 9), ("flight", 9)])
        self.assertEqual(set(out), {"doctor", "flight"})


class FakeVectors:
    words = ["doctor", "flight", "bad"]
    index = {w: i for i, w in enumerate(words)}


class RerankReports(unittest.TestCase):
    def test_review_then_rescore(self):
        solver = Solver.__new__(Solver)
        solver.v = FakeVectors()
        solver._zipf_cache = {w: 6.0 for w in FakeVectors.words}
        solver.similarity = lambda ids, words, nb: np.full((len(ids), len(words)), 0.1)
        s = Settings(n=1, simulations=50, rerank_top=3)
        roles = np.array(["team", "team", "opponent", "opponent", "assassin"])
        ctx = _Board(WORDS, roles, roles == "team", 1, np.zeros(5), Solver._payoff(roles, s))
        pool = [Clue(w, 1, [WORDS[0]], 0.5 - k / 10, 0.5, 0.0, 0.5, 0.1, "bank")
                for k, w in enumerate(FakeVectors.words)]
        events = []
        out = rerank(solver, pool, ctx, s, judgments={
            c: e for c, e in ((e["clue"], {"legal": e["legal"], "note": e["note"],
                                            "relatedness": e["relatedness"]})
                              for e in json.loads(answer(FakeVectors.words))["clues"])},
            report=lambda stage, done, total, step: events.append((stage, done, step)))
        self.assertEqual([e[0] for e in events], ["rerank"] * 3 + ["rescore"] * 3)
        self.assertEqual([e[2].reviewed for e in events[:3]], FakeVectors.words)
        self.assertEqual(events[-1][2].dropped, "bad")
        self.assertEqual([c.word for c in out], ["doctor", "flight"])
        self.assertEqual({c.vector_rank for c in out}, {1, 2})


class TestSparseLinks(unittest.TestCase):
    def test_links_become_relatedness_and_the_rest_is_zero(self):
        from codenames_solver.rerank import _parse_entry
        j = _parse_entry({"clue": "flight", "legal": True, "note": "n",
                          "links": [{"word": "PLANE", "score": 10}, {"word": "pilot", "score": 12},
                                    {"word": "plane", "score": 3}]})
        self.assertEqual(j["relatedness"], {"plane": 10, "pilot": 10})

    def test_full_maps_still_parse(self):
        from codenames_solver.rerank import _parse_entry
        j = _parse_entry({"legal": True, "note": "", "relatedness": {"Nurse": 9, "tree": -1}})
        self.assertEqual(j["relatedness"], {"nurse": 9, "tree": 0})

    def test_schema_asks_for_links_only(self):
        from codenames_solver.rerank import SYSTEM, _schema
        entry = _schema(["nurse", "tree"])["properties"]["clues"]["items"]
        self.assertIn("links", entry["required"])
        self.assertNotIn("relatedness", entry["properties"])
        self.assertIn("List only words scoring 3", SYSTEM)
