"""LLM rerank plumbing with a fake judge and fake proposals (no API, no vectors)."""
import unittest
from argparse import Namespace

import numpy as np

from codenames_solver import rerank as R
from codenames_solver.solver import DEEP, Settings, Solver, Vectors, llm_effort

BOARD = {"team": ["dog", "cat", "piano"], "opponent": ["drum"], "neutral": ["tree"],
         "assassin": ["fire"]}
VOCAB = ["dog", "cat", "piano", "drum", "tree", "fire",
         "pet", "animal", "music", "kitten", "forest", "smoke"]


def fake_vectors():
    rng = np.random.default_rng(0)
    v = Vectors.__new__(Vectors)
    v.words = VOCAB
    v.index = {w: i for i, w in enumerate(VOCAB)}
    g = rng.normal(size=(len(VOCAB), 8)).astype(np.float32)
    v.glove = g / np.linalg.norm(g, axis=1, keepdims=True)
    v.nb = v.glove.copy()
    v.has_nb = np.ones(len(VOCAB), bool)
    v.phrase_index, v.phrase_nb = {}, np.zeros((0, 8), np.float32)
    return v


def fake_judgment(clue, words):
    links = {"pet": {"dog": 10, "cat": 10}, "animal": {"dog": 7, "cat": 7},
             "hamster": {"dog": 6, "cat": 6}}
    return {"legal": clue != "smoke", "note": f"reads {clue}",
            "relatedness": {w: links.get(clue, {}).get(w, 0) for w in words}}


class RerankTest(unittest.TestCase):
    def setUp(self):
        self.solver = Solver(fake_vectors())
        self.solver.zipf = lambda w: 6.0  # everything counts as common
        self.s = Settings(n=2, shortlist=50, simulations=500, rerank_top=3)

    def judge_all(self, clues, words):
        return {c: fake_judgment(c, words) for c in clues}

    def test_proposals_join_pool_and_win(self):
        s = Settings(**{**self.s.__dict__, "rerank": False})
        results = self.solver.solve(BOARD, (), s)
        ctx = self._ctx()
        pool_words = [c.word for c in results[:3]] + ["pet", "hamster", "dogs"]
        out = R.rerank(self.solver, results, ctx, s,
                       judgments=self.judge_all(pool_words, ctx.words),
                       proposals=["pet", "hamster", "dogs"])
        words = [c.word for c in out]
        self.assertEqual(words[0], "pet")           # Claude's best link wins
        self.assertIn("hamster", words)             # unknown to the vectors, still scored
        self.assertNotIn("dogs", words)             # a form of DOG is illegal
        self.assertTrue(out[0].note.startswith("proposed by Claude"))
        self.assertEqual(sorted(out[0].targets), ["cat", "dog"])

    def test_judge_many_batches_and_averages(self):
        calls = []
        samples = iter([3, 5, 7, 9])

        def judge_fn(batch):
            calls.append(list(batch))
            k = next(samples)
            return {c: {"legal": k > 3, "note": str(k), "relatedness": {"dog": k}}
                    for c in batch}

        s = Settings(rerank_batch=2, judge_samples=2, parallel_calls=1)
        out = R.judge_many(["a", "b", "c"], ["dog"], s, judge_fn=judge_fn)
        self.assertEqual(len(calls), 4)              # 2 batches x 2 samples
        self.assertEqual(out["a"]["relatedness"]["dog"], 4.0)   # mean of 3 and 5
        self.assertFalse(out["a"]["legal"])          # 1 of 2 reviews is not a majority
        self.assertTrue(out["c"]["legal"])

    def test_llm_effort_flags(self):
        a = Namespace(rerank=False, deep=True, rerank_top=None, propose=5, judge_samples=None)
        e = llm_effort(a)
        self.assertTrue(e["rerank"])
        self.assertEqual(e["rerank_top"], DEEP["rerank_top"])
        self.assertEqual(e["llm_candidates"], 5)     # explicit flag beats --deep
        plain = llm_effort(Namespace(rerank=False, deep=False, rerank_top=None,
                                     propose=None, judge_samples=None))
        self.assertEqual(plain, {"rerank": False})

    def _ctx(self):
        from codenames_solver.solver import ROLES, _Board
        words, roles = [], []
        for r in ROLES:
            for w in BOARD.get(r, []):
                words.append(w)
                roles.append(r)
        roles = np.array(roles)
        team = roles == "team"
        bump = np.select([roles == "assassin", roles == "opponent"], [0.1, 0.04], 0.0)
        return _Board(words, roles, team, 2, bump, Solver._payoff(roles, self.s))


if __name__ == "__main__":
    unittest.main()
