"""Tests for the turn logic in scripts/crossplay.py (no word vectors needed).
Run:  python -m unittest discover tests"""
import importlib.util
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("crossplay", os.path.join(ROOT, "scripts", "crossplay.py"))
crossplay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crossplay)

BOARD = {"team": ["pilot", "plane", "nurse"], "opponent": ["ship"], "neutral": ["lemon"],
         "assassin": ["scuba diver"]}


class Scripted:
    def __init__(self, guesses):
        self.guesses = guesses

    def guess(self, clue, n, words):
        return self.guesses[:n]


class TestPlay(unittest.TestCase):
    def test_pass_is_not_a_miss(self):
        self.assertEqual(crossplay.play(Scripted(["plane"]), "flight", 2, BOARD), (1, "pass"))

    def test_all_hits(self):
        self.assertEqual(crossplay.play(Scripted(["plane", "pilot"]), "flight", 2, BOARD), (2, None))

    def test_turn_ends_on_first_miss(self):
        self.assertEqual(crossplay.play(Scripted(["plane", "ship", "pilot"]), "x", 3, BOARD),
                         (1, "opponent"))

    def test_assassin(self):
        self.assertEqual(crossplay.play(Scripted(["scuba diver"]), "ocean", 2, BOARD), (0, "assassin"))

    def test_covered_words_are_off_the_board(self):
        board = dict(BOARD, revealed=["pilot"])
        self.assertNotIn("pilot", crossplay.roles_of(board))
        self.assertEqual(crossplay.play(Scripted(["pilot"]), "x", 1, board), (0, "neutral"))

    def test_strategy_overrides(self):
        name, over = crossplay.parse_strategy("x:temperature=0.2,robust=true,top=3")
        self.assertEqual((name, over), ("x", {"temperature": 0.2, "robust": True, "top": 3}))


class TestCommitted(unittest.TestCase):
    WORDS = ["pilot", "plane", "nurse", "ship"]

    def test_commit_cuts_the_list(self):
        self.assertEqual(crossplay.committed({"guesses": ["PLANE", "PILOT", "SHIP"], "commit": 2}, 3,
                                             self.WORDS), ["plane", "pilot"])

    def test_at_least_one_guess_and_at_most_n(self):
        a = {"guesses": ["plane", "pilot", "nurse"], "commit": 0}
        self.assertEqual(crossplay.committed(a, 2, self.WORDS), ["plane"])
        a["commit"] = 9
        self.assertEqual(crossplay.committed(a, 2, self.WORDS), ["plane", "pilot"])

    def test_unknown_and_repeated_words_are_dropped(self):
        a = {"guesses": ["plane", "plane", "zebra", "nurse"], "commit": 3}
        self.assertEqual(crossplay.committed(a, 3, self.WORDS), ["plane", "nurse"])


class TestCacheSharing(unittest.TestCase):
    def test_two_guessers_keep_each_others_answers(self):
        import json
        import tempfile
        from codenames_solver import rerank
        path = os.path.join(tempfile.mkdtemp(), "cache.json")

        def fake_post(url, body, timeout):
            return {"message": {"content": json.dumps({"guesses": ["PEN"], "commit": 1})}}

        old = rerank._post_json
        rerank._post_json = fake_post
        try:
            a = crossplay.LLMGuesser("ollama", "a")
            b = crossplay.LLMGuesser("ollama", "b")  # both load the cache before either writes
            for g in (a, b):
                g.cache, g.cache_path = {}, path
            a.guess("tide", 1, ["pen", "bee"])
            b.guess("tide", 1, ["pen", "bee"])
        finally:
            rerank._post_json = old
        self.assertEqual(sorted(k.split("|")[0] for k in json.load(open(path))),
                         ["ollama:a", "ollama:b"])


class TestOllamaGuesser(unittest.TestCase):
    def test_asks_once_then_uses_the_cache(self):
        import json
        from codenames_solver import rerank
        calls = []

        def fake_post(url, body, timeout):
            calls.append(body)
            return {"message": {"content": json.dumps({"guesses": ["PLANE", "PILOT"], "commit": 1})}}

        old = rerank._post_json
        rerank._post_json = fake_post
        try:
            g = crossplay.LLMGuesser("ollama", "test-model")
            g.cache, g.cache_path = {}, None
            words = ["pilot", "plane", "ship"]
            self.assertEqual(g.guess("flight", 2, words), ["plane"])
            self.assertEqual(g.guess("flight", 2, list(reversed(words))), ["plane"])
        finally:
            rerank._post_json = old
        self.assertEqual(len(calls), 1)
        self.assertIn("FLIGHT 2", calls[0]["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
