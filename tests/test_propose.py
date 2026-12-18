"""Tests for LLM clue proposals (no word vectors or LLM needed).
Run:  python -m unittest discover tests"""
import json
import unittest

from codenames_solver.propose import _prompt, note, parse, propose
from codenames_solver.solver import Settings

BOARD = {"team": ["pilot", "plane", "nurse"], "opponent": ["ship"], "neutral": ["lemon"],
         "assassin": ["scuba diver"]}


class TestParse(unittest.TestCase):
    def test_keeps_reasoned_team_targets(self):
        p = parse([{"clue": "Flight", "risk": "none", "targets": [
            {"word": "PLANE", "why": "planes make flights"},
            {"word": "pilot", "why": "pilots fly the flight"}]}], BOARD)
        self.assertEqual(p, [{"clue": "flight", "risk": "none", "targets": [
            ("plane", "planes make flights"), ("pilot", "pilots fly the flight")]}])

    def test_drops_targets_without_a_real_reason(self):
        p = parse([{"clue": "flight", "risk": "", "targets": [
            {"word": "plane", "why": "yes"},               # one word is no reason
            {"word": "ship", "why": "ships carry people"},  # not a team word
            {"word": "nurse", "why": "flight nurse"},       # only the clue plus one word
            {"word": "pilot", "why": "pilots fly planes"}]}], BOARD)
        self.assertEqual([w for w, _ in p[0]["targets"]], ["pilot"])

    def test_drops_empty_repeated_and_multiword_clues(self):
        entries = [{"clue": "flight", "risk": "", "targets": [{"word": "pilot", "why": "pilots fly"}]},
                   {"clue": "flight", "risk": "", "targets": [{"word": "plane", "why": "planes fly"}]},
                   {"clue": "air force", "risk": "", "targets": [{"word": "pilot", "why": "they fly"}]},
                   {"clue": "doctor", "risk": "", "targets": []}]
        self.assertEqual([p["clue"] for p in parse(entries, BOARD)], ["flight"])

    def test_note(self):
        self.assertEqual(note({"targets": [("pilot", "pilots fly planes")]}),
                         "proposed: PILOT (pilots fly planes)")


class TestOllama(unittest.TestCase):
    def test_request_and_parse(self):
        sent = []

        def post(url, body, timeout):
            sent.append((url, body))
            return {"message": {"content": json.dumps({"clues": [
                {"clue": "hospital", "risk": "none",
                 "targets": [{"word": "NURSE", "why": "nurses work there"}]}]})}}

        s = Settings(rerank_backend="ollama", ollama_url="http://x:1", ollama_model="m",
                     propose_count=5)
        out = propose(BOARD, s, post=post)
        self.assertEqual(out[0]["clue"], "hospital")
        url, body = sent[0]
        self.assertEqual(url, "http://x:1/api/chat")
        self.assertEqual(body["model"], "m")
        self.assertIn("Assassin: SCUBA DIVER", body["messages"][1]["content"])
        self.assertIn("suggest 5 clues", body["messages"][1]["content"])
        self.assertIn("PILOT + NURSE", body["messages"][1]["content"])
        enum = body["format"]["properties"]["clues"]["items"]["properties"]["targets"]["items"][
            "properties"]["word"]["enum"]
        self.assertEqual(enum, ["PILOT", "PLANE", "NURSE"])

    def test_prompt_lists_every_role(self):
        p = _prompt(BOARD, 3)
        for part in ("Your team: PILOT", "Opponent: SHIP", "Neutral: LEMON", "Assassin: SCUBA DIVER"):
            self.assertIn(part, p)


class TestCache(unittest.TestCase):
    def test_second_call_comes_from_disk(self):
        import os
        import tempfile
        from codenames_solver import llmcache
        path = os.path.join(tempfile.mkdtemp(), "llm.json")
        calls = []

        def post(url, body, timeout):
            calls.append(1)
            return {"message": {"content": json.dumps({"clues": [
                {"clue": "flight", "risk": "", "targets": [{"word": "PILOT", "why": "pilots fly planes"}]}]})}}

        s = Settings(rerank_backend="ollama", ollama_url="http://x:1", llm_cache=path)
        first = propose(BOARD, s, post=post)
        llmcache._loaded.clear()  # as a fresh process would
        second = propose(BOARD, s, post=post)
        self.assertEqual(first, second)
        self.assertEqual(len(calls), 1)
        # a different model asks again
        propose(BOARD, Settings(rerank_backend="ollama", ollama_model="other", llm_cache=path), post=post)
        self.assertEqual(len(calls), 2)


class TestProposeModel(unittest.TestCase):
    def test_claude_proposals_use_the_propose_model(self):
        from unittest import mock
        from codenames_solver import propose as mod
        seen = {}

        def fake(board, count, model, client=None, effort="medium"):
            seen.update(model=model, effort=effort)
            return []
        with mock.patch.object(mod, "propose_claude", fake):
            propose(BOARD, Settings(propose_model="claude-opus-5-5", propose_effort="low"))
            self.assertEqual(seen, {"model": "claude-opus-5-5", "effort": "low"})
            propose(BOARD, Settings())
            self.assertEqual(seen, {"model": Settings.llm_model, "effort": Settings.llm_effort})
            propose(BOARD, Settings(propose_model="", propose_effort="", llm_model="m", llm_effort="high"))
            self.assertEqual(seen, {"model": "m", "effort": "high"})

    def test_prompt_does_not_give_away_the_tide_board(self):
        from codenames_solver.propose import PROPOSE_SYSTEM
        for w in ("TIDE", "LAUNDRY"):
            self.assertNotIn(w, PROPOSE_SYSTEM.upper())


if __name__ == "__main__":
    unittest.main()
