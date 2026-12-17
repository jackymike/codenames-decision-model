"""Tests for loading settings from .env.  Run:  python -m unittest discover tests"""
import os
import tempfile
import unittest
from unittest import mock

from codenames_solver.env import kev_url, load_dotenv, parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Parse(unittest.TestCase):
    def test_formats(self):
        text = """
# comment
ANTHROPIC_API_KEY=sk-ant-123
export CODENAMES_KEV_URL="http://localhost:9000"
QUOTED='a b c'
INLINE=value # trailing comment
EMPTY=
not a line
"""
        self.assertEqual(parse(text), {
            "ANTHROPIC_API_KEY": "sk-ant-123",
            "CODENAMES_KEV_URL": "http://localhost:9000",
            "QUOTED": "a b c", "INLINE": "value", "EMPTY": ""})


class Load(unittest.TestCase):
    def _write(self, d, text):
        p = os.path.join(d, ".env")
        with open(p, "w") as f:
            f.write(text)
        return p

    def test_sets_missing_and_keeps_shell_values(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            os.environ["CODENAMES_KEV_URL"] = "http://from-shell:1"
            p = self._write(d, "ANTHROPIC_API_KEY=sk-test\nCODENAMES_KEV_URL=http://from-file:2\n")
            self.assertEqual(load_dotenv(p), p)
            self.assertEqual(os.environ["ANTHROPIC_API_KEY"], "sk-test")
            self.assertEqual(kev_url(), "http://from-shell:1")

    def test_empty_placeholder_is_not_set(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            load_dotenv(self._write(d, "ANTHROPIC_API_KEY=\n"))
            self.assertNotIn("ANTHROPIC_API_KEY", os.environ)

    def test_kev_url_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(kev_url(), "http://127.0.0.1:8009")

    def test_example_file_parses_and_has_the_keys(self):
        with open(os.path.join(ROOT, ".env.example")) as f:
            keys = parse(f.read())
        self.assertIn("ANTHROPIC_API_KEY", keys)
        self.assertEqual(keys["ANTHROPIC_API_KEY"], "")
        self.assertIn("CODENAMES_KEV_URL", keys)


if __name__ == "__main__":
    unittest.main()
