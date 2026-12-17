"""Tests for clue legality (rules.py). No word vectors needed."""
import unittest

from codenames_solver.rules import is_legal, pronunciations, sounds_like


class LegalityTests(unittest.TestCase):
    def test_board_words_and_forms(self):
        self.assertFalse(is_legal("fishing", ["fish"]))
        self.assertFalse(is_legal("fire", ["firework"]))
        self.assertTrue(is_legal("foliage", ["tree", "beach"]))

    def test_irregular_plurals(self):
        self.assertFalse(is_legal("mice", ["mouse"]))
        self.assertFalse(is_legal("knives", ["knife"]))
        self.assertTrue(is_legal("cheese", ["mouse"]))


@unittest.skipUnless(pronunciations("beach"), "cmudict not installed")
class SoundAlikeTests(unittest.TestCase):
    def test_homophones_are_illegal(self):
        self.assertEqual(sounds_like("beech", ["tree", "beach"]), "beach")
        self.assertFalse(is_legal("beech", ["tree", "beach"]))
        self.assertFalse(is_legal("night", ["knight"]))
        self.assertFalse(is_legal("flour", ["flower"]))

    def test_parts_of_multiword_entries(self):
        self.assertEqual(sounds_like("scream", ["ice cream"]), None)
        self.assertEqual(sounds_like("eye", ["ice cream", "i"]), "i")

    def test_rhymes_are_fine(self):
        self.assertIsNone(sounds_like("free", ["tree"]))
        self.assertTrue(is_legal("beech", ["tree", "lemon"]))


if __name__ == "__main__":
    unittest.main()
