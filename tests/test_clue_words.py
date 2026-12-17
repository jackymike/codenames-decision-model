"""Tests for the clue word dictionary (wordlists/clue_words.txt). No word vectors needed."""
import unittest

from codenames_solver.solver import load_clue_words


class ClueWordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words = load_clue_words()

    def test_large(self):
        self.assertGreater(len(self.words), 45_000)

    def test_common_words_kept(self):
        for w in ("doctor", "flight", "turkey", "apple", "bill", "rose", "march", "jack",
                  "kelvin", "pentagon", "woof", "dessert"):
            self.assertIn(w, self.words)

    def test_one_word_proper_nouns_kept(self):
        for w in ("paris", "london", "john", "china", "amazon", "google", "monday", "january",
                  "american", "french", "christmas", "mars", "jupiter", "yankees", "einstein",
                  "nike", "whitman", "trump", "bob",
                  # from Wikipedia titles (wordlists/wiki_names.txt)
                  "youtube", "rihanna", "playstation", "merkel", "federer", "minecraft"):
            self.assertIn(w, self.words)

    def test_pieces_of_longer_names_removed(self):
        for w in ("angeles", "hong", "kong", "lanka", "york", "zealand", "orleans"):
            self.assertNotIn(w, self.words)

    def test_abbreviations_and_acronyms_removed(self):
        for w in ("nasa", "cnn", "fbi", "usa", "feb", "calif", "sgt", "ltd", "pts", "sms",
                  "usa", "alot", "dont", "everytime", "von"):
            self.assertNotIn(w, self.words)

    def test_lowercase_single_words(self):
        self.assertTrue(all(w.isalpha() and w.islower() for w in self.words))


if __name__ == "__main__":
    unittest.main()
