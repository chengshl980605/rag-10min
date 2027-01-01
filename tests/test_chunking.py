import unittest

from chunking import chunk_text


class ChunkingTests(unittest.TestCase):

    def test_chunk_with_overlap(self):
        self.assertEqual(
            chunk_text("abcdefghij", chunk_size=5, overlap=2),
            ["abcde", "defgh", "ghij"],
        )

    def test_no_redundant_tail(self):
        self.assertEqual(
            chunk_text("abcdefgh", chunk_size=5, overlap=2),
            ["abcde", "defgh"],
        )

    def test_empty_text(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   "), [])

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            chunk_text("abc", chunk_size=0)

        with self.assertRaises(ValueError):
            chunk_text("abc", chunk_size=5, overlap=5)

        with self.assertRaises(ValueError):
            chunk_text("abc", chunk_size=5, overlap=-1)