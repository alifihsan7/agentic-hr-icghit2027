"""Uji pemotongan teks bertanda (common/text.py)."""
import unittest

from agentic_ds.common.text import truncate_marked


class TestTruncateMarked(unittest.TestCase):
    def test_default_and_custom_marker(self):
        self.assertEqual(truncate_marked("abcd", 4), "abcd")
        self.assertEqual(truncate_marked("abcde", 4), "abcd…[truncated by tool; original length 5 characters]")
        self.assertEqual(truncate_marked("abcde", 2, "[dipotong untuk gerbang; panjang asli {n} karakter]"),
                         "ab…[dipotong untuk gerbang; panjang asli 5 karakter]")
        self.assertEqual(truncate_marked(None, 3), "")
        self.assertEqual(truncate_marked(12345, 3), "123…[truncated by tool; original length 5 characters]")


if __name__ == "__main__":
    unittest.main()
