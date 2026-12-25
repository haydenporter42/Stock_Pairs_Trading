"""Tests for the M3 spread package initial import surface."""

import unittest

import stock_pairs_trading.spread as sp


class TestSpreadInit(unittest.TestCase):
    def test_all_is_a_list(self):
        self.assertIsInstance(sp.__all__, list)

    def test_import_without_error(self):
        self.assertIsNotNone(sp)


if __name__ == "__main__":
    unittest.main()