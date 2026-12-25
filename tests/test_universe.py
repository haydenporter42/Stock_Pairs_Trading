import unittest

from stock_pairs_trading.pairs.universe import select_current_universe


class TestSelectCurrentUniverse(unittest.TestCase):
    def test_valid_list_returns_same_list(self):
        tickers = ["KO", "PEP", "PG"]
        result = select_current_universe(tickers)
        # The same list is returned (identity, since order and content are preserved).
        self.assertIs(result, tickers)
        self.assertEqual(result, ["KO", "PEP", "PG"])

    def test_empty_list_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            select_current_universe([])

    def test_non_string_element_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, r"tickers\[1\]"):
            select_current_universe(["KO", 123])

    def test_empty_string_element_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, r"tickers\[1\]"):
            select_current_universe(["KO", "", ""])

    def test_non_list_input_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "must be a list"):
            select_current_universe("KO")


if __name__ == "__main__":
    unittest.main()