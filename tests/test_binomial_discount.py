from math import exp
from types import SimpleNamespace
from unittest import TestCase

from src.stockoption.pricing import binomial_tree_price


class BinomialDiscountTest(TestCase):
    def test_european_put_call_parity(self):
        for dividend in (0.0, 0.03):
            for periods in (1, 100):
                with self.subTest(dividend=dividend, periods=periods):
                    option = SimpleNamespace(S=100, K=105, T=2, sigma=0.2, r=0.05,
                                             div=dividend, is_european=True, side="call")
                    call = binomial_tree_price(option, periods=periods)
                    option.side = "put"
                    put = binomial_tree_price(option, periods=periods)
                    expected = (option.S * exp(-dividend * option.T)
                                - option.K * exp(-option.r * option.T))
                    self.assertAlmostEqual(call - put, expected, places=9)
