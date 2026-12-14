"""Currency conversion at fixed, dated reference rates (D92)."""

from __future__ import annotations

import pytest

from scout.analysis.fx import EUR_RATES, about, convert, rate_text
from scout.models import SUPPORTED_CURRENCIES


def test_every_market_currency_has_a_reference_rate():
    assert SUPPORTED_CURRENCIES.issubset(EUR_RATES)


def test_conversion_goes_through_the_euro_and_round_trips():
    assert convert(100.0040, "INR", "EUR") == pytest.approx(1.0)
    assert convert(1.0, "USD", "INR") == pytest.approx(100.0040 / 1.0820)
    assert convert(convert(1_450_000, "INR", "GBP"), "GBP", "INR") == pytest.approx(1_450_000)
    assert convert(1.0, "XYZ", "USD") is None


def test_rates_and_approximate_figures_read_as_what_they_are():
    assert rate_text("INR", "USD") == "1 USD = 92.43 INR"
    assert rate_text("GBP", "USD") == "1 USD = 0.7718 GBP"
    assert about(15_688.4, "USD") == "USD 15,700" and about(642.0, "GBP") == "GBP 640"
