"""Currency conversion at fixed, dated reference rates (D92). Pure: no API, no I/O.

The brief keeps every salary as the employers wrote it. When the user's currency is another one
(asked for, or remembered from earlier runs), the salary band is ALSO shown in that currency,
converted here at the European Central Bank's euro reference rates of one day, written into the
code with their date. Fixed rates mean no new API call and no new way to fail, the same figure on
every run, and an audit that can recompute it; the brief names the date, so a reader knows how
old the rate is. Updating them is a one-line change per currency.
"""

from __future__ import annotations

RATES_DATE = "2026-12-11"
RATES_SOURCE = "the European Central Bank's euro reference rates"
# Units of each currency per 1 EUR, copied from
# https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml for RATES_DATE.
# Every currency of the 19 Adzuna markets is here (a test keeps it so).
EUR_RATES: dict[str, float] = {
    "EUR": 1.0,
    "USD": 1.0820,
    "GBP": 0.83505,
    "AUD": 1.6561,
    "BRL": 6.2078,
    "CAD": 1.5524,
    "CHF": 0.9297,
    "INR": 100.0040,
    "MXN": 21.5423,
    "NZD": 2.0065,
    "PLN": 4.4675,
    "SGD": 1.4024,
    "ZAR": 18.9058,
}


def convert(amount: float, source: str, target: str) -> float | None:
    """`amount` in `source` expressed in `target`, through the euro; None for an unknown currency."""
    if source not in EUR_RATES or target not in EUR_RATES:
        return None
    return amount / EUR_RATES[source] * EUR_RATES[target]


def about(value: float, currency: str) -> str:
    """A converted figure, shown as approximate as it is: to the nearest 100 (10 under 1,000)."""
    step = 100 if value >= 1_000 else 10
    return f"{currency} {round(value / step) * step:,.0f}"


def rate_text(source: str, target: str) -> str:
    """How many units of `source` one unit of `target` buys, e.g. "1 USD = 92.43 INR"."""
    per_unit = convert(1.0, target, source)
    if per_unit is None:
        raise ValueError(f"no reference rate for {source} or {target}")
    digits = 2 if per_unit >= 1 else 4
    return f"1 {target} = {per_unit:,.{digits}f} {source}"
