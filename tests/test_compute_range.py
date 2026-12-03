"""compute_price_range (agents/pricing/nodes.py): pure Python, comparables -> PriceRange.

These FAIL with NotImplementedError until you write the function.

The expected numbers assume the starting design in the docstring: mid = median,
low/high = 25th/75th percentile, confidence from the number of comparables (>= 15 high,
5-14 medium, < 5 low), one level lower when the search was relaxed. Prices may be rounded
to the nearest 10,000, hence TOL. If you change the design (mileage adjustment, different
thresholds), change the affected expectations here on purpose, and record why in
docs/decisions.md.

Run: python -m pytest tests/test_compute_range.py -q
"""

import random

import pytest

from agents.pricing.nodes import compute_price_range
from agents.pricing.schemas import PriceRange
from pricing_helpers import COROLLA, TEN, comps

TOL = 10_000                       # rounding to the nearest 10,000 PKR is allowed
RELAXED = ["widened model year to ±1"]


def close(actual, expected):
    return abs(actual - expected) <= TOL


def test_normal_case_ten_comparables():
    pr = compute_price_range(TEN, COROLLA, [])
    assert isinstance(pr, PriceRange)
    assert close(pr.mid_pkr, 4_800_000)      # median of 30..66 lakh
    assert close(pr.low_pkr, 3_900_000)      # 25th percentile
    assert close(pr.high_pkr, 5_700_000)     # 75th percentile
    assert pr.confidence == "medium"         # 10 is in 5-14
    assert pr.n_comparables == 10
    assert pr.relaxations == []


def test_exactly_five_is_medium():
    pr = compute_price_range(comps([3_600_000, 3_800_000, 4_000_000, 4_200_000, 4_400_000]),
                             COROLLA, [])
    assert pr.confidence == "medium"         # the boundary: 5 is medium, not low
    assert close(pr.low_pkr, 3_800_000) and close(pr.mid_pkr, 4_000_000)
    assert close(pr.high_pkr, 4_200_000)
    assert pr.n_comparables == 5


def test_three_comparables_is_low():
    pr = compute_price_range(comps([3_700_000, 4_000_000, 4_300_000]), COROLLA, [])
    assert pr.confidence == "low"
    assert close(pr.mid_pkr, 4_000_000)
    assert pr.low_pkr <= pr.mid_pkr <= pr.high_pkr
    assert pr.n_comparables == 3


def test_fifteen_is_high():
    pr = compute_price_range(comps([3_000_000 + 50_000 * i for i in range(15)]), COROLLA, [])
    assert pr.confidence == "high"


@pytest.mark.parametrize("n, expected", [(15, "medium"), (10, "low"), (3, "low")])
def test_relaxed_filters_lower_confidence_one_level(n, expected):
    """high -> medium, medium -> low, low stays low."""
    pr = compute_price_range(comps([3_000_000 + 50_000 * i for i in range(n)]), COROLLA, RELAXED)
    assert pr.confidence == expected
    assert pr.relaxations == RELAXED


def test_all_identical_prices():
    pr = compute_price_range(comps([4_000_000] * 7), COROLLA, [])
    assert pr.low_pkr == pr.mid_pkr == pr.high_pkr == 4_000_000
    assert pr.confidence == "medium"


def test_unsorted_input_gives_the_same_answer():
    shuffled = TEN[:]
    random.Random(7).shuffle(shuffled)
    assert shuffled != TEN
    assert compute_price_range(shuffled, COROLLA, []) == compute_price_range(TEN, COROLLA, [])


def test_single_comparable():
    pr = compute_price_range(comps([4_000_000]), COROLLA, [])
    assert pr.low_pkr == pr.mid_pkr == pr.high_pkr == 4_000_000
    assert pr.confidence == "low" and pr.n_comparables == 1


@pytest.mark.parametrize("prices", [[4_000_000, 4_200_000],
                                    [3_100_000, 9_900_000, 4_000_000, 3_900_000],
                                    [2_000_000, 2_000_000, 2_000_000, 8_000_000]])
def test_range_is_ordered_and_inside_the_data(prices):
    pr = compute_price_range(comps(prices), COROLLA, [])
    assert pr.low_pkr <= pr.mid_pkr <= pr.high_pkr
    assert min(prices) - TOL <= pr.low_pkr and pr.high_pkr <= max(prices) + TOL


def test_relaxations_default_and_copy():
    """relaxations is optional, and the PriceRange must not share the caller's list."""
    assert compute_price_range(TEN, COROLLA).relaxations == []
    given = list(RELAXED)
    pr = compute_price_range(TEN, COROLLA, given)
    given.append("dropped the city filter")
    assert pr.relaxations == RELAXED


def test_pure_same_answer_and_input_untouched():
    before = [dict(c) for c in TEN]
    assert compute_price_range(TEN, COROLLA, []) == compute_price_range(TEN, COROLLA, [])
    assert TEN == before
