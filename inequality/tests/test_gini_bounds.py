import numpy
import pandas
import pytest

from inequality import GiniBounds
from inequality.gini import Gini


def test_gini_bounds_matches_every_possible_split():
    counts = [10, 8, 12, 9, None, None]
    population = [100000, 100000, 100000, 100000, 25000, 50000]
    result = GiniBounds(
        counts,
        population=population,
        total=44,
        suppressed=[False, False, False, False, True, True],
    )
    expected = [
        Gini(numpy.array([*counts[:4], e, 5 - e]) / population).g for e in range(1, 5)
    ]
    assert result.n_allocations == 4
    assert result.lower == pytest.approx(min(expected))
    assert result.upper == pytest.approx(max(expected))


def test_gini_bounds_complete_counts_matches_gini_and_keeps_zero():
    counts = [0, 8, 12]
    population = [100, 100, 200]
    result = GiniBounds(
        counts, population=population, total=20, suppressed=[False, False, False]
    )
    expected = Gini(numpy.array(counts) / population).g
    assert result.n_allocations == 1
    assert result.lower == result.upper == expected


def test_gini_bounds_dataframe_columns_and_single_suppressed_cell():
    table = pandas.DataFrame(
        {
            "count": pandas.array([10, None, 8], dtype="Int64"),
            "pop": [100, 50, 100],
            "suppressed": [False, True, False],
        }
    )
    result = GiniBounds(
        table, column="count", population="pop", total=23, suppressed="suppressed"
    )
    assert result.n_allocations == 1
    assert result.lower == result.upper == Gini([0.1, 0.1, 0.08]).g


@pytest.mark.parametrize(
    ("counts", "population", "total", "suppressed", "match"),
    [
        ([10, None], [100, 50], 9, [False, True], "must be positive"),
        ([10, 2], [100, 50], 13, [False, False], "do not sum"),
        ([10, None], [100, 50], 12, [False, False], "nonnegative integers"),
        ([10, 2], [100, 50], 12, [False, True], "missing counts"),
        ([10, None], [100, 0], 12, [False, True], "finite positive"),
        ([10, None], [100], 12, [False, True], "align by row"),
        ([10, None], [100, 50], 12, [0, 1], "booleans"),
        ([1.5, None], [100, 50], 12, [False, True], "nonnegative integers"),
        ([10, None, None], [100, 50, 50], 11, [False, True, True], "positive count"),
        ([None, None], [100, 100], 4, [True, True], "published count"),
        ([0] + [None] * 8, [100] * 9, 1000, [False] + [True] * 8, "5 million cases"),
    ],
)
def test_gini_bounds_rejects_inconsistent_tables(
    counts, population, total, suppressed, match
):
    with pytest.raises(ValueError, match=match):
        GiniBounds(counts, population=population, total=total, suppressed=suppressed)
