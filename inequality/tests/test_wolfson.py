import numpy as np

from inequality.wolfson import lorenz_curve, wolfson


def test_lorenz_curve():
    income = [1, 2, 3, 4, 5]
    population, cumulative_income = lorenz_curve(income)

    # Expected cumulative income values (calculated manually)
    expected_cumulative_income = np.array([0, 0.06666667, 0.2, 0.4, 0.66666667, 1])

    np.testing.assert_almost_equal(
        cumulative_income, expected_cumulative_income, decimal=6
    )
    # Should include start and end points (0 and 1)
    assert len(population) == 6


def test_wolfson():
    income = [6, 6, 8, 8, 10, 10, 12, 12]
    wolfson_idx = wolfson(income)
    expected_wolfson_idx = 1 / 6
    assert np.isclose(wolfson_idx, expected_wolfson_idx, atol=0.01)
    income = [2, 4, 6, 8, 10, 12, 14, 16]
    wolfson_idx = wolfson(income)
    expected_wolfson_idx = 11 / 36
    assert np.isclose(wolfson_idx, expected_wolfson_idx, atol=0.01)


def test_wolfson_perfect_bipolarization():
    # Half the population at zero and half at twice the mean is the most
    # bipolarized distribution, where the index reaches its maximum of 1.
    income = [0, 0, 0, 0, 2, 2, 2, 2]
    assert np.isclose(wolfson(income), 1.0)
