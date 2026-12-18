import numpy as np
import pytest

from inequality.atkinson import Atkinson, atkinson


def testatkinson_function():
    # Test case for epsilon = 0.5
    incomes = np.array([10, 20, 30, 40, 50])
    result = atkinson(incomes, 0.5)
    expected = 0.06315
    assert np.isclose(result, expected, atol=1e-5), (
        f"Expected {expected}, but got {result}"
    )

    # Test case for epsilon = 1
    result = atkinson(incomes, 1)
    expected = 0.1316096
    assert np.isclose(result, expected, atol=1e-5), (
        f"Expected {expected}, but got {result}"
    )

    # Test case for epsilon = 0
    result = atkinson(incomes, 0)
    expected = 0
    assert np.isclose(result, expected, atol=1e-5), (
        f"Expected {expected}, but got {result}"
    )


def testatkinson_class():
    # Test case for epsilon = 0.5
    incomes = np.array([10, 20, 30, 40, 50])
    atkinson = Atkinson(incomes, 0.5)
    expected_a = 0.06315
    expected_ede = 28.105398233
    assert np.isclose(atkinson.A, expected_a, atol=1e-5), (
        f"Expected Atkinson index {expected_a}, but got {atkinson.A}"
    )
    assert np.isclose(atkinson.EDE, expected_ede, atol=1e-5), (
        f"Expected EDE {expected_ede}, but got {atkinson.EDE}"
    )

    # Test case for epsilon = 1
    atkinson = Atkinson(incomes, 1)
    expected_a = 0.1316096
    expected_ede = 26.0517108
    assert np.isclose(atkinson.A, expected_a, atol=1e-5), (
        f"Expected Atkinson index {expected_a}, but got {atkinson.A}"
    )
    assert np.isclose(atkinson.EDE, expected_ede, atol=1e-5), (
        f"Expected EDE {expected_ede}, but got {atkinson.EDE}"
    )

    # Test case for epsilon = 0
    atkinson = Atkinson(incomes, 0)
    expected_a = 0
    expected_ede = incomes.mean()
    assert np.isclose(atkinson.A, expected_a, atol=1e-5), (
        f"Expected Atkinson index {expected_a}, but got {atkinson.A}"
    )
    assert np.isclose(atkinson.EDE, expected_ede, atol=1e-5), (
        f"Expected EDE {expected_ede}, but got {atkinson.EDE}"
    )


@pytest.mark.parametrize("epsilon", [2, np.uint8(2)])
def test_integer_incomes_with_integer_aversion(epsilon):
    # For epsilon=2 the equally distributed equivalent is the harmonic mean.
    incomes = [10_000, 20_000, 40_000]
    expected_ede = 120_000 / 7
    expected_index = 1 - expected_ede / np.mean(incomes)
    np.testing.assert_allclose(atkinson(incomes, epsilon), expected_index)
    result = Atkinson(incomes, epsilon)
    np.testing.assert_allclose(result.A, expected_index)
    np.testing.assert_allclose(result.EDE, expected_ede)


@pytest.mark.parametrize("dtype", [int, float])
def test_large_aversion(dtype):
    incomes = np.array([10_000, 20_000, 40_000], dtype=dtype)
    # At epsilon=100, 2**-99 and 4**-99 are too small to change 1 in float64.
    expected_ede = 10_000 * 3 ** (1 / 99)
    expected_index = 1 - expected_ede / (70_000 / 3)
    np.testing.assert_allclose(atkinson(incomes, 100), expected_index, rtol=1e-12)
    result = Atkinson(incomes, 100)
    np.testing.assert_allclose(result.A, expected_index, rtol=1e-12)
    np.testing.assert_allclose(result.EDE, expected_ede, rtol=1e-12)


def test_equivalent_income_with_small_inverse_powers():
    incomes = np.array([10_000, 20_000, 40_000], dtype=np.float16)
    expected_ede = 10_000 * np.sqrt(3 / (1 + 1 / 4 + 1 / 16))
    result = Atkinson(incomes, 3.0)
    np.testing.assert_allclose(result.EDE, expected_ede)
    np.testing.assert_allclose(result.A, 1 - expected_ede / (70_000 / 3))


def test_equivalent_income_when_index_rounds_to_one():
    result = Atkinson([1.0, 1e17], 2.0)
    np.testing.assert_allclose(result.EDE, 2.0)


if __name__ == "__main__":
    pytest.main()
