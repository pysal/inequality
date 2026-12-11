"""
Gini based Inequality Metrics
"""

__author__ = "Sergio J. Rey <srey@asu.edu> "

import math
import warnings
from itertools import combinations, pairwise
from numbers import Integral, Real

import numpy
import pandas
from scipy.stats import norm

from .utils import _resolve_array

__all__ = ["Gini", "GiniBounds", "Gini_Spatial"]


def _gini(x):
    """
    Memory efficient calculation of Gini coefficient
    in relative mean difference form.

    Parameters
    ----------

    x : array-like

    Attributes
    ----------

    g : float
        Gini coefficient.

    Notes
    -----
    Based on
    http://www.statsdirect.com/help/default.htm#nonparametric_methods/gini.htm.

    """

    n = len(x)
    try:
        x_sum = x.sum()
    except AttributeError:
        x = numpy.asarray(x)
        x_sum = x.sum()
    n_x_sum = n * x_sum
    x = x.ravel()  # ensure shape is (n,)
    r_x = (2.0 * numpy.arange(1, len(x) + 1) * x[numpy.argsort(x)]).sum()
    return (r_x - n_x_sum - x_sum) / n_x_sum


class Gini:
    """
    Classic Gini coefficient in absolute deviation form.

    Parameters
    ----------

    x : list, numpy.array, pandas.Series, or pandas.DataFrame
        An array in the shape :math:`(n,1)` containing the attribute values.
        For a :class:`pandas.DataFrame`, pass ``column`` to select the values.
    column : str, optional
        Name of the column holding the attribute values when ``x`` is a
        :class:`pandas.DataFrame`.

    Attributes
    ----------

    g : float
       Gini coefficient.

    """

    def __init__(self, x, column=None):
        x = _resolve_array(x, column)
        self.g = _gini(x)


def _is_count(value):
    if isinstance(value, (bool, numpy.bool_)):
        return False
    if isinstance(value, Integral):
        return value >= 0
    return (
        isinstance(value, Real)
        and math.isfinite(value)
        and value >= 0
        and value == int(value)
    )


class GiniBounds:
    """Sharp bounds for the Gini coefficient of rates with suppressed counts.

    Parameters
    ----------
    x : list, numpy.array, pandas.Series, or pandas.DataFrame
        One nonnegative integer count per region. Use a missing value in each
        suppressed position.
    column : str, optional
        Column holding the counts when x is a DataFrame.
    population : array-like or str
        Positive denominator for each region, in row order. A string selects
        a column when x is a DataFrame.
    total : int
        Positive published total for the same regions and reporting period.
    suppressed : array-like of bool or str
        True for suppressed cells. A string selects a boolean column when x is
        a DataFrame. Other missing counts are invalid.

    Attributes
    ----------
    lower, upper : float
        Minimum and maximum Gini across possible cases.
    n_allocations : int
        Number of possible cases.

    Notes
    -----
    Counts must add up to the published total and every suppressed count must
    be positive. At least one cell must have a published count. Each region
    has equal weight in the Gini of its per-capita rates. Each possible case
    gives a Gini value. The calculation stops before enumeration if there are
    more than 5 million cases.

    Examples
    --------
    >>> result = GiniBounds(
    ...     [10, 8, 12, 9, None, None],
    ...     population=[100000, 100000, 100000, 100000, 25000, 50000],
    ...     total=44,
    ...     suppressed=[False, False, False, False, True, True],
    ... )
    >>> result.n_allocations
    4
    >>> round(result.lower, 3), round(result.upper, 3)
    (0.116, 0.243)
    """

    def __init__(self, x, column=None, *, population, total, suppressed):
        counts = _resolve_array(x, column)
        if isinstance(population, str):
            population = _resolve_array(x, population)
        if isinstance(suppressed, str):
            suppressed = _resolve_array(x, suppressed)
        population = numpy.asarray(population, dtype=float)
        suppressed = numpy.asarray(suppressed)

        if counts.ndim != 1 or counts.size == 0:
            raise ValueError("Counts must be a nonempty one-dimensional vector.")
        if population.shape != counts.shape or suppressed.shape != counts.shape:
            raise ValueError("Counts, population, and suppression must align by row.")
        if suppressed.dtype.kind != "b":
            raise ValueError("The suppression mask must contain only booleans.")
        if numpy.all(suppressed):
            raise ValueError("At least one cell must have a published count.")
        if not numpy.all(numpy.isfinite(population) & (population > 0)):
            raise ValueError("Population must contain only finite positive values.")
        if not _is_count(total) or total == 0:
            raise ValueError("The published total must be a positive integer.")
        if not numpy.all(pandas.isna(counts[suppressed])):
            raise ValueError("Suppressed positions must contain missing counts.")
        observed = counts[~suppressed]
        if not all(_is_count(value) for value in observed):
            raise ValueError("Published counts must be nonnegative integers.")

        remaining = int(total) - sum(int(value) for value in observed)
        n_suppressed = numpy.count_nonzero(suppressed)
        rates = numpy.empty(counts.size)
        rates[~suppressed] = observed.astype(float) / population[~suppressed]
        if n_suppressed <= 1:
            if n_suppressed == 0 and remaining != 0:
                raise ValueError("Published counts do not sum to the published total.")
            if n_suppressed == 1:
                if remaining < 1:
                    raise ValueError("The suppressed count must be positive.")
                rates[suppressed] = remaining / population[suppressed]
            self.n_allocations = 1
            self.lower = self.upper = float(_gini(rates))
            return

        if remaining < n_suppressed:
            raise ValueError(
                "The remaining total cannot give every cell a positive count."
            )
        self.n_allocations = math.comb(remaining - 1, n_suppressed - 1)
        if self.n_allocations > 5_000_000:
            raise ValueError("More than 5 million cases are possible.")

        self.lower, self.upper = float("inf"), float("-inf")
        suppressed_population = population[suppressed]
        for cuts in combinations(range(1, remaining), n_suppressed - 1):
            case = [right - left for left, right in pairwise((0, *cuts, remaining))]
            rates[suppressed] = case / suppressed_population
            value = float(_gini(rates))
            self.lower = min(self.lower, value)
            self.upper = max(self.upper, value)


class Gini_Spatial:  # noqa N801
    """
    Spatial Gini coefficient.

    Provides for computationally based inference regarding the contribution of
    spatial neighbor pairs to overall inequality across a set of regions.
    See :cite:`Rey_2013_sea`.

    Parameters
    ----------

    x : list, numpy.array, pandas.Series, or pandas.DataFrame
        An array in the shape :math:`(n,1)` containing the attribute values.
        For a :class:`pandas.DataFrame`, pass ``column`` to select the values.
    w : libpysal.weights.W or libpysal.graph.Graph
        Binary spatial weights object aligned with ``x``. Observations are
        matched by position, so ``x`` must be ordered like ``w.id_order``
        (``W``) or ``w.unique_ids`` (``Graph``).
    permutations : int (default 99)
       The number of permutations for inference.
    column : str, optional
        Name of the column holding the attribute values when ``x`` is a
        :class:`pandas.DataFrame`.

    Attributes
    ----------

    g : float
       Gini coefficient.
    wg : float
       Neighbor inequality component (geographic inequality).
    wcg : float
       Non-neighbor inequality component (geographic complement inequality).
    wcg_share : float
       Share of inequality in non-neighbor component.
    p_sim : float
       (If ``permuations > 0``) pseudo :math:`p`-value for spatial gini.
    e_wcg : float
       (If ``permuations > 0``) expected value of non-neighbor
       inequality component (level) from permutations.
    s_wcg : float
        (If ``permuations > 0``) standard deviation non-neighbor
        inequality component (level) from permutations.
    z_wcg : float
        (If ``permuations > 0``) z-value non-neighbor inequality
        component (level) from permutations.
    p_z_sim : float
        (If ``permuations > 0``) pseudo :math:`p`-value based on
        standard normal approximation of permutation based values.
    polarization: float
        Spatial polarization index with an expected value of 1. ``nan`` if
        the neighbor component ``wg`` is zero.
    polarization_p_sim: float
        (If ``permutations >0``) pseudo :math:`p`-value for polarization index.
    polarization_sim: float
        (If ``permutations >0``) polarization values under the null from permutations.

    Notes
    -----
    Any nonzero weight marks a neighbor pair. Weight values are ignored and
    self-loops are dropped, so a weighted or row standardized ``Graph`` gives
    the same result as its binary version.

    For ``W`` inputs, positions now follow ``w.id_order`` instead of using
    neighbor ids directly as indices, and links with an explicit zero weight
    are not counted as neighbors.

    Examples
    --------

    >>> import libpysal
    >>> import numpy
    >>> from inequality.gini import Gini_Spatial

    Use data from the 32 Mexican States, decade frequency 1940-2010.

    >>> f = libpysal.io.open(libpysal.examples.get_path('mexico.csv'))
    >>> vnames = [f'pcgdp{dec}' for dec in range(1940, 2010, 10)]
    >>> y = numpy.transpose(numpy.array([f.by_col[v] for v in vnames]))

    Define regime neighbors.

    >>> regimes = numpy.array(f.by_col('hanson98'))
    >>> w = libpysal.weights.block_weights(regimes, silence_warnings=True)
    >>> numpy.random.seed(12345)
    >>> gs = Gini_Spatial(y[:,0], w)

    >>> float(gs.p_sim)
    0.04

    >>> float(gs.wcg)
    4353856.0

    >>> float(gs.e_wcg)
    4170356.7474747472

    Thus, the amount of inequality between pairs of states that are not in the
    same regime (neighbors) is significantly higher than what is expected
    under the null of random spatial inequality.

    """

    def __init__(self, x, w, permutations=99, column=None):
        x = _resolve_array(x, column)
        if w.sparse.shape[0] != len(x):
            raise ValueError("w and x must have the same number of observations")
        focal, neighbor, n_links = _neighbor_pairs(w)
        g = _gini(x)
        self.g = g
        n = len(x)
        den = x.mean() * 2 * n**2
        d = g * den  # sum of absolute devations SAD
        # sum of absolute deviations for neighbor pairs
        wg = self._calc(x, focal, neighbor)
        wcg = d - wg  # sum of absolution deviations for distant pairs
        n_pairs = n * (n - 1) / 2
        n_n_pairs = n_links / 2
        n_d_pairs = n_pairs - n_n_pairs
        if wg == 0:
            warnings.warn(
                "No inequality between neighbor pairs (wg == 0); "
                "polarization is undefined and set to nan.",
                RuntimeWarning,
                stacklevel=2,
            )
            polarization = numpy.nan
        else:
            polarization = (wcg / wg) * (n_n_pairs / n_d_pairs)
        self.polarization = polarization
        self.g = g
        self.wcg = wcg
        self.wg = wg
        self.dtotal = d
        self.den = den
        self.wcg_share = wcg / den

        if permutations:
            _scale = n_n_pairs / n_d_pairs
            ids = numpy.arange(n)
            wcgp = numpy.zeros((permutations,))
            polarization_sim = numpy.zeros((permutations,))
            for perm in range(permutations):
                numpy.random.shuffle(ids)
                wg_perm = self._calc(x[ids], focal, neighbor)
                wcgp[perm] = d - wg_perm
                if wg_perm == 0:
                    polarization_sim[perm] = numpy.nan
                else:
                    polarization_sim[perm] = wcgp[perm] / wg_perm * _scale
            above = wcgp >= self.wcg
            larger = above.sum()
            if (permutations - larger) < larger:
                larger = permutations - larger
            self.wcgp = wcgp
            self.p_sim = (larger + 1.0) / (permutations + 1.0)
            self.e_wcg = wcgp.mean()
            self.s_wcg = wcgp.std()
            self.z_wcg = (self.wcg - self.e_wcg) / self.s_wcg
            self.p_z_sim = 1.0 - norm.cdf(self.z_wcg)
            self.polarization_sim = polarization_sim
            # polarization is a directional concept, upper tail only
            larger = (polarization_sim >= polarization).sum()
            self.polarization_p_sim = (larger + 1) / (permutations + 1)

    def _calc(self, x, focal, neighbor):
        return numpy.abs(x[focal] - x[neighbor]).sum()


def _neighbor_pairs(w):
    """
    Positional indices of every neighbor link, and the number of links.

    Both ``W`` and ``Graph`` expose a sparse matrix ordered like their ids, so
    working from it handles either one, and ids that are not ``0..n-1``.
    Only nonzero, off-diagonal entries count as links, so weight values,
    explicit zeros (a ``Graph`` stores isolates as zero-weight self-loops) and
    self-loops do not change the pairs counted. ``w`` is not modified.
    """
    adjacency = w.sparse.tocoo()
    keep = (adjacency.data != 0) & (adjacency.row != adjacency.col)
    return adjacency.row[keep], adjacency.col[keep], int(keep.sum())
