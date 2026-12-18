"""
Diagnostics for a portfolio of single securities: size, concentration, turnover and
return attribution, measured for the portfolio as a whole, for user-defined subgroups
of securities, and - where a benchmark is supplied - for the active position against
that benchmark. A long/short book is measured against cash instead, with market beta
statistics per leg in place of the active analysis.
"""

import logging
import numbers
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from macrosynergy.management.types import QuantamentalDataFrame
from macrosynergy.management.utils.df_utils import _long_to_wide, _wide_to_long

from macrosynergy.securities.index import (
    _apply_weight_drift,
    _assign_period_labels,
    _build_reconstitution_membership,
    _cash_return_path,
    _checked_drift_returns,
)
from macrosynergy.securities.validate import (
    PortfolioInputError,
    _validate_frequency,
)

logger = logging.getLogger(__name__)


#: Accepted values of ``book_type``.
BOOK_TYPES: Tuple[str, ...] = ("long_only", "long_short", "auto")
#: Accepted values of ``leg`` in :meth:`PortfolioAnalyser.weight_stats`.
LEGS: Tuple[str, ...] = ("total", "long", "short")
#: Accepted values of ``missing_return``.
MISSING_RETURN_POLICIES: Tuple[str, ...] = ("raise", "zero")

# Every threshold and tolerance of the module, in one place.
_THRESHOLDS: Dict[str, float] = {
    # Net exposure deviating from one by more than this makes the 0% cash return the
    # drift assumes, when no ``r_cash`` is supplied, material enough to warn about.
    "cash_warn": 0.2,
    # Gross exposure above which the weights are more likely to be percentage points
    # than fractions. A long/short book can run well above 1, hence the generosity.
    "pct_weight": 5.0,
    # Cross-sectional dispersion, relative to a weight vector's own magnitude, below
    # which the vector counts as flat and carries no correlation.
    "flat_vector_tol": 1e-12,
    # Leg coverage below which fallback betas are material enough to warn about.
    "beta_coverage_warn": 0.9,
    # Ex-post sample length below which the regressions are too noisy to read unwarned.
    "min_ex_post_obs": 60,
    # Relative tolerance of the internal identities checked by `_check_identity`.
    "identity_tol": 1e-9,
    # Median spacing, in calendar days, above which a calendar is not daily.
    "daily_max_median_gap_days": 3.0,
}


#: Statistics reported for a standalone portfolio, i.e. ``active=False``.
STANDALONE_WEIGHT_STATS: List[str] = [
    "n_holdings",
    "effective_n",
    "weight",
    "gross_weight",
    "turnover",
    "turnover_annualised",
    "weight_autocorr",
]

#: Statistics reported against a benchmark, i.e. ``active=True``.
ACTIVE_WEIGHT_STATS: List[str] = [
    "n_active_holdings",
    "effective_active_n",
    "active_weight",
    "active_share",
    "active_turnover",
    "active_turnover_annualised",
    "active_weight_turnover",
    "active_weight_turnover_annualised",
    "active_weight_autocorr",
    "off_benchmark_n",
    "off_benchmark_weight",
    "benchmark_only_n",
]

#: Statistics a long/short book reports in addition to
#: :data:`STANDALONE_WEIGHT_STATS`, i.e. ``active=False`` with ``book_type`` resolved
#: to "long_short". Every standalone statistic has a ``_long`` and a ``_short``
#: version measured on that leg alone, so ``weight_stats(leg="long")`` is simply the
#: ``_long`` columns with the suffix removed. The last four describe the book as a
#: whole.
LONG_SHORT_EXTRA_STATS: List[str] = [
    f"{stat}_{leg}" for leg in ("long", "short") for stat in STANDALONE_WEIGHT_STATS
] + [
    "turnover_pct_gross",
    "turnover_pct_gross_annualised",
    "n_flips",
    "sign_persistence",
]

#: Every statistic reported for a long/short book with ``leg="total"``, in order.
LONG_SHORT_WEIGHT_STATS: List[str] = STANDALONE_WEIGHT_STATS + LONG_SHORT_EXTRA_STATS

#: Display label of every statistic, keyed by its column name. Use
#: :func:`weight_stat_labels` to key these by category name instead.
WEIGHT_STAT_LABELS: Dict[str, str] = {
    "n_holdings": "Non-zero holdings",
    "effective_n": "Effective holdings",  # inverse of the HHI concentration
    "weight": "Portfolio net weight, %",
    "gross_weight": "Portfolio gross weight, %",  # sum of absolute weights
    "turnover": "Portfolio turnover, %",  # traded at each rebalancing
    "turnover_annualised": "Portfolio turnover, % p.a.",
    "weight_autocorr": "Weight 1-period autocorrelation",
    "n_active_holdings": "Active holdings",
    "effective_active_n": "Effective active holdings",  # inverse participation ratio
    "active_weight": "Active net weight, %",  # over- or underweight vs the benchmark
    "active_share": "Active share, %",  # half the sum of absolute active weights
    "active_turnover": "Signal-driven turnover, %",  # portfolio minus benchmark
    "active_turnover_annualised": "Signal-driven turnover, % p.a.",
    "active_weight_turnover": "Active weight turnover, %",
    "active_weight_turnover_annualised": "Active weight turnover, % p.a.",
    "active_weight_autocorr": "Active weight 1-period autocorrelation",
    "off_benchmark_n": "Off-benchmark holdings",  # held, absent from the benchmark
    "off_benchmark_weight": "Off-benchmark weight, %",
    "benchmark_only_n": "Benchmark-only holdings",  # in the benchmark, never held
    "turnover_pct_gross": "Portfolio turnover, % of gross",  # turnover / mean gross
    "turnover_pct_gross_annualised": "Portfolio turnover, % of gross p.a.",
    "n_flips": "Sign flips",  # held at both rebalancings, on opposite sides
    "sign_persistence": "Sign persistence",  # share of those keeping their side
}

WEIGHT_STAT_LABELS.update(
    {
        f"{stat}_{leg}": f"{WEIGHT_STAT_LABELS[stat]} ({leg} leg)"
        for leg in ("long", "short")
        for stat in STANDALONE_WEIGHT_STATS
    }
)

#: Statistics reported by :meth:`PortfolioAnalyser.beta_stats`, holdings-based and per
#: date. The ``_long``/``_short`` columns follow the leg convention of
#: :meth:`PortfolioAnalyser.weight_stats`; see the class Conventions for definitions.
BETA_STATS: List[str] = [
    "beta_long",
    "beta_short",
    "beta_adj_long",
    "beta_adj_short",
    "beta_net",
    "beta_gross",
    "beta_ratio",
    "beta_coverage_long",
    "beta_coverage_short",
]

#: Columns of :data:`BETA_STATS` that sum across subgroups to the whole book.
BETA_ADDITIVE_STATS: List[str] = [
    "beta_adj_long",
    "beta_adj_short",
    "beta_net",
    "beta_gross",
]

#: Statistics reported by :meth:`PortfolioAnalyser.beta_stats_returns`, ex post from
#: regressions of the legs' excess returns on the market's.
BETA_RETURN_STATS: List[str] = [
    "n_obs",
    "beta_long",
    "beta_short",
    "beta_total",
    "alpha_long",
    "alpha_short",
    "alpha_total",
    "r2_total",
    "se_beta_total",
    "hedge_ratio",
    "beta_net_ex_ante",
]

WEIGHT_STAT_LABELS.update(
    {
        "beta_long": "Average beta, long leg",
        "beta_short": "Average beta, short leg",
        "beta_adj_long": "Beta-adjusted exposure, long leg",  # NAV units
        "beta_adj_short": "Beta-adjusted exposure, short leg",  # negative
        "beta_net": "Net beta exposure",
        "beta_gross": "Gross beta exposure",
        "beta_ratio": "Long/short beta exposure ratio",
        "beta_coverage_long": "Beta coverage, long leg",  # share not on the fallback
        "beta_coverage_short": "Beta coverage, short leg",
    }
)

#: Statistics reported by :meth:`PortfolioAnalyser.brinson_attribution`.
BRINSON_STATS: List[str] = ["allocation", "selection"]

# Concentration statistics carry over verbatim from the standalone to the active
# calculation - only the matrix they are measured on changes - so they are computed
# once and renamed. "gross_weight" is the exception: halved, it becomes active share.
_ACTIVE_RENAME: Dict[str, str] = {
    "n_holdings": "n_active_holdings",
    "effective_n": "effective_active_n",
    "weight": "active_weight",
}

# Rebalancings a year implied by each supported cadence, i.e. the factor turning a
# per-rebalancing turnover into an annualised one. Deliberately not taken from
# `macrosynergy.management.constants.ANNUALIZATION_FACTORS`: that map keys the annual
# cadence as "A" where this module validates "Y", and it is iterated - not merely keyed
# - in `management.utils.frequency` to rank the single-letter aliases, so adding "Y" to
# it would silently reshuffle that ranking for unrelated callers.
_REBALANCINGS_PER_YEAR: Dict[str, float] = {
    "B": 252.0,  # trading days, i.e. already stated net of market holidays
    "W": 52.0,
    "M": 12.0,
    "Q": 4.0,
    "Y": 1.0,
}


def _stat_xcat(xcat_prefix: str, stat: str) -> str:
    """
    Category name a statistic is written under when converted to a panel.

    Parameters
    ----------
    xcat_prefix : str
        Prefix naming the portfolio the statistics belong to, e.g. "PORT".
    stat : str
        Statistic's column name, e.g. "active_share".

    Returns
    -------
    str
        e.g. "PORT_ACTIVE_SHARE".
    """
    if not isinstance(xcat_prefix, str) or not xcat_prefix:
        raise TypeError("`xcat_prefix` must be a non-empty string.")
    return f"{xcat_prefix}_{stat.upper()}"


def weight_stat_labels(
    xcat_prefix: str = "PORT",
    benchmark: Optional[str] = None,
    stats: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Display labels for the statistics of :meth:`PortfolioAnalyser.weight_stats`, keyed
    by the category names they carry once converted to a panel.

    Parameters
    ----------
    xcat_prefix : str, default "PORT"
        Prefix the statistics were written under, matching the ``xcat_prefix``
        argument of :meth:`PortfolioAnalyser.weight_stats`.
    benchmark : str, optional
        Name of the benchmark the active statistics are measured against, appended to
        their labels as " (vs ...)". Standalone labels are left alone, since they do
        not depend on a benchmark.
    stats : list of str, optional
        Statistics to label. Default is every entry of
        :data:`STANDALONE_WEIGHT_STATS` followed by :data:`ACTIVE_WEIGHT_STATS`.

    Raises
    ------
    KeyError
        If ``stats`` names a statistic with no label in :data:`WEIGHT_STAT_LABELS`.

    Returns
    -------
    dict
        Mapping of category name to display label.

    Examples
    --------
    Labelling one portfolio measured against two different benchmarks:

    >>> labels = {
    ...     **weight_stat_labels("PORT", benchmark="SP500"),
    ...     **weight_stat_labels(
    ...         "PORTEW", benchmark="equal wgt", stats=ACTIVE_WEIGHT_STATS
    ...     ),
    ... }
    >>> labels["PORT_ACTIVE_SHARE"], labels["PORTEW_ACTIVE_SHARE"]
    ('Active share, % (vs SP500)', 'Active share, % (vs equal wgt)')
    """
    if stats is None:
        stats = STANDALONE_WEIGHT_STATS + ACTIVE_WEIGHT_STATS

    missing = [stat for stat in stats if stat not in WEIGHT_STAT_LABELS]
    if missing:
        raise KeyError(f"No label defined for statistic(s): {sorted(missing)}.")

    suffix = f" (vs {benchmark})" if benchmark is not None else ""
    return {
        _stat_xcat(xcat_prefix, stat): WEIGHT_STAT_LABELS[stat]
        + (suffix if stat in ACTIVE_WEIGHT_STATS else "")
        for stat in stats
    }


def _as_wide(df: pd.DataFrame, name: str, value_col: str = "value") -> pd.DataFrame:
    """
    Coerce a panel of security-level data to a wide (dates x cids) float matrix.

    Parameters
    ----------
    df : pd.DataFrame or QuantamentalDataFrame
        Either long format - columns ``"cid"``, ``"real_date"`` and a value column,
        optionally with ``"xcat"`` - or a wide frame with a date index (or a
        ``"real_date"`` column) and one column per security.
    name : str
        Name of the calling argument, used in error messages.
    value_col : str, default "value"
        Column holding the values when ``df`` is in long format.

    Raises
    ------
    TypeError
        If ``df`` is not a pandas DataFrame.
    ValueError
        If ``df`` is empty, is missing required columns, spans more than one
        ``"xcat"``, holds duplicate (cid, real_date) pairs, or has an index that
        cannot be read as dates.

    Returns
    -------
    pd.DataFrame
        Float matrix indexed by ``"real_date"`` with one column per ``"cid"``,
        sorted by date.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"`{name}` must be a pandas DataFrame.")
    if df.empty:
        raise ValueError(f"`{name}` is empty.")

    if "cid" in df.columns:
        missing = {"real_date", value_col} - set(df.columns)
        if missing:
            raise ValueError(
                f"Long-format `{name}` is missing columns: {sorted(missing)}."
            )
        if "xcat" in df.columns and df["xcat"].nunique() > 1:
            raise ValueError(
                f"`{name}` spans more than one xcat "
                f"({sorted(map(str, df['xcat'].unique()))}); reduce it to a single "
                "category before passing it in."
            )
        # Copied, so that coercing the dtypes below cannot write back into the
        # caller's frame.
        long = df[["real_date", "cid", value_col]].copy()
        long["real_date"] = pd.to_datetime(long["real_date"])
        # A QuantamentalDataFrame holds `cid` as categorical, which pivots into a
        # CategoricalIndex of columns; casting keeps the result identical to the one
        # the wide branch produces, so the same portfolio gives the same matrix
        # whichever format it arrives in.
        long["cid"] = long["cid"].astype(str)
        if long.duplicated(["real_date", "cid"]).any():
            raise PortfolioInputError(
                f"`{name}` holds duplicate (cid, real_date) pairs; each security must "
                "have at most one observation per date. Drop or aggregate the repeated "
                "rows before passing it in, e.g. "
                "`df.drop_duplicates(['cid', 'real_date'], keep='last')`."
            )
        wide = _long_to_wide(long, value_col)
    else:
        wide = df.copy()
        if "real_date" in wide.columns:
            wide = wide.set_index("real_date")
        if not isinstance(wide.index, pd.DatetimeIndex):
            # A numeric index would otherwise be read as epoch nanoseconds, silently
            # relabelling the panel; it almost always signals a long frame whose
            # "cid" column is missing or differently named.
            if pd.api.types.is_numeric_dtype(wide.index):
                raise ValueError(
                    f"`{name}` was read as a wide frame but its index is numeric. A "
                    "wide frame must be indexed by date; a long frame must carry "
                    "'cid', 'real_date' and 'value' columns."
                )
            try:
                wide.index = pd.to_datetime(wide.index)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"`{name}` was read as a wide frame but its index could not be "
                    f"interpreted as dates: {exc}"
                ) from exc
        wide.columns = wide.columns.astype(str)
        # Checked before sorting: a repeated or shuffled date index more often means
        # misaligned rows than a cosmetic ordering, so it is reported, not fixed.
        if wide.index.has_duplicates:
            raise PortfolioInputError(
                f"`{name}` repeats date(s) "
                f"{sorted({f'{d:%Y-%m-%d}' for d in wide.index[wide.index.duplicated()]})[:5]}"
                "; keep one row per date, e.g. `df[~df.index.duplicated(keep='last')]`."
            )
        if wide.columns.has_duplicates:
            raise PortfolioInputError(
                f"`{name}` repeats column(s) "
                f"{sorted(set(wide.columns[wide.columns.duplicated()]))}; keep one "
                "column per security."
            )
        if not wide.index.is_monotonic_increasing:
            raise PortfolioInputError(
                f"`{name}` has dates out of order; sort it with `.sort_index()` "
                "before passing it in."
            )

    try:
        wide = wide.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`{name}` holds non-numeric values: {exc}") from exc

    wide = wide.sort_index()
    wide.index.name = "real_date"
    wide.columns.name = "cid"
    return wide


def _align_active(
    weights: pd.DataFrame, benchmark: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Align portfolio and benchmark weights onto a common universe and date index.

    The union of securities is taken and missing entries are filled with zero: a name
    held on only one side is a full active position against a zero weight on the
    other, not a missing observation. Dates are intersected, since an active weight is
    only defined where both sides are observed.

    Parameters
    ----------
    weights : pd.DataFrame
        Wide portfolio weights (dates x cids).
    benchmark : pd.DataFrame
        Wide benchmark weights (dates x cids).

    Raises
    ------
    ValueError
        If the two share no dates, leaving no date an active weight is defined on.

    Returns
    -------
    weights, benchmark : pd.DataFrame
        Both sides on the common universe and dates.
    active : pd.DataFrame
        ``weights - benchmark``.
    """
    cids = weights.columns.union(benchmark.columns)
    dates = weights.index.intersection(benchmark.index)
    if len(dates) == 0:
        raise ValueError(
            "`weights` and `benchmark` share no dates; an active position cannot be "
            "formed."
        )
    w = weights.reindex(index=dates, columns=cids).fillna(0.0)
    b = benchmark.reindex(index=dates, columns=cids).fillna(0.0)
    return w, b, w - b


def _carry_targets_forward(
    target: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    rebalance_freq: str,
) -> pd.DataFrame:
    """
    Carry target weights onto a calendar, expiring them one rebalancing period on.

    A target panel records the book as it is set, typically once per rebalancing, so a
    target has to be carried over the days that do not re-state it. How far is the
    question a missing value cannot answer: carried without limit, the last target a
    security ever receives is held to the end of the sample, and a stalled signal feed
    reads as a live book. The cadence the caller already supplies bounds it - a target
    is in force for the rest of the period it was recorded in and for the one that
    follows, by which point a rebalancing has been and gone.

    Parameters
    ----------
    target : pd.DataFrame
        Wide target weights (dates x cids), NaN where none was recorded. Dates off the
        calendar are read rather than dropped, since a panel resampled to calendar
        month ends states a third of its targets on a weekend.
    calendar : pd.DatetimeIndex
        Business days the targets are wanted on.
    rebalance_freq : str
        Pandas period alias setting both the expiry and the periods whose coverage is
        checked.

    Raises
    ------
    ValueError
        If any rebalancing period on the calendar ends up with no target in force at
        all. Such a period cannot be traded, and carrying the previous one across it
        would annualise one rebalancing as though it were several.

    Returns
    -------
    pd.DataFrame
        The targets on ``calendar``, NaN where none is in force.
    """
    index = pd.DatetimeIndex(target.index.union(calendar))
    # Period ordinals are consecutive at every supported cadence, so "expired" is a
    # difference of more than one whatever the alias.
    ordinals = np.asarray(
        _assign_period_labels(index, rebalance_freq).astype("int64")
    )[:, None]

    observed = target.reindex(index=index)
    # The period a target was recorded in travels forward alongside the target itself,
    # so that expiry is counted in rebalancings rather than in days.
    recorded_in = pd.DataFrame(
        np.where(observed.notna(), ordinals, np.nan),
        index=index,
        columns=observed.columns,
    ).ffill()
    carried = (
        observed.ffill().where(recorded_in.ge(ordinals - 1)).reindex(index=calendar)
    )

    periods = _assign_period_labels(calendar, rebalance_freq)
    covered = carried.notna().any(axis=1).groupby(periods).any()
    if not covered.all():
        empty = [str(p) for p in covered.index[~covered]]
        shown = ", ".join(empty[:10]) + (", ..." if len(empty) > 10 else "")
        raise ValueError(
            f"`weights` records no target in force for {len(empty)} '{rebalance_freq}' "
            f"rebalancing period(s): {shown}. A target is carried forward for one "
            "period beyond the one it was recorded in and then expires, so a gap this "
            "long leaves a rebalancing with nothing to trade to. Record a target in "
            "each period, or coarsen `rebalance_freq`."
        )
    return carried


def _universe_mask(
    universe: pd.DataFrame,
    cids: pd.Index,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Coerce an investable-universe frame to a boolean mask on a given calendar.

    Membership is a state rather than an observation, so unlike a target it is carried
    forward without limit: an exit is stated as ``False`` and not as an absence, so the
    ambiguity that forces :func:`_carry_targets_forward` to expire its input does not
    arise. What the frame leaves unsaid - dates before its first observation, a
    security it never mentions - is read as investable, so that a partial frame narrows
    the book rather than emptying it.

    Parameters
    ----------
    universe : pd.DataFrame or QuantamentalDataFrame
        Boolean membership per security and date, long or wide, truthy where the
        security is investable.
    cids : pd.Index
        Securities the mask must cover.
    calendar : pd.DatetimeIndex
        Dates the mask is returned on.

    Raises
    ------
    ValueError
        If ``universe`` does not name exactly the securities in ``cids``. A membership
        frame that is stale, or whose labels are spelled differently, would otherwise
        silently drop the securities it fails to mention.

    Returns
    -------
    pd.DataFrame
        Boolean matrix indexed by ``calendar`` with one column per cid in ``cids``.
    """
    wide = _as_wide(universe, "universe")

    missing = pd.Index(cids).difference(wide.columns)
    unknown = wide.columns.difference(pd.Index(cids))
    if len(missing) or len(unknown):
        raise ValueError(
            "`universe` must name exactly the securities covered by `weights` and "
            "`returns`. Missing from `universe`: "
            f"{sorted(map(str, missing))}; unknown to `weights` and `returns`: "
            f"{sorted(map(str, unknown))}."
        )

    wide = wide.reindex(columns=cids)
    # Carried on the union of the two calendars, so that a membership record dated off
    # the business-day grid, or before it starts, still takes effect.
    wide = (
        wide.reindex(index=wide.index.union(calendar)).ffill().reindex(index=calendar)
    )
    return wide.fillna(1.0).ne(0.0)


def _effective_n(size: np.ndarray, held: np.ndarray, eps: float) -> np.ndarray:
    """
    Inverse Herfindahl index of the held positions' shares of their own total.

    Parameters
    ----------
    size : np.ndarray
        Non-negative position sizes (rows x securities): absolute weights, or one leg.
    held : np.ndarray
        Boolean matrix of the positions counted.
    eps : float
        Normaliser below which the reading is NaN; zero always is.

    Returns
    -------
    np.ndarray
        One reading per row, between one and the number of positions held.
    """
    size = np.where(held, size, 0.0)
    norm = size.sum(axis=1)
    valid = (norm > 0.0) & (norm >= eps)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = size / np.where(valid, norm, 1.0)[:, None]
        eff = 1.0 / (shares**2).sum(axis=1)
    return np.where(valid, eff, np.nan)


def _concentration_stats(weights: pd.DataFrame) -> pd.DataFrame:
    """
    Per-date size and concentration statistics of a wide weight matrix.

    Only a present, non-zero weight counts as held, so that the zero-filled remainder
    of the universe never registers as a holding.

    Parameters
    ----------
    weights : pd.DataFrame
        Wide weight matrix (dates x cids). Weights are expected as fractions.

    Returns
    -------
    pd.DataFrame
        Indexed by ``"real_date"``, with columns "n_holdings" (count of non-zero
        positions), "effective_n" (reciprocal of the Herfindahl index of gross weight
        shares, i.e. the inverse participation ratio), "weight" (net weight in
        percentage points) and "gross_weight" (sum of absolute weights in percentage
        points). Dates with no position at all carry no reading beyond a zero count.
    """
    held = weights.notna() & weights.ne(0.0)
    n_holdings = held.sum(axis=1)

    abs_w = weights.abs().where(held)
    gross = abs_w.sum(axis=1)

    stats = pd.DataFrame(
        {
            "n_holdings": n_holdings,
            "effective_n": _effective_n(
                abs_w.fillna(0.0).to_numpy(), held.to_numpy(), 0.0
            ),
            "weight": 100.0 * weights.where(held).sum(axis=1),
            "gross_weight": 100.0 * gross,
        }
    )
    stats.loc[n_holdings.eq(0), ["effective_n", "weight", "gross_weight"]] = np.nan
    stats.index.name = "real_date"
    return stats


def _assert_unbroken_schedule(periods: pd.PeriodIndex, rebalance_freq: str) -> None:
    """
    Raise if any rebalancing period in the sample carries no observation at all.

    Every turnover reading is taken between two consecutive trade dates and is charged
    to exactly one rebalancing. A period the weights skip entirely silently widens one
    of those gaps to span two periods or more, so the reading picks up the trading of
    several rebalancings and its annualisation then scales it as though it were one.
    The error is invisible in the output - a plausible number, simply too large - which
    is why this raises rather than warns.

    Business-day rebalancing is exempt: there, each period is a single observation, so
    an absent period is a market holiday rather than missing data, and the 252-day
    annualisation factor is already stated net of holidays.

    Parameters
    ----------
    periods : pd.PeriodIndex
        Period label of every observed date, from
        :func:`macrosynergy.securities.index._assign_period_labels`.
    rebalance_freq : str
        Pandas period alias defining the rebalancing cadence, one of
        {"B", "W", "M", "Q", "Y"}.

    Raises
    ------
    ValueError
        If a period between the first and last observation holds no date.
    """
    if rebalance_freq == "B":
        return

    observed = periods.unique()
    expected = pd.period_range(observed.min(), observed.max(), freq=observed.freq)
    missing = expected.difference(observed)
    if len(missing) == 0:
        return

    shown = ", ".join(str(period) for period in missing[:5])
    if len(missing) > 5:
        shown += f", ... ({len(missing)} in total)"
    raise ValueError(
        f"The weights have no observation in {len(missing)} '{rebalance_freq}' "
        f"rebalancing period(s) between {observed.min()} and {observed.max()}: "
        f"{shown}. Turnover is charged to one rebalancing apiece and annualised on "
        "that basis, so a gap would overstate both. Trim the sample with `start` and "
        "`end`, or supply the missing dates."
    )


def _trade_dates(index: pd.DatetimeIndex, rebalance_freq: str) -> pd.DatetimeIndex:
    """
    First observed date of each rebalancing period, i.e. the dates the book is set on.

    Trading only happens where the portfolio is reset to its targets. In between, a
    daily weight matrix still changes every day as positions drift with returns, which
    is market movement rather than turnover.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Dates covered by the weight matrix.
    rebalance_freq : str
        Pandas period alias defining the rebalancing cadence, one of
        {"B", "W", "M", "Q", "Y"}. Matches the argument of the same name on
        :func:`macrosynergy.securities.index.compute_daily_weights`.

    Raises
    ------
    ValueError
        If a rebalancing period in the sample holds no observation. See
        :func:`_assert_unbroken_schedule`.

    Returns
    -------
    pd.DatetimeIndex
        One date per rebalancing period, in ascending order.
    """
    periods = _assign_period_labels(index, rebalance_freq)
    _assert_unbroken_schedule(periods, rebalance_freq)
    firsts = pd.Series(index, index=periods).groupby(level=0).first()
    return pd.DatetimeIndex(firsts.values, name="real_date")


def _no_trade_weights(
    weights: pd.DataFrame,
    trade_dates: pd.DatetimeIndex,
    returns: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Weights each rebalancing would have inherited had nothing been traded since the
    previous one.

    Anchoring on the previous trade date and compounding returns forward to the
    current one reconstructs the book the market alone would have produced. It is the
    right baseline whether or not the supplied weights already drift: weights that do
    drift are reproduced exactly, so the difference against them is zero on every
    non-trading date, while static target weights are grown over the whole holding
    period rather than left flat.

    Capital is grown by the exposure-weighted return rather than by the row sum, so
    that a book which is not fully invested - a long/short or market-neutral one -
    is not rescaled by a denominator that can approach zero.

    Parameters
    ----------
    weights : pd.DataFrame
        Wide weight matrix (dates x cids), with weights expressed as fractions.
    trade_dates : pd.DatetimeIndex
        Dates on which the book is reset, as returned by :func:`_trade_dates`.
    returns : pd.DataFrame, optional
        Wide returns (dates x cids) in percentage points. When None the anchor weights
        are carried forward unchanged, so the comparison against them measures the
        change in target weights with drift left in.

    Returns
    -------
    pd.DataFrame
        Indexed by every trade date bar the first, which has no prior anchor, with the
        same columns as ``weights``.
    """
    later, earlier = trade_dates[1:], trade_dates[:-1]
    anchor = weights.reindex(index=earlier).fillna(0.0).to_numpy(dtype=float)

    if returns is None:
        carried = anchor
    else:
        rets = (
            returns.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
            / 100.0
        )
        # Growth from the start of the sample through the prior date, so that the
        # growth between any two dates is the ratio of two of its rows.
        growth = (1.0 + rets).cumprod().shift(1)
        growth.iloc[0] = 1.0
        ratio = growth.reindex(index=later).to_numpy(dtype=float) / growth.reindex(
            index=earlier
        ).to_numpy(dtype=float)

        capital = 1.0 + (anchor * (ratio - 1.0)).sum(axis=1)
        capital = np.where(capital != 0.0, capital, np.nan)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            carried = anchor * ratio / capital

    return pd.DataFrame(carried, index=later, columns=weights.columns)


def _turnover_against(
    weights: pd.DataFrame,
    carried: pd.DataFrame,
    columns: Optional[pd.Index] = None,
) -> pd.Series:
    """
    One-way turnover traded at each rebalancing, in percentage points.

    Measured against the book the previous rebalancing would have left untouched, so
    that only the buys and sells are counted and the drift in between is not. Missing
    weights are read as "not held", so entries and exits register as a full move from
    or to a zero weight.

    Restricting ``columns`` measures one subgroup's share of the portfolio's trading.
    The baseline must have been built on the whole portfolio and sliced here rather
    than rebuilt per subgroup, so that each subgroup is drifted against the
    portfolio's capital and the readings stay additive across subgroups.

    Parameters
    ----------
    weights : pd.DataFrame
        Wide weight matrix (dates x cids), with weights expressed as fractions.
    carried : pd.DataFrame
        No-trade baseline indexed by trade date, from :func:`_no_trade_weights`.
    columns : pd.Index, optional
        Securities to measure. Default is every column of ``weights``.

    Returns
    -------
    pd.Series
        Indexed by ``"real_date"`` over every date of ``weights``, carrying a reading
        on each trade date bar the first and NaN everywhere else.
    """
    cols = weights.columns if columns is None else columns
    turnover = pd.Series(np.nan, index=weights.index, name="turnover")
    turnover.index.name = "real_date"
    if carried.empty:
        return turnover

    traded = weights.loc[carried.index, cols].fillna(0.0) - carried[cols]
    turnover.loc[carried.index] = 100.0 * 0.5 * traded.abs().sum(axis=1)
    return turnover


def _masked_rowwise_corr(
    cur: np.ndarray, prev: np.ndarray, eps: float = 0.0
) -> np.ndarray:
    """
    Correlation of each row of ``cur`` against the matching row of ``prev``.

    Each pair is restricted to the columns carrying a position in at least one of the
    two rows. Without that restriction the zero-filled remainder of the universe
    dominates the cross-section and pushes the correlation trivially towards one.

    Parameters
    ----------
    cur : np.ndarray
        Two-dimensional array of weight vectors, one row per observation.
    prev : np.ndarray
        Array of the same shape holding the vectors to correlate against.
    eps : float, default 0.0
        A column carries a position where its absolute weight exceeds ``eps``. The
        default reproduces the long-only convention, where any non-zero weight does.

    Returns
    -------
    np.ndarray
        One correlation per row, NaN where fewer than two columns are relevant or
        either vector is flat across them.
    """
    mask = ((np.abs(cur) > eps) | (np.abs(prev) > eps)).astype(float)
    n_relevant = mask.sum(axis=1)
    tol = _THRESHOLDS["flat_vector_tol"]
    with np.errstate(invalid="ignore", divide="ignore"):
        # Deviations from the masked cross-sectional mean; the mask zeroes out every
        # irrelevant security so it contributes to neither moment.
        mean_c = (cur * mask).sum(axis=1, keepdims=True) / n_relevant[:, None]
        mean_p = (prev * mask).sum(axis=1, keepdims=True) / n_relevant[:, None]
        dev_c = (cur - mean_c) * mask
        dev_p = (prev - mean_p) * mask

        spread_c = np.sqrt((dev_c**2).sum(axis=1))
        spread_p = np.sqrt((dev_p**2).sum(axis=1))
        # A vector with no cross-sectional dispersion has no correlation to report -
        # an equal-weighted book is the standard case. Judged against the vector's own
        # magnitude rather than against zero, so that rounding in the weights cannot
        # leave a flat vector looking dispersed and hand back an arbitrary reading.
        varies = (
            spread_c > tol * np.sqrt(((cur * mask) ** 2).sum(axis=1))
        ) & (spread_p > tol * np.sqrt(((prev * mask) ** 2).sum(axis=1)))
        corr = (dev_c * dev_p).sum(axis=1) / (spread_c * spread_p)
    return np.where(varies & (n_relevant > 1), corr, np.nan)


def _weight_autocorr(
    weights: pd.DataFrame, trade_dates: pd.DatetimeIndex
) -> pd.Series:
    """
    Correlation of each rebalancing's weight vector with the previous rebalancing's.

    Measured across consecutive trade dates rather than consecutive days: between
    rebalancings the book only drifts, so a daily reading answers "does today's
    position look like yesterday's", which is trivially yes, instead of "does this
    rebalancing keep the last one's positions".

    Parameters
    ----------
    weights : pd.DataFrame
        Wide weight matrix (dates x cids).
    trade_dates : pd.DatetimeIndex
        Dates on which the book is reset, as returned by :func:`_trade_dates`.

    Returns
    -------
    pd.Series
        Indexed by ``"real_date"`` over every date of ``weights``, carrying a reading
        on each trade date bar the first and NaN everywhere else.
    """
    autocorr = pd.Series(np.nan, index=weights.index, name="weight_autocorr")
    autocorr.index.name = "real_date"
    if len(trade_dates) < 2 or weights.shape[1] < 2:
        return autocorr

    later, earlier = trade_dates[1:], trade_dates[:-1]
    cur = weights.reindex(index=later).fillna(0.0).to_numpy(dtype=float)
    prev = weights.reindex(index=earlier).fillna(0.0).to_numpy(dtype=float)
    autocorr.loc[later] = _masked_rowwise_corr(cur, prev)
    return autocorr


def _nav_drift(
    weights: pd.DataFrame,
    trade_dates: pd.DatetimeIndex,
    returns: Optional[pd.DataFrame],
    r_cash: Optional[Union[float, pd.Series]] = None,
    eps: float = 1e-8,
    missing_return: str = "raise",
) -> pd.DataFrame:
    """
    Weights each rebalancing would have inherited, drifted on NAV, had nothing been
    traded since the previous one.

    The book set on one trade date is held, buy and hold, to the next: the NAV basis
    of :func:`macrosynergy.securities.index._apply_weight_drift`, run over the gaps
    between trade dates and read on the last day of each. As in
    :func:`_no_trade_weights`, the gap from ``t0`` to ``t1`` compounds the returns
    dated ``t0`` up to the day before ``t1``, read on the dates of ``weights``; for a
    fully invested long-only book with a 0% cash return the two agree.

    Parameters
    ----------
    weights : pd.DataFrame
        Wide weight matrix (dates x cids), as fractions of NAV; NaN is "not held".
    trade_dates : pd.DatetimeIndex
        Dates on which the book is reset, as returned by :func:`_trade_dates`.
    returns : pd.DataFrame, optional
        Wide returns (dates x cids) in percentage points. When None nothing drifts and
        the anchor weights are carried forward unchanged.
    r_cash : float or pd.Series, optional
        Return on cash in percentage points per observation. None means 0%.
    eps : float, default 1e-8
        A position is held where its absolute weight exceeds ``eps``.
    missing_return : str, default "raise"
        "raise" or "zero"; see
        :func:`macrosynergy.securities.index._checked_drift_returns`.

    Returns
    -------
    pd.DataFrame
        Drifted weights, indexed by every trade date bar the first.
    """
    later, earlier = trade_dates[1:], trade_dates[:-1]
    if returns is None or not len(later):
        anchor = weights.reindex(index=earlier).fillna(0.0).to_numpy(dtype=float)
        return pd.DataFrame(anchor, index=later, columns=weights.columns)

    # Gap k runs from trade date k up to, not including, trade date k + 1.
    gap = trade_dates.searchsorted(weights.index, side="right") - 1
    in_gap = (gap >= 0) & (gap < len(later))
    rows = weights.index[in_gap]
    drifted = _apply_weight_drift(
        weights.loc[rows].fillna(0.0),
        returns.reindex(index=rows, columns=weights.columns) / 100.0,
        gap[in_gap],
        nav_basis=True,
        r_cash=r_cash,
        eps=eps,
        missing_return=missing_return,
        lag_returns=False,
    )
    last = drifted.groupby(gap[in_gap]).tail(1).to_numpy(dtype=float)
    return pd.DataFrame(last, index=later, columns=weights.columns)


def _long_short_block(
    weights: pd.DataFrame,
    carried: pd.DataFrame,
    trade_dates: pd.DatetimeIndex,
    columns: pd.Index,
    eps: float,
    rebalancings_per_year: float,
) -> pd.DataFrame:
    """
    Weight statistics of one set of securities in a long/short book.

    Each standalone statistic is measured on the signed weights and again on each leg,
    ``max(w, 0)`` and ``min(w, 0)``, under the same definition, so the leg columns add
    up to the book's where the statistic is additive. Weights and turnovers sum over
    every position, however small, so that they also add up across subgroups;
    ``eps`` only decides what counts as held, long or short, and which positions enter
    effective N and the autocorrelations.

    Parameters
    ----------
    weights : pd.DataFrame
        The whole book's wide weights (dates x cids), as fractions of NAV.
    carried : pd.DataFrame
        The whole book's drifted weights from :func:`_nav_drift`, sliced here rather
        than rebuilt so that a subgroup is drifted against the book's NAV.
    trade_dates : pd.DatetimeIndex
        Dates on which the book is reset.
    columns : pd.Index
        Securities to measure.
    eps : float
        Threshold below which an absolute weight is not a position.
    rebalancings_per_year : float
        Annualisation factor of the turnovers.

    Returns
    -------
    pd.DataFrame
        Indexed by ``"real_date"``, with the columns of
        :data:`LONG_SHORT_WEIGHT_STATS`.
    """
    w = weights.reindex(columns=columns).fillna(0.0)
    arr = w.to_numpy(dtype=float)
    legs = {"": arr, "_long": np.maximum(arr, 0.0), "_short": np.minimum(arr, 0.0)}
    held = {"": np.abs(arr) > eps, "_long": arr > eps, "_short": arr < -eps}

    stats = pd.DataFrame(np.nan, index=w.index, columns=LONG_SHORT_WEIGHT_STATS)
    stats.index.name = "real_date"
    for leg, leg_w in legs.items():
        stats[f"n_holdings{leg}"] = held[leg].sum(axis=1)
        stats[f"effective_n{leg}"] = _effective_n(np.abs(leg_w), held[leg], eps)
        stats[f"weight{leg}"] = 100.0 * leg_w.sum(axis=1)
        stats[f"gross_weight{leg}"] = 100.0 * np.abs(leg_w).sum(axis=1)

    later, earlier = trade_dates[1:], trade_dates[:-1]
    if len(later):
        new = w.reindex(index=later).to_numpy(dtype=float)
        prev = w.reindex(index=earlier).to_numpy(dtype=float)
        drifted = carried.reindex(index=later, columns=columns).to_numpy(dtype=float)
        side = {"": lambda x: x, "_long": np.maximum, "_short": np.minimum}

        on: Dict[str, np.ndarray] = {}
        for leg, cut in side.items():
            n_leg = cut(new, 0.0) if leg else new
            p_leg = cut(prev, 0.0) if leg else prev
            d_leg = cut(drifted, 0.0) if leg else drifted
            # Per security, before any aggregation: trades never net across names.
            # Half the two-way amount, as for a long-only book; a security flipping
            # sign closes one leg and opens the other, so the legs add up exactly.
            on[f"turnover{leg}"] = 100.0 * 0.5 * np.abs(n_leg - d_leg).sum(axis=1)
            on[f"weight_autocorr{leg}"] = _masked_rowwise_corr(
                np.abs(n_leg) if leg else n_leg, np.abs(p_leg) if leg else p_leg, eps
            )

        mean_gross = 0.5 * (np.abs(drifted).sum(axis=1) + np.abs(new).sum(axis=1))
        valid = mean_gross >= eps
        on["turnover_pct_gross"] = np.where(
            valid, on["turnover"] / np.where(valid, mean_gross, 1.0), np.nan
        )

        both = (np.abs(new) > eps) & (np.abs(prev) > eps)
        flips = both & (np.sign(new) != np.sign(prev))
        n_both = both.sum(axis=1)
        on["n_flips"] = flips.sum(axis=1).astype(float)
        on["sign_persistence"] = np.where(
            n_both > 0, (n_both - flips.sum(axis=1)) / np.maximum(n_both, 1), np.nan
        )

        for stat in ("turnover", "turnover_pct_gross"):
            for leg in ("", "_long", "_short"):
                if f"{stat}{leg}" in on:
                    on[f"{stat}_annualised{leg}"] = (
                        on[f"{stat}{leg}"] * rebalancings_per_year
                    )
        for stat, values in on.items():
            stats.loc[later, stat] = values

    counts = [f"n_holdings{leg}" for leg in legs]
    stats[counts] = stats[counts].astype(int)
    return stats


def _leg_view(
    stats: pd.DataFrame, leg: str, base: List[str] = STANDALONE_WEIGHT_STATS
) -> pd.DataFrame:
    """
    One leg of a long/short book under the leg-neutral statistic names: the ``_long``
    or ``_short`` columns of ``stats`` with the suffix removed.

    Parameters
    ----------
    stats : pd.DataFrame
        Output of :func:`_long_short_block` or of the beta statistics, possibly with
        "real_date" and "group" columns.
    leg : str
        "long" or "short".
    base : list of str, default STANDALONE_WEIGHT_STATS
        Leg-neutral names of the statistics to select.

    Returns
    -------
    pd.DataFrame
        The same rows, with the columns of ``base``.
    """
    keys = [c for c in ("real_date", "group") if c in stats.columns]
    names = {f"{stat}_{leg}": stat for stat in base}
    return stats[keys + list(names)].rename(columns=names)


def _group_labels(
    columns: pd.Index,
    group_map: Optional[Dict[str, str]],
    other_label: str,
) -> pd.Series:
    """
    Resolve the subgroup label of every security in ``columns``.

    Parameters
    ----------
    columns : pd.Index
        Security identifiers (cids) to label.
    group_map : dict or None
        Mapping of cid to subgroup label.
    other_label : str
        Fallback for a security the mapping omits, and for one it maps to a missing
        label.

    Returns
    -------
    pd.Series
        Group label per security, indexed by cid.
    """
    mapping = dict(group_map or {})
    labels = pd.Series(
        [mapping.get(cid, other_label) for cid in columns], index=columns, dtype=object
    )
    labels = labels.where(labels.notna(), other_label).astype(str)

    unmapped = [cid for cid in columns if cid not in mapping]
    if unmapped:
        logger.info(
            "%d security(ies) are absent from `groups` and were assigned to '%s': %s",
            len(unmapped),
            other_label,
            sorted(map(str, unmapped)),
        )
    return labels


def _cid_label_map(labels: Iterable[str]) -> Dict[str, str]:
    """
    Map subgroup labels onto valid cross-section identifiers.

    A cid is the part of a ticker preceding the first underscore, so an underscore in
    a label would corrupt the ticker it ends up in; underscores are replaced with
    hyphens.

    Parameters
    ----------
    labels : iterable of str
        Labels to convert.

    Raises
    ------
    ValueError
        If two distinct labels collide once underscores are replaced.

    Returns
    -------
    dict
        Mapping of label to cid.
    """
    mapping = {str(lbl): str(lbl).replace("_", "-") for lbl in dict.fromkeys(labels)}

    collisions: Dict[str, List[str]] = {}
    for raw, cid in mapping.items():
        collisions.setdefault(cid, []).append(raw)
    clashing = {cid: raws for cid, raws in collisions.items() if len(raws) > 1}
    if clashing:
        raise ValueError(
            "Subgroup labels collide once underscores are replaced with hyphens, so "
            f"they cannot be used as cross-sections: {clashing}."
        )
    return mapping


def _check_drift_options(book_type: str, eps: float, missing_return: str) -> None:
    """
    Raise :class:`PortfolioInputError` if a drift option is outside its values.
    """
    if book_type not in BOOK_TYPES:
        raise PortfolioInputError(
            f"`book_type` must be one of {list(BOOK_TYPES)}, got {book_type!r}."
        )
    if not isinstance(eps, numbers.Real) or not 0.0 < eps < np.inf:
        raise PortfolioInputError(
            f"`eps` must be a finite number above zero, got {eps!r}."
        )
    if missing_return not in MISSING_RETURN_POLICIES:
        raise PortfolioInputError(
            f"`missing_return` must be one of {list(MISSING_RETURN_POLICIES)}, got "
            f"{missing_return!r}."
        )


def _resolve_book_type(values: np.ndarray, book_type: str, eps: float) -> str:
    """
    Check weights against ``book_type`` and resolve "auto".

    Parameters
    ----------
    values : np.ndarray
        Weights as fractions of NAV, NaN where not held.
    book_type : str
        One of :data:`BOOK_TYPES`.
    eps : float
        A weight below ``-eps`` is a short position.

    Raises
    ------
    PortfolioInputError
        If a weight is infinite, or a weight is short and ``book_type`` is
        "long_only".

    Returns
    -------
    str
        "long_only" or "long_short".
    """
    if np.isinf(values).any():
        raise PortfolioInputError(
            "`weights` holds infinite values; weights must be finite fractions of "
            "NAV, NaN marking a security not held."
        )
    with np.errstate(invalid="ignore"):
        has_short = bool((values < -eps).any())
    if book_type == "auto":
        return "long_short" if has_short else "long_only"
    if book_type == "long_only" and has_short:
        raise PortfolioInputError(
            "`weights` holds short positions (below -eps) but book_type is "
            "'long_only'. Pass book_type='long_short', or 'auto' to decide from the "
            "weights."
        )
    return book_type


def _read_betas(betas: pd.DataFrame) -> pd.DataFrame:
    """
    Read supplied ``betas`` (long or wide, dates x cids) as a wide float matrix.

    Raises
    ------
    PortfolioInputError
        If the betas hold an infinite value (NaN marks a missing beta), or, through
        :func:`_as_wide`, repeat or misorder dates.
    ValueError
        If the frame cannot be read as dates x securities.
    """
    wide = _as_wide(betas, "betas")
    if np.isinf(wide.to_numpy()).any():
        raise PortfolioInputError(
            "`betas` holds infinite values; leave a beta NaN where none is known."
        )
    return wide


def _assert_daily(index: pd.DatetimeIndex, name: str) -> None:
    """
    Raise :class:`PortfolioInputError` unless ``index`` is a daily calendar.

    Beta statistics read each return on its own date and annualise with 252
    observations a year, so a weekly or monthly calendar would mislabel both.
    """
    if len(index) < 2:
        return
    gap = float(np.median(np.diff(index.asi8))) / 86_400e9
    if gap > _THRESHOLDS["daily_max_median_gap_days"]:
        raise PortfolioInputError(
            f"Beta statistics need daily data, but the dates of `{name}` lie a median "
            f"of {gap:g} days apart. Pass daily data."
        )


def _asof(frame: pd.DataFrame, dates: pd.DatetimeIndex, strict: bool) -> pd.DataFrame:
    """
    Row of ``frame`` in force at each of ``dates``: the last one dated strictly before
    it (``strict=True``) or on or before it (``strict=False``); NaN if there is none.
    Never a row dated after.
    """
    out = np.full((len(dates), frame.shape[1]), np.nan)
    if len(frame):
        pos = frame.index.searchsorted(dates, side="left" if strict else "right") - 1
        found = pos >= 0
        out[found] = frame.to_numpy(dtype=float)[pos[found]]
    return pd.DataFrame(out, index=dates, columns=frame.columns)


def _beta_block(
    w: np.ndarray, beta: np.ndarray, covered: np.ndarray, eps: float
) -> Dict[str, np.ndarray]:
    """
    Holdings-based beta statistics of one set of securities, one reading per row.

    The legs are split at zero rather than at ``eps``, so that they add up to the book
    exactly however small a position; ``eps`` only decides when a leg counts as
    empty, which leaves its averages, ratio and coverage NaN. The exposures are then
    zero, a real reading, which keeps them additive across subgroups.

    Parameters
    ----------
    w : np.ndarray
        Weights as fractions of NAV (dates x securities), zero where not held.
    beta : np.ndarray
        Beta of each security in force on each date, the fallback included.
    covered : np.ndarray
        1.0 where the beta was supplied or estimated, 0.0 where it is the fallback.
    eps : float
        Leg size below which a leg is empty.
    """
    long, short = np.maximum(w, 0.0), np.minimum(w, 0.0)
    size_l, size_s = long.sum(axis=1), -short.sum(axis=1)
    adj_l, adj_s = (long * beta).sum(axis=1), (short * beta).sum(axis=1)
    has_l, has_s = size_l >= eps, size_s >= eps

    def ratio(num: np.ndarray, den: np.ndarray, ok: np.ndarray) -> np.ndarray:
        return np.where(ok, num / np.where(ok, den, 1.0), np.nan)

    return {
        "beta_long": ratio(adj_l, size_l, has_l),
        "beta_short": ratio(-adj_s, size_s, has_s),
        "beta_adj_long": adj_l,
        "beta_adj_short": adj_s,
        "beta_net": adj_l + adj_s,
        "beta_gross": adj_l - adj_s,
        "beta_ratio": ratio(adj_l, np.abs(adj_s), has_s & (np.abs(adj_s) >= eps)),
        "beta_coverage_long": ratio((long * covered).sum(axis=1), size_l, has_l),
        "beta_coverage_short": ratio((-short * covered).sum(axis=1), size_s, has_s),
    }


def _held_weights(
    weights: pd.DataFrame,
    trade_dates: pd.DatetimeIndex,
    returns: pd.DataFrame,
    r_cash: Optional[Union[float, pd.Series]],
    eps: float,
    missing_return: str,
) -> pd.DataFrame:
    """
    The weights held on each date, the row dated ``t`` being the book that earns the
    return dated ``t``.

    The book set on each trade date is held buy and hold on NAV until the next one -
    the engine of :func:`_nav_drift`, but with every row kept and each row reflecting
    returns only through the day before it.

    Returns
    -------
    pd.DataFrame
        Indexed by every date of ``weights`` from the first trade date on.
    """
    gap = trade_dates.searchsorted(weights.index, side="right") - 1
    rows = weights.index[gap >= 0]
    return _apply_weight_drift(
        weights.loc[rows].fillna(0.0),
        returns.reindex(index=rows, columns=weights.columns) / 100.0,
        gap[gap >= 0],
        nav_basis=True,
        r_cash=r_cash,
        eps=eps,
        missing_return=missing_return,
        lag_returns=True,
    )


def _window(series: pd.Series, window: Optional[int]):
    """
    Rolling window of ``window`` rows needing ``window // 2`` observations, or an
    expanding one needing three when ``window`` is None (its last row is the whole
    sample).
    """
    if window is None:
        return series.expanding(min_periods=3)
    return series.rolling(window, min_periods=window // 2)


def _ols_on_market(
    y: pd.DataFrame, m: pd.Series, window: Optional[int]
) -> pd.DataFrame:
    """
    OLS with an intercept of each column of ``y`` ("long", "short", "total") on
    ``m``, from rolling or expanding moments; see :func:`_window`.

    ``beta = cov(y, m) / var(m)`` and ``alpha = mean(y) - beta * mean(m)`` per period.
    For "total" also ``R2 = corr(y, m) ** 2`` and the plain OLS standard error of the
    slope, ``sqrt((1 - R2) var(y) / ((n - 2) var(m)))``, which assumes uncorrelated
    residuals and is not autocorrelation-robust.
    """
    var_m = _window(m, window).var()
    var_m = var_m.where(var_m > 0.0)
    mean_m = _window(m, window).mean()
    n = _window(m, window).count()

    out = pd.DataFrame({"n_obs": n}, index=m.index)
    for leg in ("long", "short", "total"):
        beta = _window(y[leg], window).cov(m) / var_m
        out[f"beta_{leg}"] = beta
        out[f"alpha_{leg}"] = _window(y[leg], window).mean() - beta * mean_m
    r2 = _window(y["total"], window).corr(m) ** 2
    out["r2_total"] = r2
    with np.errstate(invalid="ignore", divide="ignore"):
        out["se_beta_total"] = np.sqrt(
            (1.0 - r2) * _window(y["total"], window).var() / ((n - 2.0) * var_m)
        )
    return out


def _check_identity(
    lhs, rhs, what: str, tol: float = _THRESHOLDS["identity_tol"]
) -> None:
    """
    Raise ``AssertionError`` if ``lhs`` and ``rhs`` differ anywhere by more than
    ``tol`` relative to ``max(1, |lhs|, |rhs|)``, or are NaN in different places.
    These identities hold by construction; a failure is a bug, not an input problem.
    """
    lhs, rhs = np.asarray(lhs, dtype=float), np.asarray(rhs, dtype=float)
    with np.errstate(invalid="ignore"):
        gap = np.abs(lhs - rhs)
        scale = np.maximum(1.0, np.maximum(np.abs(lhs), np.abs(rhs)))
        bad = (gap > tol * scale) | (np.isnan(lhs) != np.isnan(rhs))
    if bad.any():
        finite = gap[bad & np.isfinite(gap)]
        raise AssertionError(
            f"PortfolioAnalyser identity violated: {what} (largest gap "
            f"{finite.max() if finite.size else np.nan:.3g}). This is a bug; please "
            "report it."
        )


class PortfolioAnalyser:
    """
    Weight and return diagnostics for a portfolio of single securities.

    The same statistics are available along three axes, combined freely:

    - the portfolio as a whole, which is the default;
    - subgroups of securities defined by ``groups``, selected with ``by_group=True``,
      measured on the subgroup's own columns of the portfolio weight matrix;
    - the active position against ``benchmark``, selected with ``active=True``, which
      applies the same measurements to the portfolio's weights net of the benchmark's.
      Long-only books only: a long/short book is measured against cash, with
      :meth:`beta_stats` and :meth:`beta_stats_returns` in place of the active
      analysis.

    Which statistics aggregate across subgroups, and which are daily rather than
    per-rebalancing readings, is set out in :meth:`weight_stats`.

    Parameters
    ----------
    weights : pd.DataFrame or QuantamentalDataFrame
        Portfolio weights per security and date, as fractions of the portfolio. Either
        long format with columns ``"cid"``, ``"real_date"`` and ``"value"`` - the
        output of :func:`macrosynergy.securities.index.compute_daily_weights` - or a
        wide frame indexed by date with one column per security. A missing weight is
        read as "not held". Weights may be static targets held flat between
        rebalancings or already drifting with returns; see
        :meth:`adjust_weights_with_drift` to turn the former into the latter. That
        method requires a ``universe``, since a target panel alone cannot say whether a
        security stopped being re-stated or stopped being investable, and holding one
        that has left the universe at its last weight never sells it.
    rebalance_freq : str
        Pandas period alias defining how often the book is reset to its targets, one
        of {"B", "W", "M", "Q", "Y"}. Matches the argument of the same name on
        :func:`macrosynergy.securities.index.compute_daily_weights`, and must describe
        the *portfolio's* schedule even when measuring against a benchmark: the
        benchmark reconstitutes on its own, and only the portfolio's rebalancings say
        when the book was actually traded.
    benchmark : pd.DataFrame or QuantamentalDataFrame, optional
        Benchmark weights in the same format and units as ``weights``. Required for
        any ``active=True`` call. Portfolio and benchmark are aligned on the union of
        their securities and the intersection of their dates. A long/short book has
        no active analysis - its performance benchmark is cash - and uses
        ``benchmark`` only as the market its betas are measured against: the
        benchmark's daily return, ``sum(b r) / sum(b)``, the row dated ``t`` being the
        benchmark held on ``t`` (e.g. the output of
        :func:`macrosynergy.securities.index.compute_daily_weights`). ``returns`` must
        then cover every benchmark member.
    returns : pd.DataFrame or QuantamentalDataFrame, optional
        Single-security returns in the same format as ``weights``, in percentage
        points as JPMaQS return categories are. Required by :meth:`attribution`, whose
        contributions come back in the same units. Also used to remove drift from the
        turnover readings; without it, turnover measures the change in weights between
        rebalancings with drift left in.
    groups : dict or pd.Series, optional
        Mapping of security (cid) to subgroup label - sector, region, book, or any
        other partition. Required for any ``by_group=True`` call.
    start, end : str or pd.Timestamp, optional
        Bounds of the date window to retain. Default is None on either side, i.e. the
        earliest and latest dates available.
    other_label : str, default "OTHER"
        Subgroup label for securities missing from ``groups``.
    portfolio_name : str, default "PORTFOLIO"
        Name of the portfolio as a whole. Used as the cross-section of whole-portfolio
        statistics converted to a QuantamentalDataFrame, and as the label of the total
        column in :meth:`attribution`.
    book_type : str, default "long_only"
        One of {"long_only", "long_short", "auto"}. "long_only" reports exactly the
        statistics of :data:`STANDALONE_WEIGHT_STATS` and rejects any short position,
        so that shorts are an explicit choice. "long_short" adds those of
        :data:`LONG_SHORT_EXTRA_STATS` and enables ``leg`` in :meth:`weight_stats`.
        "auto" resolves to "long_short" if any weight is below ``-eps``; the resolved
        value is stored in ``book_type_``.
    r_cash : float or pd.Series, optional
        Return on cash, ``1 - net`` of NAV, in percentage points per observation, as
        ``returns`` are; a series is indexed by date. Used only to drift the book
        between rebalancings. Default None, i.e. 0%.
    eps : float, default 1e-8
        A security is held if its absolute weight exceeds ``eps``, long if its weight
        exceeds ``eps`` and short if below ``-eps``; a normaliser below ``eps``
        leaves a ratio NaN. It only classifies and never changes a weight.
    missing_return : str, default "raise"
        What a missing return of a held security means when the book is drifted
        between rebalancings, or its leg returns are formed in
        :meth:`beta_stats_returns`: "raise" an error, or "zero", i.e. a 0% return.
    betas : pd.DataFrame or QuantamentalDataFrame, optional
        Per-security betas known as of each date, long or wide like ``weights``. A
        beta dated on or before a weight date applies to it; one dated after never
        does. The preferred source of betas for :meth:`beta_stats`.
    beta_fn : callable, optional
        Alternative to ``betas``: ``beta_fn(excess_returns, excess_market)`` returns
        one beta per security as a pd.Series indexed by cid, NaN where it has none.
        It is called on each trade date with the daily history dated strictly before
        it - every security's and the benchmark's return less ``r_cash``, in
        percentage points, from the first return up to the day before the trade -
        and its betas apply from that trade date until the next. :meth:`ols_beta`
        builds one. Needs ``returns`` and ``benchmark``; history before ``start`` is
        used, nothing after ``end``.
    beta_fallback : float, default 1.0
        Beta of a security for which ``betas`` or ``beta_fn`` give none. Reported
        through ``beta_coverage_long`` and ``beta_coverage_short``.

    Raises
    ------
    TypeError
        If ``groups`` is neither a mapping nor a pandas Series, or ``beta_fn`` is not
        callable.
    PortfolioInputError
        A subclass of ``ValueError``: a short position with
        ``book_type="long_only"``, an infinite weight or beta, a repeated date or
        security or dates out of order in a wide frame, an invalid
        ``rebalance_freq``, ``book_type``, ``eps``, ``missing_return`` or
        ``beta_fallback``, or both ``betas`` and ``beta_fn``.
    ValueError
        If any input frame is empty, malformed, or cannot be aligned, or if the
        weights skip a whole ``rebalance_freq`` period, which would let one turnover
        reading cover several rebalancings.

    Attributes
    ----------
    weights, benchmark, returns : pd.DataFrame
        The inputs as wide (dates x cids) float matrices, trimmed to the date window.
        ``benchmark`` and ``returns`` are None when not supplied.
    active_weights : pd.DataFrame
        Portfolio weights net of the benchmark's. None when no benchmark was
        supplied, and for a long/short book.
    groups : pd.Series
        Subgroup label per security, indexed by cid. None when no mapping was supplied.
    cids : list of str
        Every security covered, i.e. the portfolio's universe, widened by the
        benchmark's for a long-only book.
    trade_dates : pd.DatetimeIndex
        The dates the book is reset on, implied by ``rebalance_freq``.
    rebalancings_per_year : float
        Rebalancings a year implied by ``rebalance_freq``, i.e. the factor the
        annualised turnovers are scaled by.
    start, end : pd.Timestamp
        First and last date of the portfolio weights actually retained.
    book_type_ : str
        "long_only" or "long_short", the resolved ``book_type``.

    Conventions
    -----------
    Weight basis
        Weights are fractions of NAV and are never renormalised: ``net = sum(w)``
        and ``gross = sum(|w|)`` may each differ from one, and ``cash = 1 - net``.
        Weights and turnovers are reported in percentage points of NAV.
    Legs
        ``w_long = max(w, 0)`` and ``w_short = min(w, 0)``, taken after drift. Every
        standalone statistic has a ``_long`` and ``_short`` version computed on that
        leg under the same definition; short weights are reported negative.
        Effective N is ``1 / sum((|w| / gross) ** 2)`` over held positions, per leg
        normalised by the leg's own size, never by net.
    Drift
        Between rebalancings the book is held buy and hold on NAV:
        ``w_i' = w_i (1 + r_i) / (1 + R_nav)`` with
        ``R_nav = sum(w r) + (1 - net) r_cash``, compounded over the observations
        between two trade dates. Never divided by the sum of the drifted weights,
        which approaches zero on a market-neutral book.
    Turnover
        With ``d = w_new - w_drifted`` taken per security, ``turnover`` is
        ``0.5 * sum(|d|)``: the one-way turnover of a fully invested long-only book,
        and on a long/short book the average of buys and sells. ``turnover_long``
        and ``turnover_short`` apply it to each leg, so they add up to ``turnover``
        exactly; a security flipping sign closes one leg and opens the other.
        ``turnover_pct_gross`` divides ``turnover`` by the mean of the drifted and
        the new gross exposure.
    Benchmark
        ``benchmark`` is the one benchmark, whatever the book. A long-only book is
        measured against its weights. A long/short book's performance benchmark is
        cash, so it has no active statistics, no active attribution and no Brinson
        attribution; ``benchmark`` is the market its betas refer to, and its daily
        return ``m = sum(b r) / sum(b)`` is the market return of
        :meth:`beta_stats_returns` and of ``beta_fn``.
    Excess returns
        Every beta statistic is computed on returns in excess of cash,
        ``r - r_cash``, in percentage points per observation; ``r_cash=None`` is 0%.
        Returns must be daily, and annualisation uses 252 observations a year.
    Timing
        The weight row dated ``t`` is the book held during ``t``: it earns the return
        dated ``t``. On a trade date it is the post-trade book; between trade dates it
        is the previous one drifted through ``t - 1``. ``beta_fn`` is therefore
        called on each trade date with returns dated strictly before it - the
        information the book was set on - and never sees ``r(t)`` or anything later;
        its betas hold until the next trade date. A supplied beta applies from its
        own date on, i.e. as of ``<= t``.
    Leg signs
        ``w_short = min(w, 0)`` is negative, so ``beta_adj_short`` and the short
        leg's excess return ``S`` carry the sign of the position: a short leg of
        positive-beta names has ``beta_adj_short < 0`` and an ex-post ``beta_short <
        0``. ``beta_short`` in :meth:`beta_stats` is the leg's average beta, positive
        for positive-beta names. The legs are split at zero, so they add up to the
        book exactly.
    Beta definitions
        Holdings-based, per date, with each security's beta at that date:
        ``beta_long = sum(w_long b) / sum(w_long)``, ``beta_short = sum(|w_short| b)
        / sum(|w_short|)``, ``beta_adj_long = sum(w_long b)``, ``beta_adj_short =
        sum(w_short b)``, ``beta_net`` their sum and ``beta_gross`` their difference,
        ``beta_ratio = beta_adj_long / |beta_adj_short|``. Betas are supplied or
        come from ``beta_fn``; :meth:`ols_beta` regresses ``r_i - r_cash`` on
        ``m - r_cash``. Returns-based, ex post:
        with held weights ``w``, ``L = sum(w_long (r - r_cash))`` and ``S =
        sum(w_short (r - r_cash))``, so ``L + S`` is the book's return over cash;
        each of ``L``, ``S`` and ``L + S`` is regressed on ``m - r_cash``.

    Notes
    -----

    The annualised turnover answers what the book costs to run over a year and is the
    one to compare across cadences - but it is not a cadence-neutral measure of how
    active a strategy is, and the difference matters. Turnover is the length of the
    path the weights travel, not the distance between their endpoints. Only where every
    weight moves monotonically between rebalancings does the path length telescope, and
    the same journey then annualises to the same figure however finely it is cut.
    Movement that reverses does not: signal noise, and the drift a fixed target has to
    be pulled back from, lengthen the measured path the more often it is measured. That
    component behaves like a random walk, whose path length grows with the square root
    of the number of steps, so its annualised turnover scales with the square root of
    the rebalancing frequency - a daily and an annual rebalancing of identical targets
    over identical markets differ by a factor of around ``sqrt(252)`` on it.
    """

    def __init__(
        self,
        weights: pd.DataFrame,
        rebalance_freq: str,
        benchmark: Optional[pd.DataFrame] = None,
        returns: Optional[pd.DataFrame] = None,
        groups: Optional[Union[Dict[str, str], pd.Series]] = None,
        start: Optional[Union[str, pd.Timestamp]] = None,
        end: Optional[Union[str, pd.Timestamp]] = None,
        other_label: str = "OTHER",
        portfolio_name: str = "PORTFOLIO",
        book_type: str = "long_only",
        r_cash: Optional[Union[float, pd.Series]] = None,
        eps: float = 1e-8,
        missing_return: str = "raise",
        betas: Optional[pd.DataFrame] = None,
        beta_fn: Optional[Callable[[pd.DataFrame, pd.Series], pd.Series]] = None,
        beta_fallback: float = 1.0,
    ):
        if not isinstance(other_label, str):
            raise TypeError("`other_label` must be a string.")
        if not isinstance(portfolio_name, str):
            raise TypeError("`portfolio_name` must be a string.")
        if groups is not None and not isinstance(groups, (dict, pd.Series)):
            raise TypeError("`groups` must be a dict or a pandas Series.")
        try:
            _validate_frequency(rebalance_freq, "rebalance_freq")
        except ValueError as exc:
            raise PortfolioInputError(
                f"{exc} Pass the cadence the book is reset on, e.g. 'M' for monthly."
            ) from exc
        _check_drift_options(book_type, eps, missing_return)
        if beta_fn is not None and not callable(beta_fn):
            raise TypeError("`beta_fn` must be callable.")
        if beta_fn is not None and betas is not None:
            raise PortfolioInputError(
                "Pass either `betas` or `beta_fn`, not both: supplied betas are never "
                "mixed with computed ones."
            )
        if (
            not isinstance(beta_fallback, numbers.Real)
            or isinstance(beta_fallback, bool)
            or not np.isfinite(beta_fallback)
        ):
            raise PortfolioInputError(
                f"`beta_fallback` must be a finite number, got {beta_fallback!r}."
            )

        self.other_label = other_label
        self.portfolio_name = portfolio_name
        self.rebalance_freq = rebalance_freq
        self.rebalancings_per_year = _REBALANCINGS_PER_YEAR[rebalance_freq]
        self.eps = float(eps)
        self.missing_return = missing_return
        self.r_cash = r_cash
        self._drift_cache: Optional[pd.DataFrame] = None
        self._beta_cache: Optional[Tuple[pd.DataFrame, pd.DataFrame]] = None
        self.beta_fn = beta_fn
        self.beta_fallback = float(beta_fallback)

        self.weights = self._trim(_as_wide(weights, "weights"), start, end)
        bench_wide = _as_wide(benchmark, "benchmark") if benchmark is not None else None
        self.benchmark = (
            self._trim(bench_wide, start, end) if bench_wide is not None else None
        )
        returns_wide = _as_wide(returns, "returns") if returns is not None else None
        self.returns = (
            self._trim(returns_wide, start, end) if returns_wide is not None else None
        )
        # `beta_fn` may use history before `start`, never anything after `end`.
        cutoff = pd.Timestamp(end) if end is not None else None
        self._returns_hist = (
            returns_wide.loc[:cutoff] if returns_wide is not None else None
        )
        self._benchmark_hist = (
            bench_wide.loc[:cutoff] if bench_wide is not None else None
        )
        self._betas = _read_betas(betas) if betas is not None else None

        self.start, self.end = self.weights.index.min(), self.weights.index.max()
        self.book_type_ = _resolve_book_type(
            self.weights.to_numpy(dtype=float), book_type, self.eps
        )
        # A long/short book has no active position: its benchmark only defines the
        # market its betas refer to, so it is neither aligned nor added to `cids`.
        bench_active = self.benchmark is not None and self.book_type_ == "long_only"
        # Derived from the portfolio's own calendar: when measuring against a
        # benchmark, the benchmark drifts and reconstitutes on its own schedule, so
        # only the portfolio's rebalancings say when the book was actually traded.
        self.trade_dates = _trade_dates(self.weights.index, rebalance_freq)
        if len(self.trade_dates) < 2:
            logger.warning(
                "The weights span fewer than two '%s' rebalancing periods, so no "
                "turnover or autocorrelation can be measured.",
                rebalance_freq,
            )

        # Held alongside the raw weights: the standalone statistics must be measured
        # on the portfolio's own universe and calendar, unaffected by the benchmark.
        if bench_active:
            self._w_aligned, self._b_aligned, self.active_weights = _align_active(
                self.weights, self.benchmark
            )
        else:
            self._w_aligned = self._b_aligned = self.active_weights = None

        self._group_map = (
            {str(k): v for k, v in dict(groups).items()} if groups is not None else None
        )
        universe = (
            self.weights.columns.union(self.benchmark.columns)
            if bench_active
            else self.weights.columns
        )
        self.cids = list(universe)
        self.groups = (
            _group_labels(universe, self._group_map, other_label)
            if self._group_map is not None
            else None
        )

        self._warn_if_percentage_weights()
        if r_cash is None:
            self._warn_if_cash_matters()

    def _warn_if_cash_matters(self) -> None:
        """
        Warn when the drift's default 0% cash return applies to a book far from fully
        invested, i.e. when it moves the turnover baseline materially.
        """
        if self.returns is None or len(self.trade_dates) < 2:
            return
        net = self.weights.fillna(0.0).sum(axis=1).reindex(self.trade_dates[:-1])
        uninvested = (1.0 - net).abs() > _THRESHOLDS["cash_warn"]
        if uninvested.any():
            logger.warning(
                "Net exposure differs from 100%% by more than %.0fpp on %d rebalancing "
                "date(s), first on %s, and no `r_cash` was supplied: the drift between "
                "rebalancings assumes a 0%% return on the cash balance (1 - net). Pass "
                "`r_cash` to drift it at the actual rate.",
                100 * _THRESHOLDS["cash_warn"],
                int(uninvested.sum()),
                f"{net.index[uninvested.to_numpy()][0]:%Y-%m-%d}",
            )

    def _reject_active(self) -> None:
        """
        Raise for any active or benchmark call on a long/short book, whose benchmark
        is cash.
        """
        if self.book_type_ == "long_short":
            raise PortfolioInputError(
                "active analysis is not defined for long_short books; the benchmark "
                "is cash; use beta_stats()/beta_stats_returns()"
            )

    @staticmethod
    def adjust_weights_with_drift(
        weights: pd.DataFrame,
        returns: pd.DataFrame,
        universe: pd.DataFrame,
        rebalance_freq: str = "M",
        book_type: str = "long_only",
        r_cash: Optional[Union[float, pd.Series]] = None,
        eps: float = 1e-8,
        missing_return: str = "raise",
    ) -> pd.DataFrame:
        """
        Let static target weights drift with returns between rebalancings.

        Resets to target weights on the first business day of each rebalancing
        period, then drifts with returns until the next reset. ``turnover`` is
        unaffected, but ``n_holdings``, ``effective_n`` and the weight columns read
        differently on a drifting book than on a flat one.

        Parameters
        ----------
        weights : pd.DataFrame or QuantamentalDataFrame
            Target weights per security and date, long or wide, as fractions (need
            not be normalised). Carried forward for the rebalancing period they are
            recorded in and the one after, then expired; a period left with no target
            anywhere in it raises rather than carrying across it.
        returns : pd.DataFrame or QuantamentalDataFrame
            Single-security returns in the same format, in percentage points. NaN
            means untradable that day: the security holds its last weight and earns
            nothing until a return resumes or the next rebalancing resets it.
        universe : pd.DataFrame or QuantamentalDataFrame
            Boolean selection of securities per date, long or wide, truthy where a
            security belongs to the book. Read once at the start of each rebalancing
            period and held for the whole period; a change recorded mid-period only
            takes effect at the next rebalancing. A security dropped as of a
            rebalancing is removed then and the rest rescaled to sum to one. An
            unmentioned date or security counts as included, so a partial frame
            narrows the book rather than emptying it. Pass an all-true frame for a
            fixed universe.
        rebalance_freq : str, default "M"
            Pandas period alias for how often the book resets to target and
            ``universe`` is re-read, one of {"B", "W", "M", "Q", "Y"}.
        book_type : str, default "long_only"
            "long_only" behaves as described above and rejects short targets.
            "long_short" treats targets as fractions of NAV that are never rescaled:
            the book drifts buy and hold on NAV, with the cash balance ``1 - net``
            earning ``r_cash``, and a security leaving the universe passes its weight
            to cash rather than to the other securities. "auto" picks "long_short"
            when any target is below ``-eps``. See the class Conventions.
        r_cash : float or pd.Series, optional
            "long_short" only: return on cash, in percentage points per business
            day, a series indexed by date. Default None, i.e. 0%.
        eps : float, default 1e-8
            "long_short" only: a target is a position if its absolute value exceeds
            ``eps``.
        missing_return : str, default "raise"
            "long_short" only: a missing return of a held security raises, or with
            "zero" counts as 0%. The long-only convention described under
            ``returns`` does not apply.

        Returns
        -------
        pd.DataFrame
            Wide daily weights (business days x cids), ready to pass back in as
            ``weights``: each row summing to one in "long_only" mode, and summing to
            the drifted net exposure in "long_short" mode. Opens on the first date
            carrying a target, not the first return. A security outside the universe
            is NaN rather than 0.0; both read as "not held".

        Raises
        ------
        ValueError
            If ``rebalance_freq`` is not a supported alias, if ``universe`` does not
            name exactly the securities covered by ``weights`` and ``returns``, or if
            ``weights`` leaves a whole rebalancing period without a target.
        PortfolioInputError
            If a target is short with ``book_type="long_only"``, an option is
            invalid, or, in "long_short" mode, a held security's return is missing
            (with ``missing_return="raise"``) or wipes out the position or the NAV.

        See Also
        --------
        macrosynergy.securities.index.compute_daily_weights : the same drift applied to
            an index constituent set, with membership explicit in ``constituents``.
        """
        _validate_frequency(rebalance_freq, "rebalance_freq")
        _check_drift_options(book_type, eps, missing_return)
        target = _as_wide(weights, "weights")
        rets = _as_wide(returns, "returns")
        book_type = _resolve_book_type(target.to_numpy(dtype=float), book_type, eps)

        cids = target.columns.union(rets.columns)
        # Opens on the first target, not the first return, so the opening period
        # isn't normalised by a zero target sum and dropped.
        calendar = pd.bdate_range(
            target.index.min(), target.index.union(rets.index).max(), freq="B"
        )
        target = _carry_targets_forward(
            target.reindex(columns=cids), calendar, rebalance_freq
        )
        # NaN, not filled: `_apply_weight_drift` reads a missing return as "hold last
        # weight", where a filled 0.0 would instead compound as a real zero return.
        rets = rets.reindex(index=calendar, columns=cids) / 100.0

        # Snapped to the rebalancing dates: `universe` is a selection, not a
        # day-to-day tradability signal, so a mid-period change shouldn't force an
        # intra-period sale and redistribution (`returns` handles that instead).
        investable = _build_reconstitution_membership(
            _universe_mask(universe, cids, calendar).astype(float), rebalance_freq
        ).ne(0.0)
        drifted = _apply_weight_drift(
            target.where(investable).fillna(0.0),
            rets,
            _assign_period_labels(calendar, rebalance_freq),
            nav_basis=book_type == "long_short",
            r_cash=r_cash,
            eps=eps,
            missing_return=missing_return,
        )

        drifted = drifted.where(investable)
        drifted.index.name = "real_date"
        drifted.columns.name = "cid"
        return drifted

    @staticmethod
    def _trim(
        wide: pd.DataFrame,
        start: Optional[Union[str, pd.Timestamp]],
        end: Optional[Union[str, pd.Timestamp]],
    ) -> pd.DataFrame:
        """
        Restrict a wide frame to the ``[start, end]`` date window.

        Parameters
        ----------
        wide : pd.DataFrame
            Wide frame indexed by date.
        start, end : str or pd.Timestamp or None
            Bounds of the window, either of them None for no bound on that side.

        Raises
        ------
        ValueError
            If the window leaves no dates, which otherwise surfaces much later as an
            empty statistics frame.

        Returns
        -------
        pd.DataFrame
            The trimmed frame.
        """
        if start is None and end is None:
            return wide
        trimmed = wide.loc[
            pd.Timestamp(start) if start is not None else None : (
                pd.Timestamp(end) if end is not None else None
            )
        ]
        if trimmed.empty:
            raise ValueError(
                f"No dates remain between start={start} and end={end}; the data spans "
                f"{wide.index.min():%Y-%m-%d} to {wide.index.max():%Y-%m-%d}."
            )
        return trimmed

    def _warn_if_percentage_weights(self) -> None:
        """
        Warn when the weights look like percentage points rather than fractions.
        """
        gross = self.weights.abs().sum(axis=1).replace(0.0, np.nan)
        typical = float(gross.median()) if gross.notna().any() else np.nan
        if np.isfinite(typical) and typical > _THRESHOLDS["pct_weight"]:
            logger.warning(
                "Gross exposure of `weights` has a median of %.1f, suggesting "
                "percentage points rather than fractions; reported weights and "
                "turnovers will be overstated by a factor of 100.",
                typical,
            )

    def _resolve_frames(self, active: bool) -> Tuple[pd.DataFrame, ...]:
        """
        Return the weight matrices a statistics call should be measured on.

        Parameters
        ----------
        active : bool
            If True, measure against the benchmark.

        Raises
        ------
        ValueError
            If ``active`` is True but no benchmark was supplied.

        Returns
        -------
        tuple of pd.DataFrame
            The raw portfolio weights alone, or the benchmark-aligned portfolio,
            benchmark and active matrices. Callers read the last element, which is the
            matrix to measure either way.
        """
        if not active:
            return (self.weights,)
        w, b, active_w = self._w_aligned, self._b_aligned, self.active_weights
        if w is None or b is None or active_w is None:
            raise ValueError(
                "`benchmark` must be supplied to PortfolioAnalyser for active "
                "statistics."
            )
        return (w, b, active_w)

    def _no_trade_baselines(
        self, frames: Tuple[pd.DataFrame, ...]
    ) -> Tuple[pd.DataFrame, ...]:
        """
        No-trade baseline for every weight matrix a statistics call will measure.

        Built once on the whole portfolio, so that a subgroup can be sliced out of it
        and still be drifted against the portfolio's capital rather than its own.

        Parameters
        ----------
        frames : tuple of pd.DataFrame
            Output of :meth:`_resolve_frames`.

        Returns
        -------
        tuple of pd.DataFrame
            One baseline per input frame, each indexed by trade date. The active
            baseline is the portfolio's less the benchmark's, differenced after the
            fact because an active book nets to roughly zero and a zero-sum vector has
            no capital base to grow.
        """
        trade_dates = self.trade_dates.intersection(frames[-1].index)
        if len(frames) == 1:
            return (_no_trade_weights(frames[0], trade_dates, self.returns),)

        carry_w = _no_trade_weights(frames[0], trade_dates, self.returns)
        carry_b = _no_trade_weights(frames[1], trade_dates, self.returns)
        return (carry_w, carry_b, carry_w - carry_b)

    def _weight_stats_block(
        self,
        frames: Tuple[pd.DataFrame, ...],
        carries: Tuple[pd.DataFrame, ...],
        columns: pd.Index,
    ) -> pd.DataFrame:
        """
        Weight statistics for one set of securities, indexed by date.

        Parameters
        ----------
        frames : tuple of pd.DataFrame
            Output of :meth:`_resolve_frames`.
        carries : tuple of pd.DataFrame
            Matching no-trade baselines from :meth:`_no_trade_baselines`.
        columns : pd.Index
            Securities to measure, i.e. the whole universe or one subgroup's columns.

        Returns
        -------
        pd.DataFrame
            Indexed by ``"real_date"``, with the columns listed in
            :data:`ACTIVE_WEIGHT_STATS` when ``frames`` carries a benchmark and
            :data:`STANDALONE_WEIGHT_STATS` otherwise.
        """
        if len(frames) == 1:
            w = frames[0][columns]
            trade_dates = self.trade_dates.intersection(w.index)
            stats = _concentration_stats(w)
            stats["turnover"] = _turnover_against(frames[0], carries[0], columns)
            stats["turnover_annualised"] = (
                stats["turnover"] * self.rebalancings_per_year
            )
            stats["weight_autocorr"] = _weight_autocorr(w, trade_dates)
            return stats[STANDALONE_WEIGHT_STATS]

        w, b, active_w = frames
        trade_dates = self.trade_dates.intersection(active_w.index)

        stats = _concentration_stats(active_w[columns]).rename(columns=_ACTIVE_RENAME)
        # Active share is the one-way gross active position, hence half.
        stats["active_share"] = 0.5 * stats.pop("gross_weight")

        # How much more the portfolio traded than the benchmark reconstituted, as
        # distinct from the turnover of the active weight vector itself.
        stats["active_turnover"] = _turnover_against(
            w, carries[0], columns
        ) - _turnover_against(b, carries[1], columns)
        stats["active_weight_turnover"] = _turnover_against(
            active_w, carries[2], columns
        )
        for stat in ("active_turnover", "active_weight_turnover"):
            stats[f"{stat}_annualised"] = stats[stat] * self.rebalancings_per_year
        stats["active_weight_autocorr"] = _weight_autocorr(
            active_w[columns], trade_dates
        )

        # Which side of the universe each name sits on, read off the two weight
        # matrices rather than the active weight: the sign of an active weight says
        # which way the bet runs, not whether the other side holds the name at all.
        # `_align_active` has zero-filled both, so a zero is "not held" - a security
        # sitting in the universe at a zero weight is not an off-benchmark position.
        held = w[columns].ne(0.0)
        in_benchmark = b[columns].ne(0.0)
        off_benchmark = held & ~in_benchmark

        stats["off_benchmark_n"] = off_benchmark.sum(axis=1).astype(float)
        stats["off_benchmark_weight"] = 100.0 * w[columns].where(off_benchmark).sum(
            axis=1
        )
        stats["benchmark_only_n"] = (in_benchmark & ~held).sum(axis=1).astype(float)

        # A date the portfolio sits out carries no weight reading, as in
        # `_concentration_stats`; the count still stands at zero. Where the portfolio
        # is held but sits entirely inside the benchmark, the zero weight is a real
        # reading and is kept.
        stats.loc[~held.any(axis=1), "off_benchmark_weight"] = np.nan
        # Measured on the whole benchmark rather than on `columns`: a subgroup the
        # benchmark does not reach is a genuine off-benchmark allocation, but a date
        # the benchmark is absent on gives nothing to be off - every holding would
        # register as off-benchmark, which is true and tells you nothing.
        stats.loc[
            ~b.ne(0.0).any(axis=1),
            ["off_benchmark_n", "off_benchmark_weight", "benchmark_only_n"],
        ] = np.nan
        return stats[ACTIVE_WEIGHT_STATS]

    def weight_stats(
        self,
        by_group: bool = False,
        active: bool = False,
        as_qdf: bool = False,
        xcat_prefix: str = "PORT",
        leg: str = "total",
    ) -> pd.DataFrame:
        """
        Size, concentration and turnover statistics of the portfolio's weights.

        Parameters
        ----------
        by_group : bool, default False
            If True, report one set of statistics per subgroup of ``groups`` rather
            than one for the portfolio as a whole.
        active : bool, default False
            If True, measure the active position against ``benchmark`` instead of the
            portfolio's own weights.
        as_qdf : bool, default False
            If True, return a QuantamentalDataFrame instead of the tidy frame: one
            cross-section per subgroup - or ``portfolio_name`` when ``by_group`` is
            False - and one category per statistic. Underscores in subgroup labels
            are replaced with hyphens so that the labels are valid cross-sections.
        xcat_prefix : str, default "PORT"
            Prefix of the category names when ``as_qdf`` is True, e.g. a prefix of
            "PORT" yields "PORT_N_HOLDINGS".
        leg : str, default "total"
            One of {"total", "long", "short"}. "long" and "short" need a long/short
            book and report one leg under the names of
            :data:`STANDALONE_WEIGHT_STATS`, computed on ``max(w, 0)`` or
            ``min(w, 0)`` after drift; see the class Conventions. Use a distinct
            ``xcat_prefix`` per leg when converting to a panel, since the category
            names do not carry the leg.

        Raises
        ------
        ValueError
            If ``by_group`` is True but no ``groups`` mapping was supplied, if
            ``active`` is True but no ``benchmark`` was supplied, or if ``as_qdf`` is
            True and every statistic is missing.
        PortfolioInputError
            If ``active`` is True for a long/short book (its benchmark is cash; use
            :meth:`beta_stats`), if ``leg`` is invalid, or is not "total" for an
            active call or a long-only book; or if drifting the book meets a
            missing return (with ``missing_return="raise"``), a return of -100% or
            worse, or a non-positive NAV.

        Returns
        -------
        pd.DataFrame
            Tidy frame with a ``"real_date"`` column, a ``"group"`` column when
            ``by_group`` is True, and one column per statistic - the names in
            :data:`ACTIVE_WEIGHT_STATS` when ``active`` is True, otherwise
            :data:`STANDALONE_WEIGHT_STATS` for a long-only book or a single leg, and
            :data:`LONG_SHORT_WEIGHT_STATS` for a long/short book. Returned as a
            QuantamentalDataFrame when ``as_qdf`` is True.

        Notes
        -----
        Subgroup statistics are measured on the subgroup's columns of the
        portfolio-level weight matrix, so ``n_holdings``, ``weight``,
        ``gross_weight``, ``active_weight``, ``active_share``, the off-benchmark
        split - ``off_benchmark_n``, ``off_benchmark_weight`` and
        ``benchmark_only_n`` - and the turnovers, annualised or not, are contributions
        that sum across subgroups to the whole-portfolio figure. ``effective_n`` and
        the autocorrelations are normalised within the subgroup and do not aggregate.
        For a long/short book the same holds of each statistic's ``_long`` and
        ``_short`` versions, which also sum across the two legs to the book's figure;
        ``turnover_pct_gross``, ``n_flips`` and ``sign_persistence`` are per-group
        readings. Effective N and the autocorrelations are normalised by the group's
        gross exposure or leg, never its net.

        The standalone statistics drift the book between rebalancings on NAV (see the
        class Conventions), which needs a return for every held security over each
        holding period unless ``missing_return="zero"``.

        The off-benchmark split reports how far the portfolio's universe departs from
        the benchmark's, which ``n_active_holdings`` and ``active_share`` fold in
        without distinguishing: ``off_benchmark_n`` counts securities held with no
        benchmark weight, ``off_benchmark_weight`` sums their portfolio weight in
        percentage points, and ``benchmark_only_n`` counts benchmark members the
        portfolio does not hold. A security sitting in the universe at a zero weight
        counts as held by neither side, so ``off_benchmark_n`` and the number of
        holdings shared with the benchmark add back to the standalone ``n_holdings``.
        On a date with no position the counts still stand at zero but
        ``off_benchmark_weight`` is NaN, as ``weight`` is; a zero there means the book
        is held and sits entirely inside the benchmark. On a date the benchmark itself
        carries no weight all three are NaN, since every holding would otherwise
        register as off-benchmark against nothing.

        The concentration columns and the off-benchmark split are daily readings. The
        turnovers and the autocorrelations are reported only on the rebalancing dates
        implied by ``rebalance_freq`` and are NaN on every other date: between
        rebalancings the book changes because positions drift with returns, not
        because anything was traded. Drop those rows with
        ``.dropna(subset=["turnover"])`` to get one row per rebalancing.

        Every turnover is paired with an ``_annualised`` column holding the same
        reading multiplied by ``rebalancings_per_year``, so that books rebalanced on
        different cadences can be set side by side. Read the class Notes before
        comparing across cadences: annualisation makes the yearly cost comparable, not
        the amount of signal churn, and the drift component of turnover grows with the
        square root of the rebalancing frequency rather than staying put.
        """
        if active:
            self._reject_active()
        if leg not in LEGS:
            raise PortfolioInputError(
                f"`leg` must be one of {list(LEGS)}, got {leg!r}."
            )
        if leg != "total" and active:
            raise PortfolioInputError(
                "`leg` applies to the standalone statistics only; call with "
                "active=False, or leave leg='total' for the active statistics."
            )
        if leg != "total" and self.book_type_ != "long_short":
            raise PortfolioInputError(
                f"leg={leg!r} needs a long/short book, but book_type resolved to "
                f"{self.book_type_!r}. Pass book_type='long_short' to the analyser."
            )
        if by_group and self._group_map is None:
            raise ValueError(
                "`groups` must be supplied to PortfolioAnalyser for subgroup "
                "statistics."
            )

        if active:
            stats = self._active_stats(by_group)
        else:
            stats = self._standalone_stats(by_group, leg)

        if as_qdf:
            return self._stats_to_qdf(stats, xcat_prefix)
        return stats

    @staticmethod
    def _tidy(
        whole: Optional[pd.DataFrame], grouped: Optional[Dict[str, pd.DataFrame]]
    ) -> pd.DataFrame:
        """
        Lay out per-date statistics as the tidy frame :meth:`weight_stats` returns.

        Parameters
        ----------
        whole : pd.DataFrame or None
            Whole-portfolio statistics indexed by date, used when ``grouped`` is None.
        grouped : dict of pd.DataFrame or None
            Statistics per subgroup label, each indexed by date.

        Returns
        -------
        pd.DataFrame
            A "real_date" column, a "group" column for subgroup statistics, then the
            statistics; sorted by group and date.
        """
        if grouped is None:
            return whole.reset_index().sort_values("real_date").reset_index(drop=True)
        stats = pd.concat(
            [
                block.reset_index().assign(group=label)
                for label, block in grouped.items()
            ],
            axis=0,
            ignore_index=True,
        )
        stat_cols = [c for c in stats.columns if c not in ("real_date", "group")]
        return (
            stats[["real_date", "group"] + stat_cols]
            .sort_values(["group", "real_date"])
            .reset_index(drop=True)
        )

    def _active_stats(self, by_group: bool) -> pd.DataFrame:
        """
        Statistics of the active position against the benchmark; see
        :meth:`weight_stats`.
        """
        frames = self._resolve_frames(True)
        carries = self._no_trade_baselines(frames)
        columns = frames[-1].columns

        if not by_group:
            return self._tidy(self._weight_stats_block(frames, carries, columns), None)
        labels = _group_labels(columns, self._group_map, self.other_label)
        grouped = {
            label: self._weight_stats_block(
                frames, carries, labels.index[labels == label]
            )
            for label in sorted(labels.unique())
        }
        return self._tidy(None, grouped)

    def _standalone_carried(self) -> pd.DataFrame:
        """
        The book's NAV-drifted weights at every trade date bar the first, computed
        once and cached; see :func:`_nav_drift`.
        """
        if self._drift_cache is None:
            self._drift_cache = _nav_drift(
                self.weights,
                self.trade_dates.intersection(self.weights.index),
                self.returns,
                self.r_cash,
                self.eps,
                self.missing_return,
            )
        return self._drift_cache

    def _standalone_stats(self, by_group: bool, leg: str) -> pd.DataFrame:
        """
        Statistics of the portfolio's own weights; see :meth:`weight_stats`.
        """
        weights = self.weights
        trade_dates = self.trade_dates.intersection(weights.index)
        carried = self._standalone_carried()

        def block(cols: pd.Index) -> pd.DataFrame:
            if self.book_type_ == "long_only":
                return self._weight_stats_block((weights,), (carried,), cols)
            return _long_short_block(
                weights,
                carried,
                trade_dates,
                cols,
                self.eps,
                self.rebalancings_per_year,
            )

        if by_group:
            labels = _group_labels(weights.columns, self._group_map, self.other_label)
            grouped = {
                label: block(labels.index[labels == label])
                for label in sorted(labels.unique())
            }
            stats = self._tidy(None, grouped)
        else:
            stats = self._tidy(block(weights.columns), None)
        return stats if leg == "total" else _leg_view(stats, leg)

    def _stats_to_qdf(
        self, stats: pd.DataFrame, xcat_prefix: str
    ) -> QuantamentalDataFrame:
        """
        Convert a tidy statistics frame to a QuantamentalDataFrame.

        Parameters
        ----------
        stats : pd.DataFrame
            Output of :meth:`weight_stats`.
        xcat_prefix : str
            Prefix prepended to the upper-cased statistic name to form the category.

        Raises
        ------
        ValueError
            If every statistic is missing, leaving nothing to convert.

        Returns
        -------
        QuantamentalDataFrame
            Standard panel with columns "cid", "xcat", "real_date" and "value".
        """
        id_vars = ["real_date"] + (["group"] if "group" in stats.columns else [])
        long = stats.melt(
            id_vars=id_vars, var_name="stat", value_name="value"
        ).dropna(subset=["value"])
        if long.empty:
            raise ValueError("No statistics available to convert to a panel.")

        # Named through the same helper as `weight_stat_labels`, so that the labels
        # cannot fall out of step with the categories they are meant to describe.
        long["xcat"] = long["stat"].map(
            {stat: _stat_xcat(xcat_prefix, stat) for stat in long["stat"].unique()}
        )
        if "group" in long.columns:
            long["cid"] = long["group"].map(_cid_label_map(long["group"].unique()))
        else:
            long["cid"] = _cid_label_map([self.portfolio_name])[self.portfolio_name]

        return QuantamentalDataFrame.from_long_df(
            long[["cid", "xcat", "real_date", "value"]]
        )

    def attribution(
        self,
        by_group: bool = False,
        active: bool = False,
        lag: int = 1,
        include_total: bool = True,
        as_qdf: bool = False,
        xcat: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Contribution of each security, or each subgroup, to the portfolio's return.

        Weights are lagged before being applied to same-day returns: a weight set on
        date ``t - lag`` earns the return realised on date ``t``. A security missing a
        weight or a return on a given date contributes zero rather than NaN, so that
        the contributions always sum to the portfolio return implied by the weights.

        Parameters
        ----------
        by_group : bool, default False
            If True, sum contributions within each subgroup of ``groups`` rather than
            reporting one column per security.
        active : bool, default False
            If True, attribute the active return by applying the active weights
            against ``benchmark`` rather than the portfolio's own weights.
        lag : int, default 1
            Number of dates the weights are lagged by. The default matches the one-day
            lag used throughout the package's signal pipelines.
        include_total : bool, default True
            If True, append a column holding the sum across securities or subgroups,
            named after ``portfolio_name``.
        as_qdf : bool, default False
            If True, return a QuantamentalDataFrame instead of the wide contribution
            matrix, with one cross-section per security or subgroup. Underscores in
            subgroup labels are replaced with hyphens.
        xcat : str, optional
            Category assigned when ``as_qdf`` is True. Defaults to "ACTIVE_CONTRIB"
            when ``active`` is True and "CONTRIB" otherwise.

        Raises
        ------
        ValueError
            If no ``returns`` were supplied, if ``by_group`` is True without a
            ``groups`` mapping, if ``active`` is True without a ``benchmark``, or if
            ``portfolio_name`` collides with a security or subgroup name.
        PortfolioInputError
            If ``active`` is True for a long/short book, whose benchmark is cash.
        TypeError
            If ``lag`` is not a non-negative integer.

        Returns
        -------
        pd.DataFrame
            Indexed by ``"real_date"``, with one column per security - or per subgroup
            when ``by_group`` is True - plus the total column when ``include_total`` is
            True. Contributions are in the units of ``returns``. Returned as a
            QuantamentalDataFrame when ``as_qdf`` is True.
        """
        if active:
            self._reject_active()
        if self.returns is None:
            raise ValueError(
                "`returns` must be supplied to PortfolioAnalyser for attribution."
            )
        if not isinstance(lag, (int, np.integer)) or isinstance(lag, bool) or lag < 0:
            raise TypeError("`lag` must be a non-negative integer.")

        weights = self._resolve_frames(active)[-1]

        # Union of columns so that a security held without a return, or returning
        # without a holding, still appears - contributing zero either way.
        cids = weights.columns.union(self.returns.columns)
        lagged = weights.reindex(columns=cids).shift(lag).fillna(0.0)
        rets = self.returns.reindex(columns=cids).fillna(0.0)
        dates = lagged.index.intersection(rets.index)
        if len(dates) == 0:
            raise ValueError(
                "`weights` and `returns` share no dates; no contribution can be "
                "attributed."
            )
        contrib = lagged.loc[dates] * rets.loc[dates]

        if by_group:
            if self._group_map is None:
                raise ValueError(
                    "`groups` must be supplied to PortfolioAnalyser for subgroup "
                    "attribution."
                )
            labels = _group_labels(contrib.columns, self._group_map, self.other_label)
            contrib = contrib.T.groupby(labels).sum().T
            contrib = contrib[sorted(contrib.columns)]

        if include_total:
            if self.portfolio_name in contrib.columns:
                raise ValueError(
                    f"`portfolio_name` '{self.portfolio_name}' collides with an "
                    "existing column; choose another name or set include_total=False."
                )
            contrib[self.portfolio_name] = contrib.sum(axis=1)

        contrib.index.name = "real_date"
        contrib.columns.name = "cid"

        if as_qdf:
            if xcat is None:
                xcat = "ACTIVE_CONTRIB" if active else "CONTRIB"
            if not isinstance(xcat, str) or not xcat:
                raise TypeError("`xcat` must be a non-empty string.")
            renamed = contrib.rename(columns=_cid_label_map(contrib.columns))
            return QuantamentalDataFrame.from_long_df(
                _wide_to_long(renamed, value_name="value"), xcat=xcat
            )
        return contrib

    def brinson_attribution(
        self,
        lag: int = 1,
        include_total: bool = True,
        as_qdf: bool = False,
        xcat_prefix: str = "PORT",
    ) -> pd.DataFrame:
        """
        Brinson-Fachler decomposition of the active return into allocation and
        selection effects per subgroup of ``groups``.

        Allocation is the return earned by over- or underweighting a subgroup relative
        to ``benchmark``, with the subgroup's own return held fixed at the benchmark's:
        ``(w_p - w_b) * (r_b_group - r_b_total)``. Selection is the return earned by
        picking better- or worse-performing securities within a subgroup, held at the
        portfolio's own weight in that subgroup: ``w_p_group * (r_p_group -
        r_b_group)``. The two sum exactly to the active return with no separate
        interaction term - weighting selection by the portfolio's own subgroup weight
        absorbs it, following the Brinson-Fachler rather than the
        Brinson-Hood-Beebower model.

        Weights are lagged before being applied to same-day returns, as in
        :meth:`attribution`.

        Parameters
        ----------
        lag : int, default 1
            Number of dates the weights are lagged by.
        include_total : bool, default True
            If True, append a row per date under ``portfolio_name`` holding the sum of
            allocation and selection across every subgroup, which reconciles to the
            active return implied by the weights.
        as_qdf : bool, default False
            If True, return a QuantamentalDataFrame instead of the tidy frame, with one
            cross-section per subgroup - or ``portfolio_name`` for the total - and one
            category per effect, named ``f"{xcat_prefix}_ALLOCATION"`` and
            ``f"{xcat_prefix}_SELECTION"``. Underscores in subgroup labels are replaced
            with hyphens so that the labels are valid cross-sections.
        xcat_prefix : str, default "PORT"
            Prefix of the category names when ``as_qdf`` is True.

        Raises
        ------
        ValueError
            If no ``returns`` or ``groups`` were supplied to the analyser, if no
            ``benchmark`` was supplied, if the three share no dates, or if
            ``portfolio_name`` collides with a subgroup name.
        PortfolioInputError
            If the book is long/short, whose benchmark is cash.
        TypeError
            If ``lag`` is not a non-negative integer.

        Returns
        -------
        pd.DataFrame
            Tidy frame with a ``"real_date"`` column, a ``"group"`` column, and
            ``"allocation"`` and ``"selection"`` columns, in the units of ``returns``.
            Returned as a QuantamentalDataFrame when ``as_qdf`` is True.
        """
        self._reject_active()
        if self.returns is None:
            raise ValueError(
                "`returns` must be supplied to PortfolioAnalyser for Brinson "
                "attribution."
            )
        if self._group_map is None:
            raise ValueError(
                "`groups` must be supplied to PortfolioAnalyser for Brinson "
                "attribution."
            )
        if not isinstance(lag, (int, np.integer)) or isinstance(lag, bool) or lag < 0:
            raise TypeError("`lag` must be a non-negative integer.")

        w_p, w_b, _ = self._resolve_frames(active=True)

        # Union of columns so that a security missing a return, or returning without a
        # holding on either side, still appears - contributing zero either way.
        cids = w_p.columns.union(self.returns.columns)
        w_p = w_p.reindex(columns=cids).shift(lag).fillna(0.0)
        w_b = w_b.reindex(columns=cids).shift(lag).fillna(0.0)
        r = self.returns.reindex(columns=cids).fillna(0.0)
        dates = w_p.index.intersection(r.index)
        if len(dates) == 0:
            raise ValueError(
                "`weights`, `benchmark` and `returns` share no dates; no Brinson "
                "attribution can be computed."
            )
        w_p, w_b, r = w_p.loc[dates], w_b.loc[dates], r.loc[dates]

        labels = _group_labels(cids, self._group_map, self.other_label)
        r_b_total = (w_b * r).sum(axis=1)

        blocks = []
        for label in sorted(labels.unique()):
            gcols = labels.index[labels == label]
            wp_g = w_p[gcols].sum(axis=1)
            wb_g = w_b[gcols].sum(axis=1)
            # Weighted-average subgroup return; 0/0 (no holdings in the subgroup) -> 0,
            # which then correctly zeroes out allocation/selection via the wp_g/wb_g
            # factor each is multiplied by below.
            rp_g = (
                ((w_p[gcols] * r[gcols]).sum(axis=1) / wp_g).where(wp_g != 0).fillna(0.0)
            )
            rb_g = (
                ((w_b[gcols] * r[gcols]).sum(axis=1) / wb_g).where(wb_g != 0).fillna(0.0)
            )
            blocks.append(
                pd.DataFrame(
                    {
                        "real_date": dates,
                        "group": label,
                        "allocation": (wp_g - wb_g) * (rb_g - r_b_total),
                        "selection": wp_g * (rp_g - rb_g),
                    }
                )
            )
        stats = pd.concat(blocks, ignore_index=True)

        if include_total:
            if self.portfolio_name in stats["group"].unique():
                raise ValueError(
                    f"`portfolio_name` '{self.portfolio_name}' collides with an "
                    "existing subgroup name; choose another name or set "
                    "include_total=False."
                )
            total = (
                stats.groupby("real_date")[BRINSON_STATS]
                .sum()
                .reset_index()
                .assign(group=self.portfolio_name)
            )
            stats = pd.concat([stats, total], ignore_index=True)

        stats = (
            stats[["real_date", "group"] + BRINSON_STATS]
            .sort_values(["group", "real_date"])
            .reset_index(drop=True)
        )

        if as_qdf:
            return self._stats_to_qdf(stats, xcat_prefix)
        return stats

    # ----------------------------------------------------------------------------------
    # Market beta of the legs: the benchmark of a long/short book is cash
    # ----------------------------------------------------------------------------------

    @staticmethod
    def ols_beta(
        window: int = 252, min_obs: int = 120
    ) -> Callable[[pd.DataFrame, pd.Series], pd.Series]:
        """
        A ``beta_fn`` for the analyser: the OLS slope, with an intercept, of each
        security's excess return on the benchmark's. Pass it as
        ``PortfolioAnalyser(..., beta_fn=PortfolioAnalyser.ols_beta())``.

        Parameters
        ----------
        window : int, default 252
            Number of most recent observations the regression uses.
        min_obs : int, default 120
            Fewest observations, among those ``window``, on which both the security's
            and the benchmark's returns are known. With fewer the beta is NaN, and the
            analyser applies ``beta_fallback``.

        Raises
        ------
        PortfolioInputError
            Unless ``window`` and ``min_obs`` are integers with
            ``3 <= min_obs <= window``.

        Returns
        -------
        callable
            ``f(excess_returns, excess_market) -> pd.Series``: given the history the
            analyser passes in (see ``beta_fn`` in the class docstring), one beta
            per security, estimated on the last ``window`` rows. Each security uses the
            rows where it and the benchmark are both observed.
        """
        for name, value in (("window", window), ("min_obs", min_obs)):
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
                raise PortfolioInputError(
                    f"`{name}` must be an integer, got {value!r}."
                )
        if not 3 <= min_obs <= window:
            raise PortfolioInputError(
                "Need 3 <= min_obs <= window, got "
                f"min_obs={min_obs} and window={window}."
            )

        def beta_fn(
            excess_returns: pd.DataFrame, excess_market: pd.Series
        ) -> pd.Series:
            y = excess_returns.iloc[-window:].to_numpy(dtype=float)
            x = excess_market.iloc[-window:].to_numpy(dtype=float)[:, None]
            # Each security on its own pairs: dates where it and the market are known.
            pair = np.isfinite(y) & np.isfinite(x)
            n = pair.sum(axis=0)
            y, x = np.where(pair, y, 0.0), np.where(pair, x, 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                dx = np.where(pair, x - x.sum(axis=0) / n, 0.0)
                dy = np.where(pair, y - y.sum(axis=0) / n, 0.0)
                var = (dx**2).sum(axis=0)
                beta = (dx * dy).sum(axis=0) / np.where(var > 0.0, var, np.nan)
            return pd.Series(
                np.where(n >= min_obs, beta, np.nan), index=excess_returns.columns
            )

        return beta_fn

    def _benchmark_return(self, calendar: pd.DatetimeIndex, what: str) -> pd.Series:
        """
        The benchmark's return in percentage points on each date of ``calendar``,
        ``m_t = sum(b_t r_t) / sum(b_t)`` with ``b_t`` the benchmark held on ``t``;
        NaN where the benchmark has no row or holds nothing. A missing return of a
        benchmark member follows ``missing_return``.
        """
        if self._benchmark_hist is None:
            raise ValueError(
                f"`benchmark` must be supplied to PortfolioAnalyser for {what}: its "
                "daily return is the market the betas refer to."
            )
        if self._returns_hist is None:
            raise ValueError(
                f"`returns` must be supplied to PortfolioAnalyser for {what}."
            )
        _assert_daily(self._benchmark_hist.index, "benchmark")
        # NaN is "not held"; a date with no benchmark row holds nothing at all.
        held = self._benchmark_hist.reindex(index=calendar).fillna(0.0)
        none = pd.Series(0.0, index=calendar)
        rets, _ = _checked_drift_returns(
            held,
            self._returns_hist.reindex(index=calendar, columns=held.columns) / 100.0,
            none,
            none,
            self.eps,
            self.missing_return,
        )
        total = held.sum(axis=1)
        return 100.0 * (held * rets).sum(axis=1) / total.where(total.abs() >= self.eps)

    def _betas_from_fn(self) -> pd.DataFrame:
        """
        Betas from ``beta_fn``, one row per trade date: each call sees only the
        excess returns dated strictly before that trade date.
        """
        if self._returns_hist is None:
            raise ValueError(
                "`returns` must be supplied to PortfolioAnalyser to use `beta_fn`."
            )
        calendar = self._returns_hist.index
        _assert_daily(calendar, "returns")
        cash = 100.0 * _cash_return_path(self.r_cash, calendar)
        market = self._benchmark_return(calendar, "`beta_fn`") - cash
        excess = self._returns_hist.reindex(columns=self.weights.columns)
        excess = excess.sub(cash, axis=0)

        rows = []
        for date in self.trade_dates:
            before = calendar.searchsorted(date, side="left")
            out = self.beta_fn(excess.iloc[:before].copy(), market.iloc[:before].copy())
            if not isinstance(out, pd.Series):
                raise TypeError(
                    "`beta_fn` must return a pd.Series of betas indexed by cid, got "
                    f"{type(out).__name__}."
                )
            out = out.astype(float)
            if np.isinf(out.to_numpy()).any():
                raise PortfolioInputError(
                    f"`beta_fn` returned an infinite beta on {date:%Y-%m-%d}; return "
                    "NaN where a security has no beta."
                )
            rows.append(out.reindex(self.weights.columns))
        return pd.DataFrame(rows, index=self.trade_dates, columns=self.weights.columns)

    def _beta_matrix(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Beta of every security on every date of ``weights``, and whether it came
        from ``betas`` or ``beta_fn`` (True) rather than the fallback (False);
        cached.
        """
        if self._beta_cache is not None:
            return self._beta_cache
        cids = self.weights.columns
        if self._betas is not None:
            source = self._betas.reindex(columns=cids)
        elif self.beta_fn is not None:
            source = self._betas_from_fn()
        else:
            raise ValueError(
                "`betas` or `beta_fn` must be supplied to PortfolioAnalyser for beta "
                "statistics."
            )
        # Supplied betas apply from their own date, those of `beta_fn` from the trade
        # date they were computed for: both as of <= t, never from a later date.
        raw = _asof(source, self.weights.index, strict=False)
        covered = raw.notna()
        self._beta_cache = (raw.where(covered, self.beta_fallback), covered)
        return self._beta_cache

    def _beta_frame(self, cols: pd.Index) -> pd.DataFrame:
        """
        Holdings-based beta statistics of the securities ``cols``, indexed by date.
        """
        beta, covered = self._beta_matrix()
        stats = pd.DataFrame(
            _beta_block(
                self.weights[cols].fillna(0.0).to_numpy(dtype=float),
                beta[cols].to_numpy(dtype=float),
                covered[cols].to_numpy(dtype=float),
                self.eps,
            ),
            index=self.weights.index,
        )[BETA_STATS]
        stats.index.name = "real_date"
        return stats

    def _warn_on_beta_coverage(self, whole: pd.DataFrame) -> None:
        """
        Warn when fallback betas carry more than 10% of either leg on some date.
        """
        floor = _THRESHOLDS["beta_coverage_warn"]
        low = (whole["beta_coverage_long"] < floor) | (
            whole["beta_coverage_short"] < floor
        )
        if low.any():
            logger.warning(
                "Beta coverage is below %.0f%% of a leg's weight on %d date(s), first "
                "on %s: those positions carry the fallback beta of %g. Supply the "
                "missing betas.",
                100 * floor,
                int(low.sum()),
                f"{low.index[low.to_numpy()][0]:%Y-%m-%d}",
                self.beta_fallback,
            )

    def _warn_if_leg_empty(self) -> None:
        """
        Warn when a long/short book holds nothing on one side over the whole sample.
        """
        if self.book_type_ != "long_short":
            return
        w = self.weights.fillna(0.0).to_numpy()
        for leg, size in (("long", w.clip(min=0.0)), ("short", -w.clip(max=0.0))):
            if not (size.sum(axis=1) >= self.eps).any():
                logger.warning(
                    "The %s leg is empty over the whole sample; its beta statistics "
                    "are NaN.",
                    leg,
                )

    def beta_stats(
        self,
        by_group: bool = False,
        leg: str = "total",
        as_qdf: bool = False,
        xcat_prefix: str = "PORT",
    ) -> pd.DataFrame:
        """
        Holdings-based market beta of each leg, per date: the statistics of
        :data:`BETA_STATS`, defined in the class Conventions.

        Each date's weights - the post-trade book on a trade date - are combined with
        the betas in force that date: supplied ``betas`` as of that date, or those
        ``beta_fn`` computed on the latest trade date from returns dated strictly
        before it. A leg with no weight has NaN averages, ratio and coverage, and
        zero exposures.

        Parameters
        ----------
        by_group : bool, default False
            If True, report one set per subgroup of ``groups``. ``beta_adj_long``,
            ``beta_adj_short``, ``beta_net`` and ``beta_gross`` sum across subgroups
            to the whole book; the averages, ratio and coverage are normalised within
            the subgroup's leg.
        leg : str, default "total"
            "total" for every column; "long" or "short" for that leg's columns under
            the names "beta", "beta_adj" and "beta_coverage".
        as_qdf : bool, default False
            If True, return a QuantamentalDataFrame, as in :meth:`weight_stats`.
        xcat_prefix : str, default "PORT"
            Prefix of the category names when ``as_qdf`` is True.

        Raises
        ------
        PortfolioInputError
            If ``leg`` is invalid; or, with ``beta_fn``, if the returns or the
            benchmark are not daily, a benchmark member's return is missing and
            ``missing_return`` is "raise", or ``beta_fn`` returns an infinite beta.
        ValueError
            If neither ``betas`` nor ``beta_fn`` was supplied, ``beta_fn`` lacks
            ``returns`` or ``benchmark``, or ``by_group`` is True without
            ``groups``.
        TypeError
            If ``beta_fn`` does not return a pd.Series.

        Returns
        -------
        pd.DataFrame
            Tidy frame with a "real_date" column, a "group" column when ``by_group``
            is True, and the statistics; one row per date of ``weights``.
        """
        if leg not in LEGS:
            raise PortfolioInputError(
                f"`leg` must be one of {list(LEGS)}, got {leg!r}."
            )
        if by_group and self._group_map is None:
            raise ValueError(
                "`groups` must be supplied to PortfolioAnalyser for subgroup "
                "statistics."
            )

        whole = self._beta_frame(self.weights.columns)
        _check_identity(
            whole["beta_net"],
            whole["beta_adj_long"] + whole["beta_adj_short"],
            "beta_net == beta_adj_long + beta_adj_short",
        )
        self._warn_on_beta_coverage(whole)
        self._warn_if_leg_empty()

        if by_group:
            labels = _group_labels(
                self.weights.columns, self._group_map, self.other_label
            )
            grouped = {
                label: self._beta_frame(labels.index[labels == label])
                for label in sorted(labels.unique())
            }
            for stat in BETA_ADDITIVE_STATS:
                _check_identity(
                    sum(block[stat] for block in grouped.values()),
                    whole[stat],
                    f"{stat} summed over groups == whole book",
                )
            stats = self._tidy(None, grouped)
        else:
            stats = self._tidy(whole, None)

        if leg != "total":
            stats = _leg_view(stats, leg, ["beta", "beta_adj", "beta_coverage"])
        return self._stats_to_qdf(stats, xcat_prefix) if as_qdf else stats

    def _leg_excess_returns(self, cash: pd.Series) -> pd.DataFrame:
        """
        Excess returns over cash of the long leg, the short leg and the book, in
        percentage points, from the weights held on each date.

        Parameters
        ----------
        cash : pd.Series
            Return on cash in percentage points on every date of ``weights``.
        """
        weights = self.weights
        held = _held_weights(
            weights,
            self.trade_dates.intersection(weights.index),
            self.returns,
            self.r_cash,
            self.eps,
            self.missing_return,
        )
        net = held.sum(axis=1)
        # Checked on every row: the drift above never reads the return of the last
        # day before a trade, which the held book does earn.
        rets, _ = _checked_drift_returns(
            held,
            self.returns.reindex(index=held.index, columns=held.columns) / 100.0,
            1.0 - net,
            cash.reindex(held.index) / 100.0,
            self.eps,
            self.missing_return,
        )
        rets = 100.0 * rets
        cash = cash.reindex(held.index)
        excess = rets.sub(cash, axis=0)
        long = (held.clip(lower=0.0) * excess).sum(axis=1)
        short = (held.clip(upper=0.0) * excess).sum(axis=1)
        book = (held * rets).sum(axis=1) + (1.0 - net) * cash
        _check_identity(long + short, book - cash, "L + S == R_p - r_cash")
        return pd.DataFrame({"long": long, "short": short, "total": long + short})

    def beta_stats_returns(
        self, window: Optional[int] = None, ex_ante: bool = True
    ) -> pd.DataFrame:
        """
        Ex-post market beta of each leg: OLS of the legs' excess returns on the
        market's, with an intercept.

        With the weights held on each date ``t`` (the post-trade book drifted on NAV,
        see the class Conventions), ``L_t = sum(w_long (r - r_cash))`` and ``S_t =
        sum(w_short (r - r_cash))``, so that ``L_t + S_t`` is the book's return over
        cash. ``L``, ``S`` and ``L + S`` are each regressed on ``m - r_cash``, ``m``
        being the benchmark's return (see the class Conventions),
        over the same dates, so ``beta_total = beta_long + beta_short`` and
        ``alpha_total = alpha_long + alpha_short``. ``beta_short`` is negative for a
        short leg of positive-beta names, and ``hedge_ratio = -beta_short /
        beta_long`` is the share of the long leg's beta the shorts offset.

        Parameters
        ----------
        window : int, optional
            None for one regression over the whole sample; an integer of at least 6
            for rolling regressions over that many observations, each needing
            ``window // 2``.
        ex_ante : bool, default True
            If True, add ``beta_net_ex_ante``: the mean of :meth:`beta_stats`'
            ``beta_net`` over the same dates, for comparison with ``beta_total``.

        Raises
        ------
        PortfolioInputError
            If ``window`` is invalid; if the weights or the benchmark are not daily;
            if a series ``r_cash`` has a gap; or if the return of a held security or
            a benchmark member is missing and ``missing_return`` is "raise".
        ValueError
            If ``returns`` or ``benchmark`` are missing, or the benchmark's return is
            known on fewer than three dates of the weights.

        Returns
        -------
        pd.DataFrame
            A "real_date" column and the statistics of :data:`BETA_RETURN_STATS`
            (without ``beta_net_ex_ante`` when ``ex_ante`` is False). One row dated on
            the last date of the sample when ``window`` is None, otherwise one row per
            date, NaN until ``window // 2`` observations are available. Alphas are in
            percentage points a year (252 observations); ``se_beta_total`` is the
            plain OLS standard error, not robust to autocorrelation.
        """
        if window is not None and (
            not isinstance(window, (int, np.integer))
            or isinstance(window, bool)
            or window < 6
        ):
            raise PortfolioInputError(
                "`window` must be None (the whole sample) or an integer of at least 6 "
                f"observations, got {window!r}."
            )
        if self.returns is None:
            raise ValueError(
                "`returns` must be supplied to PortfolioAnalyser for "
                "beta_stats_returns."
            )
        calendar = self.weights.index
        _assert_daily(calendar, "weights")
        market = self._benchmark_return(calendar, "beta_stats_returns")
        if market.notna().sum() < 3:
            raise ValueError(
                f"The benchmark's return is known on only {int(market.notna().sum())} "
                "date(s) of the weights; a regression needs at least three."
            )
        cash = 100.0 * _cash_return_path(self.r_cash, calendar)
        if cash.isna().any():
            raise PortfolioInputError(
                f"`r_cash` has no value on {int(cash.isna().sum())} date(s) of the "
                f"weights, first on {cash.index[cash.isna().to_numpy()][0]:%Y-%m-%d}; "
                "extend the series to cover every date."
            )
        self._warn_if_leg_empty()

        legs = self._leg_excess_returns(cash)
        sample = market.notna().to_numpy()
        m, y = (market - cash)[sample], legs[sample]
        if len(m) < _THRESHOLDS["min_ex_post_obs"]:
            logger.warning(
                "The ex-post sample holds only %d observations, fewer than %d; the "
                "regression betas are imprecise.",
                len(m),
                _THRESHOLDS["min_ex_post_obs"],
            )

        fit = _ols_on_market(y, m, window)
        _check_identity(
            fit["beta_total"],
            fit["beta_long"] + fit["beta_short"],
            "beta_total == beta_long + beta_short",
        )
        _check_identity(
            fit["alpha_total"],
            fit["alpha_long"] + fit["alpha_short"],
            "alpha_total == alpha_long + alpha_short",
        )
        for leg in ("long", "short", "total"):
            fit[f"alpha_{leg}"] *= _REBALANCINGS_PER_YEAR["B"]
        beta_long = fit["beta_long"]
        fit["hedge_ratio"] = (-fit["beta_short"] / beta_long).where(
            beta_long.abs() >= self.eps
        )

        columns = list(BETA_RETURN_STATS)
        if ex_ante:
            whole = self._beta_frame(self.weights.columns)
            self._warn_on_beta_coverage(whole)
            fit["beta_net_ex_ante"] = _window(
                whole["beta_net"].reindex(m.index), window
            ).mean()
        else:
            columns.remove("beta_net_ex_ante")

        if window is None:
            fit = fit.iloc[[-1]]
        fit.index.name = "real_date"
        return fit[columns].reset_index()
