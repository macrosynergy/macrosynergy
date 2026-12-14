"""
Functions for building index-level weights, returns and excess returns from
single-security constituent data.
"""

import logging
from typing import Optional, Dict, Tuple, Union

import numpy as np
import pandas as pd

from macrosynergy.management.types import QuantamentalDataFrame
from macrosynergy.management.utils.df_utils import _long_to_wide, _wide_to_long

from macrosynergy.securities.validate import (
    PortfolioInputError,
    _validate_frequency,
    _validate_constituents,
    _validate_returns,
    _validate_index_returns,
    _validate_weights_col,
    assert_weight_grid,
)

logger = logging.getLogger(__name__)


def _resolve_reconstitution_freq(
    rebalance_freq: str,
    reconstitution_freq: Optional[str],
) -> str:
    """
    Return the effective reconstitution frequency, defaulting to the rebalance frequency.

    Parameters
    ----------
    rebalance_freq : str
        Base rebalancing frequency used when ``reconstitution_freq`` is None.
    reconstitution_freq : str or None
        Explicit reconstitution frequency, or None to inherit from
        ``rebalance_freq``.

    Returns
    -------
    str
        ``reconstitution_freq`` if not None; otherwise ``rebalance_freq``.
    """
    return reconstitution_freq if reconstitution_freq is not None else rebalance_freq


def _assign_period_labels(dates: pd.DatetimeIndex, freq: str) -> pd.PeriodIndex:
    """
    Convert a DatetimeIndex to a PeriodIndex at the given frequency.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Dates to label.
    freq : str
        Pandas period frequency alias, e.g. "M" for month-end periods.

    Returns
    -------
    pd.PeriodIndex
        Period labels corresponding to each date in ``dates``.
    """
    return dates.to_period(freq)


def _build_reconstitution_membership(
    membership_wide: pd.DataFrame,
    recon_freq: str,
) -> pd.DataFrame:
    """
    Snap membership to the first trading day of each reconstitution period.

    For each period defined by ``recon_freq``, the membership values recorded on
    the period's first day are broadcast forward across every day in that period,
    so the effective composition is held constant within a period.

    Parameters
    ----------
    membership_wide : pd.DataFrame
        Wide-format matrix with a DatetimeIndex (business days) and one column per
        security (cid), holding either binary membership flags or target weights.
    recon_freq : str
        Pandas period frequency alias defining the reconstitution cadence,
        e.g. "M" for monthly snapshots.

    Returns
    -------
    pd.DataFrame
        Wide-format DataFrame with the same shape as ``membership_wide``, where
        each cell reflects the membership recorded on the first day of its period.
    """
    periods = _assign_period_labels(membership_wide.index, recon_freq)
    first_day_idx = (
        pd.Series(membership_wide.index, index=periods).groupby(level=0).first()
    )
    first_day_mem = membership_wide.loc[first_day_idx.values]
    first_day_mem.index = first_day_idx.index
    result = membership_wide.copy()
    result.values[:] = first_day_mem.loc[periods].values
    return result


def _cash_return_path(
    r_cash: Optional[Union[float, pd.Series]], index: pd.DatetimeIndex
) -> pd.Series:
    """
    Return on cash per date as a decimal fraction, NaN where a series has no value.

    Parameters
    ----------
    r_cash : float or pd.Series or None
        Cash return in percentage points per observation, as single-security returns
        are; a series is indexed by date. None means 0%.
    index : pd.DatetimeIndex
        Dates the path is wanted on.

    Returns
    -------
    pd.Series
        One value per date of ``index``.
    """
    if isinstance(r_cash, pd.Series):
        series = r_cash.astype(float)
        series.index = pd.to_datetime(series.index)
        return series.reindex(index) / 100.0
    rate = 0.0 if r_cash is None else float(r_cash) / 100.0
    return pd.Series(rate, index=index)


def _checked_drift_returns(
    initial_w: pd.DataFrame,
    rets: pd.DataFrame,
    cash: pd.Series,
    r_cash: pd.Series,
    eps: float,
    missing_return: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Check the returns a NAV drift is about to compound.

    Only positions in force matter: a security not held drifts from zero to zero
    whatever its return, so its return is set to zero rather than reported.

    Parameters
    ----------
    initial_w : pd.DataFrame
        Weight in force on each row, as fractions of NAV.
    rets : pd.DataFrame
        Returns compounded on each row, as decimal fractions.
    cash : pd.Series
        Cash weight in force on each row, ``1 - net``.
    r_cash : pd.Series
        Return on cash on each row, as a decimal fraction.
    eps : float
        A position is held where its absolute weight exceeds ``eps``.
    missing_return : str
        "raise" for an error on a missing return of a held position, "zero" to
        treat it as 0%.

    Raises
    ------
    PortfolioInputError
        If a held position, or a cash balance, has a missing or non-finite return
        and ``missing_return`` is "raise", or a return of -100% or worse.

    Returns
    -------
    rets, r_cash
        The inputs with every non-finite entry set to zero.
    """
    held = initial_w.abs() > eps
    finite = np.isfinite(rets)
    missing = held & ~finite
    if missing_return == "raise" and missing.to_numpy().any():
        row, col = np.argwhere(missing.to_numpy())[0]
        raise PortfolioInputError(
            f"`returns` has no finite value for held security {rets.columns[col]} on "
            f"{rets.index[row]:%Y-%m-%d} ({int(missing.to_numpy().sum())} held "
            "(security, date) pair(s) in all). Supply the returns, or pass "
            "missing_return='zero' to treat a missing return as 0%."
        )
    rets = rets.where(finite, 0.0)
    wiped = held & (rets <= -1.0)
    if wiped.to_numpy().any():
        row, col = np.argwhere(wiped.to_numpy())[0]
        raise PortfolioInputError(
            f"`returns` holds a return of -100% or worse for held security "
            f"{rets.columns[col]} on {rets.index[row]:%Y-%m-%d}; a weight on NAV "
            "cannot drift through a total loss. Check the returns are in percentage "
            "points."
        )

    cash_held = cash.abs() > eps
    if missing_return == "raise" and (cash_held & ~np.isfinite(r_cash)).any():
        raise PortfolioInputError(
            "`r_cash` has no value on a date where the book holds a cash balance. "
            "Extend the series to cover every date, or pass missing_return='zero'."
        )
    r_cash = r_cash.where(np.isfinite(r_cash), 0.0)
    if (cash_held & (r_cash <= -1.0)).any():
        raise PortfolioInputError(
            "`r_cash` holds a return of -100% or worse; pass it in percentage points."
        )
    return rets, r_cash


def _apply_weight_drift(
    target_wide: pd.DataFrame,
    ret_wide: pd.DataFrame,
    rebal_periods: Union[pd.PeriodIndex, np.ndarray],
    nav_basis: bool = False,
    r_cash: Optional[Union[float, pd.Series]] = None,
    eps: float = 1e-8,
    missing_return: str = "raise",
    lag_returns: bool = True,
) -> pd.DataFrame:
    """
    Let target weights drift with returns within each rebalancing period.

    The weight on day ``d`` of a period is ``w_i(0) * G_i(d) / D(d)``, where ``G_i``
    compounds the security's returns since the start of the period and ``D`` is a
    denominator that depends on the basis:

    - Index basis (default, long-only): ``w_i(0)`` is the target normalised over the
      securities in force (``1 / N`` for equal weighting, ``target_i / total_target``
      for a custom one) and ``D`` is the sum of the drifted weights, so every row
      sums to one. A missing return is skipped by the cumulative product.
    - NAV basis (``nav_basis=True``, long/short): ``w_i(0)`` is the first target of
      the period as a fraction of NAV, never rescaled, and ``D`` is NAV growth,
      ``sum(w(0) * G) + (1 - net) * G_cash``, with cash compounding at ``r_cash``.
      Unlike the sum of the weights, NAV growth does not approach zero on a
      market-neutral book. Returns of held positions are checked first, see
      :func:`_checked_drift_returns`, and a non-positive NAV raises.

    Parameters
    ----------
    target_wide : pd.DataFrame
        Wide-format target weights (rows = dates, columns = cids). Need not be
        normalised.
    ret_wide : pd.DataFrame
        Wide-format returns on the same index and columns, expressed as decimal
        fractions (not percentage points).
    rebal_periods : pd.PeriodIndex or np.ndarray
        Rebalancing period of each row, as produced by :func:`_assign_period_labels`,
        or any label per row that is constant within a period.
    nav_basis : bool, default False
        Drift on NAV rather than renormalising, as described above.
    r_cash : float or pd.Series, optional
        NAV basis only: return on cash in percentage points per row. None means 0%.
    eps : float, default 1e-8
        NAV basis only: a position is held where its absolute weight exceeds ``eps``.
    missing_return : str, default "raise"
        NAV basis only: "raise" or "zero"; see :func:`_checked_drift_returns`.
    lag_returns : bool, default True
        If True, day ``d`` reflects returns through day ``d - 1``, so day 0 carries
        the target. If False, through day ``d`` itself, so the last row of a period
        is the book just before the next reset.

    Returns
    -------
    pd.DataFrame
        Wide-format daily drifting weights with the same shape as ``target_wide``.
        On the index basis each row sums to one where any weight is in force and to
        zero otherwise; on the NAV basis each row sums to the drifted net exposure.
    """
    first = target_wide.groupby(rebal_periods).transform("first")
    if nav_basis:
        initial_w = first
        cash = 1.0 - initial_w.sum(axis=1)
        rets = ret_wide.copy()
        r_c = _cash_return_path(r_cash, ret_wide.index)
        if lag_returns:
            # The last day of a period is reset away before its return is earned.
            codes = pd.factorize(np.asarray(rebal_periods))[0]
            unused = np.append(codes[1:] != codes[:-1], True)
            rets.iloc[unused] = 0.0
            r_c.iloc[unused] = 0.0
        rets, r_c = _checked_drift_returns(
            initial_w, rets, cash, r_c, eps, missing_return
        )
    else:
        initial_w = target_wide.div(
            first.sum(axis=1).replace(0, np.nan), axis=0
        ).fillna(0.0)
        rets = ret_wide

    growth = (1 + rets).groupby(rebal_periods).cumprod()
    if lag_returns:
        growth = growth.groupby(rebal_periods).shift(1).fillna(1.0)
    weights_raw = initial_w * growth

    denominator = weights_raw.sum(axis=1)
    if nav_basis:
        growth_c = (1 + r_c).groupby(rebal_periods).cumprod()
        if lag_returns:
            growth_c = growth_c.groupby(rebal_periods).shift(1).fillna(1.0)
        denominator = denominator + cash * growth_c
        if (denominator <= 0.0).any():
            raise PortfolioInputError(
                "The book's NAV is wiped out on "
                f"{denominator.index[denominator.to_numpy() <= 0.0][0]:%Y-%m-%d}: the "
                "weights and returns imply a loss of all capital, which no weight on "
                "NAV can describe. Check that weights are fractions of NAV and returns "
                "are in percentage points."
            )
    return weights_raw.div(denominator.replace(0, np.nan), axis=0).fillna(0.0)


def _apply_er_formula(
    stock_returns: pd.DataFrame,
    bench_returns: pd.Series,
    method: str,
) -> pd.DataFrame:
    """
    Apply the chosen excess-return formula element-wise to stock and benchmark returns.

    Parameters
    ----------
    stock_returns : pd.DataFrame
        Wide-format returns for individual stocks (rows = dates, columns = cids),
        expressed as decimal fractions (not percentage points).
    bench_returns : pd.Series
        Benchmark return series aligned to the same date index as ``stock_returns``,
        expressed as decimal fractions.
    method : str
        Excess-return formula: "ratio", "log", or "diff".

    Returns
    -------
    pd.DataFrame
        Wide-format excess returns with the same shape as ``stock_returns``,
        expressed as decimal fractions.
    """
    if method == "ratio":
        return stock_returns.add(1).div(bench_returns + 1, axis=0) - 1
    elif method == "log":
        return np.log1p(stock_returns).sub(np.log1p(bench_returns), axis=0)
    elif method == "diff":
        return stock_returns.sub(bench_returns, axis=0)


def compute_daily_weights(
    constituents: pd.DataFrame,
    returns: pd.DataFrame,
    rebalance_freq: str = "M",
    reconstitution_freq: Optional[str] = None,
    blacklist: Optional[Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]] = None,
    weights_col: str = "membership",
) -> pd.DataFrame:
    """
    Compute daily drifting weights for an index constituent set.

    At the start of each rebalancing period the portfolio is set to the target
    weights implied by ``weights_col``: equal weights over the current constituent
    set for ``"membership"``, or the supplied raw weights (e.g. float-adjusted market
    caps) rescaled to sum to one for ``"raw_weight"``. Within the period the weights
    drift with realized returns, and on the next rebalance date they are reset to
    target. Reconstitution (membership changes) can be snapped to a coarser frequency
    than rebalancing via ``reconstitution_freq``.

    Parameters
    ----------
    constituents : pd.DataFrame or QuantamentalDataFrame
        Long-format DataFrame with columns ``"cid"``, ``"real_date"``, and
        ``"membership"`` (binary 0/1). Each row records whether a security was a
        constituent on a given date. A non-negative ``"raw_weight"`` column is
        additionally required when ``weights_col`` is ``"raw_weight"``. The
        ``weights_col`` column must hold at least one observation per reconstitution
        period (see ``reconstitution_freq``); gaps coarser than that are
        forward-filled, so a sparser input would silently reset the target to a stale
        value on reconstitution. An ``AssertionError`` is raised otherwise.
    returns : pd.DataFrame or QuantamentalDataFrame
        Long-format DataFrame with columns ``"cid"``, ``"real_date"``, ``"xcat"``,
        and ``"value"`` (daily return in percentage points). Must be filtered to a
        single xcat before passing.
    rebalance_freq : str, default "M"
        Pandas period alias controlling how often the portfolio is reset to its
        target weights. Must be one of {"B", "W", "M", "Q", "Y"}.
    reconstitution_freq : str or None, default None
        Pandas period alias controlling how often membership changes take effect.
        If None, defaults to ``rebalance_freq``.
    blacklist : dict or None, default None
        Mapping of ``"cid"`` to (start, end) pd.Timestamp pairs
        identifying securities to exclude. Exclusions are snapped to rebalance
        period starts, matching the weight-reset cadence.
    weights_col : str, default "membership"
        Column of ``constituents`` holding the target weighting input. Must be one of
        {"membership", "raw_weight"}. ``"membership"`` yields the equal-weighted
        index: the binary flag is divided by the number of constituents in force at
        the rebalance date. ``"raw_weight"`` yields a custom weighting (e.g. a
        cap-weighted index): the column is forward-filled over gaps, masked by
        ``"membership"`` so that only current constituents receive weight, held
        constant over each reconstitution period, and normalised across
        constituents. Raw weights need not sum to one on input, as weights are
        rescaled row-wise. Members whose raw weight is zero or missing receive no
        weight, and are reported via a warning.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns ["real_date", "cid", "value"]
        containing the daily portfolio weight for each constituent, with
        zero-weight rows dropped.
    """
    _validate_frequency(rebalance_freq, "rebalance_freq")
    if reconstitution_freq is not None:
        _validate_frequency(reconstitution_freq, "reconstitution_freq")
    _validate_constituents(constituents)
    _validate_returns(returns)
    _validate_weights_col(constituents, weights_col)

    recon_freq = _resolve_reconstitution_freq(rebalance_freq, reconstitution_freq)
    assert_weight_grid(constituents, recon_freq, weights_col=weights_col)

    # Pivot to wide. Membership always defines the constituent set; "weights_col"
    # only defines the target weighting *within* that set. All matrices are held as
    # floats so that fractional target weights survive the alignment steps below.
    constituents["real_date"] = pd.to_datetime(constituents["real_date"])
    mem_wide = (
        _long_to_wide(constituents[["cid", "real_date", "membership"]], "membership")
        .fillna(0.0)
        .astype(float)
    )
    if weights_col == "membership":
        target_wide = mem_wide
    else:
        # Raw weights are carried forward over gaps, then masked by membership so
        # that only current constituents can receive weight.
        raw_wide = (
            _long_to_wide(constituents[["cid", "real_date", weights_col]], weights_col)
            .ffill()
            .fillna(0.0)
            .astype(float)
        )
        target_wide = raw_wide.mul(mem_wide)

        # A member with no raw weight is silently dropped from the index, so report it
        unweighted = (mem_wide.gt(0) & target_wide.le(0)).any()
        if unweighted.any():
            logger.warning(
                "'%s' is zero or missing for %d security(ies) on dates where they are "
                "index members; these receive no weight: %s",
                weights_col,
                int(unweighted.sum()),
                sorted(unweighted[unweighted].index.astype(str)),
            )

    returns["real_date"] = pd.to_datetime(returns["real_date"])
    ret_wide = _long_to_wide(returns[["cid", "real_date", "value"]], "value")

    # Align columns
    common_cids = target_wide.columns.intersection(ret_wide.columns)
    assert (
        len(common_cids) > 0
    ), "No common cids between constituents and returns DataFrames."
    target_wide = target_wide[common_cids]
    ret_wide = ret_wide[common_cids]

    # Reindex both to a common complete business-day calendar, then align
    all_dates = target_wide.index.union(ret_wide.index).sort_values()
    full_bdays = pd.bdate_range(all_dates.min(), all_dates.max(), freq="B")

    target_wide = target_wide.reindex(full_bdays).ffill().fillna(0.0)
    ret_wide = ret_wide.reindex(full_bdays).fillna(0.0) / 100.0  # pct -> decimal

    # Apply reconstitution: snapshot at period start, hold through period
    target_effective = _build_reconstitution_membership(target_wide, recon_freq)

    # Apply blacklist: zero out blacklisted securities on each rebalance date.
    # Snapshot blacklist state at the first day of each rebalancing period and
    # hold through the period, so a blacklisted security stays excluded until
    # the next rebalance where it is no longer blacklisted.
    if blacklist:
        rebal_periods_pre = _assign_period_labels(full_bdays, rebalance_freq)
        active_periods_before = (
            target_effective.groupby(rebal_periods_pre)
            .first()
            .gt(0)
            .sum()
            .rename("active_periods_before")
        )

        bl_mask = pd.DataFrame(
            False, index=full_bdays, columns=target_effective.columns
        )
        for cid, (start, end) in blacklist.items():
            if cid in bl_mask.columns:
                bl_mask.loc[(bl_mask.index >= start) & (bl_mask.index <= end), cid] = (
                    True
                )
            else:
                logger.info(
                    "Blacklist cid '%s' not found in constituent universe — skipped.",
                    cid,
                )
        bl_effective = _build_reconstitution_membership(
            bl_mask.astype(float), rebalance_freq
        ).astype(bool)
        target_effective = target_effective.where(~bl_effective, 0.0)

        active_periods_after = (
            target_effective.groupby(rebal_periods_pre)
            .first()
            .gt(0)
            .sum()
            .rename("active_periods_after")
        )
        summary = pd.concat([active_periods_before, active_periods_after], axis=1)
        summary["periods_removed"] = (
            summary["active_periods_before"] - summary["active_periods_after"]
        )
        affected = summary[summary["periods_removed"] > 0]
        if affected.empty:
            logger.info("Blacklist applied but no rebalancing periods were affected.")
        else:
            logger.warning(
                "Blacklist reduced active rebalancing periods for %d security(ies):\n%s",
                len(affected),
                affected.to_string(),
            )

    # Assign rebalancing periods
    rebal_periods = _assign_period_labels(full_bdays, rebalance_freq)

    weights = _apply_weight_drift(target_effective, ret_wide, rebal_periods)

    # Convert to long, drop zero-weight rows
    weights_long = _wide_to_long(weights, value_name="value")
    weights_long = weights_long[weights_long["value"] > 0].reset_index(drop=True)

    return weights_long


def compute_index_returns(
    constituents: pd.DataFrame,
    returns: pd.DataFrame,
    rebalance_freq: str = "M",
    reconstitution_freq: Optional[str] = None,
    blacklist: Optional[Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]] = None,
    weights_col: str = "membership",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute daily index-level returns from constituent weights and individual returns.

    Wraps :func:`compute_daily_weights` to obtain the daily drifting weights, then
    computes the weighted-average return across constituents for each business day.

    Parameters
    ----------
    constituents : pd.DataFrame or QuantamentalDataFrame
        Long-format DataFrame with columns ``"cid"``, ``"real_date"``, and
        ``"membership"`` (binary 0/1). A ``"raw_weight"`` column is additionally
        required when ``weights_col`` is ``"raw_weight"``.
    returns : pd.DataFrame or QuantamentalDataFrame
        Long-format DataFrame with columns ``"cid"``, ``"real_date"``, ``"xcat"``,
        and ``"value"`` (daily return in percentage points). Must be filtered to a
        single xcat before passing.
    rebalance_freq : str, default "M"
        Portfolio rebalancing frequency. Must be one of {"B", "W", "M", "Q", "Y"}.
    reconstitution_freq : str or None, default None
        Membership reconstitution frequency. Defaults to ``rebalance_freq`` when
        None.
    blacklist : dict or None, default None
        Mapping of ``"cid"`` to (start, end) pd.Timestamp pairs for
        securities to exclude.
    weights_col : str, default "membership"
        Column of ``constituents`` holding the target weighting input, passed
        through to :func:`compute_daily_weights`. Must be one of
        {"membership", "raw_weight"}: ``"membership"`` produces an equal-weighted
        index, ``"raw_weight"`` a custom (e.g. cap-weighted) index.

    Returns
    -------
    daily_index : pd.DataFrame
        DataFrame with columns ["real_date", "value"] containing the daily
        index return in percentage points.
    weights_long : pd.DataFrame
        Long-format weight DataFrame as returned by :func:`compute_daily_weights`.
    """
    weights_long = compute_daily_weights(
        constituents,
        returns,
        rebalance_freq,
        reconstitution_freq,
        blacklist,
        weights_col,
    )

    # Pivot weights to wide for multiplication
    w_wide = weights_long.pivot(
        index="real_date", columns="cid", values="value"
    ).fillna(0.0)

    # Align returns to same dates/cids
    ret_wide = _long_to_wide(returns[["cid", "real_date", "value"]], "value")
    full_bdays = w_wide.index
    common_cids = w_wide.columns
    ret_wide = (
        ret_wide.reindex(index=full_bdays, columns=common_cids).fillna(0.0) / 100.0
    )

    # Daily index return = sum(w_i * r_i)
    daily_ret = 100 * (w_wide * ret_wide).sum(axis=1)

    daily_index = pd.DataFrame(
        {
            "real_date": full_bdays,
            "value": daily_ret.values,
        }
    )

    return daily_index, weights_long


def compute_excess_returns(
    returns: pd.DataFrame,
    index_returns: pd.DataFrame,
    method: str = "ratio",
    output_freq: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compute per-stock excess (active) returns relative to a benchmark index.

    Three excess-return formulations are supported:

    - "ratio" : (1 + r_stock) / (1 + r_bench) - 1
    - "log"   : log(1 + r_stock) - log(1 + r_bench)
    - "diff"  : r_stock - r_bench

    Optionally compounds daily returns to a lower frequency before computing the
    excess return.

    Parameters
    ----------
    returns : pd.DataFrame or QuantamentalDataFrame
        Long-format DataFrame with columns ``"cid"``, ``"real_date"``, ``"xcat"``,
        and ``"value"`` (daily return in percentage points).
    index_returns : pd.DataFrame or QuantamentalDataFrame
        DataFrame with columns ``"real_date"`` and ``"value"`` (daily index return
        in percentage points). Must contain one row per date (no duplicates).
    method : str, default "ratio"
        Excess-return formula. One of {"ratio", "log", "diff"}.
    output_freq : str or None, default None
        If provided, daily returns are compounded to this frequency before the
        excess-return formula is applied. Must be one of
        {"B", "W", "M", "Q", "Y"}. When None, excess returns are
        computed at daily frequency.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns ["real_date", "cid", "value"]
        containing excess returns in percentage points. Dates correspond to
        period-end timestamps when ``output_freq`` is set.
    """
    _validate_returns(returns)
    _validate_index_returns(index_returns)
    if output_freq is not None:
        _validate_frequency(output_freq, "output_freq")
    assert method in (
        "ratio",
        "log",
        "diff",
    ), f"method must be 'ratio', 'log', or 'diff', got '{method}'."

    # Pivot stock returns to wide, convert to decimal
    ret_wide = _long_to_wide(returns[["cid", "real_date", "value"]], "value") / 100.0
    index_returns = index_returns.copy(deep=True)
    index_returns["value"] = index_returns["value"] / 100.0  # pct -> decimal

    # Benchmark as Series
    bench = index_returns.set_index("real_date")["value"]

    # Align to common business-day index
    all_dates = ret_wide.index.union(bench.index).sort_values()
    full_bdays = pd.bdate_range(all_dates.min(), all_dates.max(), freq="B")

    # Keep NaN for stocks on dates they have no return (preserves sparsity)
    ret_wide = ret_wide.reindex(full_bdays)
    bench = bench.reindex(full_bdays).fillna(0.0)

    if output_freq is not None:
        periods = _assign_period_labels(full_bdays, output_freq)

        # Compound daily -> period; NaN days treated as no return (1+NaN -> NaN)
        # Use skipna=False via manual approach: fill NaN with 0 for prod, but
        # track which stock-periods have any data
        has_data = ret_wide.notna().groupby(periods).any()
        ret_filled = ret_wide.fillna(0.0)

        stock_period = (1 + ret_filled).groupby(periods).prod() - 1
        bench_period = (1 + bench).groupby(periods).prod() - 1

        er_wide = _apply_er_formula(stock_period, bench_period, method)
        er_wide = er_wide.where(has_data)

        er_wide.index = er_wide.index.to_timestamp(how="end")
        er_long = _wide_to_long(er_wide, value_name="value")
        er_long["value"] = er_long["value"] * 100.0  # decimal -> pct
        return er_long

    else:
        er_wide = _apply_er_formula(ret_wide, bench, method)
        # NaN propagation: stocks with no return on a date stay NaN
        er_long = _wide_to_long(er_wide, value_name="value")
        er_long["value"] = er_long["value"] * 100.0  # decimal -> pct
        return er_long
