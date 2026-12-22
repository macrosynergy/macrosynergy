"""
Market beta of the legs of a long/short book in :class:`PortfolioAnalyser`, and the
gating of the active analysis, whose benchmark for such a book is cash.

Every random input is seeded. Weights are fractions of NAV; returns and the cash rate
are in percentage points per business day, as the class expects. The market is the
benchmark's return: in most tests the benchmark holds a single security, "MKT", whose
return is the simulated market factor, so the true betas are known exactly.
"""

import logging

import numpy as np
import pandas as pd
import pytest

import macrosynergy.securities.analyse as analyse
from macrosynergy.securities.analyse import (
    BETA_ADDITIVE_STATS,
    BETA_RETURN_STATS,
    BETA_STATS,
    PortfolioAnalyser,
    PortfolioInputError,
)

R_CASH = 0.01  # percentage points per day
EXACT = 1e-10


def _world(seed=0, n_dates=2000, n_cids=40, net=0.3, gross=1.6):
    """
    A one-factor world: ``r_i - r_cash = b_i (m - r_cash) + e_i``, a benchmark holding
    only "MKT" (whose return is ``m``), and a static book long the even names and
    short the odd ones, with the given net and gross.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_dates, name="real_date")
    cids = [f"S{i:02d}" for i in range(n_cids)]
    true_beta = rng.uniform(0.5, 1.5, n_cids)
    market = pd.Series(rng.normal(0.04, 1.0, n_dates), index=dates)
    idio = rng.normal(0.0, 1.5, (n_dates, n_cids))
    returns = pd.DataFrame(
        R_CASH + true_beta * (market.to_numpy()[:, None] - R_CASH) + idio,
        index=dates,
        columns=cids,
    )
    returns["MKT"] = market
    is_long = np.arange(n_cids) % 2 == 0
    per_name = np.where(
        is_long,
        (gross + net) / 2 / is_long.sum(),
        -(gross - net) / 2 / (~is_long).sum(),
    )
    weights = pd.DataFrame(np.tile(per_name, (n_dates, 1)), index=dates, columns=cids)
    benchmark = pd.DataFrame({"MKT": 1.0}, index=dates)
    groups = {cid: ("ALPHA", "BETA", "GAMMA")[i % 3] for i, cid in enumerate(cids)}
    betas = pd.DataFrame([true_beta], index=dates[:1], columns=cids)
    return weights, returns, market, benchmark, groups, betas


W, R, M, BENCH, G, B_TRUE = _world()


def _pa(weights=W, **kwargs):
    defaults = dict(
        rebalance_freq="W",
        returns=R,
        benchmark=BENCH,
        groups=G,
        book_type="long_short",
        r_cash=R_CASH,
    )
    if "beta_fn" not in kwargs:
        defaults["betas"] = B_TRUE
    defaults.update(kwargs)
    return PortfolioAnalyser(weights, **defaults)


def _row(date):
    return W.index.get_loc(date)


def _first_trade_from(pa, row):
    return pa.trade_dates[pa.trade_dates >= W.index[row]][0]


@pytest.fixture(scope="module")
def estimated():
    """`ols_beta` betas, with 300 days of history before `start`."""
    return _pa(start=W.index[300], beta_fn=PortfolioAnalyser.ols_beta())


@pytest.fixture(scope="module")
def supplied():
    return _pa()


# --------------------------------------------------------------------------------------
# One-factor world: ex post agrees with ex ante
# --------------------------------------------------------------------------------------


class TestOneFactorWorld:
    @pytest.mark.parametrize("which", ["supplied", "estimated"])
    def test_ex_post_beta_total_matches_ex_ante_beta_net(self, which, request):
        pa = request.getfixturevalue(which)
        out = pa.beta_stats_returns()
        assert len(out) == 1
        assert abs(out["beta_total"].iloc[0] - out["beta_net_ex_ante"].iloc[0]) < 0.05
        assert out["beta_short"].iloc[0] < 0.0
        assert out["beta_long"].iloc[0] > 0.0
        assert out["n_obs"].iloc[0] == len(pa.weights)

    def test_beta_ratio(self, supplied):
        stats = supplied.beta_stats()
        expected = stats["beta_adj_long"] / stats["beta_adj_short"].abs()
        np.testing.assert_allclose(stats["beta_ratio"], expected, rtol=EXACT)

    def test_holdings_definitions_with_true_betas(self, supplied):
        stats = supplied.beta_stats().iloc[0]
        w, b = W.iloc[0].to_numpy(), B_TRUE.iloc[0].to_numpy()
        long, short = np.maximum(w, 0.0), np.minimum(w, 0.0)
        assert stats["beta_long"] == pytest.approx((long * b).sum() / long.sum())
        assert stats["beta_short"] == pytest.approx((-short * b).sum() / -short.sum())
        assert stats["beta_short"] > 0.0  # an average beta, not an exposure
        assert stats["beta_adj_short"] == pytest.approx((short * b).sum())
        assert stats["beta_adj_short"] < 0.0
        assert stats["beta_net"] == pytest.approx((w * b).sum())
        assert stats["beta_gross"] == pytest.approx((np.abs(w) * b).sum())
        assert stats["beta_coverage_long"] == pytest.approx(1.0)
        assert stats["beta_coverage_short"] == pytest.approx(1.0)

    def test_ols_matches_numpy(self, supplied):
        out = supplied.beta_stats_returns().iloc[0]
        cash = pd.Series(R_CASH, index=W.index)
        legs = supplied._leg_excess_returns(cash)
        m = M - R_CASH
        slope, intercept = np.polyfit(m, legs["total"], 1)
        assert out["beta_total"] == pytest.approx(slope, rel=1e-10)
        assert out["alpha_total"] == pytest.approx(252 * intercept, rel=1e-8, abs=1e-10)
        r2 = np.corrcoef(m, legs["total"])[0, 1] ** 2
        assert out["r2_total"] == pytest.approx(r2)
        resid = legs["total"] - intercept - slope * m
        se = np.sqrt((resid**2).sum() / (len(m) - 2) / ((m - m.mean()) ** 2).sum())
        assert out["se_beta_total"] == pytest.approx(se, rel=1e-8)
        hedge = -out["beta_short"] / out["beta_long"]
        assert out["hedge_ratio"] == pytest.approx(hedge)

    def test_rolling_layout(self, supplied):
        out = supplied.beta_stats_returns(window=252)
        assert list(out.columns) == ["real_date"] + BETA_RETURN_STATS
        assert len(out) == len(W)
        assert out["beta_total"].iloc[: 252 // 2 - 1].isna().all()
        assert out["beta_total"].iloc[252 // 2 - 1 :].notna().all()
        assert out["n_obs"].max() == 252

    def test_ex_ante_column_is_optional(self, supplied):
        out = supplied.beta_stats_returns(ex_ante=False)
        assert list(out.columns) == ["real_date"] + BETA_RETURN_STATS[:-1]

    def test_ex_post_needs_no_betas(self):
        out = _pa(betas=None).beta_stats_returns(ex_ante=False)
        assert out["beta_total"].notna().all()


# --------------------------------------------------------------------------------------
# The market is the benchmark's return
# --------------------------------------------------------------------------------------


class TestBenchmarkReturn:
    def test_weighted_return_of_the_held_benchmark(self):
        bench = pd.DataFrame({"S00": 1.2, "S01": 0.8}, index=W.index)
        bench.iloc[5] = [0.3, 0.1]  # rows need not sum to one, nor stay constant
        got = _pa(benchmark=bench)._benchmark_return(W.index, "test")
        weights = bench.div(bench.sum(axis=1), axis=0)
        expected = (weights * R[["S00", "S01"]]).sum(axis=1)
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_a_date_without_a_benchmark_row_is_unobserved(self):
        pa = _pa(benchmark=BENCH.drop(W.index[10]))
        market = pa._benchmark_return(W.index, "test")
        assert np.isnan(market.iloc[10]) and market.drop(W.index[10]).notna().all()
        assert pa.beta_stats_returns()["n_obs"].iloc[0] == len(W) - 1

    def test_long_short_benchmark_is_no_active_position(self):
        pa = _pa()
        assert pa.active_weights is None
        assert pa.cids == list(W.columns)


# --------------------------------------------------------------------------------------
# Exact identities
# --------------------------------------------------------------------------------------


def _simulated_book_excess(weights, returns, r_cash, trade_dates):
    """
    The book's return over cash, by holding money amounts buy and hold between trade
    dates: independent of the class's drift engine.
    """
    out, nav, units = [], 1.0, None
    for date in weights.index:
        if date in trade_dates:
            units = weights.loc[date].to_numpy() * nav
            cash = nav - units.sum()
        r = returns.loc[date].to_numpy() / 100.0
        end = (units * (1 + r)).sum() + cash * (1 + r_cash / 100.0)
        out.append(100.0 * (end / nav - 1.0) - r_cash)
        units, cash, nav = units * (1 + r), cash * (1 + r_cash / 100.0), end
    return np.array(out)


class TestIdentities:
    def test_legs_add_up_to_the_book_return_over_cash(self):
        weights, returns = W.iloc[:120, :8], R.iloc[:120, :8]
        pa = _pa(weights, returns=returns, benchmark=None, betas=None)
        legs = pa._leg_excess_returns(pd.Series(R_CASH, index=weights.index))
        expected = _simulated_book_excess(weights, returns, R_CASH, pa.trade_dates)
        np.testing.assert_allclose(legs["long"] + legs["short"], expected, atol=1e-12)
        np.testing.assert_allclose(legs["total"], expected, atol=1e-12)

    @pytest.mark.parametrize("window", [None, 120])
    def test_regression_additivity(self, supplied, window):
        out = supplied.beta_stats_returns(window=window).dropna()
        np.testing.assert_allclose(
            out["beta_total"], out["beta_long"] + out["beta_short"], atol=EXACT
        )
        np.testing.assert_allclose(
            out["alpha_total"], out["alpha_long"] + out["alpha_short"], atol=EXACT
        )

    def test_net_and_gross(self, estimated):
        stats = estimated.beta_stats()
        adj_l, adj_s = stats["beta_adj_long"], stats["beta_adj_short"]
        np.testing.assert_allclose(stats["beta_net"], adj_l + adj_s, atol=EXACT)
        np.testing.assert_allclose(stats["beta_gross"], adj_l - adj_s, atol=EXACT)

    def test_a_broken_identity_raises(self, supplied, monkeypatch):
        real = analyse._ols_on_market

        def broken(y, m, window):
            out = real(y, m, window)
            out["beta_total"] += 1e-6
            return out

        monkeypatch.setattr(analyse, "_ols_on_market", broken)
        with pytest.raises(AssertionError, match="beta_total == beta_long"):
            supplied.beta_stats_returns()


# --------------------------------------------------------------------------------------
# beta_fn: called per trade date, never sees the future
# --------------------------------------------------------------------------------------


class TestBetaFn:
    def test_called_once_per_trade_date_on_strictly_earlier_data(self):
        seen = []

        def spy(excess_returns, excess_market):
            seen.append((excess_returns.index.max(), excess_market.index.max()))
            assert list(excess_returns.columns) == list(W.columns)  # MKT not passed
            return pd.Series(1.0, index=excess_returns.columns)

        pa = _pa(beta_fn=spy)
        pa.beta_stats()
        assert len(seen) == len(pa.trade_dates)
        for (last_r, last_m), trade in zip(seen[1:], pa.trade_dates[1:]):
            previous = W.index[_row(trade) - 1]
            assert last_r == last_m == previous

    def test_inputs_are_excess_of_cash(self):
        seen = {}

        def spy(excess_returns, excess_market):
            seen["r"], seen["m"] = excess_returns, excess_market
            return pd.Series(dtype=float)

        _pa(beta_fn=spy).beta_stats()
        n = len(seen["m"])
        np.testing.assert_allclose(seen["m"], M.iloc[:n] - R_CASH, rtol=1e-12)
        np.testing.assert_allclose(seen["r"], R[W.columns].iloc[:n] - R_CASH)

    def test_betas_hold_between_trade_dates(self, estimated):
        beta = estimated._beta_matrix()[0]
        gap = estimated.trade_dates.searchsorted(beta.index, side="right")
        assert (beta.groupby(gap).nunique() == 1).all().all()

    def test_returns_from_t_on_do_not_move_the_betas_at_t(self):
        t = _first_trade_from(_pa(), 400)
        returns = R.copy()
        returns.iloc[_row(t) :] += 50.0
        base = _pa(beta_fn=PortfolioAnalyser.ols_beta())
        shocked = _pa(beta_fn=PortfolioAnalyser.ols_beta(), returns=returns)
        pd.testing.assert_frame_equal(
            base._beta_matrix()[0].loc[:t], shocked._beta_matrix()[0].loc[:t]
        )
        before = base.beta_stats().set_index("real_date").loc[:t]
        after = shocked.beta_stats().set_index("real_date").loc[:t]
        pd.testing.assert_frame_equal(before, after)

    def test_the_return_just_before_a_trade_date_does_move_them(self):
        t = _first_trade_from(_pa(), 400)
        returns = R.copy()
        returns.iloc[_row(t) - 1] += 50.0
        base = _pa(beta_fn=PortfolioAnalyser.ols_beta())._beta_matrix()[0].loc[t]
        shocked = _pa(beta_fn=PortfolioAnalyser.ols_beta(), returns=returns)
        shocked = shocked._beta_matrix()[0].loc[t]
        assert not np.allclose(base, shocked)

    def test_history_before_start_is_used(self, estimated):
        assert estimated._beta_matrix()[1].to_numpy().all()


class TestOlsBeta:
    def test_window_and_min_obs(self):
        pa = _pa(beta_fn=PortfolioAnalyser.ols_beta(window=150, min_obs=100))
        beta, covered = pa._beta_matrix()
        first = _first_trade_from(pa, 100)
        assert not covered.loc[: W.index[_row(first) - 1]].to_numpy().any()
        assert covered.loc[first:].to_numpy().all()
        t = _first_trade_from(pa, 350)
        k = _row(t)
        expected = np.polyfit(
            M.iloc[k - 150 : k] - R_CASH, R["S00"].iloc[k - 150 : k] - R_CASH, 1
        )[0]
        assert beta.loc[t, "S00"] == pytest.approx(expected, rel=1e-9)

    def test_pairwise_observations(self):
        rng = np.random.default_rng(1)
        x = pd.Series(rng.normal(size=60))
        y = pd.DataFrame({"A": 2.0 * x + rng.normal(size=60), "B": rng.normal(size=60)})
        y.loc[[3, 15, 21], "A"] = np.nan
        x.iloc[30] = np.nan
        keep = y["A"].notna() & x.notna()
        keep.iloc[:10] = False  # outside the last 50 rows
        beta = PortfolioAnalyser.ols_beta(window=50, min_obs=30)(y, x)
        assert beta["A"] == pytest.approx(np.polyfit(x[keep], y["A"][keep], 1)[0])
        # 47 usable pairs for A: one more required and its beta is missing.
        assert int(keep.sum()) == 47
        assert np.isnan(PortfolioAnalyser.ols_beta(window=50, min_obs=48)(y, x)["A"])

    @pytest.mark.parametrize(
        "kwargs", [{"window": 2.5}, {"window": True}, {"min_obs": 2}, {"min_obs": 300}]
    )
    def test_invalid_options(self, kwargs):
        with pytest.raises(PortfolioInputError):
            PortfolioAnalyser.ols_beta(**kwargs)


class TestSuppliedBetas:
    def test_beta_dated_after_the_weight_date_is_ignored(self):
        dates = W.index
        betas = pd.DataFrame(
            {cid: [1.0, 3.0] for cid in W.columns}, index=dates[[0, 10]]
        )
        stats = _pa(betas=betas).beta_stats().set_index("real_date")
        np.testing.assert_allclose(stats.loc[dates[:10], "beta_long"], 1.0)
        np.testing.assert_allclose(stats.loc[dates[10:], "beta_long"], 3.0)

    def test_dates_before_the_first_beta_take_the_fallback(self):
        betas = pd.DataFrame({cid: [2.0] for cid in W.columns}, index=W.index[[5]])
        stats = _pa(betas=betas, beta_fallback=0.7).beta_stats()
        np.testing.assert_allclose(stats["beta_long"].iloc[:5], 0.7)
        assert (stats["beta_coverage_long"].iloc[:5] == 0.0).all()
        np.testing.assert_allclose(stats["beta_long"].iloc[5:], 2.0)

    def test_need_neither_returns_nor_benchmark(self):
        _pa(returns=None, benchmark=None).beta_stats()

    def test_a_name_without_a_beta_takes_the_fallback(self):
        beta, covered = _pa(betas=B_TRUE.drop(columns="S00"))._beta_matrix()
        assert (beta["S00"] == 1.0).all() and not covered["S00"].any()


# --------------------------------------------------------------------------------------
# Groups and legs
# --------------------------------------------------------------------------------------


class TestGroups:
    def test_additive_statistics_sum_to_the_whole_book(self, estimated):
        whole = estimated.beta_stats().set_index("real_date")
        grouped = estimated.beta_stats(by_group=True)
        summed = grouped.groupby("real_date")[BETA_ADDITIVE_STATS].sum()
        np.testing.assert_allclose(summed, whole[BETA_ADDITIVE_STATS], atol=EXACT)

    def test_an_empty_group_leg_has_nan_averages_and_zero_exposure(self):
        groups = {cid: "LONGS" if i % 2 == 0 else "SHORTS" for i, cid in enumerate(W)}
        stats = _pa(groups=groups).beta_stats(by_group=True)
        longs = stats[stats["group"] == "LONGS"]
        for stat in ("beta_short", "beta_ratio", "beta_coverage_short"):
            assert longs[stat].isna().all(), stat
        assert (longs["beta_adj_short"] == 0.0).all()
        assert longs["beta_long"].notna().all()

    def test_leg_view_and_panel(self, supplied):
        stats = supplied.beta_stats()
        short = supplied.beta_stats(leg="short")
        assert list(short.columns) == ["real_date", "beta", "beta_adj", "beta_coverage"]
        np.testing.assert_array_equal(short["beta_adj"], stats["beta_adj_short"])
        qdf = supplied.beta_stats(by_group=True, as_qdf=True)
        assert "PORT_BETA_NET" in set(map(str, qdf["xcat"].unique()))
        assert list(stats.columns) == ["real_date"] + BETA_STATS


# --------------------------------------------------------------------------------------
# Gating of the active analysis
# --------------------------------------------------------------------------------------


class TestGating:
    @pytest.mark.parametrize(
        "call",
        [
            lambda pa: pa.weight_stats(active=True),
            lambda pa: pa.weight_stats(active=True, by_group=True),
            lambda pa: pa.attribution(active=True),
            lambda pa: pa.brinson_attribution(),
        ],
    )
    def test_active_methods_raise_for_a_long_short_book(self, call):
        with pytest.raises(PortfolioInputError, match="the benchmark is cash"):
            call(_pa())

    @pytest.mark.parametrize("book_type", ["long_short", "auto"])
    def test_benchmark_is_accepted_as_the_market(self, book_type):
        pa = _pa(book_type=book_type)
        assert pa.book_type_ == "long_short"
        pa.beta_stats_returns()

    def test_standalone_calls_still_work(self):
        pa = _pa()
        pa.weight_stats()
        pa.attribution()

    def test_long_only_active_analysis_is_untouched(self):
        weights = W.abs().div(W.abs().sum(axis=1), axis=0)
        pa = PortfolioAnalyser(
            weights, "W", benchmark=weights.iloc[:, :10], returns=R, groups=G
        )
        pa.weight_stats(active=True)
        pa.attribution(active=True)
        pa.brinson_attribution()


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


def _held_nan(row, col=0):
    returns = R.copy()
    returns.iloc[row, col] = np.nan  # S00 is held long on every date
    return returns


class TestErrors:
    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            ({"betas": B_TRUE.set_axis([0])}, ValueError, "numeric"),
            (
                {"betas": pd.concat([B_TRUE, B_TRUE.shift(-1, freq="D")])},
                PortfolioInputError,
                "out of order",
            ),
            (
                {"betas": B_TRUE.replace(B_TRUE.iloc[0, 0], np.inf)},
                PortfolioInputError,
                "infinite",
            ),
            (
                {"betas": B_TRUE, "beta_fn": PortfolioAnalyser.ols_beta()},
                PortfolioInputError,
                "either `betas` or",
            ),
            ({"beta_fn": 1.0}, TypeError, "callable"),
            ({"beta_fallback": np.nan}, PortfolioInputError, "beta_fallback"),
        ],
    )
    def test_constructor(self, kwargs, error, match):
        with pytest.raises(error, match=match):
            _pa(**kwargs)

    def test_no_betas(self):
        with pytest.raises(ValueError, match="`betas` or `beta_fn` must be"):
            _pa(betas=None).beta_stats()

    @pytest.mark.parametrize(
        "kwargs, call",
        [
            ({"beta_fn": PortfolioAnalyser.ols_beta()}, "beta_stats"),
            ({}, "beta_stats_returns"),
        ],
    )
    def test_no_benchmark(self, kwargs, call):
        with pytest.raises(ValueError, match="`benchmark` must be supplied"):
            getattr(_pa(benchmark=None, **kwargs), call)()

    @pytest.mark.parametrize(
        "kwargs, call",
        [
            ({"beta_fn": PortfolioAnalyser.ols_beta()}, "beta_stats"),
            ({}, "beta_stats_returns"),
        ],
    )
    def test_no_returns(self, kwargs, call):
        with pytest.raises(ValueError, match="`returns` must be supplied"):
            getattr(_pa(returns=None, **kwargs), call)()

    @pytest.mark.parametrize(
        "output, error, match",
        [
            ([1.0] * 40, TypeError, "pd.Series"),
            (pd.Series(np.inf, index=W.columns), PortfolioInputError, "infinite"),
        ],
    )
    def test_bad_beta_fn_output(self, output, error, match):
        with pytest.raises(error, match=match):
            _pa(beta_fn=lambda r, m: output).beta_stats()

    def test_benchmark_known_on_too_few_dates(self):
        with pytest.raises(ValueError, match="at least three"):
            _pa(benchmark=BENCH.iloc[:2]).beta_stats_returns()

    @pytest.mark.parametrize("window", [0, 5, 2.5, True, "252"])
    def test_invalid_window(self, window):
        with pytest.raises(PortfolioInputError, match="`window`"):
            _pa().beta_stats_returns(window=window)

    @pytest.mark.parametrize("row", [3, 6])  # inside a gap, and its last day
    def test_missing_return_of_a_held_name(self, row):
        # Weekly trades on Mondays; row 6 is the Friday before one, a return the
        # drift never reads but the held book does earn.
        assert W.index[6].dayofweek == 4 and W.index[7] in _pa().trade_dates
        with pytest.raises(PortfolioInputError, match="missing_return='zero'"):
            _pa(returns=_held_nan(row)).beta_stats_returns()

    def test_missing_return_of_a_benchmark_member(self):
        returns = _held_nan(9, col=R.columns.get_loc("MKT"))
        with pytest.raises(PortfolioInputError, match="MKT"):
            _pa(returns=returns).beta_stats_returns()

    def test_missing_return_zero_is_a_zero_return(self):
        lenient = _pa(returns=_held_nan(6), missing_return="zero")
        explicit = _pa(returns=_held_nan(6).fillna(0.0))
        pd.testing.assert_frame_equal(
            lenient.beta_stats_returns(), explicit.beta_stats_returns()
        )

    def test_monthly_data(self):
        pa = _pa(
            W.resample("ME").last(),
            rebalance_freq="M",
            returns=R.resample("ME").sum(),
            benchmark=BENCH.resample("ME").last(),
            beta_fn=PortfolioAnalyser.ols_beta(window=30, min_obs=20),
        )
        for method in ("beta_stats", "beta_stats_returns"):
            with pytest.raises(PortfolioInputError, match="daily data"):
                getattr(pa, method)()

    def test_monthly_benchmark(self):
        with pytest.raises(PortfolioInputError, match="`benchmark` lie a median"):
            _pa(benchmark=BENCH.resample("ME").last()).beta_stats_returns()

    def test_r_cash_gap(self):
        r_cash = pd.Series(R_CASH, index=W.index).drop(W.index[7])
        with pytest.raises(PortfolioInputError, match="`r_cash` has no value"):
            _pa(r_cash=r_cash).beta_stats_returns()


# --------------------------------------------------------------------------------------
# Warnings
# --------------------------------------------------------------------------------------


class TestWarnings:
    def test_low_beta_coverage(self, caplog, estimated):
        with caplog.at_level(logging.WARNING, logger=analyse.__name__):
            # No history before the first date, so the first betas fall back.
            _pa(beta_fn=PortfolioAnalyser.ols_beta()).beta_stats()
        assert "Beta coverage is below 90%" in caplog.text
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=analyse.__name__):
            estimated.beta_stats()
        assert "Beta coverage" not in caplog.text

    def test_short_ex_post_sample(self, caplog):
        pa = _pa(W.iloc[:50], returns=R.iloc[:50], benchmark=BENCH.iloc[:50])
        with caplog.at_level(logging.WARNING, logger=analyse.__name__):
            pa.beta_stats_returns(ex_ante=False)
        assert "only 50 observations" in caplog.text

    def test_empty_leg(self, caplog):
        with caplog.at_level(logging.WARNING, logger=analyse.__name__):
            out = _pa(W.abs()).beta_stats()
            _pa(W.abs()).beta_stats_returns()
        assert caplog.text.count("The short leg is empty") == 2
        assert out["beta_short"].isna().all()
        assert (out["beta_adj_short"] == 0.0).all()

    def test_no_empty_leg_warning_for_a_long_only_book(self, caplog):
        weights = W.abs().div(W.abs().sum(axis=1), axis=0)
        with caplog.at_level(logging.WARNING, logger=analyse.__name__):
            _pa(weights, book_type="long_only").beta_stats()
        assert "leg is empty" not in caplog.text
