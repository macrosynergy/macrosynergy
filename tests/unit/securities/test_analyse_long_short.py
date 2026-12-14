"""
Long/short support of the standalone statistics of :class:`PortfolioAnalyser`.

Every random input is seeded. Weights are fractions of NAV; returns are in percentage
points, as the class expects.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import macrosynergy.securities.analyse as analyse
from macrosynergy.securities.analyse import (
    LONG_SHORT_EXTRA_STATS,
    LONG_SHORT_WEIGHT_STATS,
    STANDALONE_WEIGHT_STATS,
    WEIGHT_STAT_LABELS,
    PortfolioAnalyser,
    PortfolioAnalyserWarning,
    PortfolioInputError,
    _nav_drift,
    _no_trade_weights,
    _turnover_against,
    weight_stat_labels,
)

# Statistics that sum across groups, and across the two legs, to the book's figure.
ADDITIVE = ["n_holdings", "weight", "gross_weight", "turnover", "turnover_annualised"]
ADDITIVE_ALL = ADDITIVE + [f"{s}_{leg}" for leg in ("long", "short") for s in ADDITIVE]


def _wide(values, cids, start="2021-01-04"):
    idx = pd.bdate_range(start, periods=len(values))
    frame = pd.DataFrame(values, index=idx, columns=cids, dtype=float)
    frame.index.name = "real_date"
    frame.columns.name = "cid"
    return frame


def _ls_book(seed=0, n_cids=12, n_dates=130, net=0.0):
    """A long/short book with entries, exits and sign flips, and its returns."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    cids = [f"S{i:02d}" for i in range(n_cids)]
    raw = rng.normal(0.0, 1.0, (n_dates, n_cids))
    raw[rng.random(raw.shape) < 0.2] = 0.0
    longs, shorts = np.maximum(raw, 0.0), np.minimum(raw, 0.0)
    # Each leg scaled so the gross is 1.6 and the net is `net`.
    with np.errstate(invalid="ignore"):
        weights = np.nan_to_num(longs / longs.sum(axis=1, keepdims=True)) * (
            0.8 + net / 2
        ) + np.nan_to_num(shorts / -shorts.sum(axis=1, keepdims=True)) * (0.8 - net / 2)
    weights = pd.DataFrame(weights, index=dates, columns=cids)
    returns = pd.DataFrame(
        rng.normal(0.0, 1.5, (n_dates, n_cids)), index=dates, columns=cids
    )
    groups = {cid: ("ALPHA", "BETA", "GAMMA")[i % 3] for i, cid in enumerate(cids)}
    return weights, returns, groups


def _quiet(**kwargs):
    """Build an analyser with its informational warnings silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PortfolioAnalyserWarning)
        return PortfolioAnalyser(**kwargs)


def _stats(analyser, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PortfolioAnalyserWarning)
        return analyser.weight_stats(**kwargs)


def _ls(weights, freq="W", **kwargs):
    return _quiet(
        weights=weights, rebalance_freq=freq, book_type="long_short", **kwargs
    )


def _on_trades(stats):
    return stats.dropna(subset=["turnover"])


# --------------------------------------------------------------------------------------
# Book type, layout and labels
# --------------------------------------------------------------------------------------


class TestBookType:
    def test_auto_resolves_from_the_weights(self):
        weights, _, _ = _ls_book()
        auto = _quiet(weights=weights, rebalance_freq="W", book_type="auto")
        assert auto.book_type_ == "long_short"
        auto = _quiet(weights=weights.abs(), rebalance_freq="W", book_type="auto")
        assert auto.book_type_ == "long_only"

    def test_shorts_within_eps_do_not_make_a_short_book(self):
        weights = _wide([[0.5, 0.5, -1e-12]] * 10, ["A", "B", "C"])
        auto = _quiet(weights=weights, rebalance_freq="W", book_type="auto")
        assert auto.book_type_ == "long_only"
        PortfolioAnalyser(weights, "W")  # long_only accepts it too

    def test_long_short_columns(self):
        weights, returns, groups = _ls_book()
        analyser = _ls(weights, returns=returns, groups=groups)
        assert list(_stats(analyser).columns) == ["real_date"] + LONG_SHORT_WEIGHT_STATS
        assert (
            list(_stats(analyser, by_group=True).columns)
            == [
                "real_date",
                "group",
            ]
            + LONG_SHORT_WEIGHT_STATS
        )

    def test_every_standalone_statistic_has_both_legs(self):
        for leg in ("long", "short"):
            for stat in STANDALONE_WEIGHT_STATS:
                assert f"{stat}_{leg}" in LONG_SHORT_EXTRA_STATS

    def test_long_only_columns_are_unchanged(self):
        weights, returns, groups = _ls_book()
        long_only = weights.abs().div(weights.abs().sum(axis=1), axis=0)
        analyser = PortfolioAnalyser(long_only, "W", returns=returns, groups=groups)
        assert (
            list(analyser.weight_stats().columns)
            == ["real_date"] + STANDALONE_WEIGHT_STATS
        )

    def test_every_new_statistic_has_a_label(self):
        for stat in LONG_SHORT_EXTRA_STATS:
            assert stat in WEIGHT_STAT_LABELS
        assert (
            WEIGHT_STAT_LABELS["turnover_short"] == "Portfolio turnover, % (short leg)"
        )
        labels = weight_stat_labels("PORT", stats=LONG_SHORT_WEIGHT_STATS)
        weights, returns, groups = _ls_book()
        analyser = _ls(weights, returns=returns, groups=groups)
        qdf = _stats(analyser, by_group=True, as_qdf=True)
        assert set(map(str, qdf["xcat"].unique())).issubset(labels)

    def test_long_short_mode_on_a_long_only_book_keeps_the_legacy_numbers(self):
        # Effective N must equal the old value for long-only input, and turnover
        # keeps its legacy meaning: run the long/short engine on the golden book.
        fixtures = Path(__file__).parent / "fixtures"
        inputs = pd.read_csv(
            fixtures / "long_only_golden_inputs.csv", parse_dates=["real_date"]
        )
        weights = inputs.pivot(index="real_date", columns="cid", values="weight_full")
        returns = inputs.pivot(index="real_date", columns="cid", values="return")
        legacy = PortfolioAnalyser(weights, "M", returns=returns).weight_stats()
        ls = _stats(_ls(weights, "M", returns=returns))
        for col in STANDALONE_WEIGHT_STATS:
            np.testing.assert_allclose(
                ls[col], legacy[col], rtol=1e-12, atol=1e-12, err_msg=col
            )
            # The long leg is the whole book.
            np.testing.assert_allclose(
                ls[f"{col}_long"], ls[col], rtol=1e-12, atol=1e-12, err_msg=col
            )
        np.testing.assert_allclose(_on_trades(ls)["turnover_short"], 0.0)


# --------------------------------------------------------------------------------------
# Drift
# --------------------------------------------------------------------------------------


class TestNavDrift:
    def test_nav_consistency_when_net_is_not_one(self):
        weights, returns, _ = _ls_book(net=0.05)
        trade_dates = analyse._trade_dates(weights.index, "W")
        carried = _nav_drift(weights, trade_dates, returns, r_cash=0.5)
        anchor = weights.reindex(trade_dates[:-1]).to_numpy()

        # Against a direct computation of NAV growth, gap by gap: securities and cash
        # each compound, and drifted weights plus drifted cash make up the whole NAV.
        for k, (t0, t1) in enumerate(zip(trade_dates[:-1], trade_dates[1:])):
            gap = returns.loc[t0:t1].iloc[:-1] / 100.0
            growth = (1.0 + gap).prod().to_numpy()
            cash = (1.0 - anchor[k].sum()) * 1.005 ** len(gap)
            nav = (anchor[k] * growth).sum() + cash
            np.testing.assert_allclose(
                carried.iloc[k], anchor[k] * growth / nav, rtol=1e-12, atol=1e-15
            )
            assert carried.iloc[k].sum() + cash / nav == pytest.approx(1.0, abs=1e-12)

    def test_naive_renormalisation_would_blow_up(self):
        # Net 5%, gross 160%: dividing the drifted weights by their own sum - the
        # renormalisation the NAV drift replaces - inflates the gross many times.
        weights, returns, _ = _ls_book(net=0.05)
        trade_dates = analyse._trade_dates(weights.index, "W")
        carried = _nav_drift(weights, trade_dates, returns)
        gross_anchor = weights.reindex(trade_dates[:-1]).abs().sum(axis=1).to_numpy()
        np.testing.assert_allclose(
            carried.abs().sum(axis=1).to_numpy(), gross_anchor, rtol=0.25
        )
        # Up to a positive factor the naively grown weights are the NAV-drifted ones,
        # so the naive result is those divided by their own sum.
        naive = carried.to_numpy() / carried.sum(axis=1).to_numpy()[:, None]
        assert np.max(np.abs(naive).sum(axis=1) / gross_anchor) > 5.0

    def test_long_only_fully_invested_matches_the_legacy_drift(self):
        rng = np.random.default_rng(4)
        raw = rng.random((60, 6))
        weights = _wide(raw / raw.sum(axis=1, keepdims=True), list("ABCDEF"))
        returns = _wide(rng.normal(0, 2, (60, 6)), list("ABCDEF"))
        trade_dates = analyse._trade_dates(weights.index, "W")
        pd.testing.assert_frame_equal(
            _nav_drift(weights, trade_dates, returns),
            _no_trade_weights(weights, trade_dates, returns),
            rtol=1e-13,
            atol=1e-15,
        )

    def test_market_neutral_book_drifts_on_nav(self):
        weights = _wide([[0.5, -0.5], [0.5, -0.5], [0.3, -0.3]], ["A", "B"])
        returns = _wide([[10.0, 0.0], [0.0, 0.0], [0.0, 0.0]], ["A", "B"])
        carried = _nav_drift(weights, weights.index[[0, 2]], returns)
        # NAV grows by 0.5 * 10% = 5%; cash (1 - net = 1) earns nothing.
        np.testing.assert_allclose(carried.iloc[0], [0.55 / 1.05, -0.5 / 1.05])

    def test_without_returns_nothing_drifts(self):
        weights, _, _ = _ls_book()
        trade_dates = analyse._trade_dates(weights.index, "W")
        np.testing.assert_allclose(
            _nav_drift(weights, trade_dates, None),
            weights.reindex(trade_dates[:-1]).to_numpy(),
        )

    def test_cash_return_series(self):
        weights = _wide([[0.5, -0.3]] * 3, ["A", "B"])
        returns = _wide([[0.0, 0.0]] * 3, ["A", "B"])
        r_cash = pd.Series([1.0, 2.0, 3.0], index=weights.index)
        carried = _nav_drift(weights, weights.index[[0, 2]], returns, r_cash=r_cash)
        nav = 0.2 + 0.8 * 1.01 * 1.02
        np.testing.assert_allclose(carried.iloc[0], [0.5 / nav, -0.3 / nav])

    def test_adjust_weights_with_drift_long_short_never_rescales(self):
        targets = _wide([[0.6, -0.55]] * 6, ["A", "B"])
        returns = _wide(
            [[10.0, -10.0], [0.0, 0.0], [5.0, 5.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            ["A", "B"],
        )
        universe = pd.DataFrame(True, index=targets.index, columns=targets.columns)
        drifted = PortfolioAnalyser.adjust_weights_with_drift(
            targets, returns, universe, "W", book_type="long_short", r_cash=1.0
        )
        # Day 0 is the target itself, not rescaled to sum to one.
        np.testing.assert_allclose(drifted.iloc[0], [0.6, -0.55])
        # Day 1 reflects day 0's returns, on NAV including 1% on cash of 0.95.
        nav = 1.0 + 0.6 * 0.10 + (-0.55) * (-0.10) + 0.95 * 0.01
        np.testing.assert_allclose(
            drifted.iloc[1], [0.6 * 1.1 / nav, -0.55 * 0.9 / nav]
        )

    def test_daily_path_and_turnover_baseline_share_one_engine(self):
        # A book left to drift by adjust_weights_with_drift has traded nothing within
        # a period: measured at rebalancings that fall inside one of its periods, its
        # turnover is zero.
        weights, returns, _ = _ls_book(net=0.1)
        target = pd.DataFrame(
            np.tile(weights.iloc[0].to_numpy(), (len(weights), 1)),
            index=weights.index,
            columns=weights.columns,
        )
        universe = pd.DataFrame(True, index=target.index, columns=target.columns)
        path = PortfolioAnalyser.adjust_weights_with_drift(
            target, returns, universe, "Y", book_type="long_short"
        )
        stats = _on_trades(_stats(_ls(path, "W", returns=returns)))
        np.testing.assert_allclose(stats["turnover"], 0.0, atol=1e-10)

    def test_adjust_weights_with_drift_rejects_shorts_in_long_only_mode(self):
        targets = _wide([[0.6, -0.4]] * 4, ["A", "B"])
        returns = _wide([[0.0, 0.0]] * 4, ["A", "B"])
        universe = pd.DataFrame(True, index=targets.index, columns=targets.columns)
        with pytest.raises(PortfolioInputError, match="book_type='long_short'"):
            PortfolioAnalyser.adjust_weights_with_drift(targets, returns, universe, "W")


# --------------------------------------------------------------------------------------
# Turnover
# --------------------------------------------------------------------------------------


class TestTurnover:
    def test_known_values_with_a_flip(self):
        # Without returns the drifted book is the previous target. A flips from long
        # to short, B deepens its short, C is unchanged: d = [-0.4, -0.1, 0.0].
        weights = _wide([[0.3, -0.2, 0.1], [-0.1, -0.3, 0.1]], ["A", "B", "C"])
        row = _stats(_ls(weights, "B")).iloc[1]
        assert row["turnover"] == pytest.approx(25.0)
        # Long leg: A closes 0.3. Short leg: A opens 0.1, B adds 0.1. Halved.
        assert row["turnover_long"] == pytest.approx(15.0)
        assert row["turnover_short"] == pytest.approx(10.0)
        assert row["n_flips"] == 1
        assert row["sign_persistence"] == pytest.approx(2 / 3)
        # Mean gross of 0.6 and 0.5.
        assert row["turnover_pct_gross"] == pytest.approx(100.0 * 0.25 / 0.55)

    def test_traded_amounts_never_net_across_names(self):
        # A rotation from A to C leaves the net unchanged but trades 0.2 each way.
        weights = _wide([[0.3, -0.3, 0.0], [0.1, -0.3, 0.2]], ["A", "B", "C"])
        row = _stats(_ls(weights, "B")).iloc[1]
        assert row["turnover"] == pytest.approx(20.0)

    def test_matches_a_direct_computation(self):
        weights, returns, _ = _ls_book(net=0.1)
        analyser = _ls(weights, returns=returns)
        stats = _on_trades(_stats(analyser)).set_index("real_date")
        carried = analyser._standalone_carried()
        new = weights.reindex(carried.index)
        np.testing.assert_allclose(
            stats["turnover"], 50.0 * (new - carried).abs().sum(axis=1), rtol=1e-12
        )
        np.testing.assert_allclose(
            stats["turnover_long"],
            50.0 * (new.clip(lower=0) - carried.clip(lower=0)).abs().sum(axis=1),
            rtol=1e-12,
        )

    def test_leg_split_sums_to_the_total_including_flips(self):
        weights, returns, _ = _ls_book(net=0.1)
        stats = _on_trades(_stats(_ls(weights, returns=returns)))
        assert stats["n_flips"].sum() > 0
        np.testing.assert_allclose(
            stats["turnover_long"] + stats["turnover_short"],
            stats["turnover"],
            rtol=1e-12,
        )

    def test_every_turnover_is_annualised_with_the_class_factor(self):
        weights, returns, _ = _ls_book()
        for freq, factor in (("W", 52.0), ("M", 12.0)):
            analyser = _ls(weights, freq, returns=returns)
            assert analyser.rebalancings_per_year == factor
            stats = _on_trades(_stats(analyser))
            for raw, ann in (
                ("turnover", "turnover_annualised"),
                ("turnover_long", "turnover_annualised_long"),
                ("turnover_short", "turnover_annualised_short"),
                ("turnover_pct_gross", "turnover_pct_gross_annualised"),
            ):
                np.testing.assert_allclose(stats[ann], stats[raw] * factor, err_msg=ann)

    def test_traded_amounts_only_on_trade_dates(self):
        weights, returns, _ = _ls_book()
        analyser = _ls(weights, returns=returns)
        stats = _stats(analyser).set_index("real_date")
        n_trades = len(analyser.trade_dates) - 1
        for col in ("turnover_long", "n_flips", "weight_autocorr_long"):
            assert stats[col].notna().sum() <= n_trades
            assert stats[col].dropna().index.isin(analyser.trade_dates).all()
        assert stats["n_holdings_long"].notna().all()


# --------------------------------------------------------------------------------------
# Effective N and autocorrelation
# --------------------------------------------------------------------------------------


class TestEffectiveN:
    @pytest.mark.parametrize("n", [1, 3, 10])
    def test_two_equal_legs_give_twice_n(self, n):
        row = [0.5 / n] * n + [-0.5 / n] * n
        stats = _stats(_ls(_wide([row] * 5, [f"S{i}" for i in range(2 * n)]), "B"))
        np.testing.assert_allclose(stats["effective_n"], 2 * n)
        np.testing.assert_allclose(stats["effective_n_long"], n)
        np.testing.assert_allclose(stats["effective_n_short"], n)
        np.testing.assert_allclose(stats["weight"], 0.0, atol=1e-12)

    def test_no_dependence_on_net(self):
        # The same absolute sizes under three sign patterns: net exactly zero, mostly
        # long, and long-only. Effective N depends on the sizes alone.
        sizes = np.repeat(np.random.default_rng(7).random(4) + 0.05, 2)
        patterns = {
            "net_zero": np.tile([1.0, -1.0], 4),
            "mostly_long": np.array([1, 1, 1, 1, 1, 1, 1, -1.0]),
            "long_only": np.ones(8),
        }
        expected = sizes.sum() ** 2 / (sizes**2).sum()
        for name, signs in patterns.items():
            weights = _wide([sizes * signs] * 3, [f"S{i}" for i in range(8)])
            stats = _stats(_ls(weights, "B"))
            if name == "net_zero":
                np.testing.assert_allclose(stats["weight"], 0.0, atol=1e-12)
            np.testing.assert_allclose(
                stats["effective_n"], expected, rtol=1e-12, err_msg=name
            )

    def test_net_near_zero_is_finite(self):
        weights = _wide([[0.4, 0.3, -0.35, -0.35 + 1e-9]] * 3, list("ABCD"))
        stats = _stats(_ls(weights, "B"))
        assert np.isfinite(stats["effective_n"]).all()
        assert (stats["effective_n"] <= 4).all()

    def test_empty_leg_is_nan(self):
        stats = _stats(_ls(_wide([[0.5, 0.5, 0.0]] * 3, list("ABC")), "B"))
        assert stats["effective_n_short"].isna().all()
        assert (stats["n_holdings_short"] == 0).all()


class TestAutocorrelation:
    def test_signed_and_leg_autocorrelations(self):
        weights = _wide([[0.4, 0.2, -0.3, -0.1], [0.3, 0.2, -0.1, -0.4]], list("ABCD"))
        stats = _stats(_ls(weights, "B")).iloc[1]
        prev, cur = weights.iloc[0].to_numpy(), weights.iloc[1].to_numpy()
        assert stats["weight_autocorr"] == pytest.approx(np.corrcoef(cur, prev)[0, 1])
        # Long leg: A and B; short leg: C and D, measured on |w_short|.
        assert stats["weight_autocorr_long"] == pytest.approx(
            np.corrcoef([0.3, 0.2], [0.4, 0.2])[0, 1]
        )
        assert stats["weight_autocorr_short"] == pytest.approx(
            np.corrcoef([0.1, 0.4], [0.3, 0.1])[0, 1]
        )
        assert stats["n_flips"] == 0
        assert stats["sign_persistence"] == 1.0

    def test_sign_persistence_counts_names_held_at_both_dates(self):
        # A flips, B keeps its side, C enters, D exits.
        weights = _wide([[0.3, -0.2, 0.0, 0.1], [-0.2, -0.1, 0.2, 0.0]], list("ABCD"))
        row = _stats(_ls(weights, "B")).iloc[1]
        assert row["n_flips"] == 1
        assert row["sign_persistence"] == pytest.approx(0.5)


# --------------------------------------------------------------------------------------
# Groups and legs
# --------------------------------------------------------------------------------------


class TestGroups:
    def setup_method(self):
        weights, returns, groups = _ls_book(net=0.05)
        self.analyser = _ls(weights, returns=returns, groups=groups)

    def test_additive_statistics_sum_to_the_whole_book(self):
        whole = _stats(self.analyser).set_index("real_date")
        grouped = _stats(self.analyser, by_group=True).pivot(
            index="real_date", columns="group"
        )
        for col in ADDITIVE_ALL:
            np.testing.assert_allclose(
                grouped[col].sum(axis=1, min_count=1),
                whole[col],
                rtol=1e-12,
                atol=1e-10,
                err_msg=col,
            )

    def test_a_group_with_net_near_zero_has_finite_effective_n(self):
        weights = _wide(
            [[0.3, -0.3 + 1e-10, 0.2, 0.1]] * 3 + [[0.25, -0.25, 0.3, 0.1]] * 3,
            list("ABCD"),
        )
        groups = {"A": "NEUTRAL", "B": "NEUTRAL", "C": "LONG", "D": "LONG"}
        stats = _stats(_ls(weights, "B", groups=groups), by_group=True)
        neutral = stats[stats["group"] == "NEUTRAL"]
        np.testing.assert_allclose(neutral["effective_n"], 2.0, rtol=1e-8)
        np.testing.assert_allclose(neutral["weight"], 0.0, atol=1e-7)
        # Autocorrelation is defined (2 names) and normalised by gross, not net.
        assert (neutral["weight_autocorr"].dropna().abs() <= 1.0 + 1e-12).all()


class TestLegs:
    def setup_method(self):
        self.weights, self.returns, self.groups = _ls_book(net=0.1)

    def test_leg_views_are_the_suffixed_columns(self):
        analyser = _ls(self.weights, returns=self.returns, groups=self.groups)
        for by_group in (False, True):
            total = _stats(analyser, by_group=by_group)
            keys = ["real_date", "group"] if by_group else ["real_date"]
            for leg in ("long", "short"):
                view = _stats(analyser, leg=leg, by_group=by_group)
                assert list(view.columns) == keys + STANDALONE_WEIGHT_STATS
                for stat in STANDALONE_WEIGHT_STATS:
                    pd.testing.assert_series_equal(
                        view[stat], total[f"{stat}_{leg}"], check_names=False
                    )

    def test_legs_add_up_to_the_book(self):
        total = _stats(_ls(self.weights, returns=self.returns))
        for col in ADDITIVE:
            np.testing.assert_allclose(
                total[f"{col}_long"] + total[f"{col}_short"],
                total[col],
                rtol=1e-12,
                atol=1e-10,
                err_msg=col,
            )
        assert (total["weight_short"] <= 0).all()
        np.testing.assert_allclose(total["gross_weight_short"], -total["weight_short"])

    @pytest.mark.parametrize("leg", ["long", "short"])
    def test_a_leg_is_the_long_only_logic_on_that_leg(self, leg):
        # Without drift, the long-only analyser run on |leg| gives the leg's figures.
        view = _stats(_ls(self.weights), leg=leg)
        if leg == "long":
            leg_w = self.weights.clip(lower=0.0)
        else:
            leg_w = -self.weights.clip(upper=0.0)
        legacy = _quiet(weights=leg_w, rebalance_freq="W").weight_stats()
        if leg == "short":
            legacy["weight"] *= -1.0
        for col in STANDALONE_WEIGHT_STATS:
            got = view[col]
            if col in ("weight", "gross_weight"):
                # Long-only reports no weight on a date nothing is held; a leg, 0.
                got = got.where(legacy["n_holdings"] > 0)
            np.testing.assert_allclose(
                got, legacy[col], rtol=1e-12, atol=1e-12, err_msg=col
            )


# --------------------------------------------------------------------------------------
# Identities that hold across books and cadences
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("net", [-0.3, 0.0, 0.05, 1.0])
@pytest.mark.parametrize("freq", ["W", "M"])
def test_identities_hold(net, freq):
    weights, returns, groups = _ls_book(seed=11, net=net)
    analyser = _ls(weights, freq, returns=returns, groups=groups, r_cash=0.01)
    whole = _stats(analyser).set_index("real_date")
    grouped = _stats(analyser, by_group=True)
    for stats in (whole.reset_index(), grouped):
        for leg in ("", "_long", "_short"):
            eff, n = stats[f"effective_n{leg}"], stats[f"n_holdings{leg}"]
            within = (eff >= 1 - 1e-12) & (eff <= n + 1e-9)
            assert within[eff.notna()].all()
            assert (stats[f"weight_autocorr{leg}"].dropna().abs() <= 1 + 1e-12).all()
            assert (stats[f"turnover{leg}"].dropna() >= 0).all()
        assert stats["sign_persistence"].dropna().between(0, 1).all()
        trades = stats.dropna(subset=["turnover"])
        np.testing.assert_allclose(
            trades["turnover_long"] + trades["turnover_short"],
            trades["turnover"],
            rtol=1e-12,
            atol=1e-12,
        )
    by_group = grouped.pivot(index="real_date", columns="group")
    for col in ADDITIVE_ALL:
        np.testing.assert_allclose(
            by_group[col].sum(axis=1, min_count=1), whole[col], rtol=1e-12, atol=1e-10
        )


@pytest.mark.parametrize("k", [0.25, 3.0])
def test_scaling_weights_scales_amounts_and_leaves_ratios_alone(k):
    weights, _, groups = _ls_book(net=0.1)
    base = _stats(_ls(weights, groups=groups), by_group=True)
    scaled = _stats(_ls(weights * k, groups=groups), by_group=True)
    for stat in ("weight", "gross_weight", "turnover", "turnover_annualised"):
        for col in (stat, f"{stat}_long", f"{stat}_short"):
            np.testing.assert_allclose(
                scaled[col], k * base[col], rtol=1e-12, atol=1e-12, err_msg=col
            )
    for stat in ("effective_n", "weight_autocorr", "n_holdings"):
        for col in (stat, f"{stat}_long", f"{stat}_short"):
            np.testing.assert_allclose(
                scaled[col], base[col], rtol=1e-12, atol=1e-12, err_msg=col
            )
    for col in ("turnover_pct_gross", "n_flips", "sign_persistence"):
        np.testing.assert_allclose(
            scaled[col], base[col], rtol=1e-12, atol=1e-12, err_msg=col
        )


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


class TestErrors:
    def setup_method(self):
        self.weights, self.returns, self.groups = _ls_book()

    def _held_cell(self):
        row = self.weights.iloc[1]
        return self.weights.index[1], row.index[(row.abs() > 0).to_numpy()][0]

    def test_shorts_in_a_long_only_book(self):
        with pytest.raises(PortfolioInputError, match="book_type='long_short'"):
            PortfolioAnalyser(self.weights, "W")

    def test_infinite_weights(self):
        weights = self.weights.copy()
        weights.iloc[3, 2] = np.inf
        with pytest.raises(PortfolioInputError, match="infinite"):
            PortfolioAnalyser(weights, "W", book_type="long_short")

    def test_nan_weights_are_not_held_rather_than_an_error(self):
        weights = self.weights.copy()
        weights.iloc[3, 2] = np.nan
        _ls(weights)

    def test_repeated_dates(self):
        weights = pd.concat(
            [self.weights.iloc[:5], self.weights.iloc[[4]], self.weights.iloc[5:]]
        )
        with pytest.raises(PortfolioInputError, match="repeats date"):
            PortfolioAnalyser(weights, "W", book_type="long_short")

    def test_repeated_securities(self):
        weights = self.weights.copy()
        weights.columns = ["S00"] + list(weights.columns[1:-1]) + ["S00"]
        with pytest.raises(PortfolioInputError, match="repeats column"):
            PortfolioAnalyser(weights, "W", book_type="long_short")

    def test_repeated_long_rows(self):
        long = self.weights.stack().rename("value").reset_index()
        long.columns = ["real_date", "cid", "value"]
        long = pd.concat([long, long.iloc[[0]]])
        with pytest.raises(PortfolioInputError, match="duplicate"):
            PortfolioAnalyser(long, "W", book_type="long_short")

    def test_dates_out_of_order(self):
        weights = self.weights.iloc[[1, 0] + list(range(2, len(self.weights)))]
        with pytest.raises(PortfolioInputError, match="out of order"):
            PortfolioAnalyser(weights, "W", book_type="long_short")
        with pytest.raises(PortfolioInputError, match="out of order"):
            PortfolioAnalyser(
                self.weights,
                "W",
                returns=self.returns.iloc[::-1],
                book_type="long_short",
            )

    def test_missing_return_of_a_held_name(self):
        returns = self.returns.copy()
        returns.loc[self._held_cell()] = np.nan
        analyser = _ls(self.weights, returns=returns)
        with pytest.raises(PortfolioInputError, match="missing_return='zero'"):
            analyser.weight_stats()

    def test_missing_return_zero_is_a_zero_return(self):
        returns = self.returns.copy()
        returns.loc[self._held_cell()] = np.nan
        lenient = _stats(_ls(self.weights, returns=returns, missing_return="zero"))
        explicit = _stats(_ls(self.weights, returns=returns.fillna(0.0)))
        pd.testing.assert_frame_equal(lenient, explicit)

    def test_missing_return_of_an_unheld_name_is_irrelevant(self):
        weights, returns = self.weights.copy(), self.returns.copy()
        weights["ZZ"], returns["ZZ"] = 0.0, np.nan
        _stats(_ls(weights, returns=returns))

    def test_missing_return_in_a_long_only_book(self):
        weights = self.weights.abs().div(self.weights.abs().sum(axis=1), axis=0)
        returns = self.returns.copy()
        held = weights.columns[(weights.iloc[1] > 0).to_numpy()][0]
        returns.loc[weights.index[1], held] = np.nan
        with pytest.raises(PortfolioInputError, match="missing_return"):
            PortfolioAnalyser(weights, "W", returns=returns).weight_stats()
        # "zero" reproduces the legacy fill exactly.
        lenient = PortfolioAnalyser(
            weights, "W", returns=returns, missing_return="zero"
        )
        legacy = _turnover_against(
            weights, _no_trade_weights(weights, lenient.trade_dates, returns)
        )
        np.testing.assert_allclose(
            lenient.weight_stats()["turnover"], legacy, rtol=1e-12
        )

    def test_non_finite_return(self):
        returns = self.returns.copy()
        returns.loc[self._held_cell()] = np.inf
        with pytest.raises(PortfolioInputError, match="no finite value"):
            _ls(self.weights, returns=returns).weight_stats()

    def test_total_loss_of_a_held_name(self):
        returns = self.returns.copy()
        returns.loc[self._held_cell()] = -100.0
        with pytest.raises(PortfolioInputError, match="-100%"):
            _ls(self.weights, returns=returns).weight_stats()

    def test_nav_wiped_out(self):
        weights = _wide([[3.0, -2.0]] * 6, ["A", "B"])
        returns = _wide([[-40.0, 0.0]] + [[0.0, 0.0]] * 5, ["A", "B"])
        with pytest.raises(PortfolioInputError, match="NAV is wiped out"):
            _ls(weights, returns=returns).weight_stats()

    def test_cash_return_series_with_a_gap(self):
        r_cash = pd.Series(0.01, index=self.weights.index).iloc[10:]
        analyser = _ls(self.weights, returns=self.returns, r_cash=r_cash)
        with pytest.raises(PortfolioInputError, match="r_cash"):
            analyser.weight_stats()

    def test_invalid_leg(self):
        with pytest.raises(PortfolioInputError, match="`leg`"):
            _ls(self.weights).weight_stats(leg="middle")
        with pytest.raises(PortfolioInputError, match="long_short"):
            PortfolioAnalyser(self.weights.abs(), "W").weight_stats(leg="long")

    def test_leg_with_active(self):
        analyser = _ls(self.weights, benchmark=self.weights.abs())
        with pytest.raises(PortfolioInputError, match="standalone"):
            analyser.weight_stats(active=True, leg="short")

    def test_invalid_rebalance_freq(self):
        with pytest.raises(PortfolioInputError, match="rebalance_freq"):
            PortfolioAnalyser(self.weights, "daily", book_type="long_short")

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"book_type": "130/30"}, "book_type"),
            ({"book_type": "long_short", "missing_return": "ffill"}, "missing_return"),
            ({"book_type": "long_short", "eps": 0.0}, "eps"),
            ({"book_type": "long_short", "eps": -1e-8}, "eps"),
            ({"book_type": "long_short", "eps": np.nan}, "eps"),
            ({"book_type": "long_short", "eps": np.inf}, "eps"),
            ({"book_type": "long_short", "eps": "1e-8"}, "eps"),
        ],
    )
    def test_invalid_options(self, kwargs, match):
        with pytest.raises(PortfolioInputError, match=match):
            PortfolioAnalyser(self.weights, "W", **kwargs)

    def test_input_errors_are_value_errors(self):
        assert issubclass(PortfolioInputError, ValueError)


# --------------------------------------------------------------------------------------
# Warnings
# --------------------------------------------------------------------------------------


def _codes(analyser):
    return set(analyser.diagnostics["code"])


class TestWarnings:
    def setup_method(self):
        self.weights, self.returns, self.groups = _ls_book()

    def test_percent_points(self):
        with pytest.warns(PortfolioAnalyserWarning, match="percent points"):
            analyser = PortfolioAnalyser(
                self.weights * 100.0, "W", book_type="long_short"
            )
        assert "weights_look_like_percent" in _codes(analyser)

    def test_cash_return_assumed_zero(self):
        with pytest.warns(PortfolioAnalyserWarning, match="0% return"):
            analyser = PortfolioAnalyser(
                self.weights, "W", returns=self.returns, book_type="long_short"
            )
        assert "cash_return_assumed_zero" in _codes(analyser)
        analyser = _ls(self.weights, returns=self.returns, r_cash=0.01)
        assert "cash_return_assumed_zero" not in _codes(analyser)

    def test_looks_leg_normalised(self):
        weights = _wide(
            [[0.5, 0.5, -0.5, -0.5], [0.6, 0.4, -0.7, -0.3]] * 5, list("ABCD")
        )
        with pytest.warns(PortfolioAnalyserWarning, match="leg"):
            analyser = PortfolioAnalyser(weights, "W", book_type="long_short")
        assert "looks_leg_normalised" in _codes(analyser)

    def test_dates_with_no_position(self):
        weights = self.weights.copy()
        weights.iloc[7] = 0.0
        with pytest.warns(PortfolioAnalyserWarning, match="hold no position"):
            analyser = PortfolioAnalyser(weights, "W", book_type="long_short")
        diag = analyser.diagnostics.set_index("code")
        assert diag.loc["gross_below_eps", "date"] == weights.index[7]
        stats = _stats(analyser)
        assert np.isnan(stats["effective_n"].iloc[7])
        assert stats["gross_weight"].iloc[7] == 0.0

    def test_group_too_small_for_autocorrelation(self):
        groups = dict(self.groups)
        groups["S00"] = "SOLO"
        analyser = _ls(self.weights, groups=groups)
        with pytest.warns(PortfolioAnalyserWarning, match="SOLO"):
            stats = analyser.weight_stats(by_group=True)
        assert stats.loc[stats["group"] == "SOLO", "weight_autocorr"].isna().all()

    def test_sign_flips(self):
        analyser = _ls(self.weights)
        with pytest.warns(PortfolioAnalyserWarning, match="flipped"):
            analyser.weight_stats()
        assert "sign_flips" in _codes(analyser)

    def test_long_short_without_shorts(self):
        with pytest.warns(PortfolioAnalyserWarning, match="no short position"):
            analyser = PortfolioAnalyser(
                self.weights.abs(), "W", book_type="long_short"
            )
        assert "no_shorts_held" in _codes(analyser)

    def test_warnings_are_recorded_once(self):
        analyser = _ls(self.weights)
        for _ in range(3):
            _stats(analyser)
        assert list(analyser.diagnostics.columns) == ["date", "code", "message"]
        assert not analyser.diagnostics.duplicated().any()
