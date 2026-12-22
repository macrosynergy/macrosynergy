"""
Long-only regression against golden outputs.

The fixtures in ``fixtures/`` were produced by the long-only implementation of
:class:`PortfolioAnalyser` as it stood before long/short support was added (commit
402390b5c), on a seeded dataset of 12 securities over 190 business days:

- ``weight_full``: a fully invested book (rows sum to one) with entries and exits;
- ``weight_part``: the same book scaled to a net exposure of 80-95%, the rest in cash;
- ``return``: single-security returns in percentage points, with no gaps.

Each was analysed at weekly and monthly rebalancing, for the whole portfolio and with
``by_group=True`` (three groups, assigned by security number modulo 3). Every number
the current implementation reports for those inputs must match to 1e-12, relative
and absolute: annualised turnovers run into the thousands of percentage points, where
an absolute 1e-12 is finer than one ulp and the pre-change code itself misses it by
reduction order alone.

The active-analysis fixtures were produced by commit c805fed79, before beta statistics
for long/short books were added, on the same inputs with a benchmark equal-weighting
S00-S07 on every date (so both off-benchmark and benchmark-only names occur):

- ``long_only_active_golden_outputs.csv``: ``weight_stats(active=True)`` for the same
  datasets, cadences and views;
- ``long_only_attribution_golden_outputs.csv``: ``attribution`` (plain and active, per
  security and per group) and ``brinson_attribution``, weekly cadence, in long format.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from macrosynergy.securities.analyse import (
    ACTIVE_WEIGHT_STATS,
    BRINSON_STATS,
    STANDALONE_WEIGHT_STATS,
    PortfolioAnalyser,
)

FIXTURES = Path(__file__).parent / "fixtures"
TOL = 1e-12


def _groups(cids):
    return {cid: ("ALPHA", "BETA", "GAMMA")[int(cid[1:]) % 3] for cid in cids}


@pytest.fixture(scope="module")
def golden_inputs():
    return pd.read_csv(
        FIXTURES / "long_only_golden_inputs.csv", parse_dates=["real_date"]
    )


@pytest.fixture(scope="module")
def golden_outputs():
    out = pd.read_csv(
        FIXTURES / "long_only_golden_outputs.csv",
        parse_dates=["real_date"],
        keep_default_na=False,
        na_values=[""],
    )
    out["group"] = out["group"].fillna("")
    return out


@pytest.mark.parametrize("dataset", ["full", "part"])
@pytest.mark.parametrize("freq", ["W", "M"])
@pytest.mark.parametrize("view", ["total", "group"])
@pytest.mark.parametrize("book_type", ["long_only", "auto"])
def test_long_only_matches_golden(
    golden_inputs, golden_outputs, dataset, freq, view, book_type
):
    weights = golden_inputs.pivot(
        index="real_date", columns="cid", values=f"weight_{dataset}"
    )
    returns = golden_inputs.pivot(index="real_date", columns="cid", values="return")
    analyser = PortfolioAnalyser(
        weights,
        freq,
        returns=returns,
        groups=_groups(weights.columns),
        book_type=book_type,
    )
    assert analyser.book_type_ == "long_only"

    stats = analyser.weight_stats(by_group=(view == "group"))
    expected = golden_outputs[
        (golden_outputs["dataset"] == dataset)
        & (golden_outputs["freq"] == freq)
        & (golden_outputs["view"] == view)
    ].drop(columns=["dataset", "freq", "view"])
    if view == "total":
        expected = expected.drop(columns=["group"])
        assert list(stats.columns) == ["real_date"] + STANDALONE_WEIGHT_STATS
    else:
        assert list(stats.columns) == ["real_date", "group"] + STANDALONE_WEIGHT_STATS

    expected = expected.reset_index(drop=True)
    assert len(stats) == len(expected)
    assert (stats["real_date"].to_numpy() == expected["real_date"].to_numpy()).all()
    if view == "group":
        assert (stats["group"].to_numpy() == expected["group"].to_numpy()).all()
    for col in STANDALONE_WEIGHT_STATS:
        got = stats[col].to_numpy(dtype=float)
        want = expected[col].to_numpy(dtype=float)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=col)
        np.testing.assert_allclose(got, want, rtol=TOL, atol=TOL, err_msg=col)


def _benchmark(weights):
    cids = [f"S{i:02d}" for i in range(8)]
    return pd.DataFrame(1.0 / len(cids), index=weights.index, columns=cids)


def _golden_analyser(golden_inputs, dataset, freq, book_type):
    weights = golden_inputs.pivot(
        index="real_date", columns="cid", values=f"weight_{dataset}"
    )
    returns = golden_inputs.pivot(index="real_date", columns="cid", values="return")
    analyser = PortfolioAnalyser(
        weights,
        freq,
        benchmark=_benchmark(weights),
        returns=returns,
        groups=_groups(weights.columns),
        book_type=book_type,
    )
    assert analyser.book_type_ == "long_only"
    return analyser


def _assert_close(got, want, label):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=label)
    np.testing.assert_allclose(got, want, rtol=TOL, atol=TOL, err_msg=label)


@pytest.fixture(scope="module")
def active_golden():
    out = pd.read_csv(
        FIXTURES / "long_only_active_golden_outputs.csv",
        parse_dates=["real_date"],
        keep_default_na=False,
        na_values=[""],
    )
    out["group"] = out["group"].fillna("")
    return out


@pytest.fixture(scope="module")
def attribution_golden():
    return pd.read_csv(
        FIXTURES / "long_only_attribution_golden_outputs.csv",
        parse_dates=["real_date"],
        keep_default_na=False,
        na_values=[""],
    )


@pytest.mark.parametrize("dataset", ["full", "part"])
@pytest.mark.parametrize("freq", ["W", "M"])
@pytest.mark.parametrize("view", ["total", "group"])
@pytest.mark.parametrize("book_type", ["long_only", "auto"])
def test_long_only_active_matches_golden(
    golden_inputs, active_golden, dataset, freq, view, book_type
):
    analyser = _golden_analyser(golden_inputs, dataset, freq, book_type)
    stats = analyser.weight_stats(by_group=(view == "group"), active=True)
    expected = active_golden[
        (active_golden["dataset"] == dataset)
        & (active_golden["freq"] == freq)
        & (active_golden["view"] == view)
    ].reset_index(drop=True)
    keys = ["real_date"] + (["group"] if view == "group" else [])
    assert list(stats.columns) == keys + ACTIVE_WEIGHT_STATS
    assert len(stats) == len(expected)
    for key in keys:
        assert (stats[key].to_numpy() == expected[key].to_numpy()).all()
    for col in ACTIVE_WEIGHT_STATS:
        _assert_close(stats[col], expected[col], col)


@pytest.mark.parametrize("dataset", ["full", "part"])
@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("by_group", [False, True])
@pytest.mark.parametrize("book_type", ["long_only", "auto"])
def test_long_only_attribution_matches_golden(
    golden_inputs, attribution_golden, dataset, active, by_group, book_type
):
    analyser = _golden_analyser(golden_inputs, dataset, "W", book_type)
    wide = analyser.attribution(by_group=by_group, active=active)
    method = (
        f"attribution_{'active' if active else 'plain'}_"
        f"{'group' if by_group else 'cid'}"
    )
    expected = attribution_golden[
        (attribution_golden["dataset"] == dataset)
        & (attribution_golden["method"] == method)
    ]
    expected = expected.pivot(index="real_date", columns="cid", values="value")
    assert sorted(wide.columns) == sorted(expected.columns)
    assert (wide.index == expected.index).all()
    for col in wide.columns:
        _assert_close(wide[col], expected[col], col)


@pytest.mark.parametrize("dataset", ["full", "part"])
@pytest.mark.parametrize("book_type", ["long_only", "auto"])
def test_long_only_brinson_matches_golden(
    golden_inputs, attribution_golden, dataset, book_type
):
    analyser = _golden_analyser(golden_inputs, dataset, "W", book_type)
    stats = analyser.brinson_attribution()
    expected = attribution_golden[
        (attribution_golden["dataset"] == dataset)
        & (attribution_golden["method"] == "brinson")
    ]
    split = expected["cid"].str.split("|", expand=True)
    expected = (
        expected.assign(group=split[0], stat=split[1])
        .pivot(index=["group", "real_date"], columns="stat", values="value")
        .reset_index()
        .sort_values(["group", "real_date"])
        .reset_index(drop=True)
    )
    assert len(stats) == len(expected)
    assert (stats["group"].to_numpy() == expected["group"].to_numpy()).all()
    assert (stats["real_date"].to_numpy() == expected["real_date"].to_numpy()).all()
    for col in BRINSON_STATS:
        _assert_close(stats[col], expected[col], col)
