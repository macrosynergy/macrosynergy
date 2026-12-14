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
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from macrosynergy.securities.analyse import STANDALONE_WEIGHT_STATS, PortfolioAnalyser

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
