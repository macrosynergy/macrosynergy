"""Compare the wrapper with ordinary SignalOptimizer runs."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from joblib import cpu_count
from pydantic import ValidationError
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import make_scorer, mean_squared_error

from macrosynergy.learning import (
    DynamicSignalOptimizer,
    ExpandingKFoldPanelSplit,
    SignalOptimizer,
)

MODULE = "macrosynergy.learning.sequential.dynamic_signal_optimizer"


def make_panel(freq="D"):
    dates = (
        pd.bdate_range("2018-01-01", periods=40)
        if freq == "D"
        else pd.bdate_range("2018-01-01", "2019-12-31")
    )
    rng = np.random.RandomState(17)
    frames = []
    for cid in ["A", "B", "C"]:
        f1, f2 = rng.normal(size=(2, len(dates)))
        wide = pd.DataFrame(
            {
                "F1": f1,
                "F2": f2,
                "Y": 2 * f1 - f2 + rng.normal(size=len(dates)),
                "Z": f1 + 3 * f2 + rng.normal(size=len(dates)),
            },
            index=dates,
        )
        wide.index.name = "real_date"
        long = wide.reset_index().melt(
            id_vars="real_date", var_name="xcat", value_name="value"
        )
        long["cid"] = cid
        frames.append(long)
    return pd.concat(frames, ignore_index=True), dates


def make_single_regime(targets=("Y",)):
    return {
        0: {
            "start": "2018-06-30",
            "end": "2018-09-30",
            "targets": list(targets),
        }
    }


def within_regime(frame, details):
    bday = pd.offsets.BDay()
    return frame.loc[
        (frame.real_date >= bday.rollback(pd.Timestamp(details["start"])))
        & (frame.real_date < bday.rollback(pd.Timestamp(details["end"])))
    ].reset_index(drop=True)


def calculate(optimizer, name="signal", **kwargs):
    options = dict(
        models={"lr": LinearRegression()},
        min_cids=1,
        min_periods=5,
        show_tqdm=False,
    )
    if not isinstance(optimizer, DynamicSignalOptimizer):
        options["n_jobs_outer"] = 1
    options.update(kwargs)
    optimizer.calculate_predictions(name, **options)
    return optimizer


def assert_signals(left, right):
    def clean(frame):
        frame = frame.copy()
        for key in ["cid", "xcat"]:
            frame[key] = frame[key].astype(object)
        return frame.sort_values(["real_date", "cid", "xcat"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(clean(left), clean(right), check_dtype=False)


@pytest.mark.parametrize("freq", ["D", "M"])
@pytest.mark.parametrize("lag", [0, 1, 2])
@pytest.mark.parametrize("max_periods", [None, 8])
def test_single_regime_matches_signal_optimizer(freq, lag, max_periods):
    df, _ = make_panel("M")
    regimes = make_single_regime()
    options = dict(test_size=3, max_periods=max_periods)
    dynamic = calculate(
        DynamicSignalOptimizer(
            df, features=["F1", "F2"], regimes=regimes, cids=["A"], freq=freq, lag=lag
        ),
        **options,
    )
    ordinary = manual_notebook_run(df, regimes[0], freq=freq, lag=lag, **options)
    assert_signals(dynamic.preds, within_regime(ordinary.preds, regimes[0]))
    for table in [
        "feature_importances",
        "selected_ftrs",
        "chosen_models",
        "intercepts",
    ]:
        pd.testing.assert_frame_equal(
            getattr(dynamic, table).reset_index(drop=True),
            within_regime(getattr(ordinary, table), regimes[0]),
            check_dtype=False,
            check_categorical=False,
        )
    assert type(dynamic.optimizers["signal"][0]) is SignalOptimizer


def test_cv_controls_are_delegated_and_inputs_are_not_mutated():
    df, _ = make_panel("M")
    model = Ridge()
    cv = ExpandingKFoldPanelSplit(n_splits=2)
    kwargs = dict(
        models={"ridge": model},
        inner_splitters={"cv": cv},
        hyperparameters={"ridge": {"alpha": [1, 2]}},
        scorers={"mse": make_scorer(mean_squared_error, greater_is_better=False)},
        split_functions={"cv": lambda n: n / 20},
        test_size=10,
        min_periods=5,
    )
    regimes = make_single_regime()
    dynamic = calculate(
        DynamicSignalOptimizer(
            df, features=["F1", "F2"], regimes=regimes, cids=["A"], freq="D"
        ),
        **kwargs,
    )
    assert cv.n_splits == 2
    assert not hasattr(model, "coef_")
    ordinary = manual_notebook_run(df, regimes[0], freq="D", **kwargs)
    assert_signals(dynamic.preds, within_regime(ordinary.preds, regimes[0]))
    pd.testing.assert_frame_equal(
        dynamic.chosen_models, within_regime(ordinary.chosen_models, regimes[0])
    )


@pytest.mark.parametrize("options,expected", [({}, 36), ({"min_periods": 6}, 6)])
def test_min_periods_default_and_override_reach_child(options, expected):
    df, _ = make_panel("M")
    earlier = df.assign(real_date=df.real_date - pd.DateOffset(years=2))
    df = pd.concat([earlier, df], ignore_index=True)
    regimes = make_single_regime()
    regimes[0].update(start="2019-06-30", end="2019-12-31")
    optimizer = DynamicSignalOptimizer(df, features=["F1"], regimes=regimes)
    with patch.object(SignalOptimizer, "calculate_predictions") as predict:
        optimizer.calculate_predictions(
            "signal", models={"lr": LinearRegression()}, show_tqdm=False, **options
        )
    _, kwargs = predict.call_args
    assert kwargs["min_periods"] == expected


@pytest.mark.parametrize("value", [None, 0])
def test_invalid_min_periods_fails_before_workers_start(value):
    df, _ = make_panel("M")
    optimizer = DynamicSignalOptimizer(
        df, features=["F1"], regimes=make_single_regime(), freq="D"
    )
    with patch(f"{MODULE}._fit_vintage") as fit:
        with pytest.raises(ValidationError):
            calculate(optimizer, min_periods=value)
        fit.assert_not_called()


@pytest.mark.parametrize("value", [0, -2, True, 1.5])
def test_invalid_worker_counts_fail_before_fitting(value):
    df, _ = make_panel("M")
    optimizer = DynamicSignalOptimizer(
        df, features=["F1"], regimes=make_single_regime(), freq="D"
    )
    with patch(f"{MODULE}._fit_vintage") as fit:
        with pytest.raises(ValidationError):
            calculate(optimizer, n_jobs_vintages=value)
        fit.assert_not_called()


def test_vintage_workers_cannot_exceed_available_cores():
    df, _ = make_panel("M")
    optimizer = DynamicSignalOptimizer(
        df, features=["F1"], regimes=make_single_regime(), freq="D"
    )
    with patch(f"{MODULE}.cpu_count", return_value=8), patch(
        f"{MODULE}._fit_vintage"
    ) as fit:
        with pytest.raises(ValidationError, match="exceeding 8 available cores"):
            calculate(optimizer, n_jobs_vintages=9)
        fit.assert_not_called()


@pytest.mark.parametrize("jobs", [8, -1])
def test_core_budget_accepts_equality_and_resolves_all_cores(jobs):
    from macrosynergy.learning.sequential.dynamic_signal_optimizer import (
        _ExecutionConfig,
    )

    with patch(f"{MODULE}.cpu_count", return_value=8):
        config = _ExecutionConfig(n_jobs_vintages=jobs)
    assert config.n_jobs_vintages == 8


@pytest.mark.parametrize("field", ["n_jobs_outer", "n_jobs_inner"])
def test_nested_worker_options_are_not_exposed(field):
    df, _ = make_panel("M")
    optimizer = DynamicSignalOptimizer(
        df, features=["F1"], regimes=make_single_regime(), freq="D"
    )
    with patch(f"{MODULE}._fit_vintage") as fit:
        with pytest.raises(TypeError, match="fixed at 1"):
            calculate(optimizer, **{field: 2})
        fit.assert_not_called()


def test_child_parallelism_and_progress_are_hard_coded():
    from macrosynergy.learning.sequential.dynamic_signal_optimizer import (
        _fit_vintage,
        _RegimeConfig,
    )

    with patch.object(SignalOptimizer, "calculate_predictions") as predict:
        df, _ = make_panel("M")
        _fit_vintage(
            df=df,
            features=["F1"],
            regime=_RegimeConfig(**make_single_regime()[0]),
            cids=None,
            init_options={"freq": "D"},
            name="signal",
            models={"lr": LinearRegression()},
            run_options={"test_size": 3, "min_periods": 5},
        )
    _, kwargs = predict.call_args
    assert kwargs == {
        "n_jobs_outer": 1,
        "n_jobs_inner": 1,
        "show_tqdm": False,
        "test_size": 3,
        "min_periods": 5,
        "start_date": "2018-06-29",
    }


def test_rerunning_one_process_preserves_other_process_results():
    df, _ = make_panel("M")
    optimizer = DynamicSignalOptimizer(
        df, features=["F1"], regimes=make_single_regime(["Y", "Z"]), freq="D"
    )
    calculate(optimizer, name="first", test_size=20)
    calculate(optimizer, name="second", test_size=20)
    second_signals = optimizer.get_optimized_signals("second").copy(deep=True)
    second_models = optimizer.chosen_models.loc[
        optimizer.chosen_models.name == "second"
    ].copy()
    calculate(optimizer, name="first", models={"ridge": Ridge()}, test_size=20)
    assert_signals(optimizer.get_optimized_signals("second"), second_signals)
    pd.testing.assert_frame_equal(
        optimizer.chosen_models.loc[
            optimizer.chosen_models.name == "second"
        ].reset_index(drop=True),
        second_models.reset_index(drop=True),
        # Other processes can extend shared category vocabularies.
        check_categorical=False,
    )
    assert not optimizer.preds.duplicated(["cid", "xcat", "real_date"]).any()


@pytest.mark.parametrize("failure", ["name_collision", "merge"])
def test_storage_failure_preserves_all_published_state(failure):
    from macrosynergy.management.utils import concat_categorical

    df, _ = make_panel("M")
    optimizer = DynamicSignalOptimizer(
        df, features=["F1"], regimes=make_single_regime(["Y", "Z"]), freq="D"
    )
    calculate(optimizer, test_size=20)
    original_tables = {
        key: getattr(optimizer, key).copy(deep=True) for key in optimizer._RESULT_TABLES
    }
    original_children = optimizer.optimizers.copy()
    original_outputs = optimizer._process_outputs.copy()
    original_regimes = optimizer.regimes.copy(deep=True)

    if failure == "name_collision":
        with pytest.raises(ValueError, match="collide"):
            calculate(optimizer, name="Y_signal", test_size=20)
    else:
        # Fail after staging one table, without publishing a partial update.
        calls = 0

        def fail_second_merge(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("Result merge failed")
            return concat_categorical(*args, **kwargs)

        with patch(f"{MODULE}.concat_categorical", side_effect=fail_second_merge):
            with pytest.raises(ValueError, match="Result merge failed"):
                calculate(optimizer, test_size=20)

    for key, frame in original_tables.items():
        pd.testing.assert_frame_equal(getattr(optimizer, key), frame)
    assert optimizer.optimizers == original_children
    assert optimizer._process_outputs == original_outputs
    pd.testing.assert_frame_equal(optimizer.regimes, original_regimes)


@pytest.mark.parametrize("name", [123, ["signal", 1], {"signal": None}])
def test_signal_getter_rejects_invalid_name_types(name):
    df, _ = make_panel("M")
    optimizer = DynamicSignalOptimizer(
        df, features=["F1"], regimes=make_single_regime(), freq="D"
    )
    with pytest.raises(TypeError, match="string or a list of strings"):
        optimizer.get_optimized_signals(name)


@pytest.mark.parametrize(
    "method",
    [
        "get_optimized_signals",
        "get_optimal_models",
        "get_selected_features",
        "get_feature_importances",
        "get_intercepts",
        "get_feature_correlations",
    ],
)
def test_combined_result_getters_match_native_optimizer(method):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df, _ = make_panel("M")
    regimes = make_single_regime()
    options = dict(
        models={"pipeline": make_pipeline(StandardScaler(), LinearRegression())},
        store_correlations=True,
        test_size=20,
    )
    dynamic = calculate(
        DynamicSignalOptimizer(
            df, features=["F1", "F2"], regimes=regimes, cids=["A"], freq="D"
        ),
        **options,
    )
    ordinary = manual_notebook_run(df, regimes[0], freq="D", **options)
    for name in (None, "signal", ["signal"]):
        actual = getattr(dynamic, method)(name)
        expected = within_regime(getattr(ordinary, method)(name), regimes[0])
        pd.testing.assert_frame_equal(actual, expected)
    with pytest.raises(ValueError):
        getattr(dynamic, method)("missing")
    with pytest.raises(TypeError):
        getattr(dynamic, method)(123)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cids": ["unknown"]},
        {"features": ["unknown"]},
        {"start": "2099-01-01"},
    ],
)
def test_invalid_input_selection_is_rejected_without_a_learner(kwargs):
    df, _ = make_panel("M")
    options = dict(features=["F1"], regimes=make_single_regime(), freq="D")
    options.update(kwargs)
    with patch(
        f"{MODULE}.SignalOptimizer", side_effect=AssertionError("Unexpected learner")
    ):
        with pytest.raises(ValueError):
            DynamicSignalOptimizer(df, **options)


def make_regimes():
    return {
        "summer": {
            "start": "2018-06-30",
            "end": "2018-09-30",
            "targets": ["Y", "Z", "MISSING"],
        },
        17: {
            "start": "2018-09-30",
            "end": "2018-12-31",
            "targets": ["Z"],
        },
    }


def make_dynamic(df, regimes=None, **kwargs):
    return DynamicSignalOptimizer(
        df,
        features=["F1", "F2"],
        cids=["A"],
        freq="M",
        regimes=make_regimes() if regimes is None else regimes,
        **kwargs,
    )


def test_targets_are_derived_from_regimes_and_counted_after_filtering():
    df, _ = make_panel("M")
    regimes = make_regimes()
    regimes["summer"]["targets"] = ["Z"]
    regimes[17]["targets"] = ["Y", "Z", "MISSING"]
    regimes = {17: regimes[17], "summer": regimes["summer"]}
    optimizer = DynamicSignalOptimizer(
        df, features=["F2"], regimes=regimes, cids=["A"], freq="M"
    )
    assert optimizer.features == ["F2"]
    assert optimizer.targets == ["Z", "Y", "MISSING"]

    calculate(optimizer, test_size=3)
    first = optimizer.optimizers["signal"]["summer"]
    second = optimizer.optimizers["signal"][17]
    assert first.xcats == ["F2", "Z"]
    assert first.n_targets == 1
    assert second.xcats == ["F2", "Y", "Z"]
    assert second.n_targets == 2
    assert optimizer.get_regimes("signal").loc[17, "missing_targets"] == ("MISSING",)
    assert set(optimizer.get_optimized_signals("signal").xcat) == {
        "Y_signal",
        "Z_signal",
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"features": []},
        {"features": ["F1", "F1"]},
        {"features": [1]},
        {"features": "F1"},
    ],
)
def test_invalid_features_are_rejected_before_fitting(kwargs):
    df, _ = make_panel("M")
    options = {"regimes": make_regimes(), **kwargs}
    with patch(
        f"{MODULE}.SignalOptimizer", side_effect=AssertionError("Unexpected learner")
    ):
        with pytest.raises(ValidationError):
            DynamicSignalOptimizer(df, **options)


def test_regimes_cannot_be_omitted():
    df, _ = make_panel("M")
    with pytest.raises(TypeError, match="regimes"):
        DynamicSignalOptimizer(df, features=["F1"])
    with pytest.raises(TypeError, match="regimes"):
        DynamicSignalOptimizer(df, features=["F1"], regimes=None)


def test_standalone_targets_are_not_accepted():
    df, _ = make_panel("M")
    with pytest.raises(TypeError, match="targets"):
        DynamicSignalOptimizer(
            df, features=["F1"], regimes=make_regimes(), targets=["Y"]
        )


def manual_notebook_run(
    df, details, *, features=("F1", "F2"), freq="M", lag=1, test_size=3, **kwargs
):
    """Reproduce the original notebook's two-pass preparation for a closed regime."""
    regime_data = df.loc[(df.cid == "A") & (df.real_date <= details["end"])]
    returns = regime_data.loc[regime_data.xcat.isin(details["targets"])]
    if returns.real_date.dt.to_period("M").nunique() < 5:
        return None
    targets = [target for target in details["targets"] if target in set(returns.xcat)]
    feature_rows = regime_data.loc[regime_data.xcat.isin(features)]
    inputs = pd.concat([feature_rows, returns], ignore_index=True)
    last_input_day = pd.Timestamp(details["end"]) - pd.Timedelta(days=1)
    inputs = inputs.loc[inputs.real_date <= last_input_day]
    child = SignalOptimizer(
        inputs,
        list(features) + targets,
        cids=["A"],
        n_targets=len(targets),
        freq=freq,
        lag=lag,
    )
    dates = child.y.index.get_level_values(1).unique().sort_values()
    first_prediction = dates[dates <= pd.Timestamp(details["start"])][-1]
    if first_prediction >= dates.max():
        return None
    calculate(
        child,
        start_date=first_prediction.strftime("%Y-%m-%d"),
        test_size=test_size,
        **kwargs,
    )
    return child


@pytest.mark.parametrize("lag", [0, 1, 2])
@pytest.mark.parametrize("test_size", [1, 3])
def test_explicit_regimes_match_notebook(lag, test_size):
    from copy import deepcopy

    df, _ = make_panel("M")
    regimes = make_regimes()
    original_regimes = deepcopy(regimes)
    original_df = df.copy(deep=True)
    dynamic = calculate(make_dynamic(df, regimes, lag=lag), test_size=test_size)
    expected_tables = {table: [] for table in dynamic._RESULT_TABLES}
    for key, details in regimes.items():
        ordinary = manual_notebook_run(df, details, lag=lag, test_size=test_size)
        child = dynamic.optimizers["signal"][key]
        pd.testing.assert_frame_equal(child.X, ordinary.X)
        if isinstance(child.y, pd.Series):
            pd.testing.assert_series_equal(child.y, ordinary.y)
        else:
            pd.testing.assert_frame_equal(child.y, ordinary.y)
        assert child.df.real_date.max() < pd.Timestamp(details["end"])
        assert child.df.real_date.min() < pd.Timestamp(details["start"])
        for table in dynamic._RESULT_TABLES:
            pd.testing.assert_frame_equal(
                getattr(child, table), getattr(ordinary, table)
            )
            frame = getattr(ordinary, table).copy()
            if table == "preds" and ordinary.n_targets == 1:
                frame["xcat"] = ordinary.xcats[-1] + "_signal"
            bday = pd.offsets.BDay()
            frame = frame.loc[
                (frame.real_date >= bday.rollback(pd.Timestamp(details["start"])))
                & (frame.real_date < bday.rollback(pd.Timestamp(details["end"])))
            ]
            expected_tables[table].append(frame)
    for table, frames in expected_tables.items():
        expected = pd.concat(frames, ignore_index=True)
        actual = getattr(dynamic, table)
        if table == "preds":
            assert_signals(actual, expected)
        else:
            pd.testing.assert_frame_equal(actual, expected, check_categorical=False)
    report = dynamic.get_regimes("signal")
    assert list(report.index) == ["summer", 17]
    assert report.loc["summer", "missing_targets"] == ("MISSING",)
    assert report.loc[17, "available_targets"] == ("Z",)
    assert list(report.first_prediction) == list(
        pd.to_datetime(["2018-06-29", "2018-09-28"])
    )
    if lag > 0:
        assert dynamic.preds.real_date.min() == pd.Timestamp("2018-06-29")
        assert dynamic.preds.loc[
            dynamic.preds.real_date == "2018-09-28", "xcat"
        ].tolist() == ["Z_signal"]
    assert not dynamic.preds.duplicated(["cid", "xcat", "real_date"]).any()
    assert regimes == original_regimes
    pd.testing.assert_frame_equal(df, original_df)


def test_plan_preserves_ids_target_order_and_separate_identical_regimes():
    df, _ = make_panel("M")
    regimes = make_regimes()
    regimes[17]["targets"] = regimes["summer"]["targets"] = ["Z", "Y"]
    regimes = {17: regimes[17], "summer": regimes["summer"]}
    with patch(
        f"{MODULE}.SignalOptimizer", side_effect=AssertionError("Unexpected learner")
    ):
        optimizer = make_dynamic(df, regimes)
        plan = optimizer.get_regimes()
    assert list(plan.columns) == ["start", "end", "targets", "features"]
    assert list(plan.features) == [("F1", "F2"), ("F1", "F2")]
    assert list(plan.index) == ["summer", 17]
    assert list(plan.targets) == [("Z", "Y"), ("Z", "Y")]
    assert plan.loc["summer", "start"] == pd.Timestamp("2018-06-30")
    calculate(optimizer, test_size=3)
    assert len(optimizer.optimizers["signal"]) == 2
    assert list(optimizer.get_regimes("signal").first_prediction) == list(
        pd.to_datetime(["2018-06-29", "2018-09-28"])
    )
    assert all(
        child.xcats[-2:] == ["Z", "Y"]
        for child in optimizer.optimizers["signal"].values()
    )


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"a": {"start": "2018-06-30", "targets": ["Y"]}},
        {
            "a": {
                "start": "bad",
                "end": "2018-09-30",
                "targets": ["Y"],
            }
        },
        {
            "a": {
                "start": "2018-09-30",
                "end": "2018-06-30",
                "targets": ["Y"],
            }
        },
        {
            "a": {
                "start": "2018-06-30",
                "end": "2018-09-30",
                "targets": ["F1"],
            }
        },
        {
            "a": {
                "start": "2018-06-30",
                "end": "2018-09-30",
                "targets": ["Y", "Y"],
            }
        },
        {
            "a": {
                "start": "2018-06-30",
                "end": "2018-09-30",
                "targets": "Y",
            }
        },
        {
            "a": {
                "start": "2018-06-30",
                "end": "2018-09-30",
                "targets": ["Y"],
                "end_return": "2018-09-29",
            }
        },
    ],
)
def test_invalid_regimes_fail_before_a_learner_is_created(bad):
    df, _ = make_panel("M")
    with patch(
        f"{MODULE}.SignalOptimizer", side_effect=AssertionError("Unexpected learner")
    ):
        with pytest.raises(ValidationError):
            DynamicSignalOptimizer(df, features=["F1", "F2"], regimes=bad)


def test_overlapping_regimes_are_rejected():
    df, _ = make_panel("M")
    regimes = make_regimes()
    regimes[17]["start"] = "2018-09-29"
    with pytest.raises(ValidationError, match="overlap"):
        make_dynamic(df, regimes)


@pytest.mark.parametrize("start_date", [None, "2018-01-31"])
def test_regime_start_date_cannot_be_overridden(start_date):
    df, _ = make_panel("M")
    with patch(f"{MODULE}._fit_vintage") as fit:
        with pytest.raises(TypeError, match="derived"):
            calculate(make_dynamic(df), start_date=start_date)
        fit.assert_not_called()


@pytest.mark.parametrize(
    "targets,minimum,reason",
    [
        ([], 5, "no_targets"),
        (["MISSING"], 5, "no_targets"),
        (["Y"], 100, "insufficient_history"),
    ],
)
def test_skipped_regimes_produce_empty_results_and_a_report(targets, minimum, reason):
    df, _ = make_panel("M")
    regimes = {"skip": dict(make_regimes()["summer"], targets=targets)}
    optimizer = make_dynamic(df, regimes)
    with patch(
        f"{MODULE}.SignalOptimizer", side_effect=AssertionError("Unexpected learner")
    ):
        calculate(optimizer, min_periods=minimum)
    assert optimizer.optimizers["signal"] == {}
    assert optimizer.get_optimized_signals("signal").empty
    report = optimizer.get_regimes("signal")
    assert report.loc["skip", "status"] == "skipped"
    assert report.loc["skip", "skip_reason"] == reason
    assert all(getattr(optimizer, table).empty for table in optimizer._RESULT_TABLES)


@pytest.mark.parametrize("start", ["2017-12-31", "2018-12-31"])
def test_regimes_without_a_prediction_period_are_skipped(start):
    df, _ = make_panel("M")
    regimes = {
        "skip": {
            "start": start,
            "end": "2019-03-31",
            "targets": ["Y"],
        }
    }
    with patch.object(
        SignalOptimizer,
        "calculate_predictions",
        side_effect=AssertionError("Unexpected fit"),
    ):
        optimizer = calculate(make_dynamic(df, regimes, end="2018-06-29"))
    assert (
        optimizer.get_regimes("signal").loc["skip", "skip_reason"]
        == "no_prediction_periods"
    )


def test_history_check_and_fit_use_the_same_months():
    df, _ = make_panel("M")
    regimes = {
        "spring": {
            "start": "2018-04-30",
            "end": "2018-06-01",
            "targets": ["Y"],
        }
    }
    optimizer = calculate(make_dynamic(df, regimes), min_periods=6)
    report = optimizer.get_regimes("signal")
    assert report.loc["spring", "history_months"] == 5
    assert report.loc["spring", "skip_reason"] == "insufficient_history"
    assert not optimizer.optimizers["signal"]

    calculate(optimizer, min_periods=5)
    child = optimizer.optimizers["signal"]["spring"]
    report = optimizer.get_regimes("signal")
    assert (
        child.df.real_date.dt.to_period("M").nunique()
        == report.at["spring", "history_months"]
    )
    assert child.df.real_date.max() == pd.Timestamp("2018-05-31")


def test_history_counts_union_months_including_nan_records():
    df, _ = make_panel("M")
    df = df.loc[
        ~((df.xcat == "Y") & (df.real_date >= "2018-04-01"))
        & ~((df.xcat == "Z") & (df.real_date < "2018-04-01"))
    ].copy()
    df.loc[df.xcat.isin(["Y", "Z"]), "value"] = np.nan
    regimes = {
        "split_history": {
            "start": "2018-04-30",
            "end": "2018-06-30",
            "targets": ["Y", "Z"],
        }
    }
    with patch.object(SignalOptimizer, "calculate_predictions") as fit:
        optimizer = calculate(make_dynamic(df, regimes, drop_nas="X"), min_periods=6)
    fit.assert_called_once()
    report = optimizer.get_regimes("signal")
    assert report.loc["split_history", "history_months"] == 6
    assert report.loc["split_history", "available_targets"] == ("Y", "Z")


def test_target_first_seen_on_the_shared_boundary_is_only_available_to_the_next_regime():
    df, _ = make_panel("M")
    boundary = "2018-09-28"
    regimes = make_regimes()
    regimes["summer"]["end"] = regimes[17]["start"] = boundary
    df = df.loc[~((df.xcat == "Z") & (df.real_date < boundary))]
    optimizer = calculate(make_dynamic(df, regimes))
    report = optimizer.get_regimes("signal")
    assert report.loc["summer", "available_targets"] == ("Y",)
    assert report.loc["summer", "missing_targets"] == ("Z", "MISSING")
    assert report.loc[17, "available_targets"] == ("Z",)


def test_data_on_or_after_the_regime_end_does_not_change_its_predictions():
    df, _ = make_panel("M")
    regimes = make_regimes()
    regimes["summer"]["end"] = regimes[17]["start"] = "2018-09-28"
    original = calculate(make_dynamic(df, regimes), test_size=3)
    changed = df.copy()
    changed.loc[changed.real_date >= "2018-09-28", "value"] *= 100
    future = calculate(make_dynamic(changed, regimes), test_size=3)
    assert_signals(
        original.optimizers["signal"]["summer"].preds,
        future.optimizers["signal"]["summer"].preds,
    )
    assert_signals(
        original.preds.loc[original.preds.real_date < "2018-09-28"],
        future.preds.loc[future.preds.real_date < "2018-09-28"],
    )


def test_global_input_bounds_apply_without_truncating_training_at_regime_start():
    df, _ = make_panel("M")
    optimizer = calculate(make_dynamic(df, start="2018-02-01", end="2018-10-31"))
    report = optimizer.get_regimes("signal")
    assert report.loc["summer", "history_months"] == 8
    assert report.loc[17, "history_months"] == 9
    for child in optimizer.optimizers["signal"].values():
        assert child.df.real_date.min() == pd.Timestamp("2018-02-01")
    assert optimizer.optimizers["signal"][17].df.real_date.max() == pd.Timestamp(
        "2018-10-31"
    )


def test_all_skipped_rerun_replaces_old_results_but_preserves_other_processes():
    df, _ = make_panel("M")
    optimizer = calculate(make_dynamic(df))
    calculate(optimizer, name="second")
    second = optimizer.get_optimized_signals("second")
    calculate(optimizer, min_periods=100)
    assert optimizer.get_optimized_signals("signal").empty
    assert optimizer.optimizers["signal"] == {}
    assert set(optimizer.get_regimes("signal").status) == {"skipped"}
    assert_signals(optimizer.get_optimized_signals("second"), second)


@pytest.mark.parametrize("show", [True, False])
def test_one_progress_bar_covers_fitted_and_skipped_regimes(show):
    df, _ = make_panel("M")
    regimes = make_regimes()
    regimes["skip"] = {
        "start": "2018-12-31",
        "end": "2019-03-31",
        "targets": [],
    }
    with patch(f"{MODULE}.tqdm") as progress, patch(
        "macrosynergy.learning.sequential.base_panel_learner.tqdm",
        side_effect=lambda iterable, **kwargs: iterable,
    ) as child_progress:
        calculate(make_dynamic(df, regimes), show_tqdm=show)
    progress.assert_called_once_with(total=3, desc="Vintages", disable=not show)
    assert progress.return_value.__enter__.return_value.update.call_count == 3
    assert child_progress.call_count == 2
    assert all(kwargs["disable"] for _, kwargs in child_progress.call_args_list)


def test_parallel_regimes_match_serial_with_cv_and_preserve_ids():
    if cpu_count() < 2:
        pytest.skip("Requires two cores")
    df, _ = make_panel("M")
    kwargs = dict(
        models={"ridge": Ridge()},
        hyperparameters={"ridge": {"alpha": [1, 2]}},
        scorers={"mse": make_scorer(mean_squared_error, greater_is_better=False)},
        inner_splitters={"cv": ExpandingKFoldPanelSplit(n_splits=2)},
        test_size=3,
    )
    serial = calculate(make_dynamic(df), **kwargs)
    parallel = calculate(make_dynamic(df), n_jobs_vintages=2, **kwargs)
    for table in serial._RESULT_TABLES:
        pd.testing.assert_frame_equal(getattr(serial, table), getattr(parallel, table))
    pd.testing.assert_frame_equal(
        serial.get_regimes("signal"), parallel.get_regimes("signal")
    )
    assert list(parallel.optimizers["signal"]) == ["summer", 17]
    for key, child in parallel.optimizers["signal"].items():
        pd.testing.assert_frame_equal(
            child.get_optimized_signals(),
            serial.optimizers["signal"][key].get_optimized_signals(),
        )


class RejectMultipleTargets(LinearRegression):
    def fit(self, X, y, **kwargs):
        if y.ndim == 2 and y.shape[1] > 1:
            raise ValueError("Multiple targets rejected for this test")
        return super().fit(X, y, **kwargs)


def test_parallel_failure_preserves_results_children_and_reports():
    if cpu_count() < 2:
        pytest.skip("Requires two cores")
    df, _ = make_panel("M")
    optimizer = calculate(make_dynamic(df))
    original = {
        table: getattr(optimizer, table).copy(deep=True)
        for table in optimizer._RESULT_TABLES
    }
    report = optimizer.get_regimes("signal")
    children = optimizer.optimizers["signal"]
    with pytest.raises(ValueError, match="Multiple targets rejected"):
        calculate(
            optimizer,
            models={"bad": RejectMultipleTargets()},
            n_jobs_vintages=2,
            skip_validation=True,
        )
    for table, frame in original.items():
        pd.testing.assert_frame_equal(getattr(optimizer, table), frame)
    pd.testing.assert_frame_equal(optimizer.get_regimes("signal"), report)
    assert optimizer.optimizers["signal"] is children


@pytest.mark.parametrize("n_jobs_vintages", [1, 2])
def test_portfolio_network_with_changing_target_counts(n_jobs_vintages):
    if cpu_count() < n_jobs_vintages:
        pytest.skip("Insufficient cores")
    torch = pytest.importorskip("torch")
    from macrosynergy.learning import MLPRegressor, NegMeanPortfolioReturn

    df, _ = make_panel("M")
    third = df.loc[df.xcat == "Y"].copy()
    third["xcat"] = "W"
    third["value"] = -third.value
    df = pd.concat([df, third], ignore_index=True)
    regimes = make_regimes()
    regimes[17]["targets"] = ["Y", "Z", "W"]
    network = MLPRegressor(
        n_latent=4,
        epochs=1,
        patience=None,
        batch_size=8,
        min_samples=3,
        signal_modifier=torch.nn.Softmax(dim=1),
        loss_func=NegMeanPortfolioReturn(),
        random_state=42,
    )
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        optimizer = calculate(
            DynamicSignalOptimizer(
                df,
                features=["F1", "F2"],
                cids=["A"],
                freq="M",
                drop_nas="X",
                regimes=regimes,
            ),
            models={"network": network},
            n_jobs_vintages=n_jobs_vintages,
            test_size=3,
            skip_validation=True,
            store_additional_data=["targets"],
        )
    finally:
        torch.set_num_threads(threads)
    weights = optimizer.get_optimized_signals("signal")
    assert np.isfinite(weights.value).all()
    np.testing.assert_allclose(weights.groupby("real_date").value.sum(), 1, atol=1e-6)
    assert set(weights.loc[weights.real_date >= "2018-09-28", "xcat"]) == {
        "Y_signal",
        "Z_signal",
        "W_signal",
    }
    assert not hasattr(network, "targets")


def test_collection_preserves_categories_and_child_results():
    from macrosynergy.learning.sequential.dynamic_signal_optimizer import _RegimeResult

    df, _ = make_panel("M")
    optimizer = calculate(make_dynamic(df))
    children = optimizer.optimizers["signal"]
    before = {
        key: {
            table: getattr(child, table).copy(deep=True)
            for table in optimizer._RESULT_TABLES
        }
        for key, child in children.items()
    }
    results = {
        key: _RegimeResult(
            targets=tuple(child.xcats[-child.n_targets :]), optimizer=child
        )
        for key, child in children.items()
    }
    collected = optimizer._collect_results(results, "signal")
    for table, frame in collected.items():
        stored = getattr(optimizer, table)
        assert list(frame.select_dtypes("category")) == list(
            stored.select_dtypes("category")
        )
        pd.testing.assert_frame_equal(frame, stored, check_categorical=False)
    for key, child in children.items():
        for table, frame in before[key].items():
            pd.testing.assert_frame_equal(getattr(child, table), frame)


def test_gaps_between_regimes_have_no_signals():
    df, _ = make_panel("M")
    regimes = make_regimes()
    regimes[17]["start"] = "2018-10-31"
    optimizer = calculate(make_dynamic(df, regimes))
    assert optimizer.preds.loc[
        optimizer.preds.real_date.between("2018-09-28", "2018-10-30")
    ].empty
    assert not optimizer.preds.loc[optimizer.preds.real_date >= "2018-10-31"].empty


@pytest.mark.parametrize(
    "boundary,last_input",
    [
        ("2018-09-28", "2018-09-27"),  # Friday
        ("2018-09-29", "2018-09-28"),  # Saturday
        ("2018-09-30", "2018-09-29"),  # Sunday
    ],
)
def test_weekend_rollback_applies_only_to_output_dates(boundary, last_input):
    df, _ = make_panel("M")
    friday = df.loc[df.real_date == "2018-09-28"]
    weekend = pd.date_range("2018-09-29", periods=2)
    weekend_rows = [friday.assign(real_date=day) for day in weekend]
    df = pd.concat([df, *weekend_rows], ignore_index=True)
    regimes = make_regimes()
    regimes["summer"].update(end=boundary, targets=["Y"])
    regimes[17]["start"] = boundary
    optimizer = calculate(make_dynamic(df, regimes))
    child = optimizer.optimizers["signal"]["summer"]
    assert child.end == last_input
    assert child.df.real_date.max() == pd.Timestamp(last_input)
    friday_signals = optimizer.preds.loc[optimizer.preds.real_date == "2018-09-28"]
    assert friday_signals.xcat.tolist() == ["Z_signal"]


@pytest.mark.parametrize("end", [None, "2099-12-31"])
def test_open_ended_regime_includes_the_marker_in_inputs_only(end):
    df, dates = make_panel("M")
    future_dates = pd.bdate_range(end="2100-01-04", periods=len(dates))
    df["real_date"] = df.real_date.map(dict(zip(dates, future_dates)))
    regimes = {0: {"start": "2099-08-31", "end": end, "targets": ["Y"]}}
    optimizer = calculate(make_dynamic(df, regimes))
    marker = pd.Timestamp("2099-12-31")
    assert optimizer.optimizers["signal"][0].df.real_date.max() == marker
    assert optimizer.preds.real_date.max() < marker
    for name in (None, "signal"):
        reported_end = optimizer.get_regimes(name).loc[0, "end"]
        if end is None:
            assert pd.isna(reported_end)
        else:
            assert reported_end == marker


def test_final_regime_with_no_end_respects_global_input_cutoff():
    df, _ = make_panel("M")
    regimes = make_regimes()
    regimes[17]["end"] = None
    regimes = dict(reversed(list(regimes.items())))
    optimizer = calculate(make_dynamic(df, regimes, end="2018-12-14"))
    assert optimizer.get_regimes().index.tolist() == ["summer", 17]
    assert optimizer.optimizers["signal"][17].df.real_date.max() == pd.Timestamp(
        "2018-12-14"
    )


def test_only_final_regime_can_have_no_end():
    df, _ = make_panel("M")
    regimes = make_regimes()
    regimes["summer"]["end"] = None
    with pytest.raises(ValueError, match="Only the final regime"):
        make_dynamic(df, regimes)


def test_report_is_a_copy_and_unrun_process_is_rejected():
    df, _ = make_panel("M")
    optimizer = make_dynamic(df)
    with pytest.raises(ValueError, match="No regime results"):
        optimizer.get_regimes("signal")
    calculate(optimizer)
    report = optimizer.get_regimes("signal")
    report.loc["summer", "status"] = "changed"
    assert optimizer.get_regimes("signal").loc["summer", "status"] == "fitted"


# Regime-specific features.


def make_late_feature_panel(start="2018-07-02"):
    """Add a third feature that only starts after the early regime's first fit date."""
    df, _ = make_panel("M")
    late = df.loc[df.xcat == "F2"].copy()
    late["xcat"] = "F3"
    late["value"] = np.random.RandomState(5).normal(size=len(late))
    return pd.concat([df, late.loc[late.real_date >= start]], ignore_index=True)


def make_late_feature_regimes(early_features=("F1", "F2")):
    early = {"start": "2018-06-30", "end": "2018-09-30", "targets": ["Y"]}
    if early_features is not None:
        early["features"] = list(early_features)
    return {
        "early": early,
        "late": {"start": "2019-03-31", "end": "2019-06-30", "targets": ["Y", "Z"]},
    }


def make_late_dynamic(df, regimes=None, **kwargs):
    options = dict(features=["F1", "F2", "F3"], cids=["A"], freq="M")
    options.update(kwargs)
    return DynamicSignalOptimizer(
        df,
        regimes=make_late_feature_regimes() if regimes is None else regimes,
        **options,
    )


def test_regimes_are_trained_on_their_own_features_and_match_native_runs():
    df = make_late_feature_panel()
    regimes = make_late_feature_regimes()
    optimizer = make_late_dynamic(df, regimes)
    assert optimizer.features == ["F1", "F2", "F3"]
    assert optimizer.regime_features == {
        "early": ["F1", "F2"],
        "late": ["F1", "F2", "F3"],
    }
    plan = optimizer.get_regimes()
    assert list(plan.columns) == ["start", "end", "targets", "features"]
    assert list(plan.features) == [("F1", "F2"), ("F1", "F2", "F3")]

    calculate(optimizer, test_size=3)
    children = optimizer.optimizers["signal"]
    assert children["early"].xcats == ["F1", "F2", "Y"]
    assert children["late"].xcats == ["F1", "F2", "F3", "Y", "Z"]
    for key, features in optimizer.regime_features.items():
        ordinary = manual_notebook_run(df, regimes[key], features=features)
        pd.testing.assert_frame_equal(children[key].X, ordinary.X)
        for table in optimizer._RESULT_TABLES:
            pd.testing.assert_frame_equal(
                getattr(children[key], table), getattr(ordinary, table)
            )
    assert list(optimizer.get_regimes("signal").features) == list(plan.features)


def test_a_regime_fits_on_features_that_exist_when_the_default_cannot():
    df = make_late_feature_panel()
    default = calculate(make_late_dynamic(df, make_late_feature_regimes(None)))
    report = default.get_regimes("signal")
    assert report.loc["early", "skip_reason"] == "no_prediction_periods"
    assert report.loc["late", "status"] == "fitted"

    own = calculate(make_late_dynamic(df))
    report = own.get_regimes("signal")
    assert list(report.status) == ["fitted", "fitted"]
    assert report.loc["early", "first_prediction"] == pd.Timestamp("2018-06-29")
    assert own.preds.real_date.min() == pd.Timestamp("2018-06-29")


def test_result_tables_have_one_column_per_feature_with_unused_features_filled():
    optimizer = calculate(make_late_dynamic(make_late_feature_panel()), test_size=3)
    columns = ["real_date", "name", "F1", "F2", "F3"]
    selected = optimizer.get_selected_features("signal")
    importances = optimizer.get_feature_importances("signal")
    for table in (selected, importances):
        assert list(table.columns) == columns
    assert set(selected[["F1", "F2", "F3"]].dtypes) == {np.dtype("int64")}
    assert set(importances[["F1", "F2", "F3"]].dtypes) == {np.dtype("float32")}

    early = pd.Timestamp("2018-09-30")
    assert (selected.loc[selected.real_date < early, "F3"] == 0).all()
    assert importances.loc[importances.real_date < early, "F3"].isna().all()
    assert importances.loc[importances.real_date < early, ["F1", "F2"]].notna().all(
        axis=None
    )
    assert (selected.loc[selected.real_date >= early, "F3"] == 1).all()
    assert importances.loc[importances.real_date >= early, "F3"].notna().all()
    assert not optimizer.get_feature_correlations().columns.empty


@pytest.mark.filterwarnings(
    "error:DataFrame is highly fragmented:pandas.errors.PerformanceWarning"
)
@pytest.mark.parametrize(
    "n_features, n_targets, n_unused", [(2, 1, 120), (120, 1, 0), (2, 120, 0)]
)
def test_wide_regimes_do_not_fragment_dataframes(n_features, n_targets, n_unused):
    active = [f"F{i}" for i in range(n_features)]
    unused = [f"U{i}" for i in range(n_unused)]
    features = active + unused
    targets = [f"Y{i}" for i in range(n_targets)]
    dates = pd.date_range("2018-01-01", periods=9, freq="BMS", name="real_date")
    wide = pd.DataFrame(
        np.random.RandomState(17).normal(size=(len(dates), len(features) + n_targets)),
        index=dates,
        columns=features + targets,
    )
    df = wide.reset_index().melt(id_vars="real_date", var_name="xcat")
    df["cid"] = "A"
    regimes = make_single_regime(targets)
    regimes[0]["features"] = active
    optimizer = calculate(
        DynamicSignalOptimizer(df, features=features, regimes=regimes), test_size=3
    )

    assert optimizer.get_optimized_signals("signal").xcat.nunique() == n_targets
    selected = optimizer.get_selected_features("signal")
    importances = optimizer.get_feature_importances("signal")
    assert not selected.empty and not importances.empty
    columns = ["real_date", "name", *features]
    assert list(selected.columns) == list(importances.columns) == columns
    assert (selected[active] == 1).all(axis=None)
    assert importances[active].notna().all(axis=None)
    assert (selected[unused] == 0).all(axis=None)
    assert importances[unused].isna().all(axis=None)


def test_empty_feature_list_skips_a_regime_without_a_learner():
    df = make_late_feature_panel()
    regimes = make_late_feature_regimes(early_features=())
    optimizer = make_late_dynamic(df, regimes)
    assert optimizer.regime_features["early"] == []
    calculate(optimizer, test_size=3)
    report = optimizer.get_regimes("signal")
    assert report.loc["early", "status"] == "skipped"
    assert report.loc["early", "skip_reason"] == "no_features"
    assert report.loc["early", "features"] == ()
    assert report.loc["late", "status"] == "fitted"
    assert list(optimizer.optimizers["signal"]) == ["late"]
    assert optimizer.preds.real_date.min() >= pd.Timestamp("2019-03-29")

    only_empty = {"early": regimes["early"]}
    with patch(
        f"{MODULE}.SignalOptimizer", side_effect=AssertionError("Unexpected learner")
    ):
        skipped = calculate(make_late_dynamic(df, only_empty))
    assert skipped.get_optimized_signals("signal").empty
    assert skipped.get_regimes("signal").loc["early", "skip_reason"] == "no_features"


def test_default_features_are_optional_when_every_regime_names_its_own():
    df = make_late_feature_panel()
    regimes = make_late_feature_regimes()
    regimes["late"]["features"] = ["F3", "F1"]
    optimizer = make_late_dynamic(df, regimes, features=None)
    assert optimizer.features == ["F1", "F2", "F3"]
    assert optimizer.regime_features["late"] == ["F3", "F1"]
    calculate(optimizer, test_size=3)
    assert optimizer.optimizers["signal"]["late"].xcats == ["F3", "F1", "Y", "Z"]
    selected = optimizer.get_selected_features("signal")
    assert list(selected.columns) == ["real_date", "name", "F1", "F2", "F3"]
    assert (selected.loc[selected.real_date >= "2019-03-29", "F2"] == 0).all()


def test_feature_union_lists_defaults_first_then_regimes_by_start_date():
    df = make_late_feature_panel()
    regimes = make_late_feature_regimes()
    regimes["early"]["features"] = ["F1", "F2"]
    regimes["late"]["features"] = ["F3", "F1"]
    regimes = dict(reversed(list(regimes.items())))
    optimizer = make_late_dynamic(df, regimes, features=["F2"])
    assert optimizer.features == ["F2", "F1", "F3"]
    assert list(optimizer.regime_features) == ["early", "late"]


@pytest.mark.parametrize(
    "default,early_features",
    [
        (None, None),  # No default for a regime that names nothing.
        ([], None),  # Nothing named anywhere.
        (["F1", "F1"], ["F1"]),
        (["F1"], ["F2", "F2"]),
        (["F1"], "F2"),
        (["F1"], [2]),
        (["F1"], ["Z"]),  # Z is a target of the other regime.
        (["Z"], ["F1"]),
    ],
)
def test_invalid_regime_features_are_rejected_before_fitting(default, early_features):
    df = make_late_feature_panel()
    regimes = make_late_feature_regimes(early_features=None)
    if early_features is not None:
        regimes["early"]["features"] = early_features
    with patch(
        f"{MODULE}.SignalOptimizer", side_effect=AssertionError("Unexpected learner")
    ):
        with pytest.raises(ValidationError):
            make_late_dynamic(df, regimes, features=default)


def test_features_named_by_a_regime_must_exist_in_the_data():
    df = make_late_feature_panel()
    regimes = make_late_feature_regimes(early_features=("F1", "F4"))
    with pytest.raises(ValueError, match="Unknown xcat values: \\['F4'\\]"):
        make_late_dynamic(df, regimes)


def test_a_regime_feature_without_rows_in_its_input_window_raises():
    # F3 first appears after the early regime ends, so its window holds no F3 rows.
    df = make_late_feature_panel(start="2018-11-01")
    optimizer = make_late_dynamic(df, make_late_feature_regimes(("F1", "F3")))
    with pytest.raises(ValueError, match="F3"):
        calculate(optimizer)
    assert optimizer.optimizers == {}


def test_parallel_regimes_with_their_own_features_match_serial():
    if cpu_count() < 2:
        pytest.skip("Requires two cores")
    df = make_late_feature_panel()
    serial = calculate(make_late_dynamic(df), test_size=3)
    parallel = calculate(make_late_dynamic(df), test_size=3, n_jobs_vintages=2)
    for table in serial._RESULT_TABLES:
        pd.testing.assert_frame_equal(getattr(serial, table), getattr(parallel, table))
    assert list(parallel.optimizers["signal"]) == ["early", "late"]
