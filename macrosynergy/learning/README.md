# `macrosynergy.learning`

## Description

The `macrosynergy.learning` subpackage contains functions and classes to assist the 
creation of machine learning solutions with macro quantamental data. 

Currently, the functionality is built around integrating the `macrosynergy` package and 
associated JPMaQS data with the popular `scikit-learn` library, which provides a simple
interface for fitting common statistical machine learning models, as well as feature
selection methods, cross-validation classes and performance metrics.

The panel format of our quantamental dataframes renders many of the common classes and 
functions in scikit-learn either impossible or difficult to use, either conceptually or
practically. We provide custom scikit-learn estimators, transformers, metrics, wrappers
and classes to build a bridge between tradable economics and machine learning.

## Changing portfolio targets

`DynamicSignalOptimizer` wraps one `SignalOptimizer` per explicit regime. Supply a
single JPMaQS dataframe containing every feature and all available target
histories, an optional default list of feature categories, and a mapping of regime
IDs to dates, target names and, optionally, their own features. The regime mapping
is required and must be nonempty. The wrapper
derives the candidate targets from that mapping and
handles per-regime input preparation, history checks, prediction starts and output
slicing. Pydantic validates the inputs; a dataclass carries each run's outcome.

For the Macro-aware S&P500 notebook, rotate stock returns to target categories once
outside the class, then combine them with the macro features. Keep all history from
`_ANALYSIS_START`. The optimizer regime dictionary has three keys, `start`, `end`
and `targets`. Remove `end_return` from older optimizer dictionaries. The example
builds the new dictionary from the notebook's `compressed_index_summary`.

```python
from macrosynergy.learning import DynamicSignalOptimizer

regimes = {
    regime_id: {
        "start": details["start"],
        "end": details["end"],
        "targets": [
            blueprint_stock_relative_return_category.replace("{cid}", stock)
            for stock in sorted(details["constituents"])
        ],
    }
    for regime_id, details in compressed_index_summary.items()
}

# df_inputs contains macro features and the rotated stock return categories
# under the same cross-section. Stock rotation and output renaming stay outside
# the wrapper, using the notebook's existing conventions.
optimizer = DynamicSignalOptimizer(
    df=df_inputs,
    features=features_xcats,
    cids=cidx,
    start=_ANALYSIS_START,
    freq=forecast_frequency,
    lag=1,
    xcat_aggs=["last", "sum"],
    drop_nas="X",
    regimes=regimes,
)
print(optimizer.get_regimes())  # Inspect the plan without fitting.

optimizer.calculate_predictions(
    name=strat_name,
    models={strat_name: make_ensemble()},
    multi_target_fill="zero",
    store_additional_data=["weights_"],
    min_cids=1,
    min_periods=MIN_TRAIN_PERIODS,
    test_size=REFIT_PERIODS,
    skip_validation=True,
    n_jobs_vintages=2,
)
weights = optimizer.get_optimized_signals(strat_name)
report = optimizer.get_regimes(strat_name)
print(report[["status", "missing_targets", "skip_reason"]])
```

Each regime preserves its ID and its supplied target order. Regimes are sorted by
start date, must not overlap, and remain separate even when their target lists are
identical. Gaps between regimes produce no signals. Each child receives that regime's
features followed by its available targets, with `n_targets` set to the
number of available targets. No separate candidate list or target count is needed.
This `regimes` mapping replaces the earlier date-to-list `target_schedule` interface.

### Regime-specific features

The default `features` list applies to every regime. A regime can name its own with
a `features` key, so a regime fitted before some features existed uses the features
that did, instead of waiting for the latest-starting feature to accumulate history:

```python
optimizer = DynamicSignalOptimizer(
    df,
    features=["F1", "F2", "F3"],  # Default, optional if every regime names its own.
    regimes={
        # Predates F3, so it is trained on F1 and F2 only.
        "Q1": {"start": "2018-12-31", "end": "2019-03-31", "targets": ["Y"],
               "features": ["F1", "F2"]},
        "Q2": {"start": "2019-03-31", "end": "2019-06-30", "targets": ["Y", "Z"],
               "features": ["F1", "F2", "F3"]},
        # Names no features, so it uses the default.
        "Q3": {"start": "2019-06-30", "end": "2019-09-30", "targets": ["Y", "Z"]},
    },
)
```

- `features` absent or `None` uses the default; a list uses exactly those categories, in
  that order; an empty list skips the regime with `skip_reason` `"no_features"`. With no
  default, every regime must name its own.
- A category cannot be a feature in one regime and a target in another. Features
  named anywhere, by the default or a regime, must exist in `df` and must not overlap the
  candidate targets.
- A feature a regime names must have rows inside that regime's input window, as for
  the default features. The child raises if one is missing and the error propagates, so
  choose each regime's features from what exists before it starts.
- `optimizer.features` lists every named feature (default first, then each regime's own in
  start-date order) and `optimizer.regime_features` the list each regime is trained on.
  `get_regimes()` has a `features` column with the latter.
- Result tables keep one column per feature in `optimizer.features`. A feature a regime
  does not use is `0` in `get_selected_features()` and `NaN` in
  `get_feature_importances()`.

### Regime dates

If the final regime has no known end, supply `"end": None`. The optimizer
orders regimes by start date, so the final regime can appear anywhere in the
dictionary. Internally, `None` uses the same boundary as the notebook's explicit
`2099-12-31`. Both forms admit inputs through that date and retain outputs
strictly before it. `get_regimes()` reports a supplied `None` as `NaT`.

1. Select features and returns strictly **before** the regime's calendar `end`
   for a closed regime (`real_date < end`). Inputs can precede the regime's
   `start`. The constructor's global `start`
   and `end` impose additional inclusive bounds on every regime's inputs.
2. Select targets with at least one row in those inputs and count distinct calendar
   months across their return records, including rows with missing values. Skip the
   regime if fewer than `min_periods` months are represented. For a June 1 regime
   end, May 31 is the last eligible date for both the history check and the fit.
3. Construct a native `SignalOptimizer` from those inputs. Find its latest processed
   learning date on or before the regime's `start` and pass it as `start_date`.
   Skip if that date or a subsequent learning date is missing. Other child errors
   propagate.
4. Retain signals and diagnostics from the adjusted `start` **inclusive** to the
   adjusted `end` **exclusive**. For these output dates only, Saturday and Sunday
   roll back to the preceding Friday. Monday through Friday use the date supplied,
   including exchange holidays.

For example, suppose one regime ends and the next starts on Sunday, June 30,
2019. Friday, June 28 is eligible input for the outgoing model. A signal dated
that Friday belongs to the incoming regime. If the shared boundary falls on a
weekday, that day's input is excluded from the outgoing model and that day's
signal belongs to the incoming regime.

The two date rules live together on `_RegimeConfig` in `dynamic_signal_optimizer.py`.
`last_input_date()` supplies the cutoff to `_fit_vintage()`. `output_mask()` selects
the rows that `_collect_results()` retains for each regime.

`freq` controls the analysis frequency. `test_size` controls the retraining
interval in those periods. The wrapper derives `start_date` for each child.

Use `n_jobs_vintages` for parallel regimes: a positive integer up to
`joblib.cpu_count()`, or `-1` for all available cores. The default is 1. Child
`n_jobs_outer` and `n_jobs_inner` are fixed at 1; process workers limit native thread
pools to one thread. One progress bar covers every supplied regime, including skips,
and advances as results are collected in schedule order. Use `show_tqdm=False` to
hide it.

`get_regimes()` returns the original plan. `get_regimes(process_name)` adds available
and missing targets, history-month counts, first prediction boundaries, status and
skip reason. Empty target lists, entirely unavailable target sets and empty feature
lists are skipped.
If all regimes are skipped, the process stores empty outputs and a complete report.
A successful rerun replaces that process's outputs, children and report; a failed
run preserves previously published results.

Combined signals retain `<target>_<process>` names when there are multiple candidate
targets, including regimes with only one available target. Diagnostic getters return
records dated within each retained output interval. Child optimizers are available
by ID for full diagnostics, input data and plots:

```python
fitted_regime_id = next(iter(optimizer.optimizers[strat_name]))
child = optimizer.optimizers[strat_name][fitted_regime_id]
child.models_heatmap(strat_name)
```

Skipped regimes have no child entry. Retaining fitted children keeps their training
data and full outputs in memory. The wrapper uses composition and exposes no
inherited `run`, `X`, `y` or plotting methods.

For ordinary fixed-target fits, use `SignalOptimizer` directly. This wrapper
always derives targets from `regimes`; omitting it, passing None or supplying an
empty mapping raises an error. Cross-sections stay fixed across regimes.

A self-contained example with seeded synthetic data is available at the bottom of
`dynamic_signal_optimizer.py` under `if __name__ == "__main__":`.
