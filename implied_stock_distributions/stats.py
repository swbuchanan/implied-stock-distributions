"""Inference for forecast comparisons, and calibration diagnostics.

The sample here is far less informative than its row count suggests. Every
expiration is forecast on roughly twenty-one consecutive trading days, and
the thirty-, sixty- and ninety-day chains observed on one date all resolve
against SPX levels weeks apart but from overlapping information. Treating
several thousand chains as independent would make any difference in mean
score look decisive. Two corrections are provided:

* a Diebold-Mariano test on the score differential with a Newey-West
  variance, which is the standard treatment for overlapping forecasts; and
* a block bootstrap that resamples whole expirations, which makes no
  assumption about the correlation structure inside a block.

Two counting traps live in this module, and both changed a headline number.

**The HAC lag is in rows, not days.** The score table has one row per
``(observation date, horizon)``, so with three horizons a lag of sixty-three
*rows* is twenty-one trading days, not sixty-three. The ninety-day arm needs
189 rows. Use ``pooled_hac_lag`` rather than passing a horizon lag straight
through; ``diebold_mariano`` reports the units it was given so the mistake
cannot hide.

**"One observation per expiration and horizon" is still three observations
per outcome.** All three horizons of one expiration are scored against the
same SET print, so their PITs are strongly dependent and a KS or chi-square
p-value computed across them is anti-conservative by roughly ``sqrt(3)``.
Distinct expirations count outcomes, without establishing independence.

Even consecutive thirty-day windows can overlap in a four-week month.
``non_overlapping_panel`` compares each quote with the previous retained
settlement. Regimes and estimation choices can still link the forecasts.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    BOOTSTRAP_RANDOM_STATE,
    BOOTSTRAP_REPLICATES,
    DM_LAG_BY_HORIZON,
    TARGET_DTE_TOLERANCE_DAYS,
)

# Average calendar days between consecutive standard monthly expirations.
DAYS_PER_MONTH = 365.25 / 12

__all__ = [
    "newey_west_variance",
    "diebold_mariano",
    "rows_per_observation_date",
    "pooled_hac_lag",
    "block_bootstrap_mean",
    "nearest_to_target",
    "one_per_expiration",
    "months_spanned",
    "non_overlapping_panel",
    "interval_summary",
    "effective_sample_size",
    "pit_calibration",
    "skill_score",
]


def newey_west_variance(values, lag: int) -> float:
    """Long-run variance of the mean of a serially correlated series.

    Bartlett kernel, following Newey and West (1987). ``lag`` counts
    *observations in the series supplied*, not calendar or trading days.
    For a series with one row per day and an h-day forecast horizon that is
    roughly h; for a series pooling three horizons per day it is three
    times that. See ``pooled_hac_lag``.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    n = values.size
    if n < 2:
        return float("nan")

    lag = int(max(0, min(lag, n - 1)))
    centred = values - values.mean()

    variance = float(centred @ centred) / n

    for k in range(1, lag + 1):
        weight = 1.0 - k / (lag + 1.0)
        covariance = float(centred[k:] @ centred[:-k]) / n
        variance += 2.0 * weight * covariance

    return variance


def rows_per_observation_date(
    frame: pd.DataFrame, date_column: str = "data_date"
) -> float:
    """Average number of rows the score table carries per observation date.

    This is the factor converting a horizon lag in trading days into a lag
    in rows of the pooled series.
    """
    n_dates = int(frame[date_column].nunique())
    if n_dates == 0:
        raise ValueError("No observation dates found.")
    return len(frame) / n_dates


def pooled_hac_lag(
    frame: pd.DataFrame,
    lag_by_horizon: dict | None = None,
    date_column: str = "data_date",
    horizon_column: str = "target_dte_days",
) -> int:
    """Newey-West lag, in rows, for a score table pooled across horizons.

    The longest overlap in the pooled series is the longest horizon's, and
    each trading day contributes as many rows as there are horizons, so the
    lag in rows is the longest horizon lag times the rows per date.

    Passing ``max(DM_LAG_BY_HORIZON.values())`` directly -- as the
    conclusion cell did -- sets the window to about a third of what it
    should be, which understates the standard error on the headline
    comparison.
    """
    lag_by_horizon = lag_by_horizon or DM_LAG_BY_HORIZON

    horizons = frame[horizon_column].dropna().unique()
    horizon_lags = [
        lag_by_horizon[int(h)] for h in horizons if int(h) in lag_by_horizon
    ]
    if not horizon_lags:
        raise ValueError("No horizon in the frame appears in lag_by_horizon.")

    per_date = rows_per_observation_date(frame, date_column)
    return int(np.ceil(max(horizon_lags) * per_date))


def diebold_mariano(
    loss_a,
    loss_b,
    lag: int,
    names=("a", "b"),
    lag_units: str = "rows",
) -> dict:
    """Test whether two forecasts have equal expected loss.

    Positive ``mean_difference`` means ``loss_a`` exceeds ``loss_b``, so
    forecast ``b`` is the better one. The test statistic is the mean of the
    loss differential over its Newey-West standard error, compared against
    a normal.

    ``lag`` is in rows of the series passed in. ``lag_units`` is carried
    into the result purely so that a caller who meant days and passed days
    can see it in the output table.
    """
    loss_a = np.asarray(loss_a, dtype=float)
    loss_b = np.asarray(loss_b, dtype=float)

    if loss_a.shape != loss_b.shape:
        raise ValueError("Loss series must be aligned and the same length.")

    differential = loss_a - loss_b
    differential = differential[np.isfinite(differential)]

    n = differential.size
    if n < 3:
        raise ValueError("Too few paired observations for a test.")

    if lag >= n:
        warnings.warn(
            f"Newey-West lag {lag} is not smaller than the sample size {n}; "
            "the long-run variance is not identified.",
            stacklevel=2,
        )
    elif lag > n // 4:
        warnings.warn(
            f"Newey-West lag {lag} exceeds a quarter of the sample size {n}; "
            "the variance estimate will be noisy.",
            stacklevel=2,
        )

    mean_difference = float(differential.mean())
    variance = newey_west_variance(differential, lag)

    standard_error = float(np.sqrt(max(variance, 0.0) / n))
    statistic = mean_difference / standard_error if standard_error > 0 else np.nan
    p_value = (
        2.0 * (1.0 - stats.norm.cdf(abs(statistic)))
        if np.isfinite(statistic) else np.nan
    )

    naive_error = float(differential.std(ddof=1) / np.sqrt(n))

    return {
        "names": names,
        "n_observations": int(n),
        "mean_difference": mean_difference,
        "newey_west_standard_error": standard_error,
        "iid_standard_error": naive_error,
        "variance_inflation": (
            standard_error / naive_error if naive_error > 0 else np.nan
        ),
        "statistic": float(statistic),
        "p_value": float(p_value),
        "lag": int(lag),
        "lag_units": lag_units,
        "better": names[1] if mean_difference > 0 else names[0],
    }


def block_bootstrap_mean(
    values,
    blocks,
    replicates: int = BOOTSTRAP_REPLICATES,
    confidence: float = 0.95,
    random_state: int = BOOTSTRAP_RANDOM_STATE,
) -> dict:
    """Bootstrap the mean of ``values`` by resampling whole blocks.

    ``blocks`` labels the group each observation belongs to -- expiration
    month, here -- and blocks are drawn with replacement, so any correlation
    within a block is preserved rather than modelled. This makes no
    assumption about the ordering of rows inside a block, which is the right
    property for a panel that overlaps in two directions at once.
    """
    frame = pd.DataFrame({"value": np.asarray(values, dtype=float),
                          "block": np.asarray(blocks)})
    frame = frame.loc[np.isfinite(frame["value"])]

    grouped = [group["value"].to_numpy() for _, group in frame.groupby("block")]
    n_blocks = len(grouped)

    if n_blocks < 2:
        raise ValueError("At least two blocks are required.")

    generator = np.random.default_rng(random_state)
    means = np.empty(replicates)

    for replicate in range(replicates):
        picks = generator.integers(0, n_blocks, size=n_blocks)
        means[replicate] = np.concatenate([grouped[i] for i in picks]).mean()

    alpha = 1.0 - confidence
    lower, upper = np.quantile(means, [alpha / 2, 1.0 - alpha / 2])

    return {
        "mean": float(frame["value"].mean()),
        "standard_error": float(means.std(ddof=1)),
        "lower": float(lower),
        "upper": float(upper),
        "confidence": confidence,
        "n_blocks": int(n_blocks),
        "n_observations": int(len(frame)),
    }


# --------------------------------------------------------------------------
# Reducing the overlapping panel to something that can be tested
# --------------------------------------------------------------------------

def _intervals(frame, expiration_column, actual_column):
    """Use settlement dates, with expiration as a proxy for date-only fixtures."""
    frame = frame.copy()
    end = "settlement_date" if "settlement_date" in frame else expiration_column
    start = pd.to_datetime(frame["data_date"])
    stop = pd.to_datetime(frame[end])
    if start.isna().any() or stop.isna().any():
        raise ValueError("Missing forecast start or settlement")
    frame[actual_column] = (stop.dt.normalize() - start.dt.normalize()).dt.days
    return frame, start, stop


def nearest_to_target(
    frame: pd.DataFrame,
    group_columns=("expiration_date", "target_dte_days"),
    horizon_column: str = "target_dte_days",
    actual_column: str = "actual_dte",
) -> pd.DataFrame:
    """Keep a whole row per group. Earlier starts win equal-distance ties."""
    frame, start, _ = _intervals(frame, group_columns[0], actual_column)
    distance = (frame[actual_column] - frame[horizon_column]).abs()
    return (
        frame.assign(_distance=distance, _start=start)
        .sort_values(["_distance", "_start"], kind="stable")
        .drop_duplicates(list(group_columns))
        .drop(columns=["_distance", "_start"])
        .sort_values(list(group_columns), ignore_index=True)
    )


def one_per_expiration(
    frame: pd.DataFrame,
    horizon: int,
    horizon_column: str = "target_dte_days",
    expiration_column: str = "expiration_date",
    actual_column: str = "actual_dte",
) -> pd.DataFrame:
    """Nearest observation for one horizon. Its windows may still overlap."""
    frame = frame.loc[frame[horizon_column].eq(horizon)]
    if frame.empty:
        raise ValueError(f"No observations at the {horizon}-day horizon.")
    return nearest_to_target(
        frame, (expiration_column,), horizon_column, actual_column
    )


def months_spanned(horizon: int) -> int:
    """Desired cadence in months. Actual window lengths vary."""
    return max(1, round(int(horizon) / DAYS_PER_MONTH))


def non_overlapping_panel(
    frame: pd.DataFrame,
    horizon: int,
    horizon_column: str = "target_dte_days",
    expiration_column: str = "expiration_date",
    actual_column: str = "actual_dte",
    tolerance: int = TARGET_DTE_TOLERANCE_DAYS,
) -> pd.DataFrame:
    """Select the nearest eligible quote after the previous retained SET.

    Compare timestamps directly. With daily inputs the quote is at the close
    and SET at the open, so a same-day quote is eligible. DTE is in calendar
    days, separate from the pricing clock. Never fill missing forecasts from
    a different row. Selection among successful quotes is retrospective.
    """
    candidates = frame.loc[frame[horizon_column].eq(horizon)]
    if candidates.empty:
        raise ValueError(f"No observations at the {horizon}-day horizon.")
    rows, starts, stops = _intervals(candidates, expiration_column, actual_column)
    distance = (rows[actual_column] - horizon).abs()
    # Sort once, then the first eligible position per month wins.
    ordered = rows.assign(_stop=stops, _distance=distance, _start=starts).sort_values(
        ["_stop", "_distance", "_start", expiration_column], kind="stable"
    )
    step = months_spanned(horizon)
    previous = None
    next_month = 0
    keep = []
    for i, (end, gap, start) in enumerate(
        ordered[["_stop", "_distance", "_start"]].itertuples(index=False, name=None)
    ):
        month = end.year * 12 + end.month
        if month < next_month or gap > tolerance or start >= end:
            continue
        if previous is not None and start < previous:
            continue
        keep.append(i)
        previous = end
        next_month = month + step

    return (
        ordered.iloc[keep]
        .drop(columns=["_stop", "_distance", "_start"])
        .reset_index(drop=True)
    )


def interval_summary(frame, horizon):
    """Audit the previous month-only cadence against actual selected windows."""
    # The old notebook selected by expiration label (sometimes Saturday).
    # Measure both sets of intervals against the actual settlement.
    legacy = frame.copy()
    if "settlement_date" in legacy:
        legacy = legacy.rename(columns={"settlement_date": "_actual_end"})
    nearest = one_per_expiration(legacy, horizon)
    nearest = nearest.rename(columns={"_actual_end": "settlement_date"})
    nearest, _, _ = _intervals(nearest, "expiration_date", "actual_dte")
    before = []
    next_month = 0
    for i, label in enumerate(nearest["expiration_date"]):
        month = label.year * 12 + label.month
        if month >= next_month:
            before.append(i)
            next_month = month + months_spanned(horizon)

    def summarize(panel):
        ends = panel.get("settlement_date", panel["expiration_date"])
        return {
            "n": len(panel),
            "overlaps": int((panel["data_date"] < ends.shift()).sum()),
            "mean_dte": panel["actual_dte"].mean(),
        }

    return {
        "before": summarize(nearest.iloc[before]),
        "after": summarize(non_overlapping_panel(frame, horizon)),
    }


def effective_sample_size(
    frame: pd.DataFrame,
    expiration_column: str = "expiration_date",
) -> dict:
    """Row count against the count of distinct outcomes behind it.

    Distinct labels alone cannot establish an effective independent sample size.
    """
    return {
        "rows": int(len(frame)),
        "distinct_expirations": int(frame[expiration_column].nunique()),
        "rows_per_expiration": (
            len(frame) / frame[expiration_column].nunique()
            if frame[expiration_column].nunique() else float("nan")
        ),
    }


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def pit_calibration(
    pit_values,
    confidence: float = 0.95,
    parameters_estimated: int = 0,
) -> dict:
    """Compare PIT location, squared distance from 1/2 and left-tail share.

    Uniform benchmarks are 1/2, 1 and 10%. The second statistic is
    12 E[(U - 1/2)^2], including both dispersion and squared location error.
    None identifies an economic premium. The first two tests use approximate
    t references and can over-reject in small samples. The tail test and
    Clopper-Pearson interval use a binomial model. All assume independent
    trials, which disjoint forecast windows alone cannot guarantee.

    If the forecast was tuned on these same observations -- as the
    CRRA-tilted density is, since gamma minimises the score on them -- the
    null distributions do not apply. Set ``parameters_estimated`` to the
    number fitted in-sample; the p-values are then returned as ``nan`` and
    the intervals are omitted, because a number that cannot be interpreted
    is worse than no number. The point estimates remain informative.
    """
    values = np.asarray(pit_values, dtype=float)
    values = values[np.isfinite(values)]

    n = int(values.size)
    if n < 2:
        raise ValueError("Too few PIT values.")

    def two_sided(difference, standard_error):
        # Identical PITs carry no estimate of spread to test against.
        if not standard_error > 0:
            return float("nan")
        t_statistic = difference / standard_error
        return float(2.0 * stats.t.sf(abs(t_statistic), df=n - 1))

    mean = float(values.mean())
    mean_se = float(values.std(ddof=1) / np.sqrt(n))
    mean_p = two_sided(mean - 0.5, mean_se)

    squared_deviation = 12.0 * (values - 0.5) ** 2
    squared_distance_ratio = float(squared_deviation.mean())
    squared_distance_ratio_se = float(squared_deviation.std(ddof=1) / np.sqrt(n))
    distance_p = two_sided(squared_distance_ratio - 1.0, squared_distance_ratio_se)

    # Clopper-Pearson: the exact interval, in its closed beta-quantile form.
    in_lowest_decile = int(np.sum(values < 0.1))
    alpha = 1.0 - confidence
    tail_lower = (
        float(stats.beta.ppf(alpha / 2, in_lowest_decile, n - in_lowest_decile + 1))
        if in_lowest_decile > 0 else 0.0
    )
    tail_upper = (
        float(stats.beta.ppf(1 - alpha / 2, in_lowest_decile + 1, n - in_lowest_decile))
        if in_lowest_decile < n else 1.0
    )
    tail_p = float(stats.binomtest(in_lowest_decile, n, 0.1).pvalue)

    in_sample = int(parameters_estimated) > 0
    if in_sample:
        mean_p = distance_p = tail_p = float("nan")
        tail_lower = tail_upper = float("nan")

    return {
        "n_observations": n,
        "mean": mean,
        "mean_standard_error": mean_se,
        "mean_p_value": mean_p,
        "squared_distance_ratio": squared_distance_ratio,
        "squared_distance_ratio_standard_error": squared_distance_ratio_se,
        "squared_distance_ratio_p_value": distance_p,
        "share_below_10pct": in_lowest_decile / n,
        "share_below_10pct_lower": tail_lower,
        "share_below_10pct_upper": tail_upper,
        "share_below_10pct_p_value": tail_p,
        "confidence": confidence,
        "parameters_estimated": int(parameters_estimated),
        "p_values_reported": not in_sample,
    }


def skill_score(score, reference_score) -> float:
    """Fractional improvement over a reference forecast.

    ``1 - score / reference`` : zero means no better than the reference,
    one would mean a perfect forecast, and negative means worse.
    """
    score = float(np.mean(score))
    reference_score = float(np.mean(reference_score))

    if reference_score <= 0:
        return float("nan")

    return 1.0 - score / reference_score
