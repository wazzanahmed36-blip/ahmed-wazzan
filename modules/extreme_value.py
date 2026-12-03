from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

MINIMUM_ANNUAL_MAXIMA = 8
STANDARD_RETURN_PERIODS = (10, 25, 50, 100)


def annual_maxima(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar-year maxima and estimate usable observation coverage."""
    if cleaned.empty:
        raise ValueError("There are no measurements to analyze.")
    frame = cleaned[["timestamp", "water_level_m"]].dropna().copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "water_level_m"])
    frame = frame.sort_values("timestamp")
    if frame.empty:
        raise ValueError("There are no timestamped measurements to analyze.")

    frame["year"] = pd.to_datetime(frame["timestamp"]).dt.year
    maxima = (
        frame.groupby("year", as_index=False)
        .agg(
            water_level_m=("water_level_m", "max"),
            analysis_observations=("timestamp", "size"),
            first_timestamp=("timestamp", "min"),
            last_timestamp=("timestamp", "max"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )
    if maxima["water_level_m"].nunique() < 3:
        raise ValueError("At least three distinct annual-maximum levels are required.")

    unique_timestamps = frame["timestamp"].drop_duplicates().sort_values()
    intervals = unique_timestamps.diff().dropna()
    intervals = intervals.loc[intervals > pd.Timedelta(0)]
    typical_interval = intervals.median() if not intervals.empty else pd.NaT
    # Coverage estimates are intended for regular hourly or daily observations.
    if pd.notna(typical_interval) and typical_interval <= pd.Timedelta(days=1):
        coverage_rows = []
        for row in maxima.itertuples(index=False):
            year_start = pd.Timestamp(year=int(row.year), month=1, day=1)
            next_year_start = pd.Timestamp(year=int(row.year) + 1, month=1, day=1)
            expected_count = int(
                round((next_year_start - year_start) / typical_interval)
            )
            expected_last = year_start + (expected_count - 1) * typical_interval
            first_gap = row.first_timestamp - year_start
            last_gap = expected_last - row.last_timestamp
            coverage_pct = (
                100.0 * int(row.analysis_observations) / expected_count
                if expected_count > 0
                else float("nan")
            )
            boundary_incomplete = (
                first_gap > typical_interval * 1.5
                or last_gap > typical_interval * 1.5
            )
            coverage_rows.append(
                {
                    "expected_observations": expected_count,
                    "coverage_pct": coverage_pct,
                    "partial_year": bool(
                        boundary_incomplete or coverage_pct < 95.0
                    ),
                }
            )
        coverage = pd.DataFrame(coverage_rows)
        maxima = pd.concat([maxima, coverage], axis=1)
    else:
        maxima["expected_observations"] = pd.NA
        maxima["coverage_pct"] = np.nan
        maxima["partial_year"] = False
    return maxima


def descriptive_statistics(water_levels: pd.Series) -> dict[str, float | int]:
    values = pd.to_numeric(water_levels, errors="coerce").dropna()
    if values.empty:
        raise ValueError("No numeric measurements are available for statistics.")
    return {
        "count": int(values.count()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
    }


def fit_extreme_value_models(annual_maximum_values: np.ndarray) -> dict[str, dict]:
    """Fit Gumbel and GEV models to annual maxima with maximum likelihood."""
    values = np.asarray(annual_maximum_values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < MINIMUM_ANNUAL_MAXIMA:
        raise ValueError(
            f"At least {MINIMUM_ANNUAL_MAXIMA} annual maxima are required; "
            f"only {len(values)} are available."
        )
    if np.ptp(values) <= 0:
        raise ValueError("Annual maxima must vary to fit an extreme-value model.")

    results: dict[str, dict] = {}
    distributions = {
        "Gumbel": (stats.gumbel_r, "loc_scale"),
        "GEV": (stats.genextreme, "shape_loc_scale"),
    }
    for name, (distribution, parameterization) in distributions.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parameters = distribution.fit(values)
            scale = float(parameters[-1])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("The fitted scale parameter is invalid.")
            log_likelihood = float(np.sum(distribution.logpdf(values, *parameters)))
            parameter_count = len(parameters)
            aic = (
                float(2 * parameter_count - 2 * log_likelihood)
                if np.isfinite(log_likelihood)
                else float("inf")
            )
            bic = (
                float(parameter_count * np.log(len(values)) - 2 * log_likelihood)
                if np.isfinite(log_likelihood)
                else float("inf")
            )
            ordered_values = np.sort(values)
            plotting_positions = (
                np.arange(1, len(ordered_values) + 1) - 0.44
            ) / (len(ordered_values) + 0.12)
            fitted_quantiles = distribution.ppf(plotting_positions, *parameters)
            rmse = float(
                np.sqrt(np.mean(np.square(ordered_values - fitted_quantiles)))
            )
            results[name] = {
                "distribution": distribution,
                "parameters": tuple(float(value) for value in parameters),
                "parameterization": parameterization,
                "log_likelihood": log_likelihood,
                "parameter_count": parameter_count,
                "aic": aic,
                "bic": bic,
                "rmse": rmse,
            }
        except Exception as exc:
            raise ValueError(f"The {name} distribution could not be fitted: {exc}") from exc
    return results


def select_best_model(fitted_models: dict[str, dict]) -> str:
    """Select the finite model with the lowest AIC."""
    scores = {
        name: float(model.get("aic", float("inf")))
        for name, model in fitted_models.items()
    }
    finite_scores = {name: score for name, score in scores.items() if np.isfinite(score)}
    if not finite_scores:
        raise ValueError("No fitted extreme-value model has a finite AIC score.")
    return min(finite_scores, key=finite_scores.get)


def _return_level(model: dict, return_period: float) -> float:
    if return_period <= 1:
        raise ValueError("Return periods must be greater than one year.")
    exceedance_probability = 1.0 / float(return_period)
    value = model["distribution"].ppf(
        1.0 - exceedance_probability, *model["parameters"]
    )
    if not np.isfinite(value):
        raise ValueError(
            "The fitted distribution returned a non-finite level for this period."
        )
    return float(value)


def return_level_table(
    fitted_models: dict[str, dict], return_periods: tuple[int, ...] | list[int]
) -> pd.DataFrame:
    rows = []
    for return_period in return_periods:
        rows.append(
            {
                "return_period_years": int(return_period),
                "Gumbel_m": _return_level(fitted_models["Gumbel"], return_period),
                "GEV_m": _return_level(fitted_models["GEV"], return_period),
            }
        )
    return pd.DataFrame(rows)


def return_level_for_model(model: dict, return_period: int | float) -> float:
    return _return_level(model, float(return_period))


def upper_endpoint_for_model(model: dict) -> float:
    """Return the fitted distribution's finite upper support, or infinity."""
    _, upper = model["distribution"].support(*model["parameters"])
    return float(upper)
