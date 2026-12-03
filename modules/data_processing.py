from __future__ import annotations

import io
import re
from typing import Any

import numpy as np
import pandas as pd

UNIT_TO_METERS = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "ft": 0.3048,
}

MISSING_SENTINELS = {
    "",
    "-999",
    "-9999",
    "-99999",
    "99999",
    "999999",
    "nan",
    "null",
    "none",
    "n/a",
    "na",
}

DATE_NAME_HINTS = ("date", "time", "datetime", "timestamp", "epoch")
LEVEL_NAME_HINTS = ("water", "level", "height", "surge", "elevation", "sea")
QUALITY_NAME_HINTS = ("quality_flag", "qualityflag", "qc_flag", "quality", "flag")
QUALITY_FLAGS = {"G", "S", "M", "O"}


def read_csv_bytes(csv_bytes: bytes) -> pd.DataFrame:
    """Read comma-, semicolon-, or tab-delimited CSV data."""
    if not csv_bytes:
        raise ValueError("The uploaded file is empty.")
    try:
        frame = pd.read_csv(io.BytesIO(csv_bytes), sep=None, engine="python")
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError("The file is not a readable CSV.") from exc
    if frame.empty:
        raise ValueError("The CSV has no data rows.")
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def _normalized_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _numeric_column(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip()
    values = values.mask(values.str.lower().isin(MISSING_SENTINELS))
    return pd.to_numeric(values, errors="coerce")


def _datetime_column(series: pd.Series) -> pd.Series:
    """Normalize offset-aware input to UTC while retaining naive clock values."""
    return pd.to_datetime(series, errors="coerce", utc=True, format="mixed").dt.tz_convert(
        None
    )


def infer_columns(frame: pd.DataFrame) -> tuple[str | None, str | None]:
    """Guess timestamp and water-level columns using names and parse coverage."""
    date_scores: list[tuple[float, str]] = []
    level_scores: list[tuple[float, str]] = []
    for column in frame.columns:
        name = _normalized_name(column)
        date_values = _datetime_column(frame[column])
        date_coverage = float(date_values.notna().mean())
        name_date_bonus = 0.35 if any(hint in name for hint in DATE_NAME_HINTS) else 0.0
        if date_coverage >= 0.5:
            date_scores.append((date_coverage + name_date_bonus, str(column)))

        numeric_values = _numeric_column(frame[column])
        numeric_coverage = float(numeric_values.notna().mean())
        name_level_bonus = 0.25 if any(hint in name for hint in LEVEL_NAME_HINTS) else 0.0
        if numeric_coverage >= 0.5:
            level_scores.append((numeric_coverage + name_level_bonus, str(column)))

    date_column = max(date_scores, default=(0.0, None))[1]
    level_scores = [item for item in level_scores if item[1] != date_column]
    level_column = max(level_scores, default=(0.0, None))[1]
    return date_column, level_column


def infer_quality_flag_column(frame: pd.DataFrame) -> str | None:
    """Find a likely quality-flag column by name and recognized values."""
    for column in frame.columns:
        name = _normalized_name(column)
        if any(hint in name for hint in QUALITY_NAME_HINTS):
            values = (
                frame[column]
                .astype("string")
                .str.strip()
                .str.upper()
                .dropna()
            )
            recognized = values.isin(QUALITY_FLAGS).mean() if len(values) else 0.0
            if recognized >= 0.5:
                return str(column)
    return None


def _outlier_mask(values: pd.Series, threshold: float) -> pd.Series:
    """Flag unusually distant values using a robust MAD score and wide IQR fence."""
    numeric = values.astype(float)
    if len(numeric) < 8:
        return pd.Series(False, index=numeric.index)
    median = float(numeric.median())
    mad = float((numeric - median).abs().median())
    if mad > 0:
        modified_z = 0.6745 * (numeric - median).abs() / mad
        mad_outliers = modified_z > threshold
    else:
        mad_outliers = pd.Series(False, index=numeric.index)

    q1, q3 = numeric.quantile([0.25, 0.75])
    iqr = float(q3 - q1)
    if iqr > 0:
        iqr_outliers = (numeric < q1 - 3.0 * iqr) | (numeric > q3 + 3.0 * iqr)
    else:
        iqr_outliers = pd.Series(False, index=numeric.index)
    return (mad_outliers | iqr_outliers).fillna(False)


def clean_water_level_data(
    raw_frame: pd.DataFrame,
    date_col: str,
    level_col: str,
    input_unit: str,
    quality_flag_col: str | None = None,
    include_suspect: bool = False,
    outlier_threshold: float = 4.5,
) -> tuple[pd.DataFrame, dict[str, int | float | str], pd.DataFrame]:
    """Normalize data and exclude M, with an explicit choice for suspect O values."""
    if date_col not in raw_frame.columns or level_col not in raw_frame.columns:
        raise ValueError("Selected columns are no longer present in the CSV.")
    if date_col == level_col:
        raise ValueError("Select different columns for timestamp and water level.")
    if input_unit not in UNIT_TO_METERS:
        raise ValueError(f"Unsupported water-level unit: {input_unit}")
    if quality_flag_col is not None and quality_flag_col not in raw_frame.columns:
        raise ValueError("The selected quality-flag column is no longer present in the CSV.")

    rows_received = len(raw_frame)
    timestamps = _datetime_column(raw_frame[date_col])
    values = _numeric_column(raw_frame[level_col])
    invalid_timestamps = int(timestamps.isna().sum())
    if quality_flag_col is None:
        quality = pd.Series("G", index=raw_frame.index, dtype="string")
        quality.loc[values.isna()] = "M"
    else:
        source_flags = (
            raw_frame[quality_flag_col]
            .astype("string")
            .str.strip()
            .str.upper()
        )
        blank = source_flags.isna() | source_flags.eq("")
        quality = source_flags.where(source_flags.isin(QUALITY_FLAGS), "O")
        quality.loc[blank] = "G"
        quality.loc[values.isna()] = "M"
    quality = quality.astype("string")
    unknown_flags = 0
    if quality_flag_col is not None:
        raw_flags = (
            raw_frame[quality_flag_col]
            .astype("string")
            .str.strip()
            .str.upper()
        )
        unknown_flags = int(
            ((~raw_flags.isin(QUALITY_FLAGS)) & raw_flags.notna() & raw_flags.ne("")).sum()
        )

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "water_level_m": values * UNIT_TO_METERS[input_unit],
            "quality_flag": quality,
        }
    )
    candidates = frame["water_level_m"].notna() & frame["quality_flag"].eq("G")
    detected_outliers = _outlier_mask(
        frame.loc[candidates, "water_level_m"], outlier_threshold
    )
    detected_index = detected_outliers.index[detected_outliers]
    auto_flagged = frame.index.isin(detected_index) & frame["quality_flag"].eq("G")
    frame.loc[auto_flagged, "quality_flag"] = "O"
    frame["outlier_flag"] = frame["quality_flag"].eq("O")
    frame["included_in_analysis"] = (
        frame["quality_flag"].isin(["G", "S"])
        | (include_suspect & frame["quality_flag"].eq("O"))
    )

    quality_counts = frame["quality_flag"].value_counts()
    count_good = int(quality_counts.get("G", 0))
    count_storm = int(quality_counts.get("S", 0))
    count_missing = int(quality_counts.get("M", 0))
    count_suspect = int(quality_counts.get("O", 0))
    quality_score = (
        100.0 * (count_good + count_storm) / rows_received if rows_received else 0.0
    )

    flagged_rows = frame.loc[
        frame["quality_flag"].isin(["S", "O"]),
        [
            "timestamp",
            "water_level_m",
            "quality_flag",
            "outlier_flag",
            "included_in_analysis",
        ],
    ].copy()

    analysis = frame.loc[
        frame["included_in_analysis"] & frame["timestamp"].notna()
    ].dropna(subset=["water_level_m"]).copy()
    duplicate_rows = int(analysis.duplicated(subset=["timestamp"], keep="first").sum())
    if duplicate_rows:
        def combine_flags(flags: pd.Series) -> str:
            if flags.eq("S").any():
                return "S"
            if flags.eq("O").any():
                return "O"
            return "G"

        analysis = (
            analysis.groupby("timestamp", as_index=False, sort=True)
            .agg(
                water_level_m=("water_level_m", "mean"),
                quality_flag=("quality_flag", combine_flags),
            )
            .sort_values("timestamp")
        )
    else:
        analysis = analysis.sort_values("timestamp")
    if analysis.empty:
        raise ValueError("No G, S, or selected O water-level observations remain.")
    analysis["outlier_flag"] = analysis["quality_flag"].eq("O")
    analysis = analysis.reset_index(drop=True)

    summary = {
        "rows_received": rows_received,
        "rows_after_cleaning": len(analysis),
        "invalid_timestamps_removed": invalid_timestamps,
        "missing_values_handled": count_missing,
        "duplicate_rows_combined": duplicate_rows,
        "outliers_flagged": count_suspect,
        "outliers_removed": count_suspect if not include_suspect else 0,
        "outliers_clipped": 0,
        "good_observations": count_good,
        "storm_event_observations": count_storm,
        "missing_observations": count_missing,
        "suspect_outlier_observations": count_suspect,
        "auto_flagged_outliers": int(auto_flagged.sum()),
        "unknown_quality_flags": unknown_flags,
        "quality_score": round(quality_score, 1),
        "rows_excluded_missing": count_missing,
        "rows_excluded_suspect": count_suspect if not include_suspect else 0,
        "suspect_rows_included": count_suspect if include_suspect else 0,
        "quality_flag_column": quality_flag_col or "Inferred from values and robust outlier screen",
        "suspect_inclusion": "included" if include_suspect else "excluded",
    }
    return analysis, summary, flagged_rows.reset_index(drop=True)
