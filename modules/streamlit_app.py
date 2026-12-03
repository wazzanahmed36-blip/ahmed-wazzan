from __future__ import annotations

import hashlib
import logging
from typing import Any

import pandas as pd
import streamlit as st

from modules.dashboard import DISCLAIMER, RETURN_PERIODS, YEARS, render_page
from modules.data_processing import (
    UNIT_TO_METERS,
    clean_water_level_data,
    infer_columns,
    infer_quality_flag_column,
    read_csv_bytes,
)
from modules.economics import (
    build_protection_scenarios,
    calculate_project_metrics,
    validate_damage_curve,
)
from modules.extreme_value import (
    MINIMUM_ANNUAL_MAXIMA,
    annual_maxima,
    descriptive_statistics,
    fit_extreme_value_models,
    return_level_table,
    select_best_model,
)
from reports.pdf_report import build_pdf_report

NO_QUALITY_FLAG = "No quality-flag column"
logger = logging.getLogger(__name__)
PAGES = [
    "Executive overview",
    "Extreme-value analysis",
    "Data quality & QA/QC",
    "Project economics",
    "Climate & optimization",
    "Engineering assumptions",
]


@st.cache_data(show_spinner=False, max_entries=4)
def inspect_uploaded_csv(
    csv_bytes: bytes,
) -> tuple[int, list[str], str | None, str | None, str | None]:
    frame = read_csv_bytes(csv_bytes)
    date_guess, level_guess = infer_columns(frame)
    return (
        len(frame),
        list(frame.columns),
        date_guess,
        level_guess,
        infer_quality_flag_column(frame),
    )


@st.cache_data(show_spinner=False, max_entries=8)
def read_damage_curve(csv_bytes: bytes) -> pd.DataFrame:
    return validate_damage_curve(read_csv_bytes(csv_bytes))


@st.cache_data(show_spinner=False, max_entries=8)
def analyze_uploaded_csv(
    csv_bytes: bytes,
    return_periods: tuple[int, ...],
    date_col: str,
    level_col: str,
    input_unit: str,
    quality_flag_col: str | None,
    include_suspect: bool,
    outlier_threshold: float,
    exclude_partial_years: bool,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    dict[str, dict],
    pd.DataFrame,
    dict[str, float | int],
    pd.DataFrame,
]:
    raw_frame = read_csv_bytes(csv_bytes)
    cleaned, summary, flagged = clean_water_level_data(
        raw_frame=raw_frame,
        date_col=date_col,
        level_col=level_col,
        input_unit=input_unit,
        quality_flag_col=quality_flag_col,
        include_suspect=include_suspect,
        outlier_threshold=outlier_threshold,
    )
    annual_coverage = annual_maxima(cleaned)
    incomplete_years = annual_coverage.loc[
        annual_coverage["partial_year"], "year"
    ].astype(int).tolist()
    observed_years = set(annual_coverage["year"].astype(int))
    missing_years = [
        year
        for year in range(
            int(annual_coverage["year"].min()),
            int(annual_coverage["year"].max()) + 1,
        )
        if year not in observed_years
    ]
    annual_coverage["used_for_fit"] = ~(
        exclude_partial_years & annual_coverage["partial_year"]
    )
    annual = annual_coverage.loc[annual_coverage["used_for_fit"]].copy()
    if len(annual) < MINIMUM_ANNUAL_MAXIMA:
        raise ValueError(
            f"Extreme-value fitting needs at least {MINIMUM_ANNUAL_MAXIMA} "
            f"annual maxima after coverage filtering; only {len(annual)} are "
            "available. Include incomplete years only if you have reviewed "
            "their coverage."
        )
    models = fit_extreme_value_models(
        annual["water_level_m"].to_numpy(dtype=float)
    )
    levels = return_level_table(models, return_periods)
    stats = descriptive_statistics(cleaned["water_level_m"])
    summary["partial_years"] = ", ".join(map(str, incomplete_years)) or "None"
    summary["partial_years_excluded"] = (
        ", ".join(map(str, incomplete_years))
        if exclude_partial_years
        else "None"
    )
    summary["missing_calendar_years"] = ", ".join(map(str, missing_years)) or "None"
    return cleaned, summary, flagged, annual, models, levels, stats, annual_coverage


@st.cache_data(show_spinner=False, max_entries=8)
def cached_pdf_report(
    source_name: str,
    design_model: str,
    design_return_period: int,
    currency: str,
    stats: dict[str, Any],
    levels: pd.DataFrame,
    recommendation: dict[str, Any],
    assumptions: dict[str, str],
    cleaning_summary: dict[str, Any],
    annual_maxima_count: int,
    annual_coverage: pd.DataFrame,
    climate_scenarios: pd.DataFrame,
) -> bytes:
    return build_pdf_report(
        source_name=source_name,
        design_model=design_model,
        design_return_period=design_return_period,
        currency=currency,
        stats=stats,
        return_levels=levels,
        recommendation=recommendation,
        assumptions=assumptions,
        cleaning_summary=cleaning_summary,
        annual_maxima_count=annual_maxima_count,
        annual_coverage=annual_coverage,
        climate_scenarios=climate_scenarios,
    )


def _default_climate_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Scenario": ["Low", "Medium", "High"],
            "2030": [None, None, None],
            "2050": [None, None, None],
            "2100": [None, None, None],
        }
    )


def _format_money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def run() -> None:
    st.set_page_config(
        page_title="Coastal Barrier Optimization",
        page_icon="🌊",
        layout="wide",
    )

    st.title("Coastal Barrier Optimization")
    st.subheader("Coastal flood-risk and protection screening")

    with st.sidebar:
        st.markdown("## 🌊 CBO")
        page = st.radio("Navigation", PAGES, index=0)
        st.divider()

        st.header("Water-level data")
        uploaded_file = st.file_uploader(
            "Upload water-level CSV",
            type=["csv", "txt"],
            help="Timestamp, water level, and optional quality_flag columns are supported.",
        )
        if uploaded_file is None:
            st.info("Upload your water-level CSV to start. No sample data is bundled.")
            st.stop()
        csv_bytes = uploaded_file.getvalue()
        source_name = uploaded_file.name
        upload_key = hashlib.sha256(csv_bytes).hexdigest()[:12]
        if st.session_state.get("_water_data_fingerprint") != upload_key:
            for widget_key in (
                f"timestamp_column_{upload_key}",
                f"water_level_column_{upload_key}",
                f"quality_flag_column_{upload_key}",
            ):
                st.session_state.pop(widget_key, None)
            st.session_state["_water_data_fingerprint"] = upload_key

        try:
            row_count, columns, date_guess, level_guess, quality_guess = (
                inspect_uploaded_csv(csv_bytes)
            )
        except Exception as exc:
            logger.exception("Failed to inspect uploaded water-level CSV")
            st.error(f"Could not read this CSV: {exc}")
            st.stop()
        if row_count == 0 or len(columns) < 2:
            st.error("The CSV must contain a date/time column and a water-level column.")
            st.stop()

        if date_guess is None or level_guess is None:
            st.error(
                "The CSV needs recognizable timestamp and numeric water-level columns."
            )
            st.stop()
        date_col = st.selectbox(
            "Timestamp column",
            columns,
            index=columns.index(date_guess),
            key=f"timestamp_column_{upload_key}",
        )
        level_col = st.selectbox(
            "Water-level column",
            columns,
            index=columns.index(level_guess),
            key=f"water_level_column_{upload_key}",
        )
        quality_options = [NO_QUALITY_FLAG, *columns]
        quality_index = (
            quality_options.index(quality_guess)
            if quality_guess in quality_options
            else 0
        )
        quality_choice = st.selectbox(
            "Quality-flag column",
            quality_options,
            index=quality_index,
            key=f"quality_flag_column_{upload_key}",
            help="Recognized values are G, S, M, and O. Unknown non-empty values are treated as O.",
        )
        quality_flag_col = (
            None if quality_choice == NO_QUALITY_FLAG else quality_choice
        )
        input_unit = st.selectbox(
            "Water-level units",
            options=list(UNIT_TO_METERS),
            index=0,
            help="All calculations and charts use metres.",
        )
        include_suspect = st.checkbox(
            "Include O observations in analysis",
            value=False,
            help="M observations are always excluded. Storm-event S observations remain included.",
        )
        outlier_threshold = st.slider(
            "Automatic O-flag sensitivity",
            min_value=3.0,
            max_value=8.0,
            value=4.5,
            step=0.5,
            help="Robustly unusual G observations are classified as O. S observations are preserved.",
        )
        exclude_partial_years = st.checkbox(
            "Exclude materially incomplete years from extreme-value fitting",
            value=True,
            help=(
                "For regular hourly or daily records, years with less than 95% "
                "usable coverage or a large year-boundary gap are excluded by "
                "default. Review all yearly coverage percentages before changing this."
            ),
        )

        st.divider()
        st.header("Design assumptions")
        coast_elevation = st.number_input(
            "Coast elevation (m)", min_value=-20.0, max_value=100.0, value=0.5, step=0.1
        )
        freeboard = st.number_input(
            "Freeboard (m)", min_value=0.0, max_value=20.0, value=0.5, step=0.1
        )
        sea_level_rise = st.number_input(
            "Design sea-level rise (m)",
            min_value=0.0,
            max_value=20.0,
            value=0.3,
            step=0.1,
        )
        wall_length = st.number_input(
            "Wall length (m)", min_value=0.0, value=1000.0, step=100.0
        )
        currency = st.text_input("Currency code", value="USD", max_chars=3).strip().upper()
        if not currency.isalpha() or len(currency) != 3:
            currency = "USD"
        construction_cost_per_m2 = st.number_input(
            f"Construction cost per wall face area ({currency}/m²)",
            min_value=0.0,
            value=2500.0,
            step=100.0,
            help="Screening rate multiplied by wall length and wall height. Confirm a local, site-specific rate before relying on the estimate.",
        )
        protected_asset_value = st.number_input(
            f"Protected asset value ({currency})",
            min_value=0.0,
            value=10_000_000.0,
            step=500_000.0,
        )
        asset_life_years = st.number_input(
            "Project life (years)", min_value=1, max_value=100, value=30, step=1
        )
        discount_rate_percent = st.number_input(
            "Real discount rate (%)",
            min_value=0.0,
            max_value=30.0,
            value=3.0,
            step=0.5,
            help="Editable screening assumption. Use the rate required by your project or funding guidance.",
        )
        discount_rate = discount_rate_percent / 100.0
        damage_curve_file = st.file_uploader(
            "Optional user-supplied damage curve CSV",
            type=["csv"],
            key="damage_curve_upload",
            help=(
                "Required columns: depth_above_wall_m and damage_fraction. "
                "Depth is excess water level above the protection threshold: grade "
                "for the no-wall baseline and wall top with the barrier. Fraction "
                "ranges from 0 to 1."
            ),
        )
        damage_curve: pd.DataFrame | None = None
        damage_curve_source: str | None = None
        if damage_curve_file is not None:
            damage_curve_source = damage_curve_file.name
            try:
                damage_curve = read_damage_curve(damage_curve_file.getvalue())
            except Exception as exc:
                logger.exception("Invalid uploaded depth-damage curve")
                st.error(f"Damage curve could not be used: {exc}")
                st.stop()
        if damage_curve is not None:
            asset_loss_percent = None
            st.caption(
                f"Using {len(damage_curve)} user-supplied curve points from "
                f"{damage_curve_source}. Loss above the last "
                "point is held at the final supplied fraction."
            )
        else:
            st.caption(
                "No curve uploaded. The loss estimate uses the editable loss-fraction "
                "assumption below. Upload a sourced curve to use depth-based losses."
            )
            asset_loss_percent = st.slider(
                "Assumed asset loss if overtopped (%)",
                min_value=0,
                max_value=100,
                value=10,
                step=5,
                help="Used only when no site-specific damage curve is uploaded.",
            )
        model_choice = st.selectbox(
            "Design distribution",
            ["Automatic (lowest AIC)", "GEV", "Gumbel"],
            index=0,
        )
        design_return_period = st.selectbox(
            "Design return period (years)", RETURN_PERIODS, index=3
        )
        target_return_period = st.selectbox(
            "Optimization protection target (years)", RETURN_PERIODS, index=3
        )

    try:
        (
            cleaned,
            cleaning_summary,
            flagged_rows,
            annual,
            fitted_models,
            levels,
            stats,
            annual_coverage,
        ) = analyze_uploaded_csv(
            csv_bytes=csv_bytes,
            return_periods=tuple(RETURN_PERIODS),
            date_col=date_col,
            level_col=level_col,
            input_unit=input_unit,
            quality_flag_col=quality_flag_col,
            include_suspect=include_suspect,
            outlier_threshold=outlier_threshold,
            exclude_partial_years=exclude_partial_years,
        )
    except Exception as exc:
        logger.exception("Coastal analysis failed for the selected data and settings")
        st.error(f"Analysis could not be completed: {exc}")
        st.stop()
    try:
        design_model = (
            select_best_model(fitted_models)
            if model_choice == "Automatic (lowest AIC)"
            else model_choice
        )
        scenarios = build_protection_scenarios(
            fitted_models=fitted_models,
            return_periods=RETURN_PERIODS,
            design_model=design_model,
            coast_elevation_m=coast_elevation,
            freeboard_m=freeboard,
            sea_level_rise_m=sea_level_rise,
            wall_length_m=wall_length,
            construction_cost_per_m2=construction_cost_per_m2,
        )
        recommendation = calculate_project_metrics(
            fitted_models=fitted_models,
            design_model=design_model,
            design_return_period=design_return_period,
            coast_elevation_m=coast_elevation,
            freeboard_m=freeboard,
            sea_level_rise_m=sea_level_rise,
            wall_length_m=wall_length,
            construction_cost_per_m2=construction_cost_per_m2,
            protected_asset_value=protected_asset_value,
            asset_loss_fraction=(
                asset_loss_percent / 100.0
                if asset_loss_percent is not None
                else None
            ),
            damage_curve=damage_curve,
            damage_curve_source=damage_curve_source,
            asset_life_years=int(asset_life_years),
            discount_rate=discount_rate,
        )
    except Exception as exc:
        st.error(f"Analysis could not be completed: {exc}")
        st.stop()

    def project_metrics(*, sea_level_rise_m: float) -> dict[str, Any]:
        return calculate_project_metrics(
            fitted_models=fitted_models,
            design_model=design_model,
            design_return_period=design_return_period,
            coast_elevation_m=coast_elevation,
            freeboard_m=freeboard,
            sea_level_rise_m=sea_level_rise_m,
            wall_length_m=wall_length,
            construction_cost_per_m2=construction_cost_per_m2,
            protected_asset_value=protected_asset_value,
            asset_loss_fraction=(
                asset_loss_percent / 100.0
                if asset_loss_percent is not None
                else None
            ),
            damage_curve=damage_curve,
            damage_curve_source=damage_curve_source,
            asset_life_years=int(asset_life_years),
            discount_rate=discount_rate,
        )

    default_climate = _default_climate_table()
    climate_table = st.session_state.get("climate_scenario_values", default_climate)
    if not isinstance(climate_table, pd.DataFrame):
        climate_table = default_climate
    else:
        legacy_default = {
            "2030": [None, None, None],
            "2050": [None, sea_level_rise, None],
            "2100": [None, None, None],
        }
        if list(climate_table.columns) == ["Scenario", *[str(y) for y in YEARS]]:
            only_old_default = climate_table["Scenario"].tolist() == [
                "Low",
                "Medium",
                "High",
            ]
            for year in YEARS:
                actual = pd.to_numeric(climate_table[str(year)], errors="coerce")
                for row_index, expected in enumerate(legacy_default[str(year)]):
                    value = actual.iloc[row_index]
                    if expected is None:
                        only_old_default = only_old_default and pd.isna(value)
                    else:
                        only_old_default = only_old_default and (
                            pd.notna(value) and abs(float(value) - expected) < 1e-9
                        )
            if only_old_default:
                climate_table = default_climate

    assumptions = {
        "Coast elevation": f"{coast_elevation:.2f} m",
        "Freeboard": f"{freeboard:.2f} m",
        "Design sea-level rise": f"{sea_level_rise:.2f} m",
        "Wall length": f"{wall_length:,.0f} m",
        "Construction cost per wall face area": _format_money(
            construction_cost_per_m2, currency
        ),
        "Protected asset value": _format_money(protected_asset_value, currency),
        "Project life": f"{int(asset_life_years)} years",
        "Real discount rate": f"{discount_rate:.1%}",
        "Flood-loss method": recommendation["loss_method"],
        "Damage curve source": damage_curve_source or "Not supplied",
        "Damage curve status": (
            "User supplied"
            if damage_curve is not None
            else "Not supplied; loss-fraction proxy used"
        ),
        "O observations": cleaning_summary["suspect_inclusion"],
    }
    if asset_loss_percent is not None:
        assumptions["Assumed loss if overtopped"] = f"{asset_loss_percent}%"
    pdf_bytes = b""
    if page in {"Executive overview", "Data quality & QA/QC"}:
        pdf_bytes = cached_pdf_report(
            source_name=source_name,
            design_model=design_model,
            design_return_period=design_return_period,
            currency=currency,
            stats=stats,
            levels=levels,
            recommendation=recommendation,
            assumptions=assumptions,
            cleaning_summary=cleaning_summary,
            annual_maxima_count=len(annual),
            annual_coverage=annual_coverage,
            climate_scenarios=climate_table,
        )

    context: dict[str, Any] = {
        "source_name": source_name,
        "cleaned": cleaned,
        "flagged_rows": flagged_rows,
        "cleaning_summary": cleaning_summary,
        "annual": annual,
        "annual_coverage": annual_coverage,
        "fitted_models": fitted_models,
        "design_model": design_model,
        "levels": levels,
        "stats": stats,
        "scenarios": scenarios,
        "recommendation": recommendation,
        "currency": currency,
        "protected_asset_value": protected_asset_value,
        "coast_elevation": coast_elevation,
        "freeboard": freeboard,
        "sea_level_rise": sea_level_rise,
        "wall_length": wall_length,
        "construction_cost_per_m2": construction_cost_per_m2,
        "target_return_period": target_return_period,
        "climate_defaults": climate_table,
        "project_metrics": project_metrics,
        "pdf_bytes": pdf_bytes,
    }
    render_page(page, context)
    st.caption(DISCLAIMER)
