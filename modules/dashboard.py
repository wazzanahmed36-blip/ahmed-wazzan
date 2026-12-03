from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from modules.economics import optimize_protection_height
from modules.visualizations import (
    cost_vs_protection_chart,
    flood_probability_chart,
    flood_risk_heatmap,
    historical_water_level_chart,
)

DISCLAIMER = (
    "This tool provides planning-level recommendations and does not replace "
    "detailed engineering design performed by licensed coastal engineers."
)
RETURN_PERIODS = [10, 25, 50, 100]
YEARS = [2030, 2050, 2100]
QUALITY_LABELS = {
    "G": "Good observations",
    "S": "Storm-event observations",
    "M": "Missing observations",
    "O": "Suspect/outlier observations",
}


def _money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def _probability(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A (model limit)"
    if 0 < value < 0.00005:
        return "<0.01%"
    return f"{value:.2%}"


def _money_or_unavailable(value: float | None, currency: str) -> str:
    if value is None or pd.isna(value):
        return "N/A (model limit)"
    return _money(float(value), currency)


def _render_model_endpoint_warning(recommendation: dict[str, Any]) -> None:
    if recommendation.get("wall_exceeds_model_endpoint"):
        endpoint = recommendation["model_upper_endpoint_m"]
        st.warning(
            f"The selected fitted distribution has a finite upper endpoint at "
            f"{endpoint:.2f} m. The wall threshold used by the model is "
            f"{recommendation['wall_threshold_for_model_m']:.2f} m, at or above that "
            "endpoint. Exceedance, expected-loss, NPV, and benefit–cost values "
            "are unavailable because the fitted model assigns no probability "
            "above its endpoint. This is a model limitation, not evidence that "
            "higher water levels are impossible. Review "
            "the fit and use longer records or another justified design method."
        )


def _render_automatic_outlier_warning(context: dict[str, Any]) -> None:
    summary = context["cleaning_summary"]
    if (
        not str(summary.get("quality_flag_column", "")).startswith("Inferred")
        or summary.get("auto_flagged_outliers", 0) == 0
    ):
        return
    inclusion = (
        "included"
        if summary.get("suspect_rows_included", 0)
        else "excluded"
    )
    st.warning(
        f"No source quality-flag column was supplied. The automatic outlier screen "
        f"marked {summary['auto_flagged_outliers']:,} readings as O; they are currently "
        f"{inclusion}. Rare but valid storm peaks can also look like outliers. Review "
        "these readings against source records before relying on return levels or "
        "economic results."
    )


def _render_annual_coverage(
    context: dict[str, Any], *, show_table: bool = False
) -> None:
    coverage = context["annual_coverage"]
    if coverage.empty:
        return
    if show_table:
        display = coverage[
            [
                "year",
                "water_level_m",
                "analysis_observations",
                "expected_observations",
                "coverage_pct",
                "used_for_fit",
            ]
        ].rename(
            columns={
                "year": "Calendar year",
                "water_level_m": "Annual maximum water level (m)",
                "analysis_observations": "Usable observations",
                "expected_observations": "Expected observations",
                "coverage_pct": "Usable coverage (%)",
                "used_for_fit": "Used in fit",
            }
        )
        display["Coverage status"] = "No exclusion trigger"
        display.loc[coverage["coverage_pct"].isna().to_numpy(), "Coverage status"] = (
            "Not estimated"
        )
        display.loc[coverage["partial_year"].to_numpy(), "Coverage status"] = (
            "Incomplete"
        )
        display = display[
            [
                "Calendar year",
                "Annual maximum water level (m)",
                "Usable observations",
                "Expected observations",
                "Usable coverage (%)",
                "Coverage status",
                "Used in fit",
            ]
        ]
        st.dataframe(
            display.style.format(
                {
                    "Annual maximum water level (m)": "{:.3f}",
                    "Usable coverage (%)": "{:.2f}%",
                },
                na_rep="N/A",
            ),
            hide_index=True,
            width="stretch",
        )
    summary = context["cleaning_summary"]
    partial_years = summary.get("partial_years", "None")
    missing_years = summary.get("missing_calendar_years", "None")
    if partial_years != "None" or missing_years != "None":
        excluded = summary.get("partial_years_excluded", "None")
        note = (
            f"Incomplete years detected: {partial_years}. "
            f"Years with no usable maxima: {missing_years}. "
        )
        if excluded != "None":
            note += f"Excluded from the fitted model: {excluded}."
        else:
            note += "They are included in the fitted model; review coverage carefully."
        st.warning(note)


def _render_pdf_download(context: dict[str, Any]) -> None:
    if context.get("pdf_bytes"):
        st.download_button(
            "Download PDF engineering report",
            data=context["pdf_bytes"],
            file_name="coastal_barrier_optimization_report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )


def _render_overview(context: dict[str, Any]) -> None:
    st.subheader("Executive overview")
    st.caption(
        f"Data source: {context['source_name']} · "
        f"{len(context['annual']):,} annual maxima · "
        f"Design model: {context['design_model']}"
    )

    recommendation = context["recommendation"]
    _render_model_endpoint_warning(recommendation)
    _render_automatic_outlier_warning(context)
    _render_annual_coverage(context)
    bcr = recommendation["benefit_cost_ratio"]
    metric_values = [
        ("Recommended wall height", f"{recommendation['wall_height_m']:.2f} m"),
        (
            "Estimated construction cost",
            _money(recommendation["construction_cost"], context["currency"]),
        ),
        (
            "Annual overtopping probability",
            _probability(recommendation["annual_overtopping_probability"]),
        ),
        (
            "Screening BCR (constant risk)",
            f"{bcr:.2f}" if bcr is not None else "N/A",
        ),
        (
            "Net present value",
            _money_or_unavailable(
                recommendation["net_present_value"], context["currency"]
            ),
        ),
        (
            "Avoided annual flood loss",
            _money_or_unavailable(
                recommendation["avoided_annual_flood_loss"], context["currency"]
            ),
        ),
    ]
    columns = st.columns(3)
    for index, (label, value) in enumerate(metric_values):
        columns[index % 3].metric(label, value)

    st.caption(
        f"Data-quality score: {context['cleaning_summary']['quality_score']:.1f}/100. "
        f"{context['cleaning_summary']['suspect_inclusion'].capitalize()} suspect "
        "O observations in statistical calculations."
    )
    st.plotly_chart(
        historical_water_level_chart(
            context["cleaned"], context["flagged_rows"]
        ),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": False},
    )
    st.info(
        "The benefit–cost ratio compares discounted flood losses avoided over "
        "the assumed project life with estimated construction cost, while holding "
        "annual risk constant at the selected design sea-level-rise input. It is "
        "not adjusted using the climate scenarios below. Review the editable life, "
        "discount rate, loss assumptions, and cost rate."
    )
    st.warning(DISCLAIMER)
    _render_pdf_download(context)


def _render_extreme_value(context: dict[str, Any]) -> None:
    st.subheader("Extreme-value analysis")
    st.caption(
        "Gumbel and GEV distributions are fitted to calendar-year maxima. "
        "Automatic selection uses the lower Akaike Information Criterion (AIC)."
    )
    _render_model_endpoint_warning(context["recommendation"])
    st.metric("Selected distribution", context["design_model"])
    _render_annual_coverage(context, show_table=True)

    models = context["fitted_models"]
    comparison = pd.DataFrame(
        [
            {
                "Distribution": name,
                "AIC": model["aic"],
                "BIC": model["bic"],
                "Quantile RMSE (m)": model["rmse"],
                "Selected": name == context["design_model"],
            }
            for name, model in models.items()
        ]
    )
    st.dataframe(
        comparison.style.format(
            {
                "AIC": "{:.2f}",
                "BIC": "{:.2f}",
                "Quantile RMSE (m)": "{:.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    display_levels = context["levels"].copy()
    display_levels["Annual exceedance probability"] = (
        1 / display_levels["return_period_years"]
    )
    display_levels = display_levels.rename(
        columns={
            "return_period_years": "Return period (years)",
            "Gumbel_m": "Gumbel level (m)",
            "GEV_m": "GEV level (m)",
        }
    )
    st.dataframe(
        display_levels.style.format(
            {
                "Annual exceedance probability": "{:.3%}",
                "Gumbel level (m)": "{:.3f}",
                "GEV level (m)": "{:.3f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    tail_row = display_levels.iloc[-1]
    model_spread_m = abs(tail_row["GEV level (m)"] - tail_row["Gumbel level (m)"])
    st.info(
        f"At the longest displayed return period ({int(tail_row['Return period (years)'])} years), "
        f"the GEV and Gumbel estimates differ by {model_spread_m:.2f} m. "
        "This spread is a model-sensitivity comparison, not a confidence interval. "
        "Review both tail estimates; AIC selection does not quantify uncertainty."
    )
    st.plotly_chart(
        flood_probability_chart(context["annual"], models),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": False},
    )
    if len(context["annual"]) < 20:
        st.warning(
            f"Only {len(context['annual'])} annual maxima are available. "
            "Return levels beyond the observed record are uncertain; treat "
            "the estimates as screening results."
        )
    st.caption(
        "Quantile RMSE compares fitted quantiles with empirical annual maxima "
        "using Gringorten plotting positions. A lower AIC is a relative model "
        "comparison, not proof that a distribution is correct."
    )


def _quality_report_frame(summary: dict[str, Any]) -> pd.DataFrame:
    rows = [
        ("Data-quality score (0–100)", summary["quality_score"]),
        ("Good observations (G)", summary["good_observations"]),
        ("Storm-event observations (S)", summary["storm_event_observations"]),
        ("Missing observations (M)", summary["missing_observations"]),
        ("Suspect/outlier observations (O)", summary["suspect_outlier_observations"]),
        ("Automatically flagged as O", summary["auto_flagged_outliers"]),
        ("Unknown source flags treated as O", summary["unknown_quality_flags"]),
        ("O observations included", summary["suspect_rows_included"]),
        ("O observations excluded", summary["rows_excluded_suspect"]),
        ("Rows included in analysis", summary["rows_after_cleaning"]),
        ("Invalid timestamps removed", summary["invalid_timestamps_removed"]),
        ("Duplicate timestamps combined", summary["duplicate_rows_combined"]),
        ("Incomplete calendar years", summary.get("partial_years", "Not estimated")),
        (
            "Incomplete years excluded from fit",
            summary.get("partial_years_excluded", "Not estimated"),
        ),
        (
            "Calendar years with no usable maxima",
            summary.get("missing_calendar_years", "None"),
        ),
    ]
    return pd.DataFrame(rows, columns=["Measure", "Value"])


def _render_quality(context: dict[str, Any]) -> None:
    st.subheader("Data quality and QA/QC")
    summary = context["cleaning_summary"]
    st.caption(
        "M observations are always excluded. G and S observations are included. "
        "O observations follow the sidebar choice."
    )
    _render_automatic_outlier_warning(context)
    _render_annual_coverage(context, show_table=True)
    columns = st.columns(5)
    columns[0].metric("Quality score", f"{summary['quality_score']:.1f}/100")
    columns[1].metric("Good (G)", f"{summary['good_observations']:,}")
    columns[2].metric("Storm event (S)", f"{summary['storm_event_observations']:,}")
    columns[3].metric("Missing (M)", f"{summary['missing_observations']:,}")
    columns[4].metric(
        "Suspect/outlier (O)", f"{summary['suspect_outlier_observations']:,}"
    )

    st.write(
        f"**Quality-flag source:** {summary['quality_flag_column']}  \n"
        f"**O observations:** {summary['suspect_inclusion']} in the statistical analysis  \n"
        f"**Automatically flagged as O:** {summary['auto_flagged_outliers']:,}  \n"
        f"**Unknown source flags treated as O:** {summary['unknown_quality_flags']:,}  \n"
        f"**Rows included in analysis:** {summary['rows_after_cleaning']:,} of "
        f"{summary['rows_received']:,}"
    )
    st.caption(
        "Score formula: 100 × (G + S) ÷ all input rows. Storm-event readings are "
        "valid observations; M and O reduce the score. The score is a QA/QC "
        "summary, not a certification of measurement accuracy."
    )

    st.download_button(
        "Download QA/QC summary CSV",
        data=_quality_report_frame(summary).to_csv(index=False).encode("utf-8"),
        file_name="coastal_data_quality_report.csv",
        mime="text/csv",
        width="stretch",
    )
    if not context["flagged_rows"].empty:
        st.markdown("**Storm and suspect observations**")
        st.dataframe(
            context["flagged_rows"].head(2000),
            hide_index=True,
            width="stretch",
        )
        if len(context["flagged_rows"]) > 2000:
            st.caption("Showing the first 2,000 flagged rows; the chart is sampled.")
    else:
        st.info("No storm-event or suspect/outlier observations were flagged.")

    st.markdown("**Included observations**")
    st.dataframe(
        context["cleaned"].head(2000),
        hide_index=True,
        width="stretch",
        column_config={
            "timestamp": st.column_config.DatetimeColumn("Timestamp"),
            "water_level_m": st.column_config.NumberColumn(
                "Water level (m)", format="%.3f"
            ),
            "quality_flag": st.column_config.TextColumn("Quality flag"),
            "outlier_flag": st.column_config.CheckboxColumn("Suspect/outlier"),
        },
    )
    if len(context["cleaned"]) > 2000:
        st.caption("Showing the first 2,000 included rows to keep the page responsive.")
    st.download_button(
        "Download all included observations",
        data=context["cleaned"].to_csv(index=False).encode("utf-8"),
        file_name="cleaned_water_levels.csv",
        mime="text/csv",
        width="stretch",
    )
    _render_pdf_download(context)


def _render_economics(context: dict[str, Any]) -> None:
    st.subheader("Project economics and risk")
    recommendation = context["recommendation"]
    _render_model_endpoint_warning(recommendation)
    metrics = st.columns(4)
    metrics[0].metric(
        "Annual overtopping probability",
        _probability(recommendation["annual_overtopping_probability"]),
    )
    metrics[1].metric("Screening risk", recommendation["risk_level"])
    metrics[2].metric(
        "Expected annual flood loss",
        _money_or_unavailable(
            recommendation["expected_annual_flood_loss"], context["currency"]
        ),
    )
    bcr = recommendation["benefit_cost_ratio"]
    metrics[3].metric(
        "Screening BCR (constant risk)",
        f"{bcr:.2f}" if bcr is not None else "N/A",
    )
    if recommendation["assumed_asset_loss_fraction"] is not None:
        loss_note = (
            f"Loss proxy assumes {recommendation['assumed_asset_loss_fraction']:.0%} "
            "of the protected asset value is lost in an overtopping year."
        )
    else:
        loss_note = (
            f"Annual loss is integrated over the fitted annual-maximum distribution "
            f"using {recommendation['damage_curve_source']}. Loss above "
            f"{recommendation['damage_curve_max_depth_m']:.2f} m is held at the "
            "curve's final fraction; probability in that tail is "
            f"{_probability(recommendation['tail_loss_extrapolation_probability'])}."
        )
    st.caption(
        f"{loss_note} Risk bands are internal screening categories, not regulatory criteria."
    )
    st.caption(
        f"Avoided annual loss: {_money_or_unavailable(recommendation['avoided_annual_flood_loss'], context['currency'])}; "
        f"present value over {recommendation['asset_life_years']} years at "
        f"{recommendation['discount_rate']:.1%}: "
        f"{_money_or_unavailable(recommendation['present_value_avoided_flood_loss'], context['currency'])}. "
        f"Net present value: {_money_or_unavailable(recommendation['net_present_value'], context['currency'])}."
    )
    st.plotly_chart(
        cost_vs_protection_chart(context["scenarios"], context["currency"]),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": False},
    )
    display = context["scenarios"].rename(
        columns={
            "return_period_years": "Design return period (years)",
            "annual_maximum_water_level_m": "Annual maximum water level (m)",
            "wall_height_m": "Required wall height (m)",
            "construction_cost": f"Estimated cost ({context['currency']})",
        }
    )
    st.dataframe(
        display.style.format(
            {
                "Annual maximum water level (m)": "{:.3f}",
                "Required wall height (m)": "{:.2f}",
                f"Estimated cost ({context['currency']})": "{:,.0f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption("Estimated wall cost = wall length × wall height × cost per m² of wall face. This linear cost model omits foundations, maintenance, and other site-specific costs.")


def _render_climate_and_optimization(context: dict[str, Any]) -> None:
    st.subheader("Climate scenarios and height optimization")
    st.caption(
        "Enter low, medium, and high local sea-level-rise projections for each "
        "planning year, in metres. Blank cells are not treated as forecasts. "
        "Each value is saved when you commit the input with Enter or move to "
        "another cell."
    )
    # Discard the previous data-editor widget state; keyed number inputs below
    # preserve committed values across Streamlit reruns and page navigation.
    st.session_state.pop("climate_scenario_editor", None)
    climate_defaults = context["climate_defaults"].copy()
    climate_defaults.columns = ["Scenario", *[str(year) for year in YEARS]]
    header = st.columns(4)
    header[0].markdown("**Scenario**")
    for column, year in zip(header[1:], YEARS):
        column.markdown(f"**{year} rise (m)**")

    climate_rows: list[dict[str, Any]] = []
    for row_index, scenario in enumerate(climate_defaults["Scenario"].tolist()):
        cells = st.columns(4)
        cells[0].write(scenario)
        row: dict[str, Any] = {"Scenario": scenario}
        for column_index, year in enumerate(YEARS, start=1):
            default_value = pd.to_numeric(
                pd.Series([climate_defaults.loc[row_index, str(year)]]),
                errors="coerce",
            ).iloc[0]
            value = cells[column_index].number_input(
                f"{year} rise (m) for {scenario} scenario",
                min_value=0.0,
                value=(float(default_value) if pd.notna(default_value) else None),
                step=0.05,
                format="%.2f",
                key=f"climate_rise_{scenario.lower()}_{year}",
                help="Enter a sourced projection in metres. Leave blank if unavailable.",
                label_visibility="collapsed",
            )
            row[str(year)] = value
        climate_rows.append(row)
    climate = pd.DataFrame(climate_rows, columns=["Scenario", *[str(y) for y in YEARS]])
    st.session_state["climate_scenario_values"] = climate
    numeric = climate[[str(year) for year in YEARS]].apply(
        pd.to_numeric, errors="coerce"
    )
    if numeric.isna().any().any():
        st.warning(
            "Fill all nine cells with locally sourced projections to calculate "
            "the climate scenarios."
        )
        return

    climate_rows: list[dict[str, Any]] = []
    for _, row in climate.iterrows():
        for year in YEARS:
            rise = float(row[str(year)])
            scenario_result = context["project_metrics"](
                sea_level_rise_m=rise
            )
            climate_rows.append(
                {
                    "Scenario": row["Scenario"],
                    "Year": year,
                    "Sea-level rise (m)": rise,
                    "Wall height (m)": scenario_result["wall_height_m"],
                    "Construction cost": scenario_result["construction_cost"],
                    "Annual overtopping probability": (
                        scenario_result["annual_overtopping_probability"]
                    ),
                    "Risk": scenario_result["risk_level"],
                }
            )
    st.dataframe(
        pd.DataFrame(climate_rows).style.format(
            {
                "Sea-level rise (m)": "{:.2f}",
                "Wall height (m)": "{:.2f}",
                "Construction cost": "{:,.0f}",
                "Annual overtopping probability": "{:.2%}",
            },
            na_rep="N/A (model limit)",
        ),
        hide_index=True,
        width="stretch",
    )

    selected_year = st.selectbox("Optimization projection year", YEARS, index=1)
    selected_scenario = st.selectbox(
        "Optimization projection scenario", climate["Scenario"].tolist(), index=1
    )
    selected_rise = float(
        climate.loc[
            climate["Scenario"].eq(selected_scenario), str(selected_year)
        ].iloc[0]
    )
    target = context["target_return_period"]
    optimization = optimize_protection_height(
        fitted_models=context["fitted_models"],
        design_model=context["design_model"],
        target_return_period=target,
        coast_elevation_m=context["coast_elevation"],
        freeboard_m=context["freeboard"],
        sea_level_rise_m=selected_rise,
        wall_length_m=context["wall_length"],
        construction_cost_per_m2=context["construction_cost_per_m2"],
    )
    if optimization["feasible"]:
        values = st.columns(3)
        values[0].metric(
            "Minimum tested wall height",
            f"{optimization['optimized_height_m']:.2f} m",
        )
        values[1].metric(
            "Construction cost",
            _money(optimization["construction_cost"], context["currency"]),
        )
        values[2].metric("Protection target", f"{target}-year")
    else:
        st.warning(
            f"The {target}-year target requires {optimization['required_height_m']:.2f} "
            "m, above the 15 m optimization limit."
        )
    if optimization["model_limited"]:
        st.warning(
            "The optimized wall threshold is at or above the fitted distribution's "
            f"finite endpoint ({optimization['model_upper_endpoint_m']:.2f} m). "
            "Treat the optimized height and protection probability as model-limited."
        )
    st.caption("The optimizer selects the lowest-cost tested height that meets the selected return-level target. The cost estimate scales linearly with wall face area and excludes site-specific structural and lifecycle costs.")
    sea_level_values = {
        str(row["Scenario"]): float(row[str(selected_year)])
        for _, row in climate.iterrows()
    }
    st.plotly_chart(
        flood_risk_heatmap(
            fitted_model=context["fitted_models"][context["design_model"]],
            coast_elevation_m=context["coast_elevation"],
            wall_heights_m=np.arange(3.0, 15.01, 0.5),
            sea_level_scenarios=sea_level_values,
        ),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": False},
    )
    st.caption(
        "Blank heatmap cells mean the selected fit cannot estimate thresholds at "
        "or above its finite endpoint; blank cells do not mean zero physical risk."
    )


def _render_assumptions(context: dict[str, Any]) -> None:
    st.subheader("Engineering assumptions and interpretation")
    st.markdown(
        """
**Extreme-value analysis**

- Annual maxima are calculated by calendar year, then fitted with Gumbel and GEV
  maximum-likelihood distributions.
- Annual exceedance probability (AEP) for a return period `T` is `1 / T`.
- Automatic model selection uses the lower AIC. BIC and quantile RMSE are shown
  as supporting diagnostics; neither proves a model is correct.

**Barrier screening**

- Wall-top elevation = selected return level + sea-level rise + freeboard.
- Required wall height = `max(0, wall-top elevation − coast elevation)`.
- Initial construction cost = wall length × wall height × entered cost per square
  metre of wall face.
- Annual overtopping probability is the fitted annual-maximum survival
  probability at the wall top, adjusted by the entered sea-level-rise value.
- If supplied, expected annual flood loss integrates the user damage curve over
  annual-maximum quantiles; otherwise it uses overtopping probability × asset
  value × user-entered loss fraction.
- A damage-curve CSV uses `depth_above_wall_m` and `damage_fraction` columns,
  starts at `(0, 0)`, and has nondecreasing loss fractions from 0 to 1. The app
  applies it above grade for the no-barrier baseline and above wall top with the
  barrier. Beyond its final depth the curve is held at its last fraction.
- Expected annual loss is estimated both without a barrier (water above grade) and
  with the selected barrier. Avoided loss is discounted over the entered project
  life; benefit–cost ratio = present value of avoided loss ÷ initial cost. Net
  present value = present value of avoided loss − initial cost. These are
  screening estimates that omit maintenance and changing annual flood risk.

**Quality controls**

- G and S values are included. M values are always excluded. O values are
  included only when selected in the sidebar.
- Data-quality score = `100 × (G + S) ÷ all uploaded rows`.
- Empty or unknown flag values are handled conservatively: empty values become M
  when the water level is missing; unrecognized non-empty flags become O.

**Risk categories**

Low is below 0.2% annual probability; Moderate is 0.2–1%; High is 1–5%; Extreme
is 5% or higher. These are screening bands, not regulatory or design standards.

**Climate and optimization**

Sea-level-rise scenarios must be entered from a locally appropriate projection.
The optimization tests 3–15 m heights. Wall cost scales linearly with wall-face
area; foundations, maintenance, and site-specific structural costs are omitted.
"""
    )
    st.warning(
        "No coastal design standard is hard-coded. Confirm the applicable local "
        "agency criteria, vertical datum, wave setup/run-up, overtopping limits, "
        "geotechnical conditions, and lifecycle costs with a licensed coastal engineer."
    )
    st.warning(DISCLAIMER)


def render_page(page: str, context: dict[str, Any]) -> None:
    """Render only the selected page to avoid building hidden charts and tables."""
    if page == "Executive overview":
        _render_overview(context)
    elif page == "Extreme-value analysis":
        _render_extreme_value(context)
    elif page == "Data quality & QA/QC":
        _render_quality(context)
    elif page == "Project economics":
        _render_economics(context)
    elif page == "Climate & optimization":
        _render_climate_and_optimization(context)
    else:
        _render_assumptions(context)
