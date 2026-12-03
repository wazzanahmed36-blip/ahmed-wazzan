from __future__ import annotations

from datetime import date
from io import BytesIO
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _format_money(value: float | None, currency: str) -> str:
    return "N/A (model limit)" if value is None else f"{currency} {value:,.0f}"


def _format_probability(value: float | None) -> str:
    return "N/A (model limit)" if value is None else f"{value:.2%}"


def _table(rows: list[list], widths: list[float] | None = None) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#157A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("LEADING", (0, 0), (-1, -1), 11),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D6E0E4")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F6F7")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def build_pdf_report(
    source_name: str,
    design_model: str,
    design_return_period: int,
    currency: str,
    stats: dict,
    return_levels: pd.DataFrame,
    recommendation: dict,
    assumptions: dict[str, str],
    cleaning_summary: dict,
    annual_maxima_count: int,
    annual_coverage: pd.DataFrame | None = None,
    climate_scenarios: pd.DataFrame | None = None,
) -> bytes:
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Coastal Barrier Optimization",
        author="Coastal Barrier Optimization",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#145C6B"),
        spaceAfter=8,
    )
    story = [
        Paragraph("Coastal Barrier Optimization", title_style),
        Paragraph("Coastal flood-risk and protection screening", styles["Normal"]),
        Paragraph(f"Analysis report · {date.today().isoformat()}", styles["Normal"]),
        Spacer(1, 10),
        Paragraph("<b>Data source</b>", styles["Heading2"]),
        Paragraph(
            f"{escape(source_name)} · {annual_maxima_count} annual maxima",
            styles["Normal"],
        ),
        Spacer(1, 8),
        Paragraph("<b>Recommended design</b>", styles["Heading2"]),
    ]

    bcr = recommendation["benefit_cost_ratio"]
    design_rows = [
        ["Metric", "Estimate"],
        [
            "Design basis",
            f"{design_return_period}-year {design_model} return level",
        ],
        [
            "Annual maximum water level",
            f"{recommendation['annual_maximum_water_level_m']:.3f} m",
        ],
        ["Recommended wall height above coast", f"{recommendation['wall_height_m']:.2f} m"],
        ["Wall top elevation", f"{recommendation['wall_top_elevation_m']:.2f} m"],
        [
            "Estimated construction cost",
            _format_money(recommendation["construction_cost"], currency),
        ],
        [
            "Screening BCR (constant risk)",
            f"{bcr:.2f}" if bcr is not None else "N/A",
        ],
        [
            "Avoided annual flood loss",
            _format_money(recommendation["avoided_annual_flood_loss"], currency),
        ],
        [
            "Present value of avoided loss",
            _format_money(recommendation["present_value_avoided_flood_loss"], currency),
        ],
        ["Net present value", _format_money(recommendation["net_present_value"], currency)],
    ]
    story.extend([_table(design_rows, [3.0 * inch, 3.7 * inch]), Spacer(1, 10)])

    story.append(Paragraph("<b>Design assumptions</b>", styles["Heading2"]))
    assumptions_rows = [["Input", "Value"]]
    assumptions_rows.extend([[label, value] for label, value in assumptions.items()])
    story.extend([_table(assumptions_rows, [3.0 * inch, 3.7 * inch]), Spacer(1, 10)])

    story.append(Paragraph("<b>Descriptive statistics</b>", styles["Heading2"]))
    stats_rows = [
        ["Statistic", "Value"],
        ["Clean observations", f"{stats['count']:,}"],
        ["Mean", f"{stats['mean']:.3f} m"],
        ["Median", f"{stats['median']:.3f} m"],
        ["Standard deviation", f"{stats['std']:.3f} m"],
        ["Minimum / maximum", f"{stats['min']:.3f} / {stats['max']:.3f} m"],
        ["95th / 99th percentile", f"{stats['p95']:.3f} / {stats['p99']:.3f} m"],
    ]
    story.extend([_table(stats_rows, [3.0 * inch, 3.7 * inch]), Spacer(1, 10)])

    story.append(Paragraph("<b>Risk assessment</b>", styles["Heading2"]))
    risk_rows = [
        ["Measure", "Estimate"],
        [
            "Annual overtopping probability",
            _format_probability(recommendation["annual_overtopping_probability"]),
        ],
        ["Screening risk category", recommendation["risk_level"]],
        [
            "Expected annual flood-loss estimate",
            _format_money(recommendation["expected_annual_flood_loss"], currency),
        ],
        ["Loss method", escape(recommendation["loss_method"])],
    ]
    if recommendation["assumed_asset_loss_fraction"] is not None:
        risk_rows.append(
            [
                "Assumed loss fraction when overtopped",
                f"{recommendation['assumed_asset_loss_fraction']:.0%}",
            ]
        )
    else:
        risk_rows.extend(
            [
                [
                    "Damage curve source",
                    escape(recommendation["damage_curve_source"]),
                ],
                [
                    "Curve maximum depth",
                    f"{recommendation['damage_curve_max_depth_m']:.2f} m",
                ],
                [
                    "Tail probability held at final curve loss",
                    _format_probability(
                        recommendation["tail_loss_extrapolation_probability"]
                    ),
                ],
            ]
        )
    story.extend([_table(risk_rows, [3.0 * inch, 3.7 * inch]), Spacer(1, 10)])

    if recommendation.get("wall_exceeds_model_endpoint"):
        story.append(
            Paragraph(
                f"The selected fitted distribution has a finite upper endpoint at "
                f"{recommendation['model_upper_endpoint_m']:.2f} m. The wall threshold "
                f"used by the model is {recommendation['wall_threshold_for_model_m']:.2f} m, "
                "at or above that endpoint. Exceedance and loss metrics are unavailable "
                "because the fitted model assigns no probability above its endpoint. "
                "This is a model limitation, not evidence that higher water levels are impossible. "
                "Review the fit and use longer records or another justified design method.",
                styles["BodyText"],
            )
        )
        story.append(Spacer(1, 6))

    story.append(Paragraph("<b>Climate scenarios</b>", styles["Heading2"]))
    if climate_scenarios is not None and not climate_scenarios.empty:
        scenario_rows = [["Scenario", "2030 rise (m)", "2050 rise (m)", "2100 rise (m)"]]
        projection_columns = ["2030", "2050", "2100"]
        complete = all(
            column in climate_scenarios.columns
            and pd.to_numeric(climate_scenarios[column], errors="coerce").notna().all()
            for column in projection_columns
        )
        if complete:
            for _, row in climate_scenarios.iterrows():
                scenario_rows.append(
                    [
                        escape(str(row["Scenario"])),
                        *[f"{float(row[column]):.2f}" for column in projection_columns],
                    ]
                )
            story.append(_table(scenario_rows, [1.6 * inch, 1.7 * inch, 1.7 * inch, 1.7 * inch]))
        else:
            story.append(
                Paragraph(
                    "Project-specific low, medium, and high projections were not "
                    "fully entered. Climate results are not included.",
                    styles["BodyText"],
                )
            )
    else:
        story.append(
            Paragraph(
                "Project-specific climate projections were not supplied.",
                styles["BodyText"],
            )
        )
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Extreme-value return levels</b>", styles["Heading2"]))
    return_rows = [["Return period", "Annual exceedance", "Gumbel", "GEV"]]
    for _, row in return_levels.iterrows():
        return_rows.append(
            [
                f"{int(row['return_period_years'])} years",
                f"{1 / row['return_period_years']:.2%}",
                f"{row['Gumbel_m']:.3f} m",
                f"{row['GEV_m']:.3f} m",
            ]
        )
    story.extend(
        [_table(return_rows, [1.5 * inch, 1.7 * inch, 1.6 * inch, 1.6 * inch]), Spacer(1, 10)]
    )
    tail_row = return_levels.iloc[-1]
    tail_spread_m = abs(float(tail_row["GEV_m"]) - float(tail_row["Gumbel_m"]))
    story.extend(
        [
            Paragraph(
                f"At the longest displayed return period "
                f"({int(tail_row['return_period_years'])} years), the GEV and Gumbel "
                f"estimates differ by {tail_spread_m:.2f} m. This is a model-sensitivity "
                "comparison, not a confidence interval. AIC selection does not "
                "quantify uncertainty; review both tail estimates before design use.",
                styles["BodyText"],
            ),
            Spacer(1, 10),
        ]
    )

    story.append(Paragraph("<b>Annual data coverage</b>", styles["Heading2"]))
    if annual_coverage is not None and not annual_coverage.empty:
        coverage_rows = [["Year", "Usable / expected", "Coverage", "Fit status"]]
        for _, row in annual_coverage.iterrows():
            expected = row["expected_observations"]
            coverage_rows.append(
                [
                    str(int(row["year"])),
                    (
                        f"{int(row['analysis_observations']):,} / {int(expected):,}"
                        if pd.notna(expected)
                        else f"{int(row['analysis_observations']):,} / not estimated"
                    ),
                    f"{row['coverage_pct']:.2f}%"
                    if pd.notna(row["coverage_pct"])
                    else "Not estimated",
                    (
                        "Not estimated"
                        if pd.isna(row["coverage_pct"])
                        else "Incomplete"
                        if bool(row["partial_year"])
                        else "No exclusion trigger"
                    ),
                ]
            )
        story.append(
            _table(
                coverage_rows,
                [0.8 * inch, 2.3 * inch, 1.5 * inch, 2.1 * inch],
            )
        )
    else:
        story.append(
            Paragraph(
                "Annual sampling coverage could not be estimated from the supplied timestamps.",
                styles["BodyText"],
            )
        )
    story.append(Spacer(1, 10))

    cleaning_rows = [
        ["Data-quality measure", "Value"],
        ["Rows received", f"{cleaning_summary['rows_received']:,}"],
        ["Rows after cleaning", f"{cleaning_summary['rows_after_cleaning']:,}"],
        ["Data-quality score", f"{cleaning_summary['quality_score']:.1f} / 100"],
        ["Good observations (G)", f"{cleaning_summary['good_observations']:,}"],
        ["Storm-event observations (S)", f"{cleaning_summary['storm_event_observations']:,}"],
        ["Missing observations (M)", f"{cleaning_summary['missing_observations']:,}"],
        ["Suspect/outlier observations (O)", f"{cleaning_summary['suspect_outlier_observations']:,}"],
        ["O observations included", f"{cleaning_summary['suspect_rows_included']:,}"],
        ["Unknown flags treated as O", f"{cleaning_summary['unknown_quality_flags']:,}"],
        ["Invalid timestamps removed", f"{cleaning_summary['invalid_timestamps_removed']:,}"],
        ["Duplicate rows combined", f"{cleaning_summary['duplicate_rows_combined']:,}"],
        ["Automatically flagged as O", f"{cleaning_summary['auto_flagged_outliers']:,}"],
        ["Incomplete calendar years", cleaning_summary.get("partial_years", "Not estimated")],
        ["Incomplete years excluded from fit", cleaning_summary.get("partial_years_excluded", "Not estimated")],
        ["Calendar years with no usable maxima", cleaning_summary.get("missing_calendar_years", "None")],
    ]
    story.extend(
        [
            Paragraph("<b>Data cleaning summary</b>", styles["Heading2"]),
            _table(cleaning_rows, [4.5 * inch, 2.2 * inch]),
            Spacer(1, 10),
            Paragraph("<b>Interpretation and limitations</b>", styles["Heading2"]),
            Paragraph(
                "Gumbel and generalized extreme value (GEV) distributions are "
                "fitted to annual maxima using maximum likelihood. Return levels "
                "are model-based estimates and become uncertain beyond the observed "
                "record. Flagged observations "
                "should be reviewed because genuine storm peaks may be statistically unusual.",
                styles["BodyText"],
            ),
            Spacer(1, 6),
            Paragraph("<b>Optimization assumptions</b>", styles["Heading2"]),
            Paragraph(
                "The in-app height screen tests 3–15 m in 0.1 m steps and selects "
                "the lowest-cost tested height meeting the chosen return-level target. "
                "Cost scales linearly with wall-face area.",
                styles["BodyText"],
            ),
            Spacer(1, 6),
            Paragraph(
                "The screening BCR assumes annual flood risk stays constant over "
                "the project life; entered climate scenarios are not integrated "
                "into that lifecycle value. Construction cost is calculated from wall length, wall height, "
                "and the entered cost per square metre of wall face. Maintenance, "
                "foundations, and changing annual flood risk are excluded. The "
                "lifecycle benefit–cost ratio discounts estimated avoided annual "
                "loss over the entered project life; it remains a planning estimate. "
                "Confirm units, vertical datum, local "
                "design standards, and site conditions with a qualified coastal engineer.",
                styles["BodyText"],
            ),
            Spacer(1, 6),
            Paragraph(
                (
                    "When supplied, the expected annual flood-loss estimate "
                    "integrates the uploaded depth-damage curve over the fitted "
                    "annual-maximum distribution. Above the curve's maximum depth, "
                    "the final damage fraction is held constant. Without a curve, "
                    "the estimate uses the displayed user-entered loss-fraction proxy."
                ),
                styles["BodyText"],
            ),
            Spacer(1, 6),
            Paragraph("<b>Conclusion</b>", styles["Heading2"]),
            Paragraph(
                f"The {design_return_period}-year {escape(design_model)} screening "
                f"design indicates a wall height of "
                f"{recommendation['wall_height_m']:.2f} m above the entered coast "
                f"elevation, with an estimated overtopping probability of "
                f"{_format_probability(recommendation['annual_overtopping_probability'])} per year "
                f"and a screening risk category of {escape(recommendation['risk_level'])}. "
                "Validate the input data and local design assumptions before using "
                "these results for project decisions.",
                styles["BodyText"],
            ),
            Spacer(1, 6),
            Paragraph(
                "This tool provides planning-level recommendations and does not "
                "replace detailed engineering design performed by licensed "
                "coastal engineers.",
                styles["BodyText"],
            ),
        ]
    )
    document.build(story)
    return output.getvalue()
