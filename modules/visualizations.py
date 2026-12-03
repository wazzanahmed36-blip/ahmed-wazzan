from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modules.extreme_value import return_level_for_model, upper_endpoint_for_model


def historical_water_level_chart(
    cleaned: pd.DataFrame,
    flagged_rows: pd.DataFrame,
    maximum_points: int = 2500,
) -> go.Figure:
    def sample_for_display(frame: pd.DataFrame) -> pd.DataFrame:
        if len(frame) <= maximum_points:
            return frame
        positions = np.linspace(0, len(frame) - 1, maximum_points, dtype=int)
        return frame.iloc[np.unique(positions)]

    figure = go.Figure()
    display_data = sample_for_display(cleaned)
    figure.add_trace(
        go.Scatter(
            x=display_data["timestamp"],
            y=display_data["water_level_m"],
            mode="lines",
            name="Included observations",
            line={"color": "#157A8A", "width": 2},
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>%{y:.3f} m<extra></extra>",
        )
    )

    if not flagged_rows.empty and "quality_flag" in flagged_rows.columns:
        storm_rows = flagged_rows.loc[flagged_rows["quality_flag"].eq("S")]
        suspect_rows = flagged_rows.loc[flagged_rows["quality_flag"].eq("O")]
        storm_rows = storm_rows.dropna(subset=["timestamp", "water_level_m"])
        suspect_rows = suspect_rows.dropna(subset=["timestamp", "water_level_m"])
        storm_rows = sample_for_display(storm_rows)
        suspect_rows = sample_for_display(suspect_rows)
        if not storm_rows.empty:
            figure.add_trace(
                go.Scatter(
                    x=storm_rows["timestamp"],
                    y=storm_rows["water_level_m"],
                    mode="markers",
                    name="Storm event (S)",
                    marker={"color": "#F29D38", "size": 10, "symbol": "diamond"},
                    hovertemplate=(
                        "%{x|%Y-%m-%d %H:%M}<br>%{y:.3f} m"
                        "<br>Storm-event observation<extra></extra>"
                    ),
                )
            )
        if not suspect_rows.empty:
            figure.add_trace(
                go.Scatter(
                    x=suspect_rows["timestamp"],
                    y=suspect_rows["water_level_m"],
                    mode="markers",
                    name="Suspect/outlier (O)",
                    marker={
                        "color": "#D65B47",
                        "size": 10,
                        "symbol": "x",
                        "line": {"width": 2},
                    },
                    hovertemplate=(
                        "%{x|%Y-%m-%d %H:%M}<br>%{y:.3f} m"
                        "<br>Suspect/outlier; inclusion is user-controlled"
                        "<extra></extra>"
                    ),
                )
            )
    elif not flagged_rows.empty:
        figure.add_trace(
            go.Scatter(
                x=flagged_rows["timestamp"],
                y=flagged_rows["water_level_m"],
                mode="markers",
                name="Flagged outlier",
                marker={
                    "color": "#D65B47",
                    "size": 10,
                    "symbol": "x",
                    "line": {"width": 2},
                },
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>%{y:.3f} m (flagged)<extra></extra>",
            )
        )
    figure.update_layout(
        title="Historical water levels",
        xaxis_title="Date",
        yaxis_title="Water level (m)",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12},
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    return figure


def flood_risk_heatmap(
    fitted_model: dict,
    coast_elevation_m: float,
    wall_heights_m: np.ndarray,
    sea_level_scenarios: dict[str, float],
) -> go.Figure:
    """Show annual exceedance probability by wall height and SLR scenario."""
    scenario_names = list(sea_level_scenarios)
    probabilities = []
    upper_endpoint = upper_endpoint_for_model(fitted_model)
    for height in wall_heights_m:
        wall_top = coast_elevation_m + float(height)
        row = []
        for rise in sea_level_scenarios.values():
            baseline_threshold = wall_top - float(rise)
            if np.isfinite(upper_endpoint) and baseline_threshold >= upper_endpoint:
                row.append(np.nan)
            else:
                probability = fitted_model["distribution"].sf(
                    baseline_threshold, *fitted_model["parameters"]
                )
                row.append(float(np.clip(probability, 0.0, 1.0)))
        probabilities.append(row)

    figure = go.Figure(
        data=go.Heatmap(
            x=scenario_names,
            y=np.round(wall_heights_m, 2),
            z=probabilities,
            colorscale="YlOrRd",
            colorbar={"title": "Annual probability"},
            hovertemplate=(
                "%{x}<br>Wall height %{y:.2f} m"
                "<br>Annual exceedance %{z:.2%}<extra></extra>"
            ),
            hoverongaps=False,
        )
    )
    figure.update_layout(
        title="Screening overtopping probability by wall height",
        xaxis_title="Sea-level-rise scenario",
        yaxis_title="Wall height above coast (m)",
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    return figure


def flood_probability_chart(
    annual: pd.DataFrame, fitted_models: dict[str, dict]
) -> go.Figure:
    figure = go.Figure()
    values = np.sort(annual["water_level_m"].to_numpy(dtype=float))
    exceedance = (len(values) - np.arange(len(values))) / (len(values) + 1.0)
    figure.add_trace(
        go.Scatter(
            x=values,
            y=exceedance,
            mode="markers",
            name="Observed annual maxima",
            marker={"color": "#273B4A", "size": 8},
            hovertemplate="Level %{x:.3f} m<br>AEP %{y:.2%}<extra></extra>",
        )
    )

    return_periods = np.geomspace(2.0, 100.0, 120)
    probabilities = 1.0 / return_periods
    for name, color in (("Gumbel", "#157A8A"), ("GEV", "#D65B47")):
        levels = [
            return_level_for_model(fitted_models[name], period)
            for period in return_periods
        ]
        figure.add_trace(
            go.Scatter(
                x=levels,
                y=probabilities,
                mode="lines",
                name=f"{name} fitted curve",
                line={"color": color, "width": 2.5},
                customdata=return_periods,
                hovertemplate=(
                    "Level %{x:.3f} m<br>AEP %{y:.2%}"
                    "<br>Return period %{customdata:.1f} years<extra></extra>"
                ),
            )
        )

    figure.update_layout(
        title="Flood probability curves",
        xaxis_title="Annual maximum water level (m)",
        yaxis_title="Annual exceedance probability",
        yaxis={"type": "log", "range": [-2.0, 0.0], "tickformat": ".0%"},
        hovermode="closest",
        legend={"orientation": "h", "y": 1.12},
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    return figure


def cost_vs_protection_chart(scenarios: pd.DataFrame, currency: str) -> go.Figure:
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    periods = scenarios["return_period_years"].astype(str)
    figure.add_trace(
        go.Bar(
            x=periods,
            y=scenarios["construction_cost"],
            name="Estimated construction cost",
            marker_color="#157A8A",
            customdata=scenarios["wall_height_m"],
            hovertemplate=(
                "%{x}-year design<br>"
                + currency
                + " %{y:,.0f}<br>Required wall height %{customdata:.2f} m"
                "<extra></extra>"
            ),
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=periods,
            y=scenarios["wall_height_m"],
            name="Required wall height",
            mode="lines+markers",
            line={"color": "#D65B47", "width": 3},
            marker={"size": 9},
            hovertemplate="%{x}-year design<br>%{y:.2f} m wall height<extra></extra>",
        ),
        secondary_y=True,
    )
    figure.update_layout(
        title="Construction cost versus protection standard",
        xaxis_title="Design return period",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12},
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    figure.update_yaxes(title_text=f"Estimated cost ({currency})", secondary_y=False)
    figure.update_yaxes(title_text="Required wall height (m)", secondary_y=True)
    return figure
