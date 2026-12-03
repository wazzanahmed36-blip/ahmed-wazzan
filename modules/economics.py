from __future__ import annotations

import numpy as np
import pandas as pd

from modules.extreme_value import return_level_for_model, upper_endpoint_for_model


def validate_damage_curve(
    frame: pd.DataFrame,
    depth_column: str = "depth_above_wall_m",
    damage_column: str = "damage_fraction",
) -> pd.DataFrame:
    """Validate and normalize a monotonic depth-to-damage curve."""
    if depth_column not in frame.columns or damage_column not in frame.columns:
        raise ValueError(
            "The curve CSV must contain depth_above_wall_m and damage_fraction columns."
        )
    curve = frame[[depth_column, damage_column]].copy()
    curve.columns = ["depth_above_wall_m", "damage_fraction"]
    curve["depth_above_wall_m"] = pd.to_numeric(
        curve["depth_above_wall_m"], errors="coerce"
    )
    curve["damage_fraction"] = pd.to_numeric(
        curve["damage_fraction"], errors="coerce"
    )
    if len(curve) < 2 or curve.isna().any().any():
        raise ValueError("The damage curve needs at least two complete numeric rows.")
    if not np.isfinite(curve.to_numpy(dtype=float)).all():
        raise ValueError("The damage curve cannot contain infinite values.")
    curve = curve.sort_values("depth_above_wall_m").reset_index(drop=True)
    depths = curve["depth_above_wall_m"].to_numpy(dtype=float)
    damage = curve["damage_fraction"].to_numpy(dtype=float)
    if (depths < 0).any() or np.any(np.diff(depths) <= 0):
        raise ValueError("Curve depths must be non-negative and unique.")
    if (damage < 0).any() or (damage > 1).any() or np.any(np.diff(damage) < 0):
        raise ValueError(
            "Damage fractions must be between 0 and 1 and cannot decrease with depth."
        )
    if not np.isclose(depths[0], 0.0) or not np.isclose(damage[0], 0.0):
        raise ValueError(
            "The curve must start with depth_above_wall_m=0 and damage_fraction=0."
        )
    return curve


def integrate_damage_curve_loss(
    fitted_model: dict,
    asset_value: float,
    wall_top_elevation_m: float,
    sea_level_rise_m: float,
    damage_curve: pd.DataFrame,
    quantile_points: int = 20_000,
) -> tuple[float, float]:
    """Integrate fractional damage over annual-maximum quantiles."""
    if asset_value < 0 or quantile_points < 100:
        raise ValueError("Asset value must be non-negative and integration needs 100 points.")
    curve = validate_damage_curve(damage_curve)
    probabilities = (np.arange(quantile_points, dtype=float) + 0.5) / quantile_points
    water_levels = fitted_model["distribution"].ppf(
        probabilities, *fitted_model["parameters"]
    )
    if not np.isfinite(water_levels).all():
        raise ValueError("The fitted model returned invalid quantiles for loss integration.")

    excess_depth = np.maximum(
        0.0,
        water_levels + sea_level_rise_m - wall_top_elevation_m,
    )
    damage_fraction = np.interp(
        excess_depth,
        curve["depth_above_wall_m"].to_numpy(dtype=float),
        curve["damage_fraction"].to_numpy(dtype=float),
        left=0.0,
        right=float(curve["damage_fraction"].iloc[-1]),
    )
    expected_loss = float(asset_value * np.mean(damage_fraction))
    tail_threshold = (
        wall_top_elevation_m
        - sea_level_rise_m
        + float(curve["depth_above_wall_m"].iloc[-1])
    )
    extrapolated_tail_probability = annual_exceedance_probability(
        fitted_model, tail_threshold
    )
    return expected_loss, extrapolated_tail_probability


def annual_exceedance_probability(model: dict, threshold_m: float) -> float:
    """Return the fitted annual probability of exceeding a water-level threshold."""
    probability = float(
        model["distribution"].sf(float(threshold_m), *model["parameters"])
    )
    if not np.isfinite(probability):
        raise ValueError("The fitted model returned an invalid exceedance probability.")
    return float(np.clip(probability, 0.0, 1.0))


def classify_screening_risk(probability: float) -> str:
    """Classify annual probability using transparent, non-regulatory screening bands."""
    if probability < 0.002:
        return "Low"
    if probability < 0.01:
        return "Moderate"
    if probability < 0.05:
        return "High"
    return "Extreme"


def _single_scenario(
    annual_maximum_water_level_m: float,
    return_period: int,
    coast_elevation_m: float,
    freeboard_m: float,
    sea_level_rise_m: float,
    wall_length_m: float,
    construction_cost_per_m2: float,
) -> dict:
    wall_top_elevation_m = (
        annual_maximum_water_level_m + sea_level_rise_m + freeboard_m
    )
    wall_height_m = max(0.0, wall_top_elevation_m - coast_elevation_m)
    construction_cost = (
        wall_length_m * wall_height_m * construction_cost_per_m2
        if wall_height_m > 0
        else 0.0
    )
    return {
        "return_period_years": int(return_period),
        "annual_maximum_water_level_m": float(annual_maximum_water_level_m),
        "wall_top_elevation_m": float(wall_top_elevation_m),
        "wall_height_m": float(wall_height_m),
        "construction_cost": float(construction_cost),
    }


def _discounted_value_of_annual_savings(
    annual_savings: float, asset_life_years: int, discount_rate: float
) -> float:
    if (
        asset_life_years <= 0
        or not np.isfinite(discount_rate)
        or discount_rate < 0
        or not np.isfinite(annual_savings)
        or annual_savings < 0
    ):
        raise ValueError("Asset life must be positive and discount rate non-negative.")
    if discount_rate == 0:
        factor = float(asset_life_years)
    else:
        factor = (1.0 - (1.0 + discount_rate) ** (-asset_life_years)) / discount_rate
    return float(annual_savings * factor)


def calculate_project_metrics(
    fitted_models: dict[str, dict],
    design_model: str,
    design_return_period: int,
    coast_elevation_m: float,
    freeboard_m: float,
    sea_level_rise_m: float,
    wall_length_m: float,
    construction_cost_per_m2: float,
    protected_asset_value: float,
    asset_loss_fraction: float | None = 0.1,
    damage_curve: pd.DataFrame | None = None,
    damage_curve_source: str | None = None,
    asset_life_years: int = 30,
    discount_rate: float = 0.03,
) -> dict:
    if damage_curve is None and (
        asset_loss_fraction is None or not 0.0 <= asset_loss_fraction <= 1.0
    ):
        raise ValueError("The assumed asset loss fraction must be between 0 and 1.")
    if damage_curve is not None:
        damage_curve = validate_damage_curve(damage_curve)
    annual_maximum_water_level_m = return_level_for_model(
        fitted_models[design_model], design_return_period
    )
    result = _single_scenario(
        annual_maximum_water_level_m=annual_maximum_water_level_m,
        return_period=design_return_period,
        coast_elevation_m=coast_elevation_m,
        freeboard_m=freeboard_m,
        sea_level_rise_m=sea_level_rise_m,
        wall_length_m=wall_length_m,
        construction_cost_per_m2=construction_cost_per_m2,
    )
    actual_wall_top = max(coast_elevation_m, result["wall_top_elevation_m"])
    probability = annual_exceedance_probability(
        fitted_models[design_model], actual_wall_top - sea_level_rise_m
    )
    result["design_model"] = design_model
    result["design_return_period_years"] = int(design_return_period)
    result["protected_asset_value"] = float(protected_asset_value)
    model_upper_endpoint = upper_endpoint_for_model(fitted_models[design_model])
    result["model_upper_endpoint_m"] = (
        model_upper_endpoint if np.isfinite(model_upper_endpoint) else None
    )
    result["wall_exceeds_model_endpoint"] = bool(
        np.isfinite(model_upper_endpoint)
        and actual_wall_top - sea_level_rise_m >= model_upper_endpoint
    )
    model_limited = result["wall_exceeds_model_endpoint"]
    result["annual_overtopping_probability"] = None if model_limited else probability
    result["wall_threshold_for_model_m"] = float(
        actual_wall_top - sea_level_rise_m
    )
    if damage_curve is None:
        loss_fraction = float(asset_loss_fraction)
        baseline_probability = annual_exceedance_probability(
            fitted_models[design_model], coast_elevation_m - sea_level_rise_m
        )
        result["expected_annual_flood_loss"] = (
            None
            if model_limited
            else probability * protected_asset_value * loss_fraction
        )
        baseline_loss = baseline_probability * protected_asset_value * loss_fraction
        result["assumed_asset_loss_fraction"] = loss_fraction
        result["loss_method"] = (
            f"Screening proxy: {loss_fraction:.0%} asset loss per overtopping year"
        )
        result["damage_curve_source"] = None
        result["damage_curve_max_depth_m"] = None
        result["tail_loss_extrapolation_probability"] = None
    else:
        baseline_loss, _ = integrate_damage_curve_loss(
            fitted_model=fitted_models[design_model],
            asset_value=protected_asset_value,
            wall_top_elevation_m=coast_elevation_m,
            sea_level_rise_m=sea_level_rise_m,
            damage_curve=damage_curve,
        )
        loss, extrapolated_probability = integrate_damage_curve_loss(
            fitted_model=fitted_models[design_model],
            asset_value=protected_asset_value,
            wall_top_elevation_m=actual_wall_top,
            sea_level_rise_m=sea_level_rise_m,
            damage_curve=damage_curve,
        )
        result["expected_annual_flood_loss"] = None if model_limited else loss
        result["assumed_asset_loss_fraction"] = None
        result["loss_method"] = "User-supplied depth-damage curve"
        result["damage_curve_source"] = damage_curve_source or "Uploaded curve"
        result["damage_curve_max_depth_m"] = float(
            damage_curve["depth_above_wall_m"].max()
        )
        result["tail_loss_extrapolation_probability"] = (
            None if model_limited else extrapolated_probability
        )
    result["baseline_expected_annual_flood_loss"] = float(baseline_loss)
    if model_limited:
        result["avoided_annual_flood_loss"] = None
        result["present_value_avoided_flood_loss"] = None
        result["net_present_value"] = None
        result["benefit_cost_ratio"] = None
    else:
        avoided_annual_loss = max(
            0.0, float(baseline_loss) - result["expected_annual_flood_loss"]
        )
        present_value = _discounted_value_of_annual_savings(
            avoided_annual_loss, asset_life_years, discount_rate
        )
        result["avoided_annual_flood_loss"] = avoided_annual_loss
        result["present_value_avoided_flood_loss"] = present_value
        result["net_present_value"] = present_value - result["construction_cost"]
        result["benefit_cost_ratio"] = (
            present_value / result["construction_cost"]
            if result["construction_cost"] > 0
            else None
        )
    result["asset_life_years"] = int(asset_life_years)
    result["discount_rate"] = float(discount_rate)
    result["risk_level"] = (
        "Model-limited"
        if result["wall_exceeds_model_endpoint"]
        else classify_screening_risk(probability)
    )
    return result


def optimize_protection_height(
    fitted_models: dict[str, dict],
    design_model: str,
    target_return_period: int,
    coast_elevation_m: float,
    freeboard_m: float,
    sea_level_rise_m: float,
    wall_length_m: float,
    construction_cost_per_m2: float,
    minimum_height_m: float = 3.0,
    maximum_height_m: float = 15.0,
    step_m: float = 0.1,
) -> dict:
    """Find the smallest tested wall height meeting a return-period target."""
    if step_m <= 0 or maximum_height_m < minimum_height_m:
        raise ValueError("Optimization height range and step must be positive.")
    annual_maximum_water_level_m = return_level_for_model(
        fitted_models[design_model], target_return_period
    )
    required_height = max(
        0.0,
        annual_maximum_water_level_m
        + sea_level_rise_m
        + freeboard_m
        - coast_elevation_m,
    )
    heights = np.arange(
        minimum_height_m,
        maximum_height_m + step_m / 2,
        step_m,
    )
    feasible = heights[heights >= required_height]
    selected_height = float(feasible[0]) if len(feasible) else None
    cost = (
        wall_length_m * selected_height * construction_cost_per_m2
        if selected_height is not None and selected_height > 0
        else 0.0
    )
    endpoint = upper_endpoint_for_model(fitted_models[design_model])
    evaluated_height = selected_height if selected_height is not None else required_height
    threshold_for_model = (
        coast_elevation_m + evaluated_height - sea_level_rise_m
    )
    model_limited = bool(np.isfinite(endpoint) and threshold_for_model >= endpoint)
    return {
        "target_return_period_years": int(target_return_period),
        "required_height_m": float(required_height),
        "optimized_height_m": selected_height,
        "construction_cost": float(cost),
        "feasible": selected_height is not None,
        "tested_minimum_height_m": float(minimum_height_m),
        "tested_maximum_height_m": float(maximum_height_m),
        "step_m": float(step_m),
        "model_limited": model_limited,
        "model_upper_endpoint_m": endpoint if np.isfinite(endpoint) else None,
        "wall_threshold_for_model_m": float(threshold_for_model),
    }


def build_protection_scenarios(
    fitted_models: dict[str, dict],
    return_periods: list[int] | tuple[int, ...],
    design_model: str,
    coast_elevation_m: float,
    freeboard_m: float,
    sea_level_rise_m: float,
    wall_length_m: float,
    construction_cost_per_m2: float,
) -> pd.DataFrame:
    model = fitted_models[design_model]
    rows = [
        _single_scenario(
            annual_maximum_water_level_m=return_level_for_model(model, period),
            return_period=period,
            coast_elevation_m=coast_elevation_m,
            freeboard_m=freeboard_m,
            sea_level_rise_m=sea_level_rise_m,
            wall_length_m=wall_length_m,
            construction_cost_per_m2=construction_cost_per_m2,
        )
        for period in return_periods
    ]
    return pd.DataFrame(rows)
