from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from modules.data_processing import (
    clean_water_level_data,
    infer_quality_flag_column,
)
from modules.economics import (
    calculate_project_metrics,
    classify_screening_risk,
    integrate_damage_curve_loss,
    optimize_protection_height,
    validate_damage_curve,
)
from modules.extreme_value import (
    annual_maxima,
    fit_extreme_value_models,
    return_level_table,
    select_best_model,
)
from modules.visualizations import historical_water_level_chart


def quality_fixture() -> pd.DataFrame:
    dates = pd.date_range("2000-01-01", periods=24, freq="D")
    levels = [1.0 + index * 0.01 for index in range(len(dates))]
    flags = ["G"] * len(dates)
    levels[5], flags[5] = 2.0, "S"
    levels[10], flags[10] = 7.8, "O"
    levels[11], flags[11] = 9.9, "M"
    return pd.DataFrame(
        {
            "timestamp": dates.astype(str),
            "water_level_m": levels,
            "quality_flag": flags,
        }
    )


class QualityFlagTests(unittest.TestCase):
    def test_m_is_excluded_s_is_kept_and_o_is_user_controlled(self) -> None:
        frame = quality_fixture()
        inferred = infer_quality_flag_column(frame)
        self.assertEqual(inferred, "quality_flag")

        excluded, summary, flagged = clean_water_level_data(
            frame,
            "timestamp",
            "water_level_m",
            "m",
            quality_flag_col=inferred,
            include_suspect=False,
        )
        included, included_summary, _ = clean_water_level_data(
            frame,
            "timestamp",
            "water_level_m",
            "m",
            quality_flag_col=inferred,
            include_suspect=True,
        )

        self.assertNotIn("M", excluded["quality_flag"].tolist())
        self.assertIn("S", excluded["quality_flag"].tolist())
        self.assertNotIn("O", excluded["quality_flag"].tolist())
        self.assertIn("O", included["quality_flag"].tolist())
        self.assertEqual(summary["missing_observations"], 1)
        self.assertEqual(summary["suspect_outlier_observations"], 1)
        self.assertEqual(summary["rows_excluded_suspect"], 1)
        self.assertEqual(included_summary["suspect_rows_included"], 1)
        self.assertEqual(summary["quality_score"], 91.7)
        self.assertEqual(set(flagged["quality_flag"]), {"S", "O"})

    def test_unknown_quality_flags_are_conservatively_treated_as_o(self) -> None:
        frame = quality_fixture()
        frame.loc[0, "quality_flag"] = "X"
        cleaned, summary, _ = clean_water_level_data(
            frame,
            "timestamp",
            "water_level_m",
            "m",
            quality_flag_col="quality_flag",
            include_suspect=False,
        )
        self.assertEqual(summary["unknown_quality_flags"], 1)
        self.assertNotIn(pd.Timestamp("2000-01-01"), cleaned["timestamp"].tolist())
        self.assertEqual(summary["rows_excluded_suspect"], 2)

    def test_missing_values_are_never_imputed_into_statistics(self) -> None:
        frame = quality_fixture().drop(columns="quality_flag")
        frame.loc[3, "water_level_m"] = np.nan
        cleaned, summary, _ = clean_water_level_data(
            frame,
            "timestamp",
            "water_level_m",
            "m",
        )
        self.assertEqual(summary["missing_observations"], 1)
        self.assertEqual(summary["missing_values_handled"], 1)
        self.assertNotIn(pd.Timestamp("2000-01-04"), cleaned["timestamp"].tolist())


class ExtremeValueAndRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Fixed synthetic annual maxima keep model tests independent of demo CSV files.
        annual_levels = [
            1.42, 1.61, 1.53, 1.89, 1.74, 1.48, 1.96, 1.69, 1.82, 1.57,
            2.03, 1.73, 1.50, 1.92, 1.65, 2.16, 1.77, 1.68, 1.89, 1.56,
            2.12, 1.79, 1.64, 1.97, 1.71, 2.28, 1.86, 2.04, 1.75, 2.19,
            1.68, 1.93, 1.60, 2.31, 1.83, 1.55, 2.07, 1.76, 2.21, 1.66,
            1.98, 1.72, 2.39, 1.87,
        ]
        annual_input = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "1980-01-01", periods=len(annual_levels), freq="YS"
                ),
                "water_level_m": annual_levels,
            }
        )
        cls.annual = annual_maxima(annual_input)
        cls.models = fit_extreme_value_models(
            cls.annual["water_level_m"].to_numpy()
        )

    def test_annual_maxima_identifies_incomplete_hourly_year(self) -> None:
        timestamps = pd.date_range(
            "2018-01-01", "2021-01-01", freq="h", inclusive="left"
        )
        keep = ~(
            (timestamps >= pd.Timestamp("2019-12-30"))
            & (timestamps < pd.Timestamp("2020-01-01"))
        )
        levels = 1.5 + np.sin(np.arange(len(timestamps)) / 100.0)
        levels += np.repeat([0.0, 0.02, 0.04], [8760, 8760, 8784])
        cleaned = pd.DataFrame(
            {
                "timestamp": timestamps[keep],
                "water_level_m": levels[keep],
            }
        )
        maxima = annual_maxima(cleaned)
        incomplete = maxima.set_index("year")["partial_year"]
        self.assertFalse(bool(incomplete.loc[2018]))
        self.assertTrue(bool(incomplete.loc[2019]))
        self.assertFalse(bool(incomplete.loc[2020]))
        coverage = maxima.set_index("year")
        self.assertEqual(int(coverage.loc[2019, "expected_observations"]), 8760)
        self.assertAlmostEqual(float(coverage.loc[2019, "coverage_pct"]), 99.452, places=2)

    def test_model_comparison_and_requested_return_periods(self) -> None:
        for model in self.models.values():
            self.assertTrue(np.isfinite(model["aic"]))
            self.assertTrue(np.isfinite(model["bic"]))
            self.assertTrue(np.isfinite(model["rmse"]))
        self.assertIn(select_best_model(self.models), {"GEV", "Gumbel"})
        levels = return_level_table(self.models, [10, 25, 50, 100, 500])
        self.assertEqual(levels["return_period_years"].tolist(), [10, 25, 50, 100, 500])

    def test_risk_and_height_optimizer_return_valid_results(self) -> None:
        recommendation = calculate_project_metrics(
            fitted_models=self.models,
            design_model="Gumbel",
            design_return_period=100,
            coast_elevation_m=0.5,
            freeboard_m=0.5,
            sea_level_rise_m=0.3,
            wall_length_m=1000,
            construction_cost_per_m2=1500,
            protected_asset_value=10_000_000,
            asset_loss_fraction=0.1,
        )
        self.assertGreaterEqual(recommendation["annual_overtopping_probability"], 0)
        self.assertLessEqual(recommendation["annual_overtopping_probability"], 1)
        self.assertGreaterEqual(recommendation["expected_annual_flood_loss"], 0)
        self.assertLessEqual(
            recommendation["expected_annual_flood_loss"],
            recommendation["baseline_expected_annual_flood_loss"],
        )
        self.assertAlmostEqual(
            recommendation["construction_cost"],
            1000 * recommendation["wall_height_m"] * 1500,
        )
        self.assertAlmostEqual(
            recommendation["benefit_cost_ratio"],
            recommendation["present_value_avoided_flood_loss"]
            / recommendation["construction_cost"],
        )
        self.assertIn(
            recommendation["risk_level"],
            {"Low", "Moderate", "High", "Extreme", "Model-limited"},
        )
        self.assertEqual(classify_screening_risk(0.0), "Low")

        bounded_models = dict(self.models)
        bounded_models["GEV"] = {
            **self.models["GEV"],
            "parameters": (0.5, 1.0, 0.2),
        }
        endpoint_limited = calculate_project_metrics(
            fitted_models=bounded_models,
            design_model="GEV",
            design_return_period=100,
            coast_elevation_m=100.0,
            freeboard_m=0.0,
            sea_level_rise_m=0.0,
            wall_length_m=1000,
            construction_cost_per_m2=1500,
            protected_asset_value=10_000_000,
            asset_loss_fraction=0.1,
        )
        self.assertTrue(endpoint_limited["wall_exceeds_model_endpoint"])
        self.assertEqual(endpoint_limited["risk_level"], "Model-limited")
        self.assertIsNone(endpoint_limited["annual_overtopping_probability"])
        self.assertIsNone(endpoint_limited["expected_annual_flood_loss"])
        self.assertIsNone(endpoint_limited["benefit_cost_ratio"])
        self.assertIsNone(endpoint_limited["net_present_value"])

        result = optimize_protection_height(
            self.models,
            "GEV",
            100,
            0.5,
            0.5,
            0.3,
            1000,
            15000,
        )
        self.assertGreaterEqual(result["required_height_m"], 0)
        if result["feasible"]:
            self.assertGreaterEqual(result["optimized_height_m"], 3.0)
            self.assertLessEqual(result["optimized_height_m"], 15.0)

        limited_result = optimize_protection_height(
            bounded_models,
            "GEV",
            100,
            100.0,
            0.0,
            0.0,
            1000,
            1500,
        )
        self.assertTrue(limited_result["model_limited"])

    def test_site_damage_curve_integrates_loss_and_rejects_invalid_curves(self) -> None:
        curve = validate_damage_curve(
            pd.DataFrame(
                {
                    "depth_above_wall_m": [0.0, 0.5, 1.0, 2.0],
                    "damage_fraction": [0.0, 0.1, 0.4, 1.0],
                }
            )
        )
        loss_at_low_wall, tail_probability = integrate_damage_curve_loss(
            self.models["GEV"],
            asset_value=1_000_000,
            wall_top_elevation_m=2.0,
            sea_level_rise_m=0.3,
            damage_curve=curve,
            quantile_points=1000,
        )
        loss_at_high_wall, _ = integrate_damage_curve_loss(
            self.models["GEV"],
            asset_value=1_000_000,
            wall_top_elevation_m=3.0,
            sea_level_rise_m=0.3,
            damage_curve=curve,
            quantile_points=1000,
        )
        self.assertGreaterEqual(loss_at_low_wall, loss_at_high_wall)
        self.assertGreaterEqual(loss_at_high_wall, 0)
        self.assertLessEqual(loss_at_low_wall, 1_000_000)
        self.assertGreaterEqual(tail_probability, 0)
        self.assertLessEqual(tail_probability, 1)

        project = calculate_project_metrics(
            fitted_models=self.models,
            design_model="Gumbel",
            design_return_period=100,
            coast_elevation_m=0.5,
            freeboard_m=0.5,
            sea_level_rise_m=0.3,
            wall_length_m=1000,
            construction_cost_per_m2=1500,
            protected_asset_value=1_000_000,
            damage_curve=curve,
            damage_curve_source="local-curve.csv",
        )
        self.assertEqual(project["loss_method"], "User-supplied depth-damage curve")
        self.assertEqual(project["damage_curve_source"], "local-curve.csv")
        self.assertIsNone(project["assumed_asset_loss_fraction"])
        self.assertGreaterEqual(project["expected_annual_flood_loss"], 0)
        self.assertLessEqual(project["expected_annual_flood_loss"], 1_000_000)
        self.assertLessEqual(
            project["expected_annual_flood_loss"],
            project["baseline_expected_annual_flood_loss"],
        )

        invalid_curve = pd.DataFrame(
            {
                "depth_above_wall_m": [0.0, 1.0, 2.0],
                "damage_fraction": [0.0, 0.8, 0.5],
            }
        )
        with self.assertRaises(ValueError):
            validate_damage_curve(invalid_curve)

    def test_historical_chart_highlights_storm_events_and_samples_points(self) -> None:
        cleaned = pd.DataFrame(
            {
                "timestamp": pd.date_range("2000-01-01", periods=100_000, freq="min"),
                "water_level_m": np.linspace(0.5, 1.5, 100_000),
                "quality_flag": ["G"] * 100_000,
            }
        )
        events = pd.DataFrame(
            {
                "timestamp": [cleaned.loc[10, "timestamp"]],
                "water_level_m": [2.0],
                "quality_flag": ["S"],
                "outlier_flag": [False],
                "included_in_analysis": [True],
            }
        )
        chart = historical_water_level_chart(cleaned, events)
        self.assertLessEqual(len(chart.data[0].x), 2500)
        self.assertTrue(any(trace.name == "Storm event (S)" for trace in chart.data))


if __name__ == "__main__":
    unittest.main()
