"""Tests for clinops.temporal module."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from clinops.temporal import (
    CohortAligner,
    ImputationStrategy,
    Imputer,
    LagFeatureBuilder,
    TemporalWindower,
)


def make_vitals_df(n_patients=3, n_hours=48, freq_minutes=60) -> pd.DataFrame:
    """Generate synthetic ICU vitals DataFrame for testing."""
    rows = []
    base_time = datetime(2023, 1, 1)
    for pid in range(1, n_patients + 1):
        for h in range(0, n_hours * 60, freq_minutes):
            rows.append(
                {
                    "subject_id": pid,
                    "charttime": base_time + timedelta(minutes=h),
                    "heart_rate": 70 + np.random.normal(0, 5),
                    "spo2": 97 + np.random.normal(0, 1),
                    "resp_rate": 16 + np.random.normal(0, 2),
                }
            )
    return pd.DataFrame(rows)


def _make_long_df(n_items: int = 2, n_hours: int = 6) -> pd.DataFrame:
    """
    Build a minimal long-format DataFrame with multiple itemids so that
    pd.pivot_table() produces a named columns axis that needs clearing.
    """
    base = datetime(2023, 1, 1)
    item_ids = [220045 + i for i in range(n_items)]
    rows = [
        {
            "subject_id": 1,
            "charttime": base + timedelta(hours=h),
            "itemid": item_id,
            "valuenum": float(70 + h),
        }
        for h in range(n_hours)
        for item_id in item_ids
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TemporalWindower tests
# ---------------------------------------------------------------------------


class TestTemporalWindower:
    def test_basic_windowing(self):
        df = make_vitals_df(n_patients=2, n_hours=24, freq_minutes=60)
        windower = TemporalWindower(window_hours=6, step_hours=6)
        result = windower.fit_transform(
            df, id_col="subject_id", time_col="charttime", feature_cols=["heart_rate", "spo2"]
        )
        assert len(result) > 0
        assert "window_start" in result.columns
        assert "heart_rate" in result.columns
        assert "spo2" in result.columns

    def test_overlapping_windows(self):
        df = make_vitals_df(n_patients=1, n_hours=24)
        w_tumbling = TemporalWindower(window_hours=6, step_hours=6)
        w_sliding = TemporalWindower(window_hours=6, step_hours=3)
        r_tumbling = w_tumbling.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        r_sliding = w_sliding.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert len(r_sliding) >= len(r_tumbling)

    def test_min_observations_filter(self):
        df = make_vitals_df(n_patients=1, n_hours=6, freq_minutes=60)
        windower = TemporalWindower(window_hours=1, step_hours=1, min_observations=10)
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        # Each 1h window has only 1 observation, all should be filtered
        assert len(result) == 0

    def test_custom_aggregation(self):
        df = make_vitals_df(n_patients=1, n_hours=12)
        windower = TemporalWindower(
            window_hours=6, step_hours=6, aggregations={"heart_rate": "max", "spo2": "min"}
        )
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate", "spo2"])
        assert len(result) > 0

    def test_empty_result_on_no_coverage(self):
        df = make_vitals_df(n_patients=1, n_hours=1, freq_minutes=60)
        windower = TemporalWindower(window_hours=24, step_hours=24, min_observations=20)
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert len(result) == 0

    def test_multi_patient_independence(self):
        df = make_vitals_df(n_patients=5, n_hours=24)
        windower = TemporalWindower(window_hours=6, step_hours=6)
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert result["subject_id"].nunique() == 5

    def test_long_format_pivot_produces_wide_output(self):
        base = datetime(2023, 1, 1)
        rows = []
        for h in range(12):
            t = base + timedelta(hours=h)
            rows.append({"subject_id": 1, "charttime": t, "itemid": 220045, "valuenum": 70.0 + h})
            rows.append({"subject_id": 1, "charttime": t, "itemid": 220277, "valuenum": 97.0})
        df = pd.DataFrame(rows)
        windower = TemporalWindower(window_hours=6, step_hours=6)
        result = windower.fit_transform(
            df,
            id_col="subject_id",
            time_col="charttime",
            item_col="itemid",
            value_col="valuenum",
        )
        assert len(result) > 0
        col_names = [str(c) for c in result.columns]
        assert "220045" in col_names or 220045 in result.columns

    def test_pivot_long_to_wide_clears_columns_name(self):
        """
        pd.pivot_table(..., columns="itemid") sets columns.name = "itemid".
        _pivot_long_to_wide() must clear it to None.

        The original test called fit_transform() and checked result.columns.name,
        but fit_transform() builds its output via pd.DataFrame(list_of_dicts) whose
        columns.name is always None — the pivot output is fully consumed before the
        final DataFrame is created. This test calls _pivot_long_to_wide() directly
        so it will fail if the `pivoted.columns.name = None` line is removed.
        """
        df = _make_long_df(n_items=3)
        windower = TemporalWindower(window_hours=6, step_hours=6)

        pivoted = windower._pivot_long_to_wide(
            df,
            id_col="subject_id",
            time_col="charttime",
            item_col="itemid",
            value_col="valuenum",
        )

        assert pivoted.columns.name is None, (
            f"Expected columns.name=None after _pivot_long_to_wide(), "
            f"got {pivoted.columns.name!r}. "
            f"The line `pivoted.columns.name = None` may have been removed."
        )

    def test_pivot_preserves_all_item_columns(self):
        """
        Sanity: pivoted output has one column per unique itemid.
        Ensures the pivot actually ran and columns.name = None
        isn't just from an early return or passthrough.
        """
        n_items = 4
        df = _make_long_df(n_items=n_items)
        windower = TemporalWindower(window_hours=6, step_hours=6)

        pivoted = windower._pivot_long_to_wide(
            df,
            id_col="subject_id",
            time_col="charttime",
            item_col="itemid",
            value_col="valuenum",
        )

        assert pivoted.columns.name is None
        feature_cols = [c for c in pivoted.columns if c not in ("subject_id", "charttime")]
        assert len(feature_cols) == n_items, (
            f"Expected {n_items} feature columns, got: {feature_cols}"
        )

    def test_pivot_columns_name_none_survives_reset_index(self):
        """
        reset_index() is called inside _pivot_long_to_wide() after the pivot.
        Verify that columns.name = None is set AFTER reset_index() (which can
        re-introduce a named axis), not before, and that index columns are
        restored as regular columns.
        """
        df = _make_long_df(n_items=2)
        windower = TemporalWindower(window_hours=6, step_hours=6)

        pivoted = windower._pivot_long_to_wide(
            df,
            id_col="subject_id",
            time_col="charttime",
            item_col="itemid",
            value_col="valuenum",
        )

        assert pivoted.columns.name is None
        assert "subject_id" in pivoted.columns
        assert "charttime" in pivoted.columns

    def test_feature_cols_auto_detected(self):
        base = datetime(2023, 1, 1)
        df = pd.DataFrame(
            {
                "subject_id": [1] * 6,
                "charttime": [base + timedelta(hours=h) for h in range(6)],
                "heart_rate": [70.0] * 6,
                "spo2": [97.0] * 6,
            }
        )
        windower = TemporalWindower(window_hours=6, step_hours=6)
        result = windower.fit_transform(df, id_col="subject_id", time_col="charttime")
        assert "heart_rate" in result.columns
        assert "spo2" in result.columns

    def test_missing_feature_col_produces_nan(self, caplog):
        base = datetime(2023, 1, 1)
        df = pd.DataFrame(
            {
                "subject_id": [1] * 6,
                "charttime": [base + timedelta(hours=h) for h in range(6)],
                "heart_rate": [70.0] * 6,
            }
        )
        windower = TemporalWindower(window_hours=6, step_hours=6)
        result = windower.fit_transform(
            df,
            id_col="subject_id",
            time_col="charttime",
            feature_cols=["heart_rate", "nonexistent"],
        )
        assert "nonexistent" in result.columns
        assert result["nonexistent"].isna().all()
        assert "['nonexistent']" in caplog.text

    def test_all_nan_feature_within_window_gives_nan(self):
        base = datetime(2023, 1, 1)
        df = pd.DataFrame(
            {
                "subject_id": [1, 1, 1],
                "charttime": [base + timedelta(hours=h) for h in range(3)],
                "heart_rate": [np.nan, np.nan, np.nan],
            }
        )
        windower = TemporalWindower(window_hours=6, step_hours=6, min_observations=1)
        result = windower.fit_transform(
            df, id_col="subject_id", time_col="charttime", feature_cols=["heart_rate"]
        )
        assert result["heart_rate"].isna().all()

    def test_callable_aggregation(self):
        df = make_vitals_df(n_patients=1, n_hours=12)
        windower = TemporalWindower(
            window_hours=6,
            step_hours=6,
            aggregations={"heart_rate": lambda s: s.quantile(0.9)},
        )
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert len(result) > 0
        assert pd.notna(result["heart_rate"].iloc[0])

    def test_median_aggregation(self):
        base = datetime(2023, 1, 1)
        df = pd.DataFrame(
            {
                "subject_id": [1, 1, 1],
                "charttime": [base + timedelta(hours=h) for h in range(3)],
                "heart_rate": [70.0, 80.0, 90.0],
            }
        )
        windower = TemporalWindower(
            window_hours=6, step_hours=6, aggregations={"heart_rate": "median"}
        )
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert result["heart_rate"].iloc[0] == pytest.approx(80.0)

    def test_last_aggregation(self):
        base = datetime(2023, 1, 1)
        df = pd.DataFrame(
            {
                "subject_id": [1, 1, 1],
                "charttime": [base + timedelta(hours=h) for h in range(3)],
                "heart_rate": [70.0, 75.0, 80.0],
            }
        )
        windower = TemporalWindower(
            window_hours=6, step_hours=6, aggregations={"heart_rate": "last"}
        )
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert result["heart_rate"].iloc[0] == pytest.approx(80.0)

    def test_first_aggregation(self):
        base = datetime(2023, 1, 1)
        df = pd.DataFrame(
            {
                "subject_id": [1, 1, 1],
                "charttime": [base + timedelta(hours=h) for h in range(3)],
                "heart_rate": [70.0, 75.0, 80.0],
            }
        )
        windower = TemporalWindower(
            window_hours=6, step_hours=6, aggregations={"heart_rate": "first"}
        )
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert result["heart_rate"].iloc[0] == pytest.approx(70.0)

    def test_unknown_aggregation_raises(self):
        # "p95" used to fall back to the mean without a word.
        with pytest.raises(ValueError, match="Unknown aggregation"):
            TemporalWindower(window_hours=6, step_hours=6, aggregations={"heart_rate": "p95"})

    def test_label_col_extracted_as_last_value(self):
        base = datetime(2023, 1, 1)
        df = pd.DataFrame(
            {
                "subject_id": [1] * 4,
                "charttime": [base + timedelta(hours=h) for h in range(4)],
                "heart_rate": [70.0] * 4,
                "outcome": [0, 0, 0, 1],
            }
        )
        windower = TemporalWindower(window_hours=6, step_hours=6, label_col="outcome")
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert "label" in result.columns
        assert result["label"].iloc[0] == pytest.approx(1)

    def test_custom_label_fn_applied(self):
        base = datetime(2023, 1, 1)
        df = pd.DataFrame(
            {
                "subject_id": [1] * 4,
                "charttime": [base + timedelta(hours=h) for h in range(4)],
                "heart_rate": [70.0] * 4,
                "outcome": [0, 1, 0, 1],
            }
        )
        windower = TemporalWindower(
            window_hours=6,
            step_hours=6,
            label_col="outcome",
            label_fn=lambda s: int(s.max()),
        )
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert result["label"].iloc[0] == 1

    def test_label_col_all_nan_gives_nan_label(self):
        base = datetime(2023, 1, 1)
        df = pd.DataFrame(
            {
                "subject_id": [1] * 4,
                "charttime": [base + timedelta(hours=h) for h in range(4)],
                "heart_rate": [70.0] * 4,
                "outcome": [np.nan, np.nan, np.nan, np.nan],
            }
        )
        windower = TemporalWindower(window_hours=6, step_hours=6, label_col="outcome")
        result = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert "label" in result.columns
        assert result["label"].isna().all()


# ---------------------------------------------------------------------------
# Imputer tests
# ---------------------------------------------------------------------------


class TestImputer:
    def test_forward_fill(self):
        df = pd.DataFrame({"hr": [70.0, np.nan, np.nan, 75.0]})
        imputed = Imputer(ImputationStrategy.FORWARD_FILL).fit_transform(df)
        assert imputed["hr"].isna().sum() == 0
        assert imputed["hr"].iloc[1] == 70.0

    def test_backward_fill(self):
        df = pd.DataFrame({"hr": [np.nan, np.nan, 75.0, 80.0]})
        imputed = Imputer(ImputationStrategy.BACKWARD_FILL).fit_transform(df)
        assert imputed["hr"].isna().sum() == 0
        assert imputed["hr"].iloc[0] == 75.0

    def test_linear_interpolation(self):
        df = pd.DataFrame({"hr": [60.0, np.nan, 80.0]})
        imputed = Imputer(ImputationStrategy.LINEAR).fit_transform(df)
        assert imputed["hr"].iloc[1] == pytest.approx(70.0)

    def test_mean_imputation(self):
        df = pd.DataFrame({"hr": [60.0, 80.0, 70.0]})
        imputer = Imputer(ImputationStrategy.MEAN)
        imputer.fit(df)
        test_df = pd.DataFrame({"hr": [np.nan, 75.0]})
        result = imputer.transform(test_df)
        assert result["hr"].iloc[0] == pytest.approx(70.0)

    def test_indicator_strategy(self):
        df = pd.DataFrame({"hr": [70.0, np.nan, 75.0]})
        imputed = Imputer(ImputationStrategy.INDICATOR).fit_transform(df)
        assert "hr_missing" in imputed.columns
        assert imputed["hr_missing"].iloc[1] == 1
        assert imputed["hr_missing"].iloc[0] == 0
        assert imputed["hr"].isna().sum() == 0

    def test_zero_fill(self):
        df = pd.DataFrame({"count": [1.0, np.nan, 3.0]})
        imputed = Imputer(ImputationStrategy.ZERO).fit_transform(df)
        assert imputed["count"].iloc[1] == 0.0

    def test_none_strategy_leaves_nans(self):
        df = pd.DataFrame({"hr": [70.0, np.nan, 75.0]})
        imputed = Imputer(ImputationStrategy.NONE).fit_transform(df)
        assert imputed["hr"].isna().sum() == 1

    def test_per_patient_mean_stores_patient_means(self):
        df = pd.DataFrame({"subject_id": [1, 1, 2, 2], "hr": [60.0, 80.0, 90.0, 100.0]})
        imputer = Imputer(ImputationStrategy.MEAN, per_patient=True, id_col="subject_id")
        imputer.fit(df)
        assert hasattr(imputer, "_patient_means")
        assert imputer._patient_means.loc[1, "hr"] == pytest.approx(70.0)
        assert imputer._patient_means.loc[2, "hr"] == pytest.approx(95.0)

    def test_per_patient_median_stores_patient_medians(self):
        df = pd.DataFrame({"subject_id": [1, 1, 2, 2], "hr": [60.0, 80.0, 90.0, 100.0]})
        imputer = Imputer(ImputationStrategy.MEDIAN, per_patient=True, id_col="subject_id")
        imputer.fit(df)
        assert hasattr(imputer, "_patient_medians")
        assert imputer._patient_medians.loc[1, "hr"] == pytest.approx(70.0)

    def test_global_median_fit_populates_fill_values(self):
        df = pd.DataFrame({"hr": [60.0, 80.0, 100.0]})
        imputer = Imputer(ImputationStrategy.MEDIAN)
        imputer.fit(df)
        assert imputer._fill_values["hr"] == pytest.approx(80.0)

    def test_global_median_transform_uses_fitted_median(self):
        imputer = Imputer(ImputationStrategy.MEDIAN)
        imputer.fit(pd.DataFrame({"hr": [60.0, 80.0, 100.0]}))
        result = imputer.transform(pd.DataFrame({"hr": [np.nan, 75.0]}))
        assert result["hr"].iloc[0] == pytest.approx(80.0)

    def test_forward_fill_gap_exceeding_threshold_renulled(self):
        # 6h gap > 4h threshold: ffill fills NaN then gap masking re-nulls it
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 6), datetime(2023, 1, 1, 12)]
        )
        df = pd.DataFrame({"time": times, "hr": [70.0, np.nan, 80.0]})
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        assert pd.isna(result["hr"].iloc[1])

    def test_forward_fill_gap_within_threshold_kept(self):
        # 2h gap < 4h threshold: fill should persist
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 2), datetime(2023, 1, 1, 4)]
        )
        df = pd.DataFrame({"time": times, "hr": [70.0, np.nan, 80.0]})
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        assert result["hr"].iloc[1] == pytest.approx(70.0)

    def test_backward_fill_gap_exceeding_threshold_renulled(self):
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 6), datetime(2023, 1, 1, 12)]
        )
        df = pd.DataFrame({"time": times, "hr": [np.nan, np.nan, 80.0]})
        imputer = Imputer(ImputationStrategy.BACKWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        assert pd.isna(result["hr"].iloc[0])
        assert pd.isna(result["hr"].iloc[1])

    def test_backward_fill_gap_within_threshold_kept(self):
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 2), datetime(2023, 1, 1, 4)]
        )
        df = pd.DataFrame({"time": times, "hr": [np.nan, np.nan, 80.0]})
        imputer = Imputer(ImputationStrategy.BACKWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        assert result["hr"].iloc[0] == pytest.approx(80.0)

    @pytest.mark.parametrize("strategy", [ImputationStrategy.MEAN, ImputationStrategy.MEDIAN])
    def test_unfitted_mean_median_raise(self, strategy):
        # Never compute the statistic from the data being imputed (pyOpenSci #41).
        with pytest.raises(RuntimeError, match="not fitted"):
            Imputer(strategy).transform(pd.DataFrame({"hr": [60.0, np.nan, 80.0]}))

    def test_fit_transform_fits_on_the_given_data(self):
        result = Imputer(ImputationStrategy.MEAN).fit_transform(
            pd.DataFrame({"hr": [60.0, np.nan, 80.0]})
        )
        assert result["hr"].iloc[1] == pytest.approx(70.0)

    @pytest.mark.parametrize(
        "strategy", [ImputationStrategy.BACKWARD_FILL, ImputationStrategy.LINEAR]
    )
    def test_future_looking_strategies_warn(self, strategy):
        with pytest.warns(UserWarning, match="future information"):
            Imputer(strategy)

    def test_median_fitted_uses_stored_fill_values(self):
        imputer = Imputer(ImputationStrategy.MEDIAN)
        imputer.fit(pd.DataFrame({"hr": [60.0, 80.0, 100.0]}))
        result = imputer.transform(pd.DataFrame({"hr": [np.nan]}))
        assert result["hr"].iloc[0] == pytest.approx(80.0)

    def test_max_gap_hours_raises_when_time_col_absent_from_df(self):
        # Silently skipping the limit would fill across gaps of any length.
        df = pd.DataFrame({"hr": [70.0, np.nan, 80.0]})
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=1, time_col="charttime")
        with pytest.raises(ValueError, match="charttime"):
            imputer.fit_transform(df)

    def test_max_gap_hours_requires_time_col(self):
        with pytest.raises(ValueError, match="time_col"):
            Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=1)

    def test_originally_non_null_values_not_masked(self):
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 6), datetime(2023, 1, 1, 12)]
        )
        df = pd.DataFrame({"time": times, "hr": [70.0, 75.0, 80.0]})  # no NaNs
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        assert result["hr"].iloc[1] == pytest.approx(75.0)  # original value preserved

    def test_forward_fill_gap_masking_correct_on_unsorted_input(self):
        # Rows delivered in reverse chronological order.
        # Gap masking must apply correctly (based on sorted time gaps) AND
        # the result must come back in the original input order.
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 12), datetime(2023, 1, 1, 6), datetime(2023, 1, 1, 0)]
        )
        df = pd.DataFrame({"time": times, "hr": [80.0, np.nan, 70.0]})  # reversed order
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        # Input order preserved: row 0=12:00, row 1=06:00, row 2=00:00
        assert result["time"].iloc[0] == pd.Timestamp("2023-01-01 12:00")
        assert result["time"].iloc[1] == pd.Timestamp("2023-01-01 06:00")
        assert result["time"].iloc[2] == pd.Timestamp("2023-01-01 00:00")
        # Gap masking: 06:00 NaN has 6h gap from 00:00 > 4h → stays NaN
        assert result["hr"].iloc[0] == pytest.approx(80.0)  # 12:00 — original
        assert pd.isna(result["hr"].iloc[1])  # 06:00 — gap too large, re-nulled
        assert result["hr"].iloc[2] == pytest.approx(70.0)  # 00:00 — original

    def test_forward_fill_gap_within_threshold_correct_on_unsorted_input(self):
        # Same unsorted setup but gap is within threshold — fill should persist.
        # Input order must be preserved in the result.
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 4), datetime(2023, 1, 1, 2), datetime(2023, 1, 1, 0)]
        )
        df = pd.DataFrame({"time": times, "hr": [80.0, np.nan, 70.0]})  # reversed
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        # Input order preserved: row 0=04:00, row 1=02:00, row 2=00:00
        assert result["time"].iloc[0] == pd.Timestamp("2023-01-01 04:00")
        assert result["time"].iloc[1] == pd.Timestamp("2023-01-01 02:00")
        assert result["time"].iloc[2] == pd.Timestamp("2023-01-01 00:00")
        assert result["hr"].iloc[0] == pytest.approx(80.0)  # 04:00 — original
        assert result["hr"].iloc[1] == pytest.approx(70.0)  # 02:00 — filled (2h < 4h)
        assert result["hr"].iloc[2] == pytest.approx(70.0)  # 00:00 — original

    def test_backward_fill_gap_masking_correct_on_unsorted_input(self):
        # Rows delivered in reverse chronological order.
        # Gap masking must apply correctly AND result must come back in input order.
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 12), datetime(2023, 1, 1, 6), datetime(2023, 1, 1, 0)]
        )
        df = pd.DataFrame({"time": times, "hr": [80.0, np.nan, np.nan]})  # reversed
        imputer = Imputer(ImputationStrategy.BACKWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        # Input order preserved: row 0=12:00, row 1=06:00, row 2=00:00
        assert result["time"].iloc[0] == pd.Timestamp("2023-01-01 12:00")
        assert result["time"].iloc[1] == pd.Timestamp("2023-01-01 06:00")
        assert result["time"].iloc[2] == pd.Timestamp("2023-01-01 00:00")
        # Both NaNs: 06:00 is 6h from 12:00 > 4h → stays NaN;
        #            00:00 is 12h from 12:00 > 4h → stays NaN
        assert result["hr"].iloc[0] == pytest.approx(80.0)  # 12:00 — original
        assert pd.isna(result["hr"].iloc[1])  # 06:00 — gap too large
        assert pd.isna(result["hr"].iloc[2])  # 00:00 — gap too large

    def test_backward_fill_gap_within_threshold_correct_on_unsorted_input(self):
        # Gap within threshold — fill should persist. Input order must be preserved.
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 4), datetime(2023, 1, 1, 2), datetime(2023, 1, 1, 0)]
        )
        df = pd.DataFrame({"time": times, "hr": [80.0, np.nan, np.nan]})  # reversed
        imputer = Imputer(ImputationStrategy.BACKWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        # Input order preserved: row 0=04:00, row 1=02:00, row 2=00:00
        assert result["time"].iloc[0] == pd.Timestamp("2023-01-01 04:00")
        assert result["time"].iloc[1] == pd.Timestamp("2023-01-01 02:00")
        assert result["time"].iloc[2] == pd.Timestamp("2023-01-01 00:00")
        assert result["hr"].iloc[0] == pytest.approx(80.0)  # 04:00 — original
        assert result["hr"].iloc[1] == pytest.approx(80.0)  # 02:00 — filled (2h < 4h)
        assert result["hr"].iloc[2] == pytest.approx(80.0)  # 00:00 — filled (4h <= 4h)

    def test_forward_fill_gap_masking_preserves_input_row_order(self):
        # transform() must return rows in the same order they were passed in,
        # even when gap masking internally sorts by time. Before the fix,
        # sort_values() was not reversed, so callers relying on positional
        # iloc would get silently wrong results.
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 12), datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 6)]
        )
        # Input order: 12:00, 00:00, 06:00 (deliberately shuffled)
        df = pd.DataFrame({"time": times, "hr": [80.0, 70.0, np.nan]})
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        # Row 0 (12:00), row 1 (00:00), row 2 (06:00) — input order must be preserved
        assert result["time"].iloc[0] == pd.Timestamp("2023-01-01 12:00")
        assert result["time"].iloc[1] == pd.Timestamp("2023-01-01 00:00")
        assert result["time"].iloc[2] == pd.Timestamp("2023-01-01 06:00")
        # And gap masking must still work: 06:00 NaN is 6h from 00:00 > 4h → stays NaN
        assert pd.isna(result["hr"].iloc[2])

    def test_backward_fill_gap_masking_preserves_input_row_order(self):
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 12), datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 6)]
        )
        # Input order: 12:00, 00:00, 06:00 (shuffled)
        df = pd.DataFrame({"time": times, "hr": [80.0, np.nan, np.nan]})
        imputer = Imputer(ImputationStrategy.BACKWARD_FILL, max_gap_hours=4, time_col="time")
        result = imputer.fit_transform(df)
        # Row order must match input
        assert result["time"].iloc[0] == pd.Timestamp("2023-01-01 12:00")
        assert result["time"].iloc[1] == pd.Timestamp("2023-01-01 00:00")
        assert result["time"].iloc[2] == pd.Timestamp("2023-01-01 06:00")
        # 00:00 NaN: 12h from 12:00 > 4h → stays NaN; 06:00 NaN: 6h > 4h → stays NaN
        assert pd.isna(result["hr"].iloc[1])
        assert pd.isna(result["hr"].iloc[2])

    def test_max_gap_hours_zero_enables_masking_not_disables_it(self):
        # max_gap_hours=0 means "never fill across any gap" — every filled value
        # should be re-nulled. With truthiness check (if self.max_gap_hours),
        # 0 was treated as falsey and gap masking was silently skipped entirely.
        times = pd.to_datetime(
            [datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 1), datetime(2023, 1, 1, 2)]
        )
        df = pd.DataFrame({"time": times, "hr": [70.0, np.nan, 80.0]})
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=0, time_col="time")
        result = imputer.fit_transform(df)
        # Any gap > 0h means re-null: the filled NaN at 01:00 must be restored
        assert pd.isna(result["hr"].iloc[1])

    def test_forward_fill_does_not_cross_entity_boundary_with_max_gap(self):
        # Patient 1: hr=70 at 00:00, NaN at 01:00
        # Patient 2: hr=NaN at 02:00, hr=90 at 03:00
        # Without grouping, ffill would propagate patient 1's hr=70 into patient 2's NaN.
        times = pd.to_datetime(
            [
                datetime(2023, 1, 1, 0),
                datetime(2023, 1, 1, 1),
                datetime(2023, 1, 1, 2),
                datetime(2023, 1, 1, 3),
            ]
        )
        df = pd.DataFrame(
            {
                "subject_id": [1, 1, 2, 2],
                "time": times,
                "hr": [70.0, np.nan, np.nan, 90.0],
            }
        )
        imputer = Imputer(
            ImputationStrategy.FORWARD_FILL,
            max_gap_hours=4,
            time_col="time",
            id_col="subject_id",
        )
        result = imputer.fit_transform(df)
        assert result.loc[result["subject_id"] == 1, "hr"].iloc[1] == pytest.approx(70.0)
        assert pd.isna(result.loc[result["subject_id"] == 2, "hr"].iloc[0])

    def test_backward_fill_does_not_cross_entity_boundary_with_max_gap(self):
        # Patient 1: hr=NaN at 00:00, hr=80 at 01:00
        # Patient 2: hr=90 at 02:00, hr=NaN at 03:00
        # Without grouping, bfill would propagate patient 2's hr=90 into patient 1's NaN.
        times = pd.to_datetime(
            [
                datetime(2023, 1, 1, 0),
                datetime(2023, 1, 1, 1),
                datetime(2023, 1, 1, 2),
                datetime(2023, 1, 1, 3),
            ]
        )
        df = pd.DataFrame(
            {
                "subject_id": [1, 1, 2, 2],
                "time": times,
                "hr": [np.nan, 80.0, 90.0, np.nan],
            }
        )
        imputer = Imputer(
            ImputationStrategy.BACKWARD_FILL,
            max_gap_hours=4,
            time_col="time",
            id_col="subject_id",
        )
        result = imputer.fit_transform(df)
        assert result.loc[result["subject_id"] == 1, "hr"].iloc[0] == pytest.approx(80.0)
        assert pd.isna(result.loc[result["subject_id"] == 2, "hr"].iloc[1])

    def test_forward_fill_without_max_gap_respects_entity_boundary(self):
        # Without max_gap_hours, ffill still should not cross entity boundaries
        # when id_col is provided.
        df = pd.DataFrame(
            {
                "subject_id": [1, 1, 2, 2],
                "hr": [70.0, np.nan, np.nan, 90.0],
            }
        )
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, id_col="subject_id")
        result = imputer.fit_transform(df)
        assert result.loc[result["subject_id"] == 1, "hr"].iloc[1] == pytest.approx(70.0)
        assert pd.isna(result.loc[result["subject_id"] == 2, "hr"].iloc[0])

    def test_backward_fill_without_max_gap_respects_entity_boundary(self):
        df = pd.DataFrame(
            {
                "subject_id": [1, 1, 2, 2],
                "hr": [np.nan, 80.0, 90.0, np.nan],
            }
        )
        imputer = Imputer(ImputationStrategy.BACKWARD_FILL, id_col="subject_id")
        result = imputer.fit_transform(df)
        assert result.loc[result["subject_id"] == 1, "hr"].iloc[0] == pytest.approx(80.0)
        assert pd.isna(result.loc[result["subject_id"] == 2, "hr"].iloc[1])


# ---------------------------------------------------------------------------
# LagFeatureBuilder tests
# ---------------------------------------------------------------------------


class TestImputerReviewRegressions:
    """Regressions reported in the pyOpenSci review (clinops#12, #13, #14)."""

    # --- #12: per-patient MEAN/MEDIAN must use fitted statistics -------------

    @pytest.mark.parametrize(
        ("strategy", "patient_1", "unseen"),
        [(ImputationStrategy.MEAN, 70.0, 85.0), (ImputationStrategy.MEDIAN, 70.0, 90.0)],
    )
    def test_per_patient_uses_fitted_stats(self, strategy, patient_1, unseen):
        train = pd.DataFrame({"subject_id": [1, 1, 2, 2], "hr": [60.0, 80.0, 100.0, 100.0]})
        test = pd.DataFrame({"subject_id": [1, 1, 3, 3], "hr": [None, 200.0, None, 10.0]})
        imputer = Imputer(strategy, per_patient=True, id_col="subject_id").fit(train)
        result = imputer.transform(test)["hr"].tolist()
        # Patient 1 gets its own training statistic; unseen patient 3 gets the
        # training-set statistic, never a value computed from the test data.
        assert result == pytest.approx([patient_1, 200.0, unseen, 10.0])

    def test_global_mean_uses_fitted_stats_not_transform_data(self):
        train = pd.DataFrame({"hr": [60.0, 80.0]})
        test = pd.DataFrame({"hr": [None, 500.0]})
        result = Imputer(ImputationStrategy.MEAN).fit(train).transform(test)
        assert result["hr"].iloc[0] == pytest.approx(70.0)

    def test_per_patient_mean_does_not_impute_id_col(self):
        train = pd.DataFrame({"subject_id": [1, 2], "hr": [60.0, 80.0]})
        imputer = Imputer(ImputationStrategy.MEAN, per_patient=True, id_col="subject_id")
        imputer.fit(train)
        assert "subject_id" not in imputer._fill_values

    def test_per_patient_requires_id_col(self):
        with pytest.raises(ValueError, match="id_col"):
            Imputer(ImputationStrategy.MEAN, per_patient=True)

    # --- #13: max_gap_hours measured from the last observation ---------------

    def _dense_lactate(self):
        t = pd.date_range("2150-01-01", periods=7, freq="h")
        return pd.DataFrame(
            {"subject_id": 1, "charttime": t, "hr": [80.0] * 7, "lactate": [4.0] + [np.nan] * 6}
        )

    def test_forward_fill_gap_limit_with_dense_rows(self):
        imp = Imputer(
            ImputationStrategy.FORWARD_FILL,
            max_gap_hours=2,
            time_col="charttime",
            id_col="subject_id",
        )
        result = imp.transform(self._dense_lactate())["lactate"].tolist()
        assert result[:3] == [4.0, 4.0, 4.0]
        assert all(np.isnan(v) for v in result[3:])

    def test_backward_fill_gap_limit_with_dense_rows(self):
        df = self._dense_lactate()
        df["lactate"] = [np.nan] * 6 + [4.0]
        imp = Imputer(ImputationStrategy.BACKWARD_FILL, max_gap_hours=2, time_col="charttime")
        result = imp.transform(df)["lactate"].tolist()
        assert all(np.isnan(v) for v in result[:4])
        assert result[4:] == [4.0, 4.0, 4.0]

    def test_gap_limit_preserves_row_order(self):
        df = self._dense_lactate().iloc[::-1].reset_index(drop=True)
        imp = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=2, time_col="charttime")
        result = imp.transform(df)
        assert result["charttime"].tolist() == df["charttime"].tolist()
        assert result["lactate"].tolist()[-3:] == [4.0, 4.0, 4.0]

    # --- #14: LINEAR respects id_col -------------------------------------------

    def test_linear_interpolates_within_patient(self):
        df = pd.DataFrame(
            {"subject_id": [1, 1, 1, 2, 2, 2], "hr": [60.0, 62.0, None, None, 120.0, 118.0]}
        )
        result = Imputer(ImputationStrategy.LINEAR, id_col="subject_id").fit_transform(df)
        # Edge values come from the same patient only.
        assert result["hr"].tolist() == pytest.approx([60.0, 62.0, 62.0, 120.0, 120.0, 118.0])

    def test_linear_without_id_col_unchanged(self):
        df = pd.DataFrame({"hr": [60.0, None, 80.0]})
        result = Imputer(ImputationStrategy.LINEAR).fit_transform(df)
        assert result["hr"].iloc[1] == pytest.approx(70.0)


class TestWindowerImputation:
    """TemporalWindower(imputation=...) must change the output (clinops#15)."""

    def _df(self):
        return pd.DataFrame(
            {
                "subject_id": [1] * 8 + [2] * 8,
                "charttime": list(pd.date_range("2150-01-01", periods=8, freq="h")) * 2,
                "hr": [80.0, 82.0, 84.0, 86.0] + [np.nan] * 4 + [np.nan] * 4 + [60.0] * 4,
                "label": [0] * 8 + [1] * 8,
            }
        )

    def _windows(self, strategy):
        w = TemporalWindower(window_hours=4, step_hours=4, imputation=strategy)
        return w.fit_transform(
            self._df(), id_col="subject_id", time_col="charttime", feature_cols=["hr"]
        )

    def test_forward_fill_carries_previous_window_within_subject(self):
        hr = self._windows(ImputationStrategy.FORWARD_FILL)["hr"].tolist()
        # Subject 2's first window stays empty: nothing is carried across subjects.
        assert hr[:2] == [83.0, 83.0]
        assert np.isnan(hr[2]) and hr[3] == 60.0

    def test_zero(self):
        hr = self._windows(ImputationStrategy.ZERO)["hr"].tolist()
        assert hr == [83.0, 0.0, 0.0, 60.0]

    def test_none_leaves_nan(self):
        hr = self._windows(ImputationStrategy.NONE)["hr"].tolist()
        assert hr[0] == 83.0 and np.isnan(hr[1]) and np.isnan(hr[2])

    def test_indicator_adds_missing_column(self):
        w = self._windows(ImputationStrategy.INDICATOR)
        assert w["hr_missing"].tolist() == [0, 1, 1, 0]

    def test_id_and_window_columns_untouched(self):
        w = self._windows(ImputationStrategy.ZERO)
        assert w["subject_id"].tolist() == [1, 1, 2, 2]
        assert w["window_start"].notna().all()

    @pytest.mark.parametrize("strategy", [ImputationStrategy.MEAN, ImputationStrategy.MEDIAN])
    def test_mean_median_rejected(self, strategy):
        with pytest.raises(ValueError, match="Imputer"):
            TemporalWindower(imputation=strategy)

    @pytest.mark.parametrize(
        "strategy", [ImputationStrategy.BACKWARD_FILL, ImputationStrategy.LINEAR]
    )
    def test_future_looking_strategies_rejected(self, strategy):
        with pytest.raises(ValueError, match="later windows"):
            TemporalWindower(imputation=strategy)


class TestLagFeatureBuilder:
    def test_lag_columns_created(self):
        df = make_vitals_df(n_patients=1, n_hours=12)
        windower = TemporalWindower(window_hours=2, step_hours=2)
        windows = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])

        builder = LagFeatureBuilder(lags=[1, 2], id_col="subject_id")
        enriched = builder.fit_transform(windows)
        assert "heart_rate_lag1" in enriched.columns
        assert "heart_rate_lag2" in enriched.columns

    def test_rolling_columns_created(self):
        df = make_vitals_df(n_patients=1, n_hours=24)
        windower = TemporalWindower(window_hours=3, step_hours=3)
        windows = windower.fit_transform(df, "subject_id", "charttime", ["heart_rate"])

        builder = LagFeatureBuilder(lags=[], rolling_windows=[4], id_col="subject_id")
        enriched = builder.fit_transform(windows)
        assert "heart_rate_roll4_mean" in enriched.columns
        assert "heart_rate_roll4_std" in enriched.columns


# ---------------------------------------------------------------------------
# CohortAligner tests
# ---------------------------------------------------------------------------


class TestCohortAligner:
    def test_basic_alignment(self):
        base = datetime(2023, 1, 1, 12, 0)
        events = pd.DataFrame(
            {
                "subject_id": [1, 1, 1, 1],
                "charttime": [
                    base - timedelta(hours=2),
                    base - timedelta(hours=1),
                    base + timedelta(hours=6),
                    base + timedelta(hours=50),  # outside window
                ],
                "heart_rate": [70, 72, 75, 80],
            }
        )
        anchors = pd.DataFrame({"subject_id": [1], "icu_intime": [base]})
        aligner = CohortAligner(anchor_col="icu_intime", max_hours_before=4, max_hours_after=24)
        aligned = aligner.align(events, anchors)
        assert len(aligned) == 3  # row at +50h excluded
        assert "hours_from_anchor" in aligned.columns
        assert aligned["hours_from_anchor"].min() >= -4
        assert aligned["hours_from_anchor"].max() <= 24


class TestCohortAlignerAnchors:
    """One anchor per id (pyOpenSci review: getting-started example with readmissions)."""

    def _events(self):
        return pd.DataFrame(
            {
                "subject_id": [1, 1, 2],
                "stay_id": [10, 11, 20],
                "charttime": pd.to_datetime(
                    ["2150-01-01 09:00", "2150-06-01 10:00", "2150-02-01 12:00"]
                ),
                "heart_rate": [80.0, 95.0, 70.0],
            }
        )

    def _stays(self):
        return pd.DataFrame(
            {
                "subject_id": [1, 1, 2],
                "stay_id": [10, 11, 20],
                "intime": pd.to_datetime(
                    ["2150-01-01 08:00", "2150-06-01 08:00", "2150-02-01 08:00"]
                ),
            }
        )

    def test_duplicate_anchor_raises_with_guidance(self):
        aligner = CohortAligner(anchor_col="intime", id_col="subject_id")
        with pytest.raises(ValueError, match=r"1 'subject_id' value.*id_col='stay_id'") as err:
            aligner.align(self._events(), self._stays())
        # The suggested fix is valid Python that can be pasted as is.
        suggestion = str(err.value).rsplit(" with ", 1)[1]
        assert suggestion == "anchor_df.sort_values('intime').drop_duplicates('subject_id')"
        compile(suggestion, "<message>", "eval")

    def test_identical_duplicate_rows_allowed(self):
        stays = pd.concat([self._stays(), self._stays()], ignore_index=True)
        aligned = CohortAligner(anchor_col="intime", id_col="stay_id").align(self._events(), stays)
        assert aligned["hours_from_anchor"].tolist() == [1.0, 2.0, 4.0]

    def test_align_per_stay(self):
        aligned = CohortAligner(anchor_col="intime", id_col="stay_id").align(
            self._events(), self._stays()
        )
        assert aligned["hours_from_anchor"].tolist() == [1.0, 2.0, 4.0]

    def test_first_stay_per_patient(self):
        first = self._stays().sort_values("intime").drop_duplicates("subject_id")
        aligned = CohortAligner(anchor_col="intime", id_col="subject_id").align(
            self._events(), first
        )
        # Patient 1's second-stay event is ~3600h after the first stay: outside 48h.
        assert aligned["stay_id"].tolist() == [10, 20]

    def test_missing_column_raises(self):
        with pytest.raises(ValueError, match=r"anchor_df is missing column\(s\) \['intime'\]"):
            CohortAligner(anchor_col="intime").align(self._events(), self._stays()[["subject_id"]])

    def test_unanchored_events_dropped_with_warning(self, caplog):
        stays = self._stays()[lambda d: d.stay_id != 20]
        with caplog.at_level("WARNING"):
            aligned = CohortAligner(anchor_col="intime", id_col="stay_id").align(
                self._events(), stays
            )
        assert 20 not in set(aligned["stay_id"])
        assert "dropping 1 events" in caplog.text


class TestLagFeatureBuilderInputs:
    """pyOpenSci #40: the ordering column is explicit and checked."""

    def _df(self, time_col="window_start"):
        return pd.DataFrame(
            {
                "subject_id": [1, 1, 1],
                time_col: pd.date_range("2150-01-01", periods=3, freq="h")[::-1],
                "hr": [3.0, 2.0, 1.0],
            }
        )

    def test_missing_time_col_raises(self):
        df = self._df().drop(columns="window_start")
        with pytest.raises(ValueError, match="window_start"):
            LagFeatureBuilder(feature_cols=["hr"]).fit_transform(df)

    def test_missing_id_col_raises(self):
        df = self._df().drop(columns="subject_id")
        with pytest.raises(ValueError, match="subject_id"):
            LagFeatureBuilder(feature_cols=["hr"]).fit_transform(df)

    def test_missing_both_columns_lists_both(self):
        df = self._df().drop(columns=["subject_id", "window_start"])
        with pytest.raises(ValueError, match=r"\['subject_id', 'window_start'\]"):
            LagFeatureBuilder(feature_cols=["hr"]).fit_transform(df)

    def test_custom_time_col_orders_rows(self):
        out = LagFeatureBuilder(lags=[1], feature_cols=["hr"], time_col="charttime").fit_transform(
            self._df("charttime")
        )
        # Sorted by time, so values run 1, 2, 3 and each lag is the previous one.
        assert out["hr"].tolist() == [1.0, 2.0, 3.0]
        assert out["hr_lag1"].tolist()[1:] == [1.0, 2.0]

    def test_defaults_and_empty_lags(self):
        assert LagFeatureBuilder().lags == [1, 2]
        out = LagFeatureBuilder(lags=[], rolling_windows=[2], feature_cols=["hr"]).fit_transform(
            self._df()
        )
        assert not any("lag" in c for c in out.columns)
        assert "hr_roll2_mean" in out.columns

    @pytest.mark.parametrize(
        "kwargs",
        [{"lags": [0]}, {"lags": [-1]}, {"lags": [1.5]}, {"rolling_windows": [0]}],
    )
    def test_non_positive_steps_raise(self, kwargs):
        # A lag of 0 or below would copy the current or a future value into the row.
        with pytest.raises(ValueError, match="positive integers"):
            LagFeatureBuilder(**kwargs)

    def test_explicit_empty_feature_cols_adds_nothing(self):
        df = self._df()
        out = LagFeatureBuilder(feature_cols=[]).fit_transform(df)
        assert list(out.columns) == list(df.columns)

    def test_default_columns_skip_numeric_time_col(self):
        df = pd.DataFrame({"subject_id": [1, 1, 1], "hour": [0, 1, 2], "hr": [1.0, 2.0, 3.0]})
        out = LagFeatureBuilder(lags=[1], time_col="hour").fit_transform(df)
        assert "hr_lag1" in out.columns
        assert "hour_lag1" not in out.columns

    def test_log_reports_added_columns(self, caplog):
        with caplog.at_level("INFO", logger="clinops.temporal.features"):
            LagFeatureBuilder(lags=[1, 2], feature_cols=["hr"]).fit_transform(self._df())
        assert "Added 2 lag/rolling features" in caplog.text


class TestWindowerShortData:
    """Subjects whose data span less than window_hours - step_hours get no windows."""

    def _df(self, hours_by_subject: dict[int, int]) -> pd.DataFrame:
        rows = [
            {
                "subject_id": s,
                "charttime": pd.Timestamp("2150-01-01") + pd.Timedelta(hours=h),
                "hr": 80.0,
            }
            for s, n in hours_by_subject.items()
            for h in range(n)
        ]
        return pd.DataFrame(rows)

    def test_empty_result_keeps_columns(self, caplog):
        windower = TemporalWindower(window_hours=24, step_hours=6)
        with caplog.at_level("WARNING", logger="clinops.temporal.windower"):
            out = windower.fit_transform(
                self._df({1: 4}), id_col="subject_id", time_col="charttime", feature_cols=["hr"]
            )
        assert out.empty
        assert list(out.columns) == ["subject_id", "window_start", "window_end", "hr"]
        assert "1 of 1 subjects produced no windows" in caplog.text
        assert "18h" in caplog.text

    def test_only_short_subjects_are_counted(self, caplog):
        windower = TemporalWindower(window_hours=24, step_hours=6)
        with caplog.at_level("WARNING", logger="clinops.temporal.windower"):
            out = windower.fit_transform(
                self._df({1: 4, 2: 30}),
                id_col="subject_id",
                time_col="charttime",
                feature_cols=["hr"],
            )
        assert set(out["subject_id"]) == {2}
        assert "1 of 2 subjects produced no windows" in caplog.text

    def test_no_message_when_every_subject_has_windows(self, caplog):
        windower = TemporalWindower(window_hours=24, step_hours=6)
        with caplog.at_level("WARNING", logger="clinops.temporal.windower"):
            windower.fit_transform(
                self._df({1: 30}), id_col="subject_id", time_col="charttime", feature_cols=["hr"]
            )
        assert "produced no windows" not in caplog.text


# ---------------------------------------------------------------------------
# Input validation: invalid arguments raise instead of being ignored
# ---------------------------------------------------------------------------


def _hourly(n=12, **cols):
    return pd.DataFrame(
        {
            "subject_id": 1,
            "charttime": pd.date_range("2150-01-01", periods=n, freq="h"),
            "heart_rate": 80.0,
            **cols,
        }
    )


class TestWindowerValidation:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"window_hours": 0}, "window_hours"),
            ({"window_hours": -6}, "window_hours"),
            ({"step_hours": 0}, "step_hours"),  # used to loop forever
            ({"step_hours": -6}, "step_hours"),
            ({"min_observations": 0}, "min_observations"),
        ],
    )
    def test_invalid_sizes_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            TemporalWindower(**kwargs)

    def test_callable_aggregation_accepted(self):
        w = TemporalWindower(window_hours=6, step_hours=6, aggregations={"heart_rate": max})
        out = w.fit_transform(_hourly(), "subject_id", "charttime", ["heart_rate"])
        assert out["heart_rate"].iloc[0] == 80.0

    def test_first_aggregation(self):
        df = _hourly()
        df["heart_rate"] = np.arange(12.0)
        w = TemporalWindower(window_hours=6, step_hours=6, aggregations={"heart_rate": "first"})
        out = w.fit_transform(df, "subject_id", "charttime", ["heart_rate"])
        assert out["heart_rate"].tolist() == [0.0, 6.0]

    def test_missing_id_or_time_column_raises(self):
        with pytest.raises(ValueError, match="missing column"):
            TemporalWindower().fit_transform(_hourly(), "stay_id", "charttime")
        with pytest.raises(ValueError, match="missing column"):
            TemporalWindower().fit_transform(_hourly(), "subject_id", "time")

    def test_item_col_without_value_col_raises(self):
        with pytest.raises(ValueError, match="both item_col and value_col"):
            TemporalWindower().fit_transform(_hourly(), "subject_id", "charttime", item_col="x")

    def test_feature_cols_with_long_format_raises(self):
        df = _hourly(itemid=220045, valuenum=80.0)
        with pytest.raises(ValueError, match="feature_cols applies to wide input"):
            TemporalWindower().fit_transform(
                df,
                "subject_id",
                "charttime",
                ["heart_rate"],
                value_col="valuenum",
                item_col="itemid",
            )

    def test_label_col_missing_raises(self):
        with pytest.raises(ValueError, match="label_col 'died' not found"):
            TemporalWindower(label_col="died").fit_transform(_hourly(), "subject_id", "charttime")

    def test_label_col_in_feature_cols_raises(self):
        with pytest.raises(ValueError, match="outcome into the features"):
            TemporalWindower(label_col="died").fit_transform(
                _hourly(died=1), "subject_id", "charttime", ["heart_rate", "died"]
            )

    def test_default_features_leave_out_label(self):
        # The numeric label used to be averaged into the features.
        out = TemporalWindower(window_hours=6, step_hours=6, label_col="died").fit_transform(
            _hourly(died=1), "subject_id", "charttime"
        )
        assert "died" not in out.columns
        assert out["label"].tolist() == [1, 1]

    def test_long_format_keeps_label(self):
        # label_col used to be dropped by the pivot, so long input had no labels.
        df = _hourly(itemid=220045, valuenum=80.0, died=[0] * 11 + [1])
        out = TemporalWindower(window_hours=6, step_hours=6, label_col="died").fit_transform(
            df.drop(columns="heart_rate"),
            "subject_id",
            "charttime",
            value_col="valuenum",
            item_col="itemid",
        )
        assert out["label"].tolist() == [0, 1]
        assert "died" not in out.columns.drop("label")


class TestImputerValidation:
    def test_missing_id_col_raises_instead_of_filling_across_patients(self):
        df = pd.DataFrame({"subject_id": [1, 1, 2, 2], "hr": [70.0, np.nan, np.nan, 90.0]})
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, id_col="patient_id")
        with pytest.raises(ValueError, match="id_col 'patient_id' not found"):
            imputer.transform(df)
        with pytest.raises(ValueError, match="id_col 'patient_id' not found"):
            imputer.fit(df)

    def test_missing_time_col_raises(self):
        df = pd.DataFrame({"hr": [70.0, np.nan]})
        imputer = Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=2, time_col="charttime")
        with pytest.raises(ValueError, match="time_col 'charttime' not found"):
            imputer.transform(df)

    def test_negative_max_gap_hours_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            Imputer(ImputationStrategy.FORWARD_FILL, max_gap_hours=-1, time_col="charttime")


class TestCohortAlignerWindow:
    def test_empty_window_raises(self):
        with pytest.raises(ValueError, match="Empty alignment window"):
            CohortAligner(max_hours_before=0, max_hours_after=-5)

    def test_window_starting_after_anchor_allowed(self):
        events = _hourly()
        anchors = pd.DataFrame({"subject_id": [1], "icu_intime": [events["charttime"][0]]})
        aligned = CohortAligner(max_hours_before=-2, max_hours_after=4).align(events, anchors)
        assert aligned["hours_from_anchor"].tolist() == [2.0, 3.0, 4.0]
