"""
Sliding and tumbling window extraction for clinical time-series data.

Handles the most common pattern in ICU research: given a long-format
DataFrame of timestamped observations for multiple patients, extract
fixed-size feature windows suitable for ML model training.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from clinops.temporal.imputation import ImputationStrategy, Imputer

logger = logging.getLogger(__name__)

_AGGREGATIONS = {"mean", "median", "min", "max", "first", "last"}


@dataclass
class WindowConfig:
    """
    Configuration for temporal window extraction.

    Parameters
    ----------
    window_hours:
        Duration of each feature window in hours.
    step_hours:
        Step size between consecutive windows (< window_hours = overlapping).
        Set equal to window_hours for tumbling (non-overlapping) windows.
    min_observations:
        Minimum number of input rows (measurement times) required per
        window. Windows below this threshold are dropped.
    imputation:
        Strategy for features with no observations in a window; see
        :class:`TemporalWindower`.
    aggregations:
        Dict mapping feature column names to aggregation functions.
        Defaults to mean for all numeric columns.
    label_col:
        Optional column name containing outcome labels. If provided,
        labels are extracted per window using label_fn.
    label_fn:
        Function (window_df) → label applied to each window's rows
        within the label_col. Defaults to last observed value.
    """

    window_hours: float = 24.0
    step_hours: float = 6.0
    min_observations: int = 1
    imputation: ImputationStrategy = ImputationStrategy.FORWARD_FILL
    aggregations: dict[str, str | Callable[..., Any]] = field(default_factory=dict)
    label_col: str | None = None
    label_fn: Callable[..., Any] | None = None


class TemporalWindower:
    """
    Extract fixed-size feature windows from long-format clinical time-series.

    Parameters
    ----------
    window_hours:
        Duration of each window in hours.
    step_hours:
        Step between window starts in hours. Use same value as window_hours
        for non-overlapping (tumbling) windows. Windows start at a subject's
        first measurement and stop once a window would end more than one step
        after the last, so a subject whose measurements span less than
        ``window_hours - step_hours`` gets no windows (this is logged).
    imputation:
        How to fill features that have no observations in a window. Applied
        across each subject's windows in time order after aggregation:
        ``FORWARD_FILL`` carries the previous window's value, ``ZERO`` fills 0,
        ``INDICATOR`` adds ``{col}_missing`` columns, ``NONE`` leaves NaN.
        ``BACKWARD_FILL`` and ``LINEAR`` are not accepted: they would fill a
        window from later windows, putting future information into the
        features. ``MEAN`` and ``MEDIAN`` are not accepted either, because they
        would be computed over every subject, including any later test set;
        apply :class:`Imputer` after splitting instead.
    min_observations:
        Drop windows with fewer input rows (measurement times) than this.
        Default 1.
    aggregations:
        Column → aggregation mapping: one of ``"mean"``, ``"median"``,
        ``"min"``, ``"max"``, ``"first"``, ``"last"``, or a callable taking the
        window's non-null values. Columns not listed use the mean.
    label_col:
        Column name of binary/multi-class outcome labels (optional). It is
        never used as a feature: it is left out of the default features, and
        listing it in ``feature_cols`` raises ``ValueError``.
    label_fn:
        How to derive the label for a window. Default: last non-null value.

    Examples
    --------
    Twelve hourly observations become two 6-hour windows:

    >>> import pandas as pd
    >>> from clinops.temporal import TemporalWindower
    >>> chartevents = pd.DataFrame({
    ...     "subject_id": 1,
    ...     "charttime": pd.date_range("2150-01-01", periods=12, freq="h"),
    ...     "heart_rate": [80.0 + i for i in range(12)],
    ...     "spo2": 97.0,
    ... })
    >>> windower = TemporalWindower(window_hours=6, step_hours=6)
    >>> windower.fit_transform(
    ...     df=chartevents,
    ...     id_col="subject_id",
    ...     time_col="charttime",
    ...     feature_cols=["heart_rate", "spo2"],
    ... )
       subject_id        window_start          window_end  heart_rate  spo2
    0           1 2150-01-01 00:00:00 2150-01-01 06:00:00        82.5  97.0
    1           1 2150-01-01 06:00:00 2150-01-01 12:00:00        88.5  97.0
    """

    def __init__(
        self,
        window_hours: float = 24.0,
        step_hours: float = 6.0,
        imputation: ImputationStrategy = ImputationStrategy.FORWARD_FILL,
        min_observations: int = 1,
        aggregations: dict[str, str | Callable[..., Any]] | None = None,
        label_col: str | None = None,
        label_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = WindowConfig(
            window_hours=window_hours,
            step_hours=step_hours,
            imputation=imputation,
            min_observations=min_observations,
            aggregations=aggregations or {},
            label_col=label_col,
            label_fn=label_fn,
        )
        if not window_hours > 0:
            raise ValueError(f"window_hours must be positive, got {window_hours}")
        if not step_hours > 0:
            raise ValueError(f"step_hours must be positive, got {step_hours}")
        if min_observations < 1:
            raise ValueError(f"min_observations must be at least 1, got {min_observations}")
        unknown = {
            col: agg
            for col, agg in self.config.aggregations.items()
            if not callable(agg) and agg not in _AGGREGATIONS
        }
        if unknown:
            raise ValueError(
                f"Unknown aggregation(s) {unknown}; use one of {sorted(_AGGREGATIONS)} "
                "or a callable."
            )
        if imputation in (ImputationStrategy.MEAN, ImputationStrategy.MEDIAN):
            raise ValueError(
                f"imputation={imputation.value!r} is not supported in TemporalWindower because "
                "the statistic would be computed across all subjects. Window with "
                "ImputationStrategy.NONE, split, then fit an Imputer on the training set."
            )
        if imputation in (ImputationStrategy.BACKWARD_FILL, ImputationStrategy.LINEAR):
            raise ValueError(
                f"imputation={imputation.value!r} is not supported in TemporalWindower because "
                "it fills a window from later windows, so features would include information "
                "from after the window ends. Use FORWARD_FILL, ZERO, INDICATOR, or NONE."
            )

    def fit_transform(
        self,
        df: pd.DataFrame,
        id_col: str,
        time_col: str,
        feature_cols: list[str] | None = None,
        value_col: str | None = None,
        item_col: str | None = None,
    ) -> pd.DataFrame:
        """
        Extract windows from a long-format clinical DataFrame.

        Supports two input formats:

        **Wide format** (one column per feature):
            ``df`` has columns like ``heart_rate``, ``spo2``, ``map``.
            Pass ``feature_cols`` to select which columns to use.

        **Long format** (item × value pairs):
            ``df`` has an ``item_col`` (e.g. ``itemid``) and a
            ``value_col`` (e.g. ``valuenum``).  Data is pivoted before
            windowing.

        Parameters
        ----------
        df:
            Input DataFrame in long or wide format.
        id_col:
            Column identifying each patient/subject.
        time_col:
            Datetime column for temporal ordering.
        feature_cols:
            Columns to include as features (wide format). A listed column that
            is not in ``df`` is all NaN in the output (keeping one schema
            across sites), and a warning names it. Default: every numeric column except ``id_col``,
            ``time_col``, and ``label_col``. That includes other id columns
            such as ``hadm_id`` or ``stay_id``, so passing the list is
            recommended. Not accepted with ``item_col``/``value_col``, where
            every item becomes a feature; filter ``item_col`` first instead.
        value_col:
            Numeric value column (long format, together with ``item_col``).
        item_col:
            Item identifier column (long format, e.g. itemid, together with
            ``value_col``).

        Returns
        -------
        pd.DataFrame
            One row per (patient, window_start). Columns:
            ``id_col``, ``window_start``, ``window_end``, feature columns,
            and optionally ``label``. If no subject has a window, the frame
            is empty but still has these columns.
        """
        label_col = self.config.label_col
        if (item_col is None) != (value_col is None):
            raise ValueError("Long-format input needs both item_col and value_col.")
        long_format = item_col is not None and value_col is not None
        if long_format and feature_cols is not None:
            raise ValueError(
                "feature_cols applies to wide input. With item_col/value_col every item "
                "becomes a feature; filter item_col before windowing instead."
            )
        needed = [id_col, time_col, *([item_col, value_col] if long_format else [])]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"TemporalWindower: df is missing column(s) {missing}")
        if label_col is not None and label_col not in df.columns:
            raise ValueError(f"label_col {label_col!r} not found in df")

        df = df.copy()
        df[time_col] = pd.to_datetime(df[time_col])

        # Pivot long → wide if item/value columns given
        if item_col and value_col:
            labels = df[[id_col, time_col, label_col]] if label_col else None
            df = self._pivot_long_to_wide(df, id_col, time_col, item_col, value_col)
            feature_cols = [c for c in df.columns if c not in [id_col, time_col]]
            if labels is not None:
                labels = labels.dropna(subset=[label_col]).drop_duplicates([id_col, time_col])
                df = df.merge(labels, on=[id_col, time_col], how="left")
        elif feature_cols is None:
            excluded = {id_col, time_col, label_col}
            feature_cols = [
                c for c in df.select_dtypes(include=[np.number]).columns if c not in excluded
            ]
        else:
            absent = [c for c in feature_cols if c not in df.columns]
            if absent:
                logger.warning(
                    f"feature_cols not in df, so they are all NaN in the output: {absent}"
                )
            if label_col in feature_cols:
                raise ValueError(
                    f"label_col {label_col!r} is also in feature_cols, which would put the "
                    "outcome into the features."
                )

        logger.info(
            f"Windowing {len(df):,} rows for {df[id_col].nunique()} subjects "
            f"| window={self.config.window_hours}h step={self.config.step_hours}h "
            f"| {len(feature_cols)} features"
        )

        results: list[dict[str, Any]] = []
        no_windows = 0
        window_td = pd.Timedelta(hours=self.config.window_hours)
        step_td = pd.Timedelta(hours=self.config.step_hours)

        for subject_id, subject_df in df.groupby(id_col):
            subject_df = subject_df.sort_values(time_col)
            t_start = subject_df[time_col].min()
            t_end = subject_df[time_col].max()

            window_start = t_start
            n_before = len(results)
            while window_start + window_td <= t_end + step_td:
                window_end = window_start + window_td
                mask = (subject_df[time_col] >= window_start) & (subject_df[time_col] < window_end)
                window_df = subject_df[mask]

                if len(window_df) < self.config.min_observations:
                    window_start += step_td
                    continue

                row = self._aggregate_window(
                    window_df, feature_cols, subject_id, window_start, window_end, id_col
                )
                results.append(row)
                window_start += step_td
            no_windows += len(results) == n_before

        min_span = self.config.window_hours - self.config.step_hours
        if no_windows:
            logger.warning(
                f"{no_windows:,} of {df[id_col].nunique():,} subjects produced no windows: "
                f"their measurements span less than {min_span:g}h (window_hours - step_hours) "
                f"or every window has fewer than {self.config.min_observations} rows"
            )
        if not results:
            columns = [id_col, "window_start", "window_end", *feature_cols]
            return pd.DataFrame(columns=columns)

        result_df = pd.DataFrame(results)
        result_df = self._impute_windows(result_df, id_col, feature_cols)
        logger.info(
            f"Extracted {len(result_df):,} windows across {result_df[id_col].nunique()} subjects"
        )
        return result_df

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _impute_windows(
        self, result_df: pd.DataFrame, id_col: str, feature_cols: list[str]
    ) -> pd.DataFrame:
        """Fill empty windows per subject; only feature columns are touched."""
        if self.config.imputation == ImputationStrategy.NONE:
            return result_df
        cols = [c for c in feature_cols if c in result_df.columns]
        imputer = Imputer(self.config.imputation, id_col=id_col)
        imputed = imputer.transform(result_df[[id_col, *cols]])
        for col in imputed.columns:
            if col != id_col:
                result_df[col] = imputed[col].to_numpy()
        return result_df

    def _aggregate_window(
        self,
        window_df: pd.DataFrame,
        feature_cols: list[str],
        subject_id: object,
        window_start: pd.Timestamp,
        window_end: pd.Timestamp,
        id_col: str,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            id_col: subject_id,
            "window_start": window_start,
            "window_end": window_end,
        }
        for col in feature_cols:
            if col not in window_df.columns:
                row[col] = np.nan
                continue
            series = window_df[col].dropna()
            if series.empty:
                row[col] = np.nan
                continue
            agg_fn = self.config.aggregations.get(col, "mean")
            if callable(agg_fn):
                row[col] = agg_fn(series)
            elif agg_fn == "mean":
                row[col] = series.mean()
            elif agg_fn == "median":
                row[col] = series.median()
            elif agg_fn == "min":
                row[col] = series.min()
            elif agg_fn == "max":
                row[col] = series.max()
            elif agg_fn == "last":
                row[col] = series.iloc[-1]
            else:  # "first"; names are validated in __init__
                row[col] = series.iloc[0]

        if self.config.label_col and self.config.label_col in window_df.columns:
            label_series = window_df[self.config.label_col].dropna()
            if not label_series.empty:
                fn = self.config.label_fn or (lambda s: s.iloc[-1])
                row["label"] = fn(label_series)
            else:
                row["label"] = np.nan

        return row

    def _pivot_long_to_wide(
        self,
        df: pd.DataFrame,
        id_col: str,
        time_col: str,
        item_col: str,
        value_col: str,
    ) -> pd.DataFrame:
        pivoted = df.pivot_table(
            index=[id_col, time_col],
            columns=item_col,
            values=value_col,
            aggfunc="mean",
        ).reset_index()
        pivoted.columns.name = None
        return pivoted
