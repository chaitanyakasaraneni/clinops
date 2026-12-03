# Temporal

`clinops.temporal` provides time-series windowing, gap-aware imputation, lag/rolling features, and cohort alignment for ICU and clinical event data.

---

## TemporalWindower

Extracts sliding or tumbling feature windows from a longitudinal DataFrame.

```python
from clinops.ingest import MimicTableLoader
from clinops.temporal import TemporalWindower

tbl = MimicTableLoader("/data/mimic-iv-2.2")
charts = tbl.chartevents(subject_ids=[10000032, 10001217])

# One column per vital sign: pivot chartevents (one row per measurement)
VITALS = {220045: "heart_rate", 220277: "spo2", 220210: "resp_rate", 220052: "map", 220181: "map"}
vitals = (
    charts[charts["itemid"].isin(VITALS)]
    .assign(vital=lambda d: d["itemid"].map(VITALS))
    .pivot_table(index=["subject_id", "stay_id", "charttime"], columns="vital", values="valuenum")
    .reset_index()
    .rename_axis(columns=None)
)

windower = TemporalWindower(window_hours=24, step_hours=6)
windows = windower.fit_transform(
    df=vitals,
    id_col="subject_id",
    time_col="charttime",
    feature_cols=["heart_rate", "spo2", "resp_rate", "map"],
)
# Returns: subject_id | window_start | window_end | heart_rate | spo2 | ...
```

### Long-format input (MIMIC native)

MIMIC chartevents stores data in long format (`itemid × valuenum`). Pass `item_col` and `value_col` to auto-pivot:

```python
windows = windower.fit_transform(
    df=charts,
    id_col="subject_id",
    time_col="charttime",
    item_col="itemid",
    value_col="valuenum",
)
```

### Minimum observations

Skip sparse windows with fewer than `min_observations` input rows (measurement times):

```python
windower = TemporalWindower(
    window_hours=24,
    step_hours=6,
    min_observations=3,
)
```

---

## Imputer

Gap-aware imputation for clinical time-series. When `id_col` is provided, `FORWARD_FILL`, `BACKWARD_FILL`, and `LINEAR` are applied within each patient/admission independently, so values never propagate across entity boundaries.

!!! warning "Set `id_col` on multi-patient data"
    Without `id_col`, the whole DataFrame is treated as one series. On a table with several patients, fill and interpolation would carry values from one patient into the next.

```python
from clinops.split import PatientSplitter
from clinops.temporal import Imputer, ImputationStrategy

# Split windows by patient first, so fill statistics come from training data only
split = PatientSplitter(id_col="subject_id", test_size=0.5).split(windows)
train_windows, test_windows = split.train, split.test

imputer = Imputer(
    ImputationStrategy.FORWARD_FILL,
    max_gap_hours=6,           # re-null filled values spanning gaps > 6 hours
    time_col="window_start",   # TemporalWindower output; use charttime for raw events
    id_col="subject_id",
)
imputer.fit(train_windows)
test_windows = imputer.transform(test_windows)
```

### Strategies

| Strategy | Best for |
|---|---|
| `FORWARD_FILL` | Slowly-changing vitals — carry last observation forward |
| `BACKWARD_FILL` | Retrospective summaries only: copies later values backward, so never for prediction features (warns) |
| `LINEAR` | Retrospective signal reconstruction: interpolates toward the next value, so never for prediction features (warns) |
| `MEAN` | Fit on training set, fill with per-column or per-patient mean |
| `MEDIAN` | As above, more robust to skewed lab distributions |
| `INDICATOR` | Adds `{col}_missing` binary column — lets the model learn from missingness |
| `NONE` | Leave `NaN` in place |

### Fit on training data

`MEAN` and `MEDIAN` need statistics, and those must come from the training data. Call `fit()` (or `fit_transform()`) on the training split, then `transform()` on the other splits. Calling `transform()` on an unfitted `MEAN` or `MEDIAN` imputer raises `RuntimeError` rather than quietly computing the statistic from the data being imputed.

`BACKWARD_FILL` and `LINEAR` fill a gap from a later observation, so the filled value contains information from the future. They are kept for retrospective, descriptive work and emit a `UserWarning`; do not use them for features of a model that predicts forward in time.

### Per-patient mean/median

Compute imputation statistics per patient rather than globally. `fit()` learns each patient's statistic from the training data, and `transform()` uses it. Patients that were not in the training data (for example, a patient-level test set) fall back to the training-set statistic, so no statistic is ever computed from the data being transformed:

```python
imputer = Imputer(
    ImputationStrategy.MEAN,
    per_patient=True,
    id_col="subject_id",
)
imputer.fit(train_windows)
test_windows = imputer.transform(test_windows)
```

### max_gap_hours

For `FORWARD_FILL` and `BACKWARD_FILL`, `max_gap_hours` prevents propagating stale values across long gaps. A missing value is filled only if the observation it would be filled from is at most `max_gap_hours` away. The distance is measured per column from the last (or next) actual observation, so hourly vitals rows do not keep a single lab value alive indefinitely. `max_gap_hours` requires `time_col`; a `ValueError` is raised if it is missing:

```python
# Fill gaps up to 4 hours; leave longer gaps as NaN
imputer = Imputer(
    ImputationStrategy.FORWARD_FILL,
    max_gap_hours=4,
    time_col="charttime",
    id_col="subject_id",
)
```

---

## LagFeatureBuilder

Add lag columns and rolling statistics to a windowed DataFrame.

```python
from clinops.temporal import LagFeatureBuilder

enriched = LagFeatureBuilder(
    lags=[1, 2, 4],
    rolling_windows=[4, 8],
    id_col="subject_id",
).fit_transform(windows)
# Adds: heart_rate_lag1, heart_rate_lag2, heart_rate_lag4,
#        heart_rate_roll4_mean, heart_rate_roll4_std,
#        heart_rate_roll8_mean, heart_rate_roll8_std, ...
```

Lags and rolling statistics are computed per-patient when `id_col` is set, preventing values from one patient's last window from appearing as features in the next patient's first window.

Without `feature_cols`, every numeric column except `id_col`, `time_col`, and `label` gets lag and rolling features. If the frame carries an outcome (for example `hospital_expire_flag` merged on for splitting), its lags would put the label into the features, so pass `feature_cols` explicitly. Lags and window sizes must be positive integers.

---

## CohortAligner

Align a cohort's event time-series to a common reference event (e.g. ICU admission time), then filter to a time window around that anchor.

```python
from clinops.temporal import CohortAligner

stays = tbl.icustays(subject_ids=[10000032, 10001217])
aligned = CohortAligner(
    anchor_col="intime",
    id_col="stay_id",
    max_hours_before=0,
    max_hours_after=48,
).align(events_df=charts, anchor_df=stays[["stay_id", "intime"]])
# Returns charts filtered to 48 hours after each stay's admission,
# with an additional hours_from_anchor column
```

`anchor_df` must give one anchor time per `id_col` value. Repeated identical rows are fine, but if an id has two different anchor times, `align()` raises a `ValueError`. MIMIC-IV patients can have several ICU stays, so either align per stay as above (both `chartevents` and `icustays` carry `stay_id`), or keep one stay per patient and align on `subject_id`:

```python
first_stays = stays.sort_values("intime").drop_duplicates("subject_id")
aligned = CohortAligner(anchor_col="intime", id_col="subject_id").align(charts, first_stays)
```

Events whose id has no anchor are dropped, and the number dropped is logged.

Useful for building mortality-prediction cohorts (48-hour ICU window), early-warning datasets, and any study with a defined index event.
