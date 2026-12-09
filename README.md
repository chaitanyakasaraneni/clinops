# clinops 🏥

**Clinical ML Pipeline Toolkit** — production-grade data loading, preprocessing,
and time-series feature engineering for healthcare AI research.

[![PyPI version](https://img.shields.io/pypi/v/clinops.svg)](https://pypi.org/project/clinops/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](https://opensource.org/licenses/Apache-2.0)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)\
[![Tests](https://github.com/chaitanyakasaraneni/clinops/actions/workflows/ci.yml/badge.svg)](https://github.com/chaitanyakasaraneni/clinops/actions)
[![Coverage](https://codecov.io/gh/chaitanyakasaraneni/clinops/branch/main/graph/badge.svg)](https://codecov.io/gh/chaitanyakasaraneni/clinops)
[![Documentation](https://readthedocs.org/projects/clinops/badge/?version=latest)](https://clinops.readthedocs.io/)\
[![pyOpenSci Peer-Reviewed](https://www.pyopensci.org/badges/peer-reviewed.svg)](https://github.com/pyOpenSci/software-submission/issues/362)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24992747.svg)](https://doi.org/10.5281/zenodo.24992747)

**Docs:** https://clinops.readthedocs.io/ &nbsp;|&nbsp; **PyPI:** https://pypi.org/project/clinops/

**Install:** `pip install clinops` (Python 3.12+). Cloud extras, data access, and
development setup are under [Installation](#installation).

---

![clinops pipeline diagram](https://raw.githubusercontent.com/chaitanyakasaraneni/clinops/main/imgs/clinops_v0.1.png)

---

Every healthcare AI project starts with the same two weeks of plumbing: loading
MIMIC-IV tables without hitting memory limits, clipping physiologically impossible
values before they corrupt your model, normalizing glucose from mmol/L to mg/dL
across sites, building time-series windows that handle clinical missingness correctly,
and splitting data without leaking patients across folds. `clinops` packages those
hard-won patterns into a single, well-tested library so your first notebook is actual
science.

Built from production experience in clinical and genomic data engineering across
multi-cloud environments.

---

## Modules

| Module | What it does |
|---|---|
| `clinops.ingest` | Loaders for MIMIC-IV, MIMIC-III, eICU-CRD, FHIR R4, and flat CSV/Parquet with schema validation. Includes `MimicTableLoader` (pre-built MIMIC schemas) and `EicuTableLoader` (offset-based multi-centre ICU feature/label/sequence builder). |
| `clinops.temporal` | Sliding/tumbling windows, gap-aware imputation, lag features, cohort alignment |
| `clinops.preprocess` | Outlier clipping with plausibility bounds, unit normalization (mg/dL ↔ mmol/L etc.), ICD-9→10 mapping |
| `clinops.split` | Temporal, patient-level, and stratified patient train/test splitting |
| `clinops.monitor` | Distribution drift detection (PSI, KS) and data quality checks (null rates, schema and dtype drift, row count anomalies) |
| `clinops.orchestrate` | Pipeline artifact storage on GCS/S3 and AWS Step Functions pipeline definition and execution (optional `gcp`/`aws` extras) |

See the [user guide](https://clinops.readthedocs.io/) for full walkthroughs of `clinops.monitor` and `clinops.orchestrate`.

---

## How clinops relates to other tools

clinops is a data preparation library: it turns raw clinical tables into clean,
leakage-safe DataFrames. It does not train models, and it is meant to be used
alongside modelling libraries rather than instead of them.

| | clinops | PyHealth | scikit-learn |
|---|---|---|---|
| Main purpose | Clinical data preparation on pandas DataFrames | End-to-end deep learning for healthcare (PyTorch) | General-purpose ML |
| Dataset loaders | MIMIC-III, MIMIC-IV, eICU-CRD, FHIR R4, flat CSV/Parquet | MIMIC-III, MIMIC-IV, eICU, OMOP, FHIR, and more | None |
| Patient-level splits | `PatientSplitter`, `StratifiedPatientSplitter`, `GroupedPatientSplitter` | `split_by_patient` | `GroupShuffleSplit`, `GroupKFold`, `StratifiedGroupKFold` |
| Timestamp cutoff split | `TemporalSplitter` | No | No (`TimeSeriesSplit` splits by row position) |
| Physiological range clipping | `ClinicalOutlierClipper` | No | No |
| Lab unit normalization | `UnitNormalizer` (26 conversions) | No | No |
| ICD-9 to ICD-10 mapping | `ICDMapper` | `medcode.CrossMap` | No |
| Drift and data quality monitoring | `clinops.monitor` | No | No |
| Models and training | No | Yes | Yes |

**When to choose which:**

- **PyHealth** is the better fit if you want a full deep learning pipeline:
  predefined clinical tasks, PyTorch models, and a trainer. It overlaps with
  clinops on dataset loading, patient-level splitting, and ICD code mapping.
  Use clinops when you need a pandas-native preparation step that PyHealth does
  not cover (unit normalization, physiological clipping, timestamp cutoff splits,
  drift monitoring), or when you are training classical models and do not want a
  PyTorch dependency.
- **scikit-learn's group splitters** already keep each patient's records
  together, and `StratifiedGroupKFold` also balances the outcome. For k-fold
  cross-validation, use them directly. clinops splitters produce a single
  train/test (or train/val/test) split as DataFrames with a summary of sizes
  and outcome rates, and add the timestamp cutoff split that scikit-learn lacks.

**Using clinops with scikit-learn:** clinops handles the clinical cleaning and
windowing, and scikit-learn handles patient-grouped cross-validation and the model.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from clinops.preprocess import ClinicalOutlierClipper, UnitNormalizer
from clinops.temporal import TemporalWindower

# 1. clinops: clinical cleaning that generic tools don't know about
df = UnitNormalizer(column_unit_map={"glucose": "glucose_unit"}).transform(df)
df = ClinicalOutlierClipper(action="null").fit_transform(df)

# 2. clinops: per-patient time windows -> one feature row per window
windows = TemporalWindower(window_hours=24, step_hours=6).fit_transform(
    df, id_col="subject_id", time_col="charttime", feature_cols=["heart_rate", "glucose"]
)
windows["label"] = windows["subject_id"].map(outcomes)

# 3. scikit-learn: patient-grouped, outcome-stratified cross-validation.
#    Imputation sits inside the pipeline so it is fit on each training fold only.
model = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(random_state=0))
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(
    model, windows[["heart_rate", "glucose"]], windows["label"],
    groups=windows["subject_id"], cv=cv, scoring="roc_auc",
)
```

Comparison based on PyHealth and scikit-learn 1.8 as of October 2026. If
something here is out of date, please open an issue.

---

## Quickstart

```bash
pip install clinops
```

**Tutorials** (rendered with outputs in the docs; all use synthetic data, so no MIMIC access is needed):

- [01: Getting started](https://clinops.readthedocs.io/en/latest/tutorials/01_getting_started/): a module-by-module walkthrough of ingest, preprocess, temporal, and split.
- [02: ICU mortality pipeline](https://clinops.readthedocs.io/en/latest/tutorials/02_icu_mortality_pipeline/): raw EHR-style tables to leakage-safe, model-ready train/test arrays.
- [`examples/e2e_example.py`](examples/e2e_example.py): a single script that runs the core pipeline, useful as a post-install smoke test.

The [user guide](https://clinops.readthedocs.io/en/latest/guide/ingest/) covers each module in depth, and the [API reference](https://clinops.readthedocs.io/en/latest/api/ingest/) documents every class.

---

## clinops.ingest

### MimicTableLoader — pre-built schemas, no manual ColumnSpec required

`MimicTableLoader` wraps `MimicLoader` and exposes the five MIMIC-IV tables
researchers use in every project with fully validated schemas out of the box.
No `ColumnSpec` definitions, no schema boilerplate.

```python
from clinops.ingest import MimicTableLoader

# chunk_size streams chartevents/labevents and filters each chunk, so with a
# filter (subject_ids, item_ids, ...) only the matching rows are held in memory
tbl = MimicTableLoader("/data/mimic-iv-2.2", chunk_size=1_000_000)

# ICU vitals — charttime parsed as datetime automatically
charts = tbl.chartevents(subject_ids=[10000032, 10001217])

# Lab results — reference range columns dropped by default (sparse in most exports)
labs = tbl.labevents(subject_ids=[10000032], with_ref_range=True)

# Hospital admissions with mortality flag
adm = tbl.admissions(subject_ids=[10000032])

# ICD-9/10 diagnoses — primary_only keeps only seq_num == 1
dx = tbl.diagnoses_icd(subject_ids=[10000032], primary_only=True)

# ICU stays — with_los_band adds <1d / 1-3d / 3-7d / >7d column
stays = tbl.icustays(subject_ids=[10000032], with_los_band=True)
```

Audit a new MIMIC download without loading full tables into memory (column counts and null rates estimated from the first 10,000 rows of each table; `rows_sampled` is that sample's size, not the table's row count):

```python
tbl.summary()
#        table  rows_sampled  columns  null_rate_pct
#  chartevents         10000       23           8.41
#    labevents         10000       12           4.17
#   admissions         10000       15           6.02
# diagnoses_icd        10000        5           0.00
#     icustays         10000        8           2.31
```

### MimicLoader — full control

For advanced filtering and chunk-based loading of large tables, use `MimicLoader`
directly:

```python
from clinops.ingest import MimicLoader

loader = MimicLoader("/data/mimic-iv-2.2")

# Dates are shifted per patient, so a time range is usually per patient
charts = loader.chartevents(
    subject_ids=[10000032],
    start_time="2180-07-23",
    end_time="2180-07-24",
)
labs  = loader.labevents(subject_ids=[10000032, 10001217])
stays = loader.icustays(subject_ids=[10000032, 10001217])
```

### Load eICU-CRD (multi-centre external validation)

eICU stores time as **integer minute offsets** from ICU admission, ages over 89
as the string `"> 89"`, and labs in long free-text format across 208 hospitals.
`EicuTableLoader` normalises all of that into the same canonical feature matrix
the MIMIC pipeline produces — so cross-site validation is a few lines:

```python
from clinops.ingest import EicuTableLoader
from clinops.split import GroupedPatientSplitter

loader = EicuTableLoader("/data/eicu-crd")

# 22-feature hourly sequences (7 vitals, 9 labs, 3 derived, 3 treatment) +
# 5 physiology-only organ-deterioration labels — with a programmatic leakage
# guard that refuses to emit label-defining variables as features.
X, y = loader.build_sequences(observation_hours=24, prediction_hours=6)

# Patient-grouped 70/15/15 split: uniquepid (patient) ≠ patientunitstayid (stay),
# so all stays for one patient stay in the same fold (no leakage).
meta = loader.build_cohort()[["uniquepid", "patientunitstayid", "unittype"]]
split = GroupedPatientSplitter(
    group_col="uniquepid", stay_col="patientunitstayid",
    val_size=0.15, test_size=0.15, random_state=42,
).split(meta)
```

Large CSV tables (`vitalPeriodic`, `nurseCharting`, `lab`, …) are read in chunks and
filtered by stay as they are read. When you pass stay ids (as `EicuTableLoader` does for
its cohort), only those stays' rows are held in memory. Without a filter, every row is
kept, so the result is the whole 6–11 GB table. Parquet files are read whole.

### Load FHIR R4 resources

```python
from clinops.ingest import FHIRLoader

loader   = FHIRLoader("/data/fhir_export")
obs      = loader.observations(category="vital-signs")
patients = loader.patients()
```

### Validate any flat clinical export

```python
from clinops.ingest import FlatFileLoader, ClinicalSchema, ColumnSpec

schema = ClinicalSchema(
    name="vitals",
    columns=[
        ColumnSpec("subject_id", nullable=False),
        ColumnSpec("heart_rate", min_value=0,  max_value=300),
        ColumnSpec("spo2",       min_value=50, max_value=100),
    ]
)
df = FlatFileLoader("vitals.csv", schema=schema).load()
```

---

## clinops.preprocess

### Clip physiologically impossible values

Standard statistical outlier methods (z-score, IQR) are wrong for clinical data —
a heart rate of 180 in a patient with SVT is clinically meaningful and should not
be removed. `ClinicalOutlierClipper` uses fixed plausibility bounds to catch values
that are impossible regardless of patient state.

```python
from clinops.preprocess import ClinicalOutlierClipper

clipper = ClinicalOutlierClipper(action="clip")  # or "null" or "flag"
clean_df = clipper.fit_transform(vitals_df)

print(clipper.report())
#    column  low_outliers  high_outliers  pct_outliers  bound_low  bound_high
#  heart_rate             0              3         0.012          0         300
#        spo2             1              0         0.004         50         100
```

Built-in bounds cover 37 variables, 12 vitals and 25 labs (`heart_rate`, `spo2`, `sbp`, `glucose`,
`creatinine`, `ph`, `wbc`, and more). They are deliberately wide plausibility limits chosen
by the clinops authors, not published reference ranges; the
[preprocess guide](https://clinops.readthedocs.io/en/latest/guide/preprocess/#built-in-bounds)
lists every bound. Override them or add site-specific ranges with `add_bounds()`.

### Normalize units across sites

Multi-site studies routinely mix mg/dL and mmol/L for the same lab, or °F and °C
for temperature. `UnitNormalizer` detects non-standard units via a companion unit
column and converts in-place.

```python
from clinops.preprocess import UnitNormalizer

# df has a "glucose" column and a "glucose_unit" column (mixed "mg/dL" / "mmol/L")
normalizer = UnitNormalizer(column_unit_map={"glucose": "glucose_unit"})
df = normalizer.transform(df)
# All glucose values now in mg/dL; glucose_unit column updated

print(normalizer.report())
#   column from_unit to_unit  n_converted
#  glucose    mmol/L   mg/dL          142
```

26 registered conversions covering glucose, creatinine, bilirubin, BUN, haemoglobin,
calcium, phosphate, temperature, weight, and height.

### Harmonize ICD-9 and ICD-10 codes

MIMIC-III uses ICD-9, MIMIC-IV mixes both versions, and many real-world datasets
span the October 2015 transition. `ICDMapper` converts ICD-9-CM codes to ICD-10-CM
and adds chapter-level groupings for ML features.

```python
from clinops.preprocess import ICDMapper

mapper = ICDMapper()

# Map a mixed-version DataFrame to ICD-10 in-place
df = mapper.harmonize(df, code_col="icd_code", version_col="icd_version")

# Add chapter-level grouping (e.g. "Diseases of the circulatory system")
df["chapter"] = mapper.chapter_series(df["icd_code"])

# Map a single code
mapper.map_code("4280")   # → "I509"
```

Ships with ~60 curated high-frequency mappings. Load the full CMS GEM file
(~72,000 mappings) with `ICDMapper.from_gem_file(path)`.

---

## clinops.temporal

### Build temporal feature windows

```python
from clinops.temporal import TemporalWindower, ImputationStrategy

windower = TemporalWindower(
    window_hours=24,
    step_hours=6,
    imputation=ImputationStrategy.FORWARD_FILL,
    min_observations=3,
)

# charts: chartevents from MimicTableLoader above.
# One column per vital sign: pivot chartevents (one row per measurement)
VITALS = {220045: "heart_rate", 220277: "spo2", 220210: "resp_rate", 220052: "map", 220181: "map"}
vitals = (
    charts[charts["itemid"].isin(VITALS)]
    .assign(vital=lambda d: d["itemid"].map(VITALS))
    .pivot_table(index=["subject_id", "stay_id", "charttime"], columns="vital", values="valuenum")
    .reset_index()
    .rename_axis(columns=None)
)

windows = windower.fit_transform(
    df=vitals,
    id_col="subject_id",
    time_col="charttime",
    feature_cols=["heart_rate", "spo2", "resp_rate", "map"],
)
# → DataFrame: subject_id | window_start | window_end | heart_rate | spo2 | ...
```

### Long-format input (MIMIC native itemid × valuenum)

```python
windows = windower.fit_transform(
    df=charts,
    id_col="subject_id",
    time_col="charttime",
    item_col="itemid",    # auto-pivots to wide format
    value_col="valuenum",
)
```

### Add lag and rolling features

```python
from clinops.temporal import LagFeatureBuilder

enriched = LagFeatureBuilder(
    lags=[1, 2, 4],
    rolling_windows=[4, 8],
    id_col="subject_id",
).fit_transform(windows)
# Adds: heart_rate_lag1, heart_rate_roll4_mean, heart_rate_roll4_std, ...
```

### Align a cohort to an anchor event (e.g. ICU admission)

```python
from clinops.temporal import CohortAligner

# One anchor per id: align on stay_id so patients with several ICU stays work
aligned = CohortAligner(
    anchor_col="intime",
    id_col="stay_id",
    max_hours_before=0,
    max_hours_after=48,
).align(events_df=charts, anchor_df=stays[["stay_id", "intime"]])
# → filtered to 48h after each stay's admission, with hours_from_anchor column
```

### Imputation strategies

Clinical data has unique missingness patterns that standard ML windowing gets wrong.
`clinops` provides strategies tuned for clinical context:

| Strategy | Best for |
|---|---|
| `FORWARD_FILL` | Slowly-changing vitals — carry last observation forward |
| `BACKWARD_FILL` | Retrospective summaries only: copies later values backward, so never for prediction features (warns) |
| `LINEAR` | Retrospective signal reconstruction: interpolates toward the next value, so never for prediction features (warns) |
| `MEAN` / `MEDIAN` | Fit on training set, apply to test (no leakage) |
| `INDICATOR` | Adds `{col}_missing` binary column — lets model learn from missingness |
| `NONE` | Leave NaN in place |

```python
from clinops.temporal import Imputer, ImputationStrategy

imputer = Imputer(ImputationStrategy.MEAN, per_patient=True, id_col="subject_id")
imputer.fit(train_windows)
test_windows = imputer.transform(test_windows)
```

---

## clinops.split

Standard `sklearn.train_test_split` is wrong for clinical ML: it leaks future
observations into training, and splits patients across folds so the model
memorises patient-specific patterns rather than generalising.

### Temporal split — no future leakage

```python
from clinops.split import TemporalSplitter

result = TemporalSplitter(cutoff="2155-01-01", time_col="charttime").split(df)
print(result.summary())
# Train: 38,400 rows (80.0%)
# Test:   9,600 rows (20.0%)
# cutoff: 2155-01-01 00:00:00
# ...

# Or place the cutoff 80% of the way through the data's time range
result = TemporalSplitter(train_frac=0.8, time_col="charttime").split(df)
```

`train_frac` is a fraction of the time range, not of the rows: the cutoff is placed
that far between the earliest and latest time, so the share of rows in train
depends on how the data are spread over time.

MIMIC shifts every patient's dates by a different random offset, so a calendar
cutoff across patients does not separate real time periods. For a temporal
validation on MIMIC-IV, split on `anchor_year_group` from `patients` (the real
three-year range of each patient's stay) instead.

### Patient-level split — no leakage across admissions

```python
from clinops.split import PatientSplitter

result = PatientSplitter(id_col="subject_id", test_size=0.2).split(df)

# Guaranteed: no patient appears in both splits
assert not set(result.train["subject_id"]) & set(result.test["subject_id"])
```

### Stratified patient split — preserves outcome rate

Critical for imbalanced clinical endpoints (in-hospital mortality is typically
5–15%). Stratifies on a binary or multiclass outcome while respecting patient
boundaries: each class is split at `test_size`, so every class reaches the test set.

```python
from clinops.split import StratifiedPatientSplitter

result = StratifiedPatientSplitter(
    id_col="subject_id",
    outcome_col="hospital_expire_flag",
    test_size=0.2,
).split(df)

print(result.summary())
# Train: 32,000 rows (80.0%)
# Test:   8,000 rows (20.0%)
# population_outcome_rate: 0.0821
# train_outcome_rate:      0.0819
# test_outcome_rate:       0.0826
```

---

## Installation

Requires Python **3.12+**.

```bash
pip install clinops           # core, including the MIMIC, eICU, FHIR R4, and flat-file loaders
pip install clinops[gcp]      # adds GCS storage for clinops.orchestrate
pip install clinops[aws]      # adds S3 storage and Step Functions for clinops.orchestrate
pip install -e ".[dev]"       # development
```

### Data access

MIMIC-IV, MIMIC-III, and eICU-CRD are distributed by PhysioNet and require a
credentialed account and a signed data use agreement. Open demo subsets, which need
no credentialing, are available for trying the loaders:
[MIMIC-IV demo](https://physionet.org/content/mimic-iv-demo/2.2/) and
[eICU-CRD demo](https://physionet.org/content/eicu-crd-demo/2.0.1/).
The tutorial notebooks use synthetic data and need neither.

### Cloud credentials

`clinops.orchestrate` uses the standard credential chains of the cloud SDKs; clinops
stores no keys itself. For GCS, set up Application Default Credentials
(`gcloud auth application-default login` or `GOOGLE_APPLICATION_CREDENTIALS`) or pass
`credentials_path`. For S3 and Step Functions, use the AWS credential chain
(environment variables, `~/.aws/credentials`, or an instance role) or pass `profile`.
See the [orchestrate guide](https://clinops.readthedocs.io/en/latest/guide/orchestrate/).

---

## Supported sources

| Source | Format |
|---|---|
| MIMIC-IV v2.0–v2.2 (other versions load with a warning) | CSV, CSV.GZ, Parquet |
| MIMIC-III v1.4 | CSV, CSV.GZ, Parquet |
| eICU-CRD v2.0 | CSV, CSV.GZ, Parquet |
| FHIR R4 | JSON Bundle, NDJSON |
| Flat files | CSV, CSV.GZ, Parquet |


---

## Generative AI usage disclosure

clinops is developed with AI assistance. Claude (Anthropic), via Claude Code
(Claude Opus models, including Opus 5.5), is used to find and fix bugs, to draft
tests, docstrings, documentation and review responses, and to check results on the
open PhysioNet demo datasets.

GitHub Copilot reviews pull requests automatically.

The maintainer decides what to build and how, reviews and edits every
AI-assisted change, and requires tests and CI to pass before merging.
Contributors using AI tools are asked to disclose it in their pull request.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run `pytest tests/ -v` and
`ruff check clinops/` before opening a PR.

---

## Citation

Citation metadata is in [`CITATION.cff`](CITATION.cff); GitHub's **Cite this repository** button exports it as APA or BibTeX.

```bibtex
@software{kasaraneni2026clinops,
  author  = {Kasaraneni, Chaitanya},
  title   = {clinops: Clinical ML Pipeline Toolkit},
  year    = {2026},
  url     = {https://github.com/chaitanyakasaraneni/clinops},
  doi     = {10.5281/zenodo.24992747},
  version = {0.7.1}
}
```

A companion JOSS paper is in preparation.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
