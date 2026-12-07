# Changelog

## 0.7.1 (2026-12-06)

Fixes two findings from the final [pyOpenSci review](https://github.com/pyOpenSci/software-submission/issues/362)
check of 0.7.0.

### Fixed

- **eICU GCS is scored per exam.** 0.7.0 chose once per load between `GCS Total`
  and the Eyes/Verbal/Motor components: if any stay charted a total, component-only
  exams were dropped, and otherwise components were summed per hour with no checks,
  so two exams in one hour gave about 30 and an exam missing Motor gave 9, which
  could set a false `neurological` label. Each exam (stay and charting offset) now
  uses the charted total when it is a whole number from 3 to 15, otherwise Eyes +
  Verbal + Motor when all three are charted as whole numbers within their scales,
  and is otherwise left out. Fractional values, and an item charted twice at one
  offset with different values, count as not charted. The hourly value is the mean
  of that hour's exams. On the eICU-CRD demo cohort the feature matrix and labels
  are unchanged: no demo exam has three numeric components without a valid total,
  so the component rule is exercised only by the synthetic tests. GCS charted
  outside the `Scores` category (`Score (Glasgow Coma Scale)`) is still not read.
- **`LICENSE` holds the full Apache License 2.0 text.** It previously had only the
  short notice. Package metadata now uses the SPDX expression `Apache-2.0`
  (`License-Expression`) and ships the file in the wheel.

## 0.7.0 (2026-12-02)

Addresses the second round of [pyOpenSci review](https://github.com/pyOpenSci/software-submission/issues/362)
feedback. Several changes alter results or reject input that 0.6.1 accepted; they
are listed first.

### Behavior changes

- **eICU `vasopressor_flag` comes from charted infusions.** It now marks hours with
  a vasopressor infusion charted at a rate above zero in `infusionDrug` (a rate holds
  until the drug's next charting, for at most 4 hours). Stays at hospitals that chart
  no infusions fall back to `medication` orders, matched by name or by a drug code
  that only ever carries vasopressor names, skipping cancelled, PRN, one-time, and
  non-systemic orders. On the eICU-CRD demo cohort, 151 stays have a vasopressor hour
  instead of 79. Set `EicuCohortConfig(vasopressor_source="medication_name")` to
  reproduce 0.6.1.
- **Unfitted `Imputer(MEAN/MEDIAN)` raises.** `transform()` without `fit()` raises
  `RuntimeError` instead of computing the statistic from the data being imputed.
  `fit_transform()` remains for training data. ([#41](https://github.com/chaitanyakasaraneni/clinops/issues/41))
- **`TemporalWindower` rejects `BACKWARD_FILL` and `LINEAR`,** which fill a window
  from later windows. `Imputer` still accepts them for retrospective work and warns.
  ([#41](https://github.com/chaitanyakasaraneni/clinops/issues/41))
- **`TemporalWindower` validates its inputs.** `step_hours <= 0` looped forever;
  `window_hours <= 0` and `min_observations < 1` returned nothing; an unknown
  aggregation name such as `"p95"` silently used the mean. All raise `ValueError`.
  A missing id, time, or label column raises, and `feature_cols` with
  `item_col`/`value_col` raises instead of being ignored.
- **The windower's default features leave out `label_col`.** With `label_col` set
  and no `feature_cols`, the numeric label was averaged into the features. Default
  features are now every numeric column except `id_col`, `time_col`, and
  `label_col`; listing `label_col` in `feature_cols` raises.
- **`Imputer` checks its columns.** An `id_col` or `time_col` missing from the frame
  was ignored, so values were filled from one patient into the next; it now raises
  `ValueError`. Negative `max_gap_hours` raises.
- **`LagFeatureBuilder` lags and rolling windows must be positive.** A lag of 0 or
  below copied the current or a later value into the row. `lags=[]` now means no
  lags and `feature_cols=[]` no features, instead of the defaults. ([#40](https://github.com/chaitanyakasaraneni/clinops/issues/40))
- **`TemporalSplitter`** requires `0 < train_frac < 1` whether or not a cutoff is
  given, and raises if the cutoff leaves either split empty. A numeric time column
  (e.g. eICU minute offsets) is compared as numbers; a numeric cutoff on a datetime
  column, or a string cutoff on a numeric one, raises `TypeError`. ([#39](https://github.com/chaitanyakasaraneni/clinops/issues/39))
- **Rows with a missing id or time are left out** of `PatientSplitter`,
  `GroupedPatientSplitter`, and `TemporalSplitter` splits with a warning. The patient
  splitters had put every missing-id row into one pseudo-patient.
- **`MimicLoaderConfig` is a pydantic model** like the other configs, so it takes
  keyword arguments only, and `chunk_size <= 0` raises. ([#35](https://github.com/chaitanyakasaraneni/clinops/issues/35))
- **Unit conversion factors** for calcium, phosphate, and weight changed by 0.0021%
  or less, so that every conversion and its inverse round-trip exactly. ([#36](https://github.com/chaitanyakasaraneni/clinops/issues/36))
- **Impossible settings raise `ValueError`:** a `BoundSpec` with `low > high`, a
  `CohortAligner` window that is empty, PSI thresholds that are not positive or are out of
  order in `DistributionDriftDetector`, and `DataQualityChecker` with `max_null_rate` outside
  [0, 1], negative row limits, or `min_rows > max_rows`.
- **`EicuCohortConfig.random_state` is deprecated.** It was never used; setting it
  emits a `DeprecationWarning`. ([#32](https://github.com/chaitanyakasaraneni/clinops/issues/32))
- **The `fhir` extra is empty.** The FHIR loader never needed `fhir.resources`;
  `pip install clinops[fhir]` still works.

### Added

- `EicuLoader.load_infusion_drug()`. eICU table files are found case-insensitively
  (the demo ships `infusiondrug`, the full release `infusionDrug`).
- `LagFeatureBuilder(time_col=...)`, so it can order rows that do not come from
  `TemporalWindower`. ([#40](https://github.com/chaitanyakasaraneni/clinops/issues/40))
- `random_state=None` in the patient splitters gives a different split on each run.
- `FHIRLoader.patients()` returns a `deceased_time` column.
- The package ships `py.typed`, so type checkers use its annotations.

### Fixed

- `StratifiedPatientSplitter` stratifies on every class of a multiclass outcome.
  Previously only patients labelled 0 or 1 could be sampled for test, so other
  classes were always in train, and labels such as -1/1 raised an unclear error.
  Binary 0/1 splits are unchanged for a given `random_state`. `metadata` now
  reports `train_class_counts` and `test_class_counts`; the `*_outcome_rate`
  entries are only included for 0/1 outcomes. Non-ordinal labels that vary
  within a patient now require a `patient_outcome_fn` instead of taking an
  alphabetical maximum, a split that would leave train empty raises, and rows
  with a missing `id_col` are reported instead of dropped silently.
  ([pyOpenSci review](https://github.com/pyOpenSci/software-submission/issues/362#issuecomment-6540182036),
  [#38](https://github.com/chaitanyakasaraneni/clinops/issues/38))
- `PatientSplitter` raises `RuntimeError` if a patient ends up in both splits,
  like `GroupedPatientSplitter`, instead of only logging an error.
  ([#38](https://github.com/chaitanyakasaraneni/clinops/issues/38))
- `CohortAligner.align()` raised an opaque pandas `InvalidIndexError` when
  `anchor_df` had more than one anchor time per id, as with readmitted patients. It now
  raises a `ValueError` explaining how to align per stay (`id_col="stay_id"`) or
  keep one stay per patient. Missing columns raise a clear error, and events
  with no anchor are logged as dropped.
  ([pyOpenSci review](https://github.com/pyOpenSci/software-submission/issues/362#issuecomment-6540182036))
- `FlatFileLoader` reads Parquet files with dots in their name (e.g.
  `vitals.2024-01.parquet`); they were read as CSV and failed.
- `MimicIIILoader.prescriptions(drugs=...)` matches drug names literally, so names
  with parentheses or `+` work instead of matching nothing or raising.
- `GCSPipelineStore` / `S3PipelineStore.list_artifacts()` treat the store prefix and
  the `prefix` argument as folders: a store at `clinops` no longer lists
  `clinops-old/...` (as `-old/...`), and `list_artifacts("features")` no longer
  includes `features-old/...`. A store prefix with a leading slash now lists the
  artifacts it uploaded.
- `FHIRLoader`: references written `urn:uuid:<id>` (as in Synthea bundles) now
  match `Patient.id`; `deceasedDateTime` marks a patient deceased; blood pressure and
  other component Observations give one row per component instead of a `None` value;
  `effective_time` falls back to `effectivePeriod.start`.
- `TemporalWindower` keeps `label_col` with long-format input (the pivot dropped it),
  logs feature columns missing from the input (they stay all NaN), and returns the
  expected columns when no window fits, logging which subjects were too short.
- `ICDMapper`: a duplicate built-in mapping is removed (62 mappings), and
  `mappings=[]` means no mappings instead of the built-in table. `chapter()` no
  longer crashes on unmapped codes, and `harmonize()` warns how many codes had no
  mapping.
- `DistributionDriftDetector`: `columns=[]` monitors nothing instead of every column,
  and a detector fitted on data with no usable columns no longer reports that `fit()`
  was never called.
- `MimicTableLoader.summary()` reads Parquet tables instead of failing.
- eICU: the DNR exclusion log line uses the configured `dnr_window_hours`.
  ([#38](https://github.com/chaitanyakasaraneni/clinops/issues/38))

### Documentation

- **Outlier bounds are described accurately.** The docs, README, docstrings, and
  paper called the built-in `ClinicalOutlierClipper` bounds "published physiological
  bounds" and cited a textbook that does not contain them. They are plausibility
  limits chosen by the clinops authors; the preprocess guide now lists all 37 with
  their units, generated from the code and checked by a test (the previous
  partial table had wrong `sbp`/`dbp` limits). No bound values changed.
  ([#37](https://github.com/chaitanyakasaraneni/clinops/issues/37))
- **Paper.** The statement of need cites work that supports it (patient leakage:
  Saeb et al. 2017, Kapoor & Narayanan 2023), unsupported and mislabelled references
  are removed, MIMIC-III, eICU-CRD, `monitor`, and `orchestrate` are described, the
  test figures are current, and the example code, which did not run, is rewritten
  and executed in CI on synthetic MIMIC-IV data.
  ([#44](https://github.com/chaitanyakasaraneni/clinops/issues/44))
- `ICDMapper` docs state the real size of the built-in table (62 mappings, not
  ~3,000) and no longer claim Phecode or ICD-10 → ICD-9 mapping.
  ([#38](https://github.com/chaitanyakasaraneni/clinops/issues/38))
- `CITATION.cff` and `pyproject.toml` use the same keywords.
- The getting-started walkthrough runs as written: it pivots `chartevents` to one
  column per vital before clipping, aligns each ICU stay to its own admission,
  windows per stay, attaches the outcome per admission, and splits by patient.
  CI executes it on a synthetic MIMIC-IV copy with readmitted patients, and it runs
  unchanged on the open MIMIC-IV demo. The docs home page quickstart is also run in CI.
- README and guide examples were run on the MIMIC-IV and eICU-CRD demos and fixed
  where they failed: wide-format examples were given long-format input, and a time
  filter used dates no patient has. The temporal guide now runs top to bottom.
  Examples for FHIR, MIMIC-III, and flat files still need your own data.
- Imputation: `BACKWARD_FILL` and `LINEAR` are documented as retrospective only, with
  a "Fit on training data" section; the unsupported per-cohort `MEAN` claim is gone.
  ([#41](https://github.com/chaitanyakasaraneni/clinops/issues/41))
- `TemporalSplitter`: `train_frac` is a fraction of the time range, not of the rows.
  The split guide notes that MIMIC shifts dates per patient, so calendar cutoffs
  across patients do not separate real time periods (use `anchor_year_group`).
- Random seeds: the splitters' docs explain the fixed default of 42 and how to get an
  independent split. ([#32](https://github.com/chaitanyakasaraneni/clinops/issues/32))
- Unit conversions: the module docs explain when to use the convenience functions
  versus `UnitNormalizer`, and where each factor comes from.
  ([#36](https://github.com/chaitanyakasaraneni/clinops/issues/36))
- Every loader method documents all its parameters (eICU and MIMIC), and
  `extra_filter` is typed. ([#33](https://github.com/chaitanyakasaraneni/clinops/issues/33),
  [#34](https://github.com/chaitanyakasaraneni/clinops/issues/34))
- Memory: chunked reads hold only the matching rows when you filter; unfiltered
  loads return the whole table, and Parquet files are read whole.
- The README links installation from the top, and explains PhysioNet data access,
  the open demos, and cloud credentials for `clinops.orchestrate`.
- The ICU mortality notebook passes `feature_cols`, so outcome lags no longer leak
  into its features.

### Packaging and tooling

- The configured line length is 99 characters, the most PEP 8 allows for a project
  that opts into longer lines (its default is 79). CI lints and format-checks the
  whole repository, notebooks included.
- Unused dependencies are removed (`fhir.resources`, the BigQuery client), as is the
  stale `poetry.lock`.

## 0.6.1

A patch release with one bug fix and documentation, testing, and packaging
improvements from the [pyOpenSci review](https://github.com/pyOpenSci/software-submission/issues/362).
No other behavior changes.

### Fixed

- `ICDMapper.harmonize(..., output_col=...)` left rows that were already ICD-10
  as NaN in the output column; they are now carried over. Harmonizing in place
  (no `output_col`) was not affected.
  ([#26](https://github.com/chaitanyakasaraneni/clinops/pull/26))

### Documentation

- Tutorials are rendered with outputs in the docs and executed on every build.
  The README links to them. The previous docs links to the notebooks returned 404.
  ([#25](https://github.com/chaitanyakasaraneni/clinops/pull/25))
- Every docstring example is now self-contained and runnable, and CI checks
  that each one produces the output it shows. `Imputer` gained an example, and
  `LagFeatureBuilder`'s example no longer passes `id_col` to `fit_transform()`.
  ([#26](https://github.com/chaitanyakasaraneni/clinops/pull/26))
- Corrected feature counts: `UnitNormalizer` has 26 conversions (not 30) and
  `ClinicalOutlierClipper` has 37 built-in bounds (not 20). The preprocess guide's
  conversion table now matches `UNIT_CONVERSIONS`.
  ([#25](https://github.com/chaitanyakasaraneni/clinops/pull/25))
- Added `CITATION.cff`, which enables GitHub's "Cite this repository".
  ([#25](https://github.com/chaitanyakasaraneni/clinops/pull/25))

### Testing and packaging

- Python 3.13 and 3.14 are tested in CI and listed in the classifiers. Publishing
  to PyPI now requires those jobs and the strict docs build to pass.
  ([#27](https://github.com/chaitanyakasaraneni/clinops/pull/27))
- `clinops.orchestrate` storage and Step Functions I/O are tested against fake
  clients. Total coverage is now 94%.
  ([#27](https://github.com/chaitanyakasaraneni/clinops/pull/27))

## 0.6.0

This release fixes issues found during the
[pyOpenSci review](https://github.com/pyOpenSci/software-submission/issues/362).
Several fixes change results compared with 0.5.0; see **Behavior changes** below.

### Behavior changes

- **eICU labels count only measured values.** `EicuTableLoader` organ labels now
  fire only in hours where the triggering variable was actually measured, instead
  of on the forward-filled grid. Expect fewer positive labels. Set
  `EicuCohortConfig(label_mode="locf")` to reproduce results from 0.5.0 or earlier.
  ([#18](https://github.com/chaitanyakasaraneni/clinops/issues/18))
- **`TemporalWindower(imputation=...)` is applied.** Windows with no observations
  for a feature are now filled across each subject's windows (by default, from the
  previous window). `MEAN` and `MEDIAN` are no longer accepted by the windower;
  fit an `Imputer` on the training split instead.
  ([#15](https://github.com/chaitanyakasaraneni/clinops/issues/15))
- **Stricter schema validation.** `ClinicalSchema.validate` now enforces
  `ColumnSpec.dtype` and `allow_extra_columns=False`, and reports `min_value` or
  `max_value` set on a non-numeric column. Built-in MIMIC schemas are unaffected.
  ([#17](https://github.com/chaitanyakasaraneni/clinops/issues/17))
- **`Imputer` argument checks.** `max_gap_hours` without `time_col`, and
  `per_patient=True` without `id_col`, now raise `ValueError` instead of being
  silently ignored.

### Fixed

- `Imputer(MEAN/MEDIAN, per_patient=True)` now uses the statistics learned in
  `fit()`. Patients unseen at fit time fall back to the fitted global statistic,
  never to statistics of the data being transformed.
  ([#12](https://github.com/chaitanyakasaraneni/clinops/issues/12))
- `max_gap_hours` is measured from each column's last actual observation, so dense
  rows from other features no longer extend a stale value.
  ([#13](https://github.com/chaitanyakasaraneni/clinops/issues/13))
- `Imputer(LINEAR)` interpolates within each `id_col` group.
  ([#14](https://github.com/chaitanyakasaraneni/clinops/issues/14))
- `MimicLoader(chunk_size=...)` no longer raises `TypeError`. MIMIC-IV and MIMIC-III
  loaders apply filters to each chunk, so only matching rows are held in memory.
  ([#16](https://github.com/chaitanyakasaraneni/clinops/issues/16))
- `FHIRLoader.observations(category=...)` now filters by category.
  ([#17](https://github.com/chaitanyakasaraneni/clinops/issues/17))
- pandas 3 compatibility: MIMIC time filters and `UnitNormalizer` with integer
  values. ([#11](https://github.com/chaitanyakasaraneni/clinops/pull/11))

### Documentation and tooling

- README: comparison with PyHealth and scikit-learn, with a combined workflow
  example; module list, extras, and citation updated.
- CI runs the test suite against both pandas 2 and pandas 3, and pins
  `pandas-stubs` for reproducible type checking.

Thanks to [@alex09x](https://github.com/alex09x) for the review issues and fixes.
