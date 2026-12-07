---
title: 'clinops: A Python Toolkit for Clinical ML Data Pipelines'
tags:
  - Python
  - healthcare
  - machine learning
  - MIMIC-IV
  - clinical data
  - bioinformatics
  - EHR
authors:
  - name: Chaitanya Kasaraneni
    orcid: 0000-0001-5792-1095
    affiliation: 1
    url: https://ckasaraneni.com
affiliations:
  - name: Independent Researcher, Chicago, Illinois, USA
    index: 1
date: 23 February 2026
bibliography: paper.bib
---

# Summary

`clinops` is an open-source Python library that provides production-grade building
blocks for clinical machine learning (ML) data pipelines. It addresses the
recurring engineering overhead in healthcare AI research by packaging validated
patterns for data loading, preprocessing, feature engineering, and data splitting
into a single, well-tested toolkit. The library supports MIMIC-IV [@johnson2023mimic],
MIMIC-III [@johnson2016mimic], the eICU Collaborative Research Database
[@pollard2018eicu], FHIR R4 [@hl7fhir], and arbitrary flat clinical exports, and is designed to prevent
the class of silent data errors — patient leakage, unit heterogeneity, ICD version
discontinuities, and physiologically impossible values — that commonly affect
clinical ML workflows.

# Statement of need

Building a clinical ML model requires solving a set of data engineering problems
that are largely orthogonal to the scientific question being asked. Research
groups working with the same critical care databases repeatedly re-implement the
same extraction and cleaning steps, which costs time and makes results hard to
reproduce and compare [@johnson2018mimic]. General-purpose ML libraries do not
address the clinical-specific failure modes that distinguish healthcare data from
general tabular data, so each project has to guard against them itself.

**Patient leakage** inflates performance metrics in clinical ML. When
`sklearn.train_test_split` [@sklearn] is applied to admission- or record-level
data, a patient with several admissions can appear in both the training and test
sets, so the model can exploit patient-specific patterns rather than generalising
across patients. @saeb2017need show that record-wise cross-validation, which lets
one subject's records fall on both sides of the split, substantially overestimates
prediction accuracy compared with subject-wise cross-validation, which matches how
a clinical model is used on new patients. More broadly, @kapoor2023leakage identify leakage, including
non-independence between training and test data, as a widespread cause of
irreproducible results in ML-based science.

**Unit heterogeneity** in multi-site studies is a source of silent numerical
errors. Glucose reported in mmol/L from a European site is numerically
indistinguishable from mg/dL values from a US site without explicit unit
normalisation; the conversion factor of 18 is never applied automatically by
generic ML pipelines.

**ICD version discontinuity** affects any study spanning the October 2015 US
transition from ICD-9-CM to ICD-10-CM. MIMIC-IV contains both versions; MIMIC-III
is exclusively ICD-9. Without harmonisation, the same diagnosis appears as two
distinct codes, artificially inflating apparent feature cardinality and suppressing
apparent diagnosis prevalence after the transition date.

**Clinical outlier removal** using standard statistical methods (z-score, IQR) is
inappropriate for physiological measurements. A heart rate of 180 bpm is plausible
for a patient in supraventricular tachycardia and carries clinical signal; it is
not an outlier. A heart rate of 800 bpm is a data entry error. The distinction
requires physiological reference knowledge, not statistical thresholds.

`clinops` directly addresses each of these failure modes with validated, tested
abstractions. The library targets clinical ML researchers who need reliable data
pipelines without re-implementing these safeguards from scratch on every project.

# State of the field

Several tools prepare the same critical care databases. MIMIC-Extract
[@wang2020mimicextract] and FIDDLE [@tang2020fiddle] are end-to-end extraction
pipelines: each turns MIMIC (and, for FIDDLE, eICU) tables into a fixed feature
representation with built-in cleaning and aggregation choices. ricu
[@bennett2023ricu] gives R users a harmonised interface to MIMIC, eICU, HiRID, and
AUMCdb concepts. PyHealth [@yang2023pyhealth] is a PyTorch toolkit covering dataset
loading, predefined clinical tasks, models, and training, and overlaps with
`clinops` on loading, patient-level splitting, and ICD code mapping. scikit-learn
[@sklearn] provides group-aware splitters such as `StratifiedGroupKFold`, but no
clinical cleaning.

`clinops` occupies a different layer: composable pandas transformers that slot
into an existing Python workflow, whether the model is a scikit-learn classifier,
a statistical model, or a deep network. It is a separate library rather than a
contribution to these projects because each fixes a design that this layer must
avoid. The extraction pipelines commit users to one output representation;
PyHealth's components are built around its own dataset and task objects and a
PyTorch dependency; ricu is in R. The steps `clinops` adds, namely
plausibility-bound clipping, unit normalisation, timestamp-cutoff splits, gap-aware
windowing, and drift monitoring, are useful on their own and do not fit naturally
inside any of those abstractions.

# Software design

`clinops` has six modules. `clinops.ingest` loads MIMIC-III, MIMIC-IV
[@johnson2023mimic], eICU-CRD [@pollard2018eicu], FHIR R4 [@hl7fhir], and flat
files; `clinops.preprocess` provides `ClinicalOutlierClipper` (37 plausibility
bounds), `UnitNormalizer` (26 conversions), and `ICDMapper` (CMS General
Equivalence Mappings [@cms_gem]); `clinops.temporal` provides anchoring,
windowing, lag features, and imputation; `clinops.split` provides temporal,
patient-level, stratified, and grouped splitters; `clinops.monitor` checks data
quality and drift; and `clinops.orchestrate` stores artifacts on cloud storage and
deploys pipelines to AWS Step Functions. Five design decisions shape the library.

**DataFrames in, DataFrames out.** Every component accepts and returns pandas
DataFrames rather than a custom dataset object, so outputs can be inspected at any
step and passed to any modelling library. The cost is that data must fit in
memory; loaders reduce this by reading large event tables in chunks and keeping
only rows that match the requested stays or items.

**The scikit-learn interface, with fitting enforced.** Transformers use
`fit`/`transform`, so statistics such as imputation means are learned from
training data only. Where using test data would leak information, the library
raises instead of falling back: an unfitted mean or median `Imputer` refuses to
compute statistics from the data it is imputing.

**Fail loudly rather than silently.** Configurations are validated pydantic models,
and invalid settings raise errors instead of being clamped or ignored. Splitters
check that no patient appears in more than one partition, and the eICU builder
raises a `LeakageError` if a label-only variable reaches the feature matrix.

**Clinical knowledge as inspectable data.** Plausibility bounds, unit conversions,
and ICD mappings are plain tables that users can read and override. Each unit
conversion is defined once and its reverse is the exact reciprocal, so values
survive a round trip.

**Dataset quirks encoded in adapters.** Database-specific conventions are handled
explicitly in each loader and were checked against real downloads rather than
documentation alone: eICU's minute offsets from unit admission, its free-text lab
names, its de-identified ages (`"> 89"`), and its Glasgow Coma Scale charted in
`nurseCharting` rather than the lab table. Label definitions that depend on such
choices are configurable; for example, eICU organ-deterioration labels can fire
only in hours where the trigger variable was measured (`label_mode="observed"`)
or use carried-forward values.

The library is fully typed and passes `mypy --strict`. Continuous integration runs
about 600 tests (about 95% line coverage) on Python 3.12 to 3.14 with pandas 2 and
3, executes every docstring example, and runs the example below on synthetic
MIMIC-IV data.

# Research impact statement

@kasaraneni2026multiorgan developed a model that predicts deterioration in five
organ systems from 22 hourly features, using physiology-only outcome labels, and
evaluated it on MIMIC-III. That study extracted its data with SQL and named
external validation on eICU-CRD as the next step. `clinops` provides the pipeline
for that validation. Its eICU-CRD adapter builds the same 22 hourly features and
the same 24-hour observation and 6-hour prediction windows from the raw eICU
tables. It applies the paper's physiology-only label criteria, except that the
hepatic label uses bilirubin alone, and it raises an error if a label-only variable
reaches the features. It splits by patient rather than by admission time. The
validation study itself is in progress.

`clinops` has been released on PyPI since February 2026 (`pip install clinops`),
and versions 0.7.0 and 0.7.1 address the findings of its pyOpenSci peer review. The
source is on GitHub at
[https://github.com/chaitanyakasaraneni/clinops](https://github.com/chaitanyakasaraneni/clinops)
under the Apache 2.0 license.

# Example usage

The example below builds a leakage-safe mortality-prediction dataset from the first
48 hours of each ICU stay in MIMIC-IV.

```python
from clinops.ingest import MimicTableLoader
from clinops.preprocess import ClinicalOutlierClipper, ICDMapper
from clinops.split import StratifiedPatientSplitter
from clinops.temporal import CohortAligner, TemporalWindower

VITALS = {220045: "heart_rate", 220277: "spo2", 220210: "resp_rate"}

# Load tables with pre-built schemas; chartevents is filtered chunk by chunk
tbl = MimicTableLoader("/data/mimic-iv-2.2", chunk_size=1_000_000)
charts = tbl.chartevents(item_ids=list(VITALS))
stays, adm = tbl.icustays(), tbl.admissions()

# Harmonise ICD-9 and ICD-10 diagnoses into a new column and add chapter labels
# (ICD-9 codes without a mapping are NaN and labelled "Unknown"; load the full
# CMS GEM file with ICDMapper.from_gem_file() for complete coverage)
mapper = ICDMapper()
dx = mapper.harmonize(
    tbl.diagnoses_icd(primary_only=True),
    code_col="icd_code",
    version_col="icd_version",
    output_col="icd10_code",
)
dx["chapter"] = mapper.chapter_series(dx["icd10_code"])

# One column per vital sign, then clip physiologically impossible values
vitals = (
    charts.assign(vital=charts["itemid"].map(VITALS))
    .pivot_table(index=["stay_id", "charttime"], columns="vital", values="valuenum")
    .reset_index()
)
vitals = ClinicalOutlierClipper(action="clip").fit_transform(vitals)

# First 48 hours of each ICU stay, in 24-hour windows every 6 hours
aligned = CohortAligner(anchor_col="intime", id_col="stay_id", max_hours_after=48).align(
    vitals, stays[["stay_id", "intime"]]
)
windows = TemporalWindower(window_hours=24, step_hours=6).fit_transform(
    df=aligned, id_col="stay_id", time_col="charttime", feature_cols=list(VITALS.values())
)

# Attach in-hospital mortality, then split by patient, stratified on the outcome
outcome = stays[["stay_id", "subject_id", "hadm_id"]].merge(
    adm[["hadm_id", "hospital_expire_flag"]], on="hadm_id"
)
result = StratifiedPatientSplitter(
    id_col="subject_id", outcome_col="hospital_expire_flag", test_size=0.2
).split(windows.merge(outcome, on="stay_id"))
print(result.summary())
```

# AI usage disclosure

`clinops` is developed with AI assistance. Claude (Anthropic), via Claude Code
(Claude Opus models, including Opus 5.5), is used to find and fix bugs, to draft
tests, docstrings, documentation and review responses, and to check results on the
open PhysioNet demo datasets. Claude also helped draft and copy-edit this paper.
GitHub Copilot reviews pull requests automatically.

The author decides what to build and how, reviews and edits every AI-assisted
change, and requires tests and continuous integration to pass before merging.

# Acknowledgements

The author thanks the MIMIC project team at the MIT Laboratory for Computational
Physiology for maintaining the MIMIC-IV database and making it available to the
research community, and the pyOpenSci editor and reviewers for their review of
`clinops`. [TODO: author to state funding, or that this work received no specific
funding.]

# References