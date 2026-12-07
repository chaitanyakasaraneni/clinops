"""
Tests for the eICU-CRD adapter (clinops.ingest.eicu).

All fixtures are SYNTHETIC — eICU is credentialed PhysioNet data and must never
be committed. The synthetic tables reproduce the real eICU schema (column names,
offset-based time, free-text labs, string age) so the loader logic is exercised
end-to-end without any real data.

Edge cases covered (per the adapter spec):
- ``age = '> 89'``  → parsed to 90, patient retained as adult
- a patient with two stays (``uniquepid`` repeats) → grouped split keeps them together
- a stay with missing GCS → graceful NaN, no crash
- an unmapped ``labname`` → logged warning, row ignored (not an error)
- a stay above the missingness threshold → excluded from the cohort
- the leakage guard → label-only variables never reach the feature matrix
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clinops.ingest import EicuCohortConfig, EicuLoader, EicuTableLoader
from clinops.ingest.eicu import (
    FEATURE_COLUMNS,
    LEAKAGE_FORBIDDEN,
    ORGAN_LABELS,
    parse_eicu_age,
)
from clinops.ingest.mappings.eicu_lab_map import canonical_lab_features, map_labname
from clinops.ingest.schema import LeakageError
from clinops.split import GroupedPatientSplitter

# ---------------------------------------------------------------------------
# Small cohort config so sequences are exercised without large fixtures.
# ---------------------------------------------------------------------------

TEST_CFG = EicuCohortConfig(
    min_age=18,
    min_los_hours=4,
    max_icu_hours=8,
    observation_hours=2,
    prediction_hours=1,
    baseline_hours=3,
    missingness_threshold=0.50,
    first_stay_only=True,
)


def _vital_rows(stay: int, *, low_map: bool = False) -> pd.DataFrame:
    """Dense ~30-min vitalPeriodic rows over 8h for one stay."""
    offsets = list(range(0, 8 * 60, 30))
    n = len(offsets)
    rng = np.random.default_rng(stay)
    return pd.DataFrame(
        {
            "vitalperiodicid": [stay * 1000 + i for i in range(n)],
            "patientunitstayid": stay,
            "observationoffset": offsets,
            "temperature": rng.normal(37, 0.3, n).round(1),
            "sao2": (rng.normal(85, 2, n) if low_map else rng.normal(97, 1, n)).round(),
            "heartrate": rng.normal(85, 5, n).round(),
            "respiration": rng.normal(18, 2, n).round(),
            "cvp": np.nan,
            "etco2": np.nan,
            "systemicsystolic": rng.normal(120, 8, n).round(),
            "systemicdiastolic": rng.normal(70, 5, n).round(),
            "systemicmean": (rng.normal(60, 3, n) if low_map else rng.normal(85, 5, n)).round(),
            "pasystolic": np.nan,
            "padiastolic": np.nan,
            "pamean": np.nan,
            "st1": np.nan,
            "st2": np.nan,
            "st3": np.nan,
            "icp": np.nan,
        }
    )


def _lab_rows(stay: int, *, include_unmapped: bool = False) -> pd.DataFrame:
    """Long-format lab rows mapping to canonical features."""
    base = [
        ("creatinine", 1.0),
        ("total bilirubin", 0.8),
        ("lactate", 1.2),
        ("pH", 7.38),
        ("paO2", 95.0),
        ("paCO2", 40.0),
        ("FiO2", 40.0),
        ("platelets x 1000", 220.0),
        ("WBC x 1000", 8.0),
    ]
    if include_unmapped:
        base.append(("troponin - I", 0.01))  # not in EICU_LAB_MAP
    recs = []
    for h in range(0, 8):  # one set per hour
        for name, val in base:
            recs.append(
                {
                    "labid": stay * 10000 + h * 100 + len(recs),
                    "patientunitstayid": stay,
                    "labresultoffset": h * 60 + 5,
                    "labtypeid": 1,
                    "labname": name,
                    "labresult": val,
                    "labresulttext": str(val),
                    "labmeasurenamesystem": "",
                    "labmeasurenameinterface": "",
                    "labresultrevisedoffset": h * 60 + 5,
                }
            )
    return pd.DataFrame(recs)


def _gcs_rows(stay: int, value: int = 15) -> pd.DataFrame:
    recs = []
    for h in range(0, 8):
        recs.append(
            {
                "nursingchartid": stay * 100 + h,
                "patientunitstayid": stay,
                "nursingchartoffset": h * 60 + 10,
                "nursingchartentryoffset": h * 60 + 10,
                "nursingchartcelltypecat": "Scores",
                "nursingchartcelltypevallabel": "Glasgow coma score",
                "nursingchartcelltypevalname": "GCS Total",
                "nursingchartvalue": str(value),
            }
        )
    return pd.DataFrame(recs)


@pytest.fixture
def eicu_dir(tmp_path: Path) -> Path:
    """Write a synthetic eICU-CRD directory and return its path."""
    d = tmp_path / "eicu-crd"
    d.mkdir()

    # patient.csv ----------------------------------------------------------
    patient = pd.DataFrame(
        [
            # P1 normal adult, single stay
            _pt(101, "P1", "67", "Male", "MICU", los_min=480, visit=1),
            # P2 two stays — first_stay_only must keep 201, drop 202
            _pt(201, "P2", "55", "Female", "SICU", los_min=480, visit=1),
            _pt(202, "P2", "55", "Female", "SICU", los_min=480, visit=2),
            # P3 age '> 89' → 90, adult, retained
            _pt(301, "P3", "> 89", "Male", "Cardiac ICU", los_min=480, visit=1),
            # P4 missing GCS, otherwise fine
            _pt(401, "P4", "72", "Female", "Neuro ICU", los_min=480, visit=1),
            # P5 high-missingness stay → excluded by missingness filter
            _pt(501, "P5", "60", "Male", "MICU", los_min=480, visit=1),
            # P6 pediatric → excluded by adult filter
            _pt(601, "P6", "10", "Female", "MICU", los_min=480, visit=1),
            # P7 short LOS → excluded by min_los filter
            _pt(701, "P7", "45", "Male", "MICU", los_min=120, visit=1),
            # P8 DNR within 6h → excluded
            _pt(801, "P8", "80", "Male", "MICU", los_min=480, visit=1),
        ]
    )
    patient.to_csv(d / "patient.csv", index=False)

    # vitalPeriodic.csv ----------------------------------------------------
    vitals = pd.concat(
        [_vital_rows(s) for s in [101, 201, 301, 401, 601, 701, 801]]
        # P5 (501): only 2 of 8 hours have vitals → high missingness
        + [_vital_rows(501).iloc[:4]],
        ignore_index=True,
    )
    vitals.to_csv(d / "vitalPeriodic.csv", index=False)

    # vitalAperiodic.csv (NIBP fallback) -----------------------------------
    aperiodic = pd.DataFrame(
        {
            "vitalaperiodicid": [1, 2],
            "patientunitstayid": [101, 301],
            "observationoffset": [35, 35],
            "noninvasivesystolic": [118, 119],
            "noninvasivediastolic": [68, 69],
            "noninvasivemean": [84, 85],
            "paop": [np.nan, np.nan],
            "cardiacoutput": [np.nan, np.nan],
            "cardiacinput": [np.nan, np.nan],
            "svr": [np.nan, np.nan],
            "svri": [np.nan, np.nan],
            "pvr": [np.nan, np.nan],
            "pvri": [np.nan, np.nan],
        }
    )
    aperiodic.to_csv(d / "vitalAperiodic.csv", index=False)

    # lab.csv (P1 carries an unmapped labname) -----------------------------
    labs = pd.concat(
        [_lab_rows(101, include_unmapped=True)]
        + [_lab_rows(s) for s in [201, 301, 401, 501, 601, 701, 801]],
        ignore_index=True,
    )
    labs.to_csv(d / "lab.csv", index=False)

    # nurseCharting.csv (P4=401 deliberately has NO GCS rows) --------------
    gcs = pd.concat(
        [_gcs_rows(s) for s in [101, 201, 301, 501, 601, 701, 801]],
        ignore_index=True,
    )
    gcs.to_csv(d / "nurseCharting.csv", index=False)

    # medication.csv (vasopressor for 101) ---------------------------------
    med = pd.DataFrame(
        {
            "medicationid": [1],
            "patientunitstayid": [101],
            "drugorderoffset": [60],
            "drugstartoffset": [60],
            "drugivadmixture": [""],
            "drugordercancelled": ["No"],
            "drugname": ["NOREPINEPHRINE 4 MG/250 ML NS INFUSION"],
            "drughiclseqno": [1],
            "dosage": ["5 mcg/min"],
            "routeadmin": ["IV"],
            "frequency": [""],
            "loadingdose": [""],
            "prn": ["No"],
            "drugstopoffset": [300],
            "gtc": [0],
        }
    )
    med.to_csv(d / "medication.csv", index=False)

    # respiratoryCare.csv (mech vent for 301) ------------------------------
    resp = pd.DataFrame(
        {
            "respcareid": [1],
            "patientunitstayid": [301],
            "respcarestatusoffset": [30],
            "currenthistoryseqnum": [1],
            "airwaytype": ["ETT"],
            "ventstartoffset": [30],
            "ventendoffset": [240],
        }
    )
    resp.to_csv(d / "respiratoryCare.csv", index=False)

    # treatment.csv (RRT for 401) ------------------------------------------
    treat = pd.DataFrame(
        {
            "treatmentid": [1],
            "patientunitstayid": [401],
            "treatmentoffset": [120],
            "treatmentstring": ["renal|dialysis|hemodialysis"],
            "activeupondischarge": ["true"],
        }
    )
    treat.to_csv(d / "treatment.csv", index=False)

    # diagnosis.csv (normal diagnoses; eICU has no DNR here) ---------------
    diag = pd.DataFrame(
        {
            "diagnosisid": [1, 2],
            "patientunitstayid": [101, 301],
            "activeupondischarge": ["true", "true"],
            "diagnosisoffset": [200, 200],
            "diagnosisstring": ["sepsis", "acute respiratory failure"],
            "icd9code": ["995.91", "518.81"],
            "diagnosispriority": ["Primary", "Primary"],
        }
    )
    diag.to_csv(d / "diagnosis.csv", index=False)

    # carePlanGeneral.csv (DNR within 6h for 801 — eICU's real DNR location)
    cpg = pd.DataFrame(
        {
            "cplgeneralid": [1, 2],
            "patientunitstayid": [801, 101],
            "activeupondischarge": ["true", "true"],
            "cplitemoffset": [120, 300],
            "cplgroup": ["Care Limitation", "Care Limitation"],
            "cplitemvalue": ["Do not resuscitate", "Full therapy"],
        }
    )
    cpg.to_csv(d / "carePlanGeneral.csv", index=False)

    # apachePatientResult.csv ----------------------------------------------
    apache = pd.DataFrame(
        {
            "apachepatientresultsid": [1, 2],
            "patientunitstayid": [101, 301],
            "physicianspeciality": ["", ""],
            "physicianinterventioncategory": ["", ""],
            "acutephysiologyscore": [40, 55],
            "apachescore": [62, 78],
            "apacheversion": ["IVa", "IVa"],
            "predictedicumortality": [0.1, 0.2],
            "actualicumortality": ["ALIVE", "ALIVE"],
            "predictediculos": [3.0, 4.0],
            "actualiculos": [3.5, 4.5],
            "predictedhospitalmortality": [0.1, 0.2],
            "actualhospitalmortality": ["ALIVE", "ALIVE"],
            "predictedhospitallos": [5.0, 6.0],
            "actualhospitallos": [5.5, 6.5],
            "preopmi": [0, 0],
            "preopcardiaccath": [0, 0],
            "ptcawithin24h": [0, 0],
            "unabridgedunitlos": [3.5, 4.5],
            "unabridgedhosplos": [5.5, 6.5],
            "actualventdays": [1, 2],
            "predventdays": [1, 2],
            "unabridgedactualventdays": [1, 2],
        }
    )
    apache.to_csv(d / "apachePatientResult.csv", index=False)

    return d


def _pt(
    stay: int,
    uniquepid: str,
    age: str,
    gender: str,
    unittype: str,
    *,
    los_min: int,
    visit: int,
) -> dict:
    """One synthetic patient.csv row (only the columns the loader reads matter)."""
    return {
        "patientunitstayid": stay,
        "patienthealthsystemstayid": int(uniquepid[1:]) * 10,
        "gender": gender,
        "age": age,
        "ethnicity": "Caucasian",
        "hospitalid": 100 + (stay % 3),
        "wardid": 1,
        "apacheadmissiondx": "Sepsis",
        "admissionheight": 170.0,
        "hospitaladmittime24": "00:00:00",
        "hospitaladmitoffset": -60,
        "hospitaladmitsource": "ED",
        "hospitaldischargeyear": 2015,
        "hospitaldischargetime24": "00:00:00",
        "hospitaldischargeoffset": los_min + 600,
        "hospitaldischargelocation": "Home",
        "hospitaldischargestatus": "Alive",
        "unittype": unittype,
        "unitadmittime24": "12:00:00",
        "unitadmitsource": "ED",
        "unitvisitnumber": visit,
        "unitstaytype": "admit",
        "admissionweight": 80.0,
        "dischargeweight": 80.0,
        "unitdischargetime24": "20:00:00",
        "unitdischargeoffset": los_min,
        "unitdischargelocation": "Floor",
        "unitdischargestatus": "Alive",
        "uniquepid": uniquepid,
    }


# ---------------------------------------------------------------------------
# Pure-function tests
# ---------------------------------------------------------------------------


def test_parse_eicu_age_over_89():
    assert parse_eicu_age("> 89") == 90.0
    assert parse_eicu_age("67") == 67.0
    assert np.isnan(parse_eicu_age(""))
    assert np.isnan(parse_eicu_age(None))


def test_lab_map_canonical_and_unmapped():
    assert map_labname("WBC x 1000") == "wbc"
    assert map_labname("  Total Bilirubin ") == "bilirubin"
    assert map_labname("paO2") == "pao2"
    assert map_labname("troponin - I") is None
    assert "gcs_total" not in canonical_lab_features()  # GCS comes from nurseCharting


def test_feature_schema_invariants():
    assert len(FEATURE_COLUMNS) == 22
    assert not (LEAKAGE_FORBIDDEN & set(FEATURE_COLUMNS))
    assert len(ORGAN_LABELS) == 5


# ---------------------------------------------------------------------------
# EicuLoader (low-level)
# ---------------------------------------------------------------------------


def test_loader_reads_tables(eicu_dir: Path):
    loader = EicuLoader(eicu_dir)
    pt = loader.load_patient()
    assert len(pt) == 9
    assert {"uniquepid", "patientunitstayid", "age"} <= set(pt.columns)

    vp = loader.load_vital_periodic(patient_unit_stay_ids=[101])
    assert (vp["patientunitstayid"] == 101).all()

    lab = loader.load_lab(patient_unit_stay_ids=[101], labnames=["creatinine"])
    assert set(lab["labname"].str.lower()) == {"creatinine"}


def test_loader_chunked_filter_pushdown(eicu_dir: Path):
    # Tiny chunk_size forces the chunked path; stay filter must still work.
    loader = EicuLoader(eicu_dir, chunk_size=7)
    vp = loader.load_vital_periodic(patient_unit_stay_ids=[301])
    assert len(vp) > 0
    assert set(vp["patientunitstayid"].unique()) == {301}


# ---------------------------------------------------------------------------
# EicuTableLoader (high-level)
# ---------------------------------------------------------------------------


def test_build_cohort_applies_filters(eicu_dir: Path):
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    cohort = loader.build_cohort()
    stays = set(cohort["patientunitstayid"])

    # Retained: P1, P2(first stay 201), P3(>89), P4, P5(missingness handled later)
    assert {101, 201, 301, 401} <= stays
    # P3 age '> 89' parsed to 90
    assert cohort.loc[cohort["patientunitstayid"] == 301, "age"].iloc[0] == 90.0
    # Excluded
    assert 202 not in stays  # second stay of P2
    assert 601 not in stays  # pediatric
    assert 701 not in stays  # short LOS
    assert 801 not in stays  # DNR within 6h
    # APACHE joined
    assert cohort.loc[cohort["patientunitstayid"] == 101, "apache_ii"].iloc[0] == 62


def test_build_feature_matrix_shape_and_no_leakage(eicu_dir: Path):
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    fm = loader.build_feature_matrix()
    assert list(fm.columns) == ["patientunitstayid", "hour", *FEATURE_COLUMNS]
    # Leakage-forbidden columns are absent
    assert not (LEAKAGE_FORBIDDEN & set(fm.columns))
    # Treatment flags are present and 0/1
    for col in ["vasopressor_flag", "mechanical_ventilation_flag", "rrt_flag"]:
        assert set(fm[col].unique()) <= {0, 1}
    # Vasopressor flag fired for stay 101 (norepinephrine, offsets 60–300 min)
    s101 = fm[fm["patientunitstayid"] == 101]
    assert s101["vasopressor_flag"].max() == 1


def test_leakage_guard_raises(eicu_dir: Path, monkeypatch):
    # Force a label-only variable into the feature set; the guard must refuse.
    import clinops.ingest.eicu as eicu_mod

    monkeypatch.setattr(
        eicu_mod, "FEATURE_COLUMNS", [*eicu_mod.FEATURE_COLUMNS, "baseline_creatinine"]
    )
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    with pytest.raises(LeakageError, match="baseline_creatinine"):
        loader.build_feature_matrix()


def test_missing_gcs_is_graceful(eicu_dir: Path):
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    fm = loader.build_feature_matrix()
    s401 = fm[fm["patientunitstayid"] == 401]
    # P4 has no nurseCharting GCS rows → gcs_total all NaN, no crash
    assert s401["gcs_total"].isna().all()


def test_high_missingness_stay_excluded(eicu_dir: Path):
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    fm = loader.build_feature_matrix()
    # P5 (501) only had vitals for the first 2h of an 8h stay → excluded
    assert 501 not in set(fm["patientunitstayid"])


def test_unmapped_labname_warns_not_errors(eicu_dir: Path, caplog):
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    with caplog.at_level("WARNING"):
        loader.build_feature_matrix()
    assert any("unmapped labname" in r.message for r in caplog.records)


def test_build_labels(eicu_dir: Path):
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    labels = loader.build_labels()
    assert list(labels.columns) == ["patientunitstayid", "hour", *ORGAN_LABELS]
    for organ in ORGAN_LABELS:
        assert set(labels[organ].unique()) <= {0, 1}


def test_build_sequences_shapes(eicu_dir: Path):
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    x_arr, y_arr = loader.build_sequences()
    assert x_arr.ndim == 3
    assert x_arr.shape[1] == TEST_CFG.observation_hours
    assert x_arr.shape[2] == len(FEATURE_COLUMNS)
    assert y_arr.shape[1] == len(ORGAN_LABELS)
    assert x_arr.shape[0] == y_arr.shape[0] > 0


# ---------------------------------------------------------------------------
# GroupedPatientSplitter — uniquepid grouping
# ---------------------------------------------------------------------------


def test_grouped_split_no_patient_leak():
    # Two stays per patient; split must keep each patient wholly in one fold.
    rows = []
    for p in range(30):
        for stay in range(2):
            rows.append({"uniquepid": f"P{p}", "patientunitstayid": p * 10 + stay})
    df = pd.DataFrame(rows)

    splitter = GroupedPatientSplitter(
        group_col="uniquepid",
        stay_col="patientunitstayid",
        val_size=0.2,
        test_size=0.2,
        random_state=42,
    )
    res = splitter.split(df)
    g = "uniquepid"
    assert not (set(res.train[g]) & set(res.val[g]))
    assert not (set(res.train[g]) & set(res.test[g]))
    assert not (set(res.val[g]) & set(res.test[g]))
    # every stay accounted for exactly once
    total = len(res.train) + len(res.val) + len(res.test)
    assert total == len(df)


def test_grouped_split_leak_raises(monkeypatch):
    # Simulate a bug that puts one patient in two folds: the permutation
    # repeats the first group, so it lands in both test and validation.
    class RepeatingRng:
        def permutation(self, groups):
            return np.concatenate([groups[:1], groups])

    monkeypatch.setattr(np.random, "default_rng", lambda seed: RepeatingRng())
    df = pd.DataFrame({"uniquepid": [f"P{i}" for i in range(10)]})
    with pytest.raises(RuntimeError, match="leaked across folds"):
        GroupedPatientSplitter(val_size=0.1, test_size=0.1).split(df)


def test_grouped_split_is_deterministic():
    df = pd.DataFrame({"uniquepid": [f"P{i // 2}" for i in range(40)]})
    a = GroupedPatientSplitter(random_state=7).split(df)
    b = GroupedPatientSplitter(random_state=7).split(df)
    assert set(a.test["uniquepid"]) == set(b.test["uniquepid"])


@pytest.mark.parametrize("n_groups", [1, 2])
def test_grouped_split_raises_for_tiny_cohort(n_groups):
    # A three-way split is impossible with <3 groups; must raise, not return an
    # empty train fold.
    df = pd.DataFrame({"uniquepid": [f"P{i}" for i in range(n_groups)]})
    with pytest.raises(ValueError, match="at least 3 groups"):
        GroupedPatientSplitter().split(df)


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_config_rejects_window_larger_than_horizon():
    # observation_hours + prediction_hours must fit within max_icu_hours.
    with pytest.raises(ValueError, match="max_icu_hours"):
        EicuCohortConfig(max_icu_hours=8, observation_hours=24, prediction_hours=6)


def test_config_rejects_nonpositive_and_out_of_range():
    with pytest.raises(ValueError, match="must be positive"):
        EicuCohortConfig(min_los_hours=0)
    with pytest.raises(ValueError, match="missingness_threshold"):
        EicuCohortConfig(missingness_threshold=1.5)


# ---------------------------------------------------------------------------
# Regression tests for review fixes
# ---------------------------------------------------------------------------


def test_dnr_filter_respects_care_limitation_group(tmp_path: Path):
    # Only DNR rows in the 'Care Limitation' group, within the window, exclude.
    d = tmp_path / "eicu-crd"
    d.mkdir()
    pd.DataFrame(
        {
            "cplgeneralid": [1, 2, 3],
            "patientunitstayid": [1, 2, 3],
            "cplitemoffset": [60, 60, 5000],
            "cplgroup": ["Care Limitation", "Care Plan General", "Care Limitation"],
            "cplitemvalue": ["Do not resuscitate", "Do not resuscitate", "Do not resuscitate"],
        }
    ).to_csv(d / "carePlanGeneral.csv", index=False)
    loader = EicuTableLoader(d, config=TEST_CFG)
    dnr = loader._dnr_stays(within_minutes=360)
    assert dnr == {1}  # stay 2: wrong group; stay 3: outside the 6h window


def test_load_large_columns_on_parquet(tmp_path: Path):
    # `columns=` must work for Parquet-backed tables (no CSV reader on .parquet).
    pytest.importorskip("pyarrow")
    d = tmp_path / "eicu-crd"
    d.mkdir()
    _vital_rows(101).to_parquet(d / "vitalPeriodic.parquet", index=False)
    loader = EicuLoader(d)
    out = loader.load_vital_periodic(patient_unit_stay_ids=[101], columns=["heartrate", "sao2"])
    assert {"patientunitstayid", "heartrate", "sao2"} <= set(out.columns)
    assert (out["patientunitstayid"] == 101).all()


def test_build_sequences_does_not_mutate_config(eicu_dir: Path):
    cfg = EicuCohortConfig(
        min_age=18,
        min_los_hours=4,
        max_icu_hours=8,
        observation_hours=2,
        prediction_hours=1,
        baseline_hours=3,
        missingness_threshold=0.50,
    )
    loader = EicuTableLoader(eicu_dir, config=cfg)
    before = (cfg.max_icu_hours, cfg.observation_hours, cfg.prediction_hours)
    loader.build_sequences(observation_hours=3, prediction_hours=2, max_icu_hours=6)
    after = (cfg.max_icu_hours, cfg.observation_hours, cfg.prediction_hours)
    assert before == after == (8, 2, 1)


def test_build_sequences_rejects_invalid_override(eicu_dir: Path):
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    with pytest.raises(ValueError, match="must be positive"):
        loader.build_sequences(observation_hours=0)
    with pytest.raises(ValueError, match="max_icu_hours"):
        # observation + prediction (8 + 4) exceeds max_icu_hours (8)
        loader.build_sequences(observation_hours=8, prediction_hours=4)


def test_dnr_skips_when_columns_missing(tmp_path: Path):
    # A malformed carePlanGeneral (no patientunitstayid) must skip cleanly,
    # not raise KeyError.
    d = tmp_path / "eicu-crd"
    d.mkdir()
    pd.DataFrame({"cplgroup": ["Care Limitation"], "cplitemvalue": ["Do not resuscitate"]}).to_csv(
        d / "carePlanGeneral.csv", index=False
    )
    loader = EicuTableLoader(d, config=TEST_CFG)
    assert loader._dnr_stays(within_minutes=360) == set()


# ---------------------------------------------------------------------------
# label_mode (clinops#18): carried-forward values must not create labels
# ---------------------------------------------------------------------------


def _single_high_creatinine(eicu_dir: Path, stay: int = 201) -> None:
    """Creatinine for ``stay`` measured once (3.0 at hour 0) and never again."""
    path = eicu_dir / "lab.csv"
    lab = pd.read_csv(path)
    is_cr = (lab["patientunitstayid"] == stay) & (lab["labname"] == "creatinine")
    first = lab[is_cr]["labresultoffset"].min()
    lab = lab[~is_cr | (lab["labresultoffset"] == first)].copy()
    lab.loc[is_cr & (lab["labresultoffset"] == first), "labresult"] = 3.0
    lab.to_csv(path, index=False)


def _renal(eicu_dir: Path, label_mode: str, stay: int = 201) -> list[int]:
    cfg = TEST_CFG.model_copy(update={"label_mode": label_mode})
    labels = EicuTableLoader(eicu_dir, config=cfg).build_labels()
    return labels[labels["patientunitstayid"] == stay].sort_values("hour")["renal"].tolist()


def test_observed_labels_ignore_carried_forward_values(eicu_dir: Path):
    _single_high_creatinine(eicu_dir)
    renal = _renal(eicu_dir, "observed")
    # Only the hour the 3.0 was measured is positive.
    assert renal[0] == 1
    assert renal[1:] and set(renal[1:]) == {0}


def test_locf_labels_reproduce_previous_definition(eicu_dir: Path):
    _single_high_creatinine(eicu_dir)
    renal = _renal(eicu_dir, "locf")
    assert set(renal) == {1}


def test_default_label_mode_is_observed():
    assert EicuCohortConfig().label_mode == "observed"


def test_observed_flags_not_in_outputs(eicu_dir: Path):
    loader = EicuTableLoader(eicu_dir, config=TEST_CFG)
    for frame in (loader.build_labels(), loader.build_feature_matrix()):
        assert not any(c.startswith("_observed_") for c in frame.columns)


def test_invalid_label_mode_rejected():
    with pytest.raises(ValueError):
        EicuCohortConfig(label_mode="carry")


# ---------------------------------------------------------------------------
# vasopressor_source: infusionDrug by default, medication orders as fallback
# ---------------------------------------------------------------------------

# Hospitals in the fixture are 100 + stay % 3: 201 -> 100, 301 -> 101, 101/401 -> 102.


def _write_infusions(eicu_dir: Path, rows: list[tuple[int, int, str, str]]) -> None:
    pd.DataFrame(
        [
            {
                "infusiondrugid": i,
                "patientunitstayid": stay,
                "infusionoffset": offset,
                "drugname": name,
                "drugrate": rate,
                "infusionrate": "",
                "drugamount": "",
                "volumeoffluid": "",
                "patientweight": 80,
            }
            for i, (stay, offset, name, rate) in enumerate(rows)
        ]
    ).to_csv(eicu_dir / "infusiondrug.csv", index=False)  # lowercase, as in the demo


def _write_orders(eicu_dir: Path, rows: list[dict]) -> None:
    base = {
        "drugorderoffset": 60,
        "drugstartoffset": 60,
        "drugstopoffset": 300,
        "drugivadmixture": "",
        "drugordercancelled": "No",
        "drughiclseqno": np.nan,
        "dosage": "",
        "routeadmin": "IV",
        "frequency": "",
        "loadingdose": "",
        "prn": "No",
        "gtc": 0,
    }
    frame = pd.DataFrame([{**base, "medicationid": i, **r} for i, r in enumerate(rows)])
    frame.to_csv(eicu_dir / "medication.csv", index=False)


def _vaso_hours(eicu_dir: Path, **cfg) -> dict[int, list[int]]:
    config = TEST_CFG.model_copy(update=cfg)
    loader = EicuTableLoader(eicu_dir, config=config)
    stays = loader.build_cohort()["patientunitstayid"].astype(int).tolist()
    treat = loader._hourly_treatments(stays)
    on = treat[treat["vasopressor_flag"] == 1]
    return {int(s): sorted(int(h) for h in g["hour"]) for s, g in on.groupby("patientunitstayid")}


def test_default_vasopressor_source_is_infusion():
    assert EicuCohortConfig().vasopressor_source == "infusion"
    with pytest.raises(ValueError):
        EicuCohortConfig(vasopressor_source="orders")


def test_infusion_rate_drives_vasopressor_hours(eicu_dir: Path):
    _write_infusions(
        eicu_dir,
        [
            # 201: running 60-239 min (hours 1-3), stopped by a zero rate at 240.
            (201, 60, "Norepinephrine (mcg/min)", "5"),
            (201, 120, "Norepinephrine (mcg/min)", "8"),
            (201, 240, "Norepinephrine (mcg/min)", "0"),
            # 301: one charting with nothing after it holds for at most 4 hours.
            (301, 0, "Epinephrine (mcg/min)", "2"),
            # Not vasopressors / not running.
            (301, 300, "Racepinephrine", "1"),
            (201, 400, "Propofol (mcg/kg/min)", "20"),
        ],
    )
    # 201 also has an order; at an infusion-charting hospital it is ignored.
    _write_orders(
        eicu_dir,
        [
            {"patientunitstayid": 201, "drugname": "NOREPINEPHRINE", "drugstopoffset": 470},
            {"patientunitstayid": 101, "drugname": "NOREPINEPHRINE 4 MG/250 ML NS"},
        ],
    )
    hours = _vaso_hours(eicu_dir)
    assert hours[201] == [1, 2, 3]
    assert hours[301] == [0, 1, 2, 3]
    # 101 is at a hospital with no infusion charting: its order is used (60-300 min).
    assert hours[101] == [1, 2, 3, 4, 5]


def test_brand_and_generic_names_are_one_infusion(eicu_dir: Path):
    # A rate charted under the brand name is stopped by a zero rate charted under
    # the generic name (and vice versa), because both map to the same drug.
    _write_infusions(
        eicu_dir,
        [
            (201, 60, "Neo-Synephrine (mcg/min)", "50"),
            (201, 120, "Phenylephrine (mcg/min)", "0"),
            (301, 0, "Norepinephrine (mcg/min)", "4"),
            (301, 60, "Levophed (mcg/min)", "0"),
        ],
    )
    hours = _vaso_hours(eicu_dir)
    assert hours[201] == [1]
    assert hours[301] == [0]


def test_blank_infusion_rate_is_ignored(eicu_dir: Path):
    # A charting with no rate neither stops the running infusion nor starts one.
    _write_infusions(
        eicu_dir,
        [
            (201, 60, "Norepinephrine (mcg/min)", "5"),
            (201, 120, "Norepinephrine (mcg/min)", ""),
            (201, 180, "Norepinephrine (mcg/min)", "0"),
        ],
    )
    assert _vaso_hours(eicu_dir)[201] == [1, 2]


def test_drug_codes_are_learned_from_every_hospital(eicu_dir: Path):
    # 201's hospital charts infusions, so its own orders are not used for its flag,
    # but its named order still teaches that HICL 2051 is norepinephrine. 101 is at
    # a hospital without infusion charting; its unnamed order with that code counts.
    _write_infusions(eicu_dir, [(201, 60, "Norepinephrine (mcg/min)", "5")])
    _write_orders(
        eicu_dir,
        [
            {"patientunitstayid": 201, "drugname": "NOREPINEPHRINE", "drughiclseqno": 2051},
            {"patientunitstayid": 101, "drugname": np.nan, "drughiclseqno": 2051},
        ],
    )
    assert _vaso_hours(eicu_dir)[101] == [1, 2, 3, 4, 5]


def test_no_fallback_when_every_hospital_charts_infusions(eicu_dir: Path, caplog):
    # Every fixture hospital (100, 101, 102) charts an infusion, so no stay falls
    # back to medication orders, even one with a vasopressor order of its own.
    _write_infusions(
        eicu_dir,
        [
            (201, 60, "Norepinephrine (mcg/min)", "5"),
            (301, 60, "Vasopressin (units/min)", "0.04"),
            (101, 60, "Dopamine (mcg/kg/min)", "0"),
        ],
    )
    _write_orders(eicu_dir, [{"patientunitstayid": 401, "drugname": "NOREPINEPHRINE"}])
    with caplog.at_level("INFO", logger="clinops.ingest.eicu"):
        hours = _vaso_hours(eicu_dir)
    assert "without infusion charting" not in caplog.text
    assert set(hours) == {201, 301}  # 101 charted a zero rate; 401's order is ignored


def test_charting_hospitals_come_from_the_whole_infusion_table(eicu_dir: Path):
    # 202 is dropped from the cohort (first_stay_only), but its infusion rows show
    # that its hospital (101) charts infusions. 301 is at the same hospital, so its
    # order must not be used, even though no cohort stay at 101 has an infusion row.
    _write_infusions(eicu_dir, [(202, 60, "Norepinephrine (mcg/min)", "5")])
    _write_orders(eicu_dir, [{"patientunitstayid": 301, "drugname": "NOREPINEPHRINE"}])
    assert 301 not in _vaso_hours(eicu_dir)


def test_drug_codes_are_learned_from_stays_outside_the_cohort(eicu_dir: Path):
    # The only named order with code 2051 belongs to 202, which is not in the
    # cohort; it still identifies 2051 as norepinephrine for 101's unnamed order.
    _write_orders(
        eicu_dir,
        [
            {"patientunitstayid": 202, "drugname": "NOREPINEPHRINE", "drughiclseqno": 2051},
            {"patientunitstayid": 101, "drugname": np.nan, "drughiclseqno": 2051},
            # A code that also carries a non-vasopressor name is not trusted.
            {"patientunitstayid": 202, "drugname": "PHENYLEPHRINE", "drughiclseqno": 77},
            {"patientunitstayid": 202, "drugname": "SALINE FLUSH", "drughiclseqno": 77},
            {"patientunitstayid": 401, "drugname": np.nan, "drughiclseqno": 77},
        ],
    )
    hours = _vaso_hours(eicu_dir)
    assert hours[101] == [1, 2, 3, 4, 5]
    assert 401 not in hours


def test_fallback_orders_skip_non_administered_and_non_systemic(eicu_dir: Path):
    # No infusionDrug file at all: every stay falls back to medication orders.
    _write_orders(
        eicu_dir,
        [
            # Named order teaches that HICL 2051 is norepinephrine ...
            {
                "patientunitstayid": 101,
                "drugname": "Norepinephrine 8 mg in 250ml NS",
                "drughiclseqno": 2051,
            },
            # ... so an unnamed order with that code counts.
            {"patientunitstayid": 401, "drugname": np.nan, "drughiclseqno": 2051},
            # Skipped: cancelled, PRN, one-time, local-anaesthetic combination, inhaled.
            {"patientunitstayid": 201, "drugname": "PHENYLEPHRINE", "drugordercancelled": "Yes"},
            {"patientunitstayid": 201, "drugname": "EPINEPHRINE", "prn": "Yes"},
            {"patientunitstayid": 301, "drugname": "EPINEPHRINE 1 MG/10 ML", "frequency": "Once"},
            {"patientunitstayid": 301, "drugname": "LIDOCAINE-EPINEPHRINE 1%", "routeadmin": "SC"},
            {"patientunitstayid": 301, "drugname": "RACEPINEPHRINE 2.25% NEB"},
        ],
    )
    hours = _vaso_hours(eicu_dir)
    assert set(hours) == {101, 401}


def test_medication_name_source_reproduces_previous_rule(eicu_dir: Path):
    _write_infusions(eicu_dir, [(201, 60, "Norepinephrine (mcg/min)", "5")])
    _write_orders(
        eicu_dir,
        [
            {"patientunitstayid": 101, "drugname": "NOREPINEPHRINE"},
            {"patientunitstayid": 301, "drugname": "LIDOCAINE-EPINEPHRINE 1%"},
            {"patientunitstayid": 401, "drugname": np.nan, "drughiclseqno": 2051},
        ],
    )
    hours = _vaso_hours(eicu_dir, vasopressor_source="medication_name")
    # Substring match on names only: infusions and unnamed orders are ignored,
    # and the lidocaine-epinephrine order is counted, as in clinops <= 0.6.
    assert set(hours) == {101, 301}


def test_infusion_table_is_optional(eicu_dir: Path, caplog):
    with caplog.at_level("WARNING"):
        hours = _vaso_hours(eicu_dir)
    assert "infusionDrug not found" in caplog.text
    assert hours[101] == [1, 2, 3, 4, 5]  # the fixture's norepinephrine order


def test_random_state_is_deprecated(eicu_dir: Path):
    with pytest.warns(DeprecationWarning, match="random_state"):
        EicuCohortConfig(random_state=7)
    # Re-validating a config the user did not set random_state on stays quiet.
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*random_state", category=DeprecationWarning)
        EicuTableLoader(eicu_dir, config=TEST_CFG).build_sequences(observation_hours=3)


def test_dnr_log_uses_configured_window(eicu_dir: Path, caplog):
    cfg = TEST_CFG.model_copy(update={"dnr_window_hours": 12})
    with caplog.at_level("INFO", logger="clinops.ingest.eicu"):
        EicuTableLoader(eicu_dir, config=cfg).build_cohort()
    assert "DNR<=12h" in caplog.text
    assert "DNR<=6h" not in caplog.text


def test_load_diagnosis_filters_stays(eicu_dir: Path):
    loader = EicuLoader(eicu_dir)
    all_dx = loader.load_diagnosis()
    some = loader.load_diagnosis(patient_unit_stay_ids=[all_dx["patientunitstayid"].iloc[0]])
    assert set(some["patientunitstayid"]) == {all_dx["patientunitstayid"].iloc[0]}
    assert list(some.index) == list(range(len(some)))
    assert loader.load_diagnosis(patient_unit_stay_ids=[]).empty


def test_table_file_name_matched_case_insensitively(eicu_dir: Path, monkeypatch):
    # Simulate a case-sensitive file system (Linux) on any platform.
    _write_infusions(eicu_dir, [(201, 60, "Norepinephrine (mcg/min)", "5")])
    real_exists = Path.exists

    def case_sensitive_exists(self: Path, *args, **kwargs) -> bool:
        return real_exists(self) and self.name in {p.name for p in self.parent.iterdir()}

    monkeypatch.setattr(Path, "exists", case_sensitive_exists)
    inf = EicuLoader(eicu_dir).load_infusion_drug()
    assert inf["patientunitstayid"].tolist() == [201]


def test_stays_without_hospital_id_use_their_own_charting(eicu_dir: Path):
    patient = pd.read_csv(eicu_dir / "patient.csv").drop(columns="hospitalid")
    patient.to_csv(eicu_dir / "patient.csv", index=False)
    _write_infusions(eicu_dir, [(201, 60, "Norepinephrine (mcg/min)", "5")])
    _write_orders(
        eicu_dir,
        [
            {"patientunitstayid": 201, "drugname": "NOREPINEPHRINE", "drugstopoffset": 470},
            {"patientunitstayid": 301, "drugname": "PHENYLEPHRINE"},
        ],
    )
    hours = _vaso_hours(eicu_dir)
    assert hours[201] == [1, 2, 3, 4]  # infusion only (order ignored), 60 + 240 min cap
    assert hours[301] == [1, 2, 3, 4, 5]  # no charting for this stay: order fallback


@pytest.mark.parametrize("source", ["infusion", "medication_name"])
def test_no_vasopressors_gives_no_flags(eicu_dir: Path, source):
    _write_orders(eicu_dir, [{"patientunitstayid": 101, "drugname": "ACETAMINOPHEN"}])
    med = pd.read_csv(eicu_dir / "medication.csv").iloc[0:0]
    med.to_csv(eicu_dir / "medication.csv", index=False)
    assert _vaso_hours(eicu_dir, vasopressor_source=source) == {}


def test_fallback_without_order_status_columns(eicu_dir: Path):
    _write_orders(eicu_dir, [{"patientunitstayid": 101, "drugname": "NOREPINEPHRINE"}])
    med = pd.read_csv(eicu_dir / "medication.csv").drop(
        columns=["drugordercancelled", "prn", "frequency"]
    )
    med.to_csv(eicu_dir / "medication.csv", index=False)
    assert _vaso_hours(eicu_dir)[101] == [1, 2, 3, 4, 5]


class TestDrugCodeTally:
    def test_codes_that_only_carry_vasopressor_names(self):
        from clinops.ingest.eicu import _DrugCodeTally

        tally = _DrugCodeTally()
        tally.tally(
            pd.DataFrame(
                {
                    "drugname": ["NOREPINEPHRINE", "Levophed", "PHENYLEPHRINE", "SALINE", np.nan],
                    "drughiclseqno": [2051, 2051, 77, 77, 999],
                }
            )
        )
        # 2051 only ever carries vasopressor names; 77 also carries saline; 999 has no name.
        assert tally.vasopressor_codes() == {2051.0}

    def test_table_without_code_column_teaches_nothing(self):
        from clinops.ingest.eicu import _DrugCodeTally

        tally = _DrugCodeTally()
        tally.tally(pd.DataFrame({"drugname": ["NOREPINEPHRINE"]}))
        assert tally.vasopressor_codes() == set()


# ---------------------------------------------------------------------------
# GCS is scored per exam: charted total, else three complete components.
# ---------------------------------------------------------------------------


def _write_gcs(eicu_dir: Path, stay: int, rows: list[tuple[int, str, str]]) -> None:
    """Replace ``stay``'s GCS charting with ``(offset_minutes, valname, value)`` rows."""
    path = eicu_dir / "nurseCharting.csv"
    nc = pd.read_csv(path)
    nc = nc[nc["patientunitstayid"] != stay]
    new = pd.DataFrame(
        [
            {
                "nursingchartid": 900000 + i,
                "patientunitstayid": stay,
                "nursingchartoffset": offset,
                "nursingchartentryoffset": offset,
                "nursingchartcelltypecat": "Scores",
                "nursingchartcelltypevallabel": "Glasgow coma score",
                "nursingchartcelltypevalname": name,
                "nursingchartvalue": value,
            }
            for i, (offset, name, value) in enumerate(rows)
        ]
    )
    pd.concat([nc, new], ignore_index=True).to_csv(path, index=False)


def _exam(offset: int, eyes: int | None, verbal: int | None, motor: int | None):
    parts = [("Eyes", eyes), ("Verbal", verbal), ("Motor", motor)]
    return [(offset, name, str(v)) for name, v in parts if v is not None]


def _gcs(eicu_dir: Path, stay: int = 201) -> dict[int, float]:
    """Hourly GCS for ``stay`` straight from ``_hourly_gcs``, loaded together with
    stay 101 (which charts totals): no carry-forward, no cohort filters."""
    out = EicuTableLoader(eicu_dir, config=TEST_CFG)._hourly_gcs([101, stay])
    out = out[out["patientunitstayid"] == stay]
    return dict(zip(out["hour"].astype(int), out["gcs_total"], strict=True))


def _neuro_by_hour(eicu_dir: Path, stay: int = 201) -> dict[int, int]:
    labels = EicuTableLoader(eicu_dir, config=TEST_CFG).build_labels()
    s = labels[labels["patientunitstayid"] == stay]
    return dict(zip(s["hour"], s["neurological"], strict=True))


def _full_exams(hours: range = range(8)) -> list[tuple[int, str, str]]:
    return [r for h in hours for r in _exam(h * 60 + 10, 4, 5, 6)]


def test_gcs_components_used_for_stays_without_total(eicu_dir: Path):
    # Other stays chart "GCS Total"; stay 201 charts only components.
    _write_gcs(eicu_dir, 201, _full_exams())
    assert _gcs(eicu_dir) == dict.fromkeys(range(8), 15)
    assert set(_neuro_by_hour(eicu_dir).values()) == {0}


def test_gcs_two_exams_in_one_hour_are_averaged_not_summed(eicu_dir: Path):
    _write_gcs(eicu_dir, 201, [*_exam(10, 4, 5, 6), *_exam(40, 3, 4, 5)])
    assert _gcs(eicu_dir) == {0: 13.5}


def test_gcs_incomplete_exam_is_left_out(eicu_dir: Path):
    _write_gcs(eicu_dir, 201, [*_exam(10, 4, 5, 6), *_exam(70, 3, None, 6)])
    assert _gcs(eicu_dir) == {0: 15}  # hour 1 has no score, not E3+M6 = 9


def test_gcs_incomplete_exam_sets_no_neurological_label(eicu_dir: Path):
    # Every stay charts components only, so no load contains a total.
    path = eicu_dir / "nurseCharting.csv"
    for stay in set(pd.read_csv(path)["patientunitstayid"]) - {201}:
        _write_gcs(eicu_dir, stay, _full_exams())
    rows = [r for r in _full_exams() if r[0] != 70] + _exam(70, 3, None, 6)
    _write_gcs(eicu_dir, 201, rows)
    assert not pd.read_csv(path)["nursingchartcelltypevalname"].eq("GCS Total").any()
    assert _neuro_by_hour(eicu_dir)[1] == 0


def test_gcs_total_preferred_and_components_fill_other_exams(eicu_dir: Path):
    rows = [(10, "GCS Total", "14"), *_exam(10, 4, 4, 5)]  # total wins over 13
    rows += _exam(70, 4, 5, 6)  # components only
    rows += [(130, "GCS Total", "Unable to score due to medication"), *_exam(130, 2, 3, 5)]
    rows += [(190, "GCS Total", "15"), (190, "GCS Total", "8"), *_exam(190, 3, 4, 5)]
    _write_gcs(eicu_dir, 201, rows)
    # Unscorable or conflicting totals fall back to complete components.
    assert _gcs(eicu_dir) == {0: 14, 1: 15, 2: 10, 3: 12}


def test_gcs_out_of_range_values_dropped(eicu_dir: Path):
    rows = [(10, "GCS Total", "45"), *_exam(70, 4, 5, 9), (130, "GCS Total", "11")]
    _write_gcs(eicu_dir, 201, rows)
    assert _gcs(eicu_dir) == {2: 11}


def test_gcs_fractional_and_conflicting_values_dropped(eicu_dir: Path):
    rows = [(10, "GCS Total", "12.5")]  # fractional total
    rows += [(70, "Eyes", "4"), (70, "Verbal", "5"), (70, "Motor", "5.5")]  # fractional Motor
    rows += [(130, "GCS Total", "15"), (130, "GCS Total", "8")]  # conflicting totals
    rows += [*_exam(190, 4, 5, 6), (190, "Motor", "5")]  # conflicting Motor
    rows += [*_exam(250, 4, 5, 6), (250, "Motor", "9")]  # conflict with an invalid value
    rows += [(310, "GCS Total", "11"), (310, "GCS Total", "11")]  # repeated, consistent
    _write_gcs(eicu_dir, 201, rows)
    assert _gcs(eicu_dir) == {5: 11}


@pytest.mark.parametrize(
    ("category", "label", "value"),
    [
        ("Vital Signs", "Heart Rate", "80"),  # no Scores rows at all
        ("Scores", "Braden Scale", "18"),  # Scores, but no GCS
        ("Scores", "Glasgow coma score", "Unable to score due to medication"),
    ],
)
def test_no_usable_gcs_gives_nan(eicu_dir: Path, category: str, label: str, value: str):
    path = eicu_dir / "nurseCharting.csv"
    nc = pd.read_csv(path)
    nc["nursingchartcelltypecat"] = category
    nc["nursingchartcelltypevallabel"] = label
    nc["nursingchartvalue"] = value
    nc.to_csv(path, index=False)
    assert _gcs(eicu_dir) == {}
    fm = EicuTableLoader(eicu_dir, config=TEST_CFG).build_feature_matrix()
    assert fm["gcs_total"].isna().all()
