"""
FHIR R4 resource loader.

Loads Patient, Observation, and Condition resources from FHIR JSON bundles
or NDJSON exports, normalising them into pandas DataFrames compatible with
clinops temporal and monitor modules.

The JSON is parsed with the standard library; no extra dependency is needed.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import pandas as pd

logger = logging.getLogger(__name__)

ResourceType = Literal["Patient", "Observation", "Condition"]


class FHIRLoader:
    """
    Load FHIR R4 resources from JSON bundles or NDJSON exports.

    Parameters
    ----------
    source:
        Path to a FHIR JSON Bundle file, an NDJSON file, or a directory
        of JSON resource files.

    Examples
    --------
    >>> loader = FHIRLoader("/data/fhir_export")  # doctest: +SKIP
    >>> observations = loader.observations()  # doctest: +SKIP
    >>> patients     = loader.patients()  # doctest: +SKIP
    """

    def __init__(self, source: str | Path) -> None:
        self._source = Path(source)
        if not self._source.exists():
            raise FileNotFoundError(f"FHIR source not found: {self._source}")
        logger.info(f"FHIRLoader initialised — source={self._source}")

    def patients(self) -> pd.DataFrame:
        """
        Load Patient resources → DataFrame with demographics.

        ``deceased`` is ``True`` when the resource has ``deceasedBoolean: true``
        or a ``deceasedDateTime``; the date, if given, is in ``deceased_time``.
        """
        records = self._load_resources("Patient")
        rows = []
        for r in records:
            deceased_time = r.get("deceasedDateTime")
            rows.append(
                {
                    "patient_id": r.get("id"),
                    "gender": r.get("gender"),
                    "birth_date": r.get("birthDate"),
                    "deceased": bool(r.get("deceasedBoolean", False)) or deceased_time is not None,
                    "deceased_time": deceased_time,
                }
            )
        return pd.DataFrame(rows)

    def observations(
        self,
        category: str | None = None,
        loinc_codes: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Load Observation resources → long-format DataFrame.

        One row per value. An Observation with ``component`` entries and no
        top-level value, such as a blood pressure panel, gives one row per
        component, with that component's code and value and the panel's
        ``observation_id``. ``effective_time`` is ``effectiveDateTime``, or the
        start of ``effectivePeriod``. ``patient_id`` is the id from
        ``subject.reference``, whether written ``Patient/<id>`` or
        ``urn:uuid:<id>``, so it matches :meth:`patients`.

        Parameters
        ----------
        category:
            Keep only Observations with this category code (e.g. "vital-signs",
            "laboratory"), matched against ``Observation.category[].coding[].code``.
        loinc_codes:
            Filter to specific LOINC codes.
        """
        records = self._load_resources("Observation")
        rows = []
        for r in records:
            if category is not None and category not in _category_codes(r):
                continue
            effective = r.get("effectiveDateTime") or r.get("effectivePeriod", {}).get("start")
            parts = [r]
            if "valueQuantity" not in r and r.get("component"):
                parts = r["component"]
            for part in parts:
                code_obj = part.get("code", {})
                value = part.get("valueQuantity", {})
                rows.append(
                    {
                        "observation_id": r.get("id"),
                        "patient_id": _reference_id(r.get("subject", {})),
                        "loinc_code": _loinc(code_obj),
                        "display": code_obj.get("text"),
                        "value": value.get("value"),
                        "unit": value.get("unit"),
                        "effective_time": effective,
                        "status": r.get("status"),
                    }
                )
        df = pd.DataFrame(rows, columns=_OBSERVATION_COLUMNS)
        if loinc_codes:
            df = df[df["loinc_code"].isin(loinc_codes)]
        return df

    def conditions(self) -> pd.DataFrame:
        """Load Condition resources → DataFrame with ICD/SNOMED codes."""
        records = self._load_resources("Condition")
        rows = []
        for r in records:
            codings = r.get("code", {}).get("coding", [])
            rows.append(
                {
                    "condition_id": r.get("id"),
                    "patient_id": _reference_id(r.get("subject", {})),
                    "code": codings[0].get("code") if codings else None,
                    "system": codings[0].get("system") if codings else None,
                    "display": codings[0].get("display") if codings else None,
                    "clinical_status": r.get("clinicalStatus", {})
                    .get("coding", [{}])[0]
                    .get("code"),
                    "onset": r.get("onsetDateTime"),
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_resources(self, resource_type: str) -> list[dict[str, Any]]:
        """Load all resources of a given type from the source."""
        resources: list[dict[str, Any]] = []

        if self._source.is_dir():
            for fp in self._source.glob("*.json"):
                resources.extend(self._parse_file(fp, resource_type))
            for fp in self._source.glob("*.ndjson"):
                resources.extend(self._parse_ndjson(fp, resource_type))
        elif self._source.suffix in (".ndjson", ".jsonl"):
            resources.extend(self._parse_ndjson(self._source, resource_type))
        else:
            resources.extend(self._parse_file(self._source, resource_type))

        logger.debug(f"Loaded {len(resources)} {resource_type} resources")
        return resources

    def _parse_file(self, path: Path, resource_type: str) -> list[dict[str, Any]]:
        with open(path) as f:
            data = json.load(f)
        if data.get("resourceType") == "Bundle":
            return [
                e["resource"]
                for e in data.get("entry", [])
                if e.get("resource", {}).get("resourceType") == resource_type
            ]
        if data.get("resourceType") == resource_type:
            return [data]
        return []

    def _parse_ndjson(self, path: Path, resource_type: str) -> list[dict[str, Any]]:
        records = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if r.get("resourceType") == resource_type:
                        records.append(r)
                except json.JSONDecodeError:
                    logger.warning(f"Skipping malformed NDJSON line in {path}")
        return records


_OBSERVATION_COLUMNS = [
    "observation_id",
    "patient_id",
    "loinc_code",
    "display",
    "value",
    "unit",
    "effective_time",
    "status",
]


def _reference_id(reference: dict[str, Any]) -> str:
    """Return the id in a FHIR reference: ``Patient/<id>`` or ``urn:uuid:<id>``."""
    ref: str = reference.get("reference", "")
    return ref.removeprefix("urn:uuid:").split("/")[-1]


def _loinc(code: dict[str, Any]) -> str | None:
    """Return the first LOINC code in a CodeableConcept, if any."""
    return next(
        (c["code"] for c in code.get("coding", []) if "loinc" in c.get("system", "").lower()),
        None,
    )


def _category_codes(resource: dict[str, Any]) -> set[str]:
    """Return every category code on a FHIR resource."""
    return {
        coding["code"]
        for concept in resource.get("category", [])
        for coding in concept.get("coding", [])
        if "code" in coding
    }
