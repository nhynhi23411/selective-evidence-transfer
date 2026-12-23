"""Fetch reproducible TCGA cancer metadata for the DeepSADR patient cohort.

The GDC case ``submitter_id`` is the patient identifier used by DeepSADR.
Only non-sensitive project/site/disease fields are requested.  The resulting
CSV can be joined to Tier-3 on ``patient_id`` and is suitable for constructing
held-out-cancer evaluation splits.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


GDC_CASES_URL = "https://api.gdc.cancer.gov/cases"


def fetch_chunk(patient_ids: list[str], timeout: int = 60) -> list[dict]:
    filters = {
        "op": "in",
        "content": {"field": "submitter_id", "value": patient_ids},
    }
    params = {
        "filters": json.dumps(filters, separators=(",", ":")),
        "fields": "submitter_id,project.project_id,project.name,primary_site,disease_type",
        "format": "JSON",
        "size": str(len(patient_ids)),
    }
    url = GDC_CASES_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "b2bnet-research-audit/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    return payload["data"]["hits"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients", default="deepsadr_repo/data/Patient/patients.csv")
    parser.add_argument("--out", default="data_real/tcga_patient_metadata.csv")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail when any input identifier is not a GDC case (the DeepSADR cohort contains pseudonymous IDs).",
    )
    args = parser.parse_args()

    patient_ids = pd.read_csv(args.patients, usecols=["Sample"])["Sample"].drop_duplicates().tolist()
    rows: list[dict] = []
    for start in range(0, len(patient_ids), args.chunk_size):
        chunk = patient_ids[start : start + args.chunk_size]
        hits = fetch_chunk(chunk)
        for hit in hits:
            project = hit.get("project") or {}
            rows.append(
                {
                    "patient_id": hit.get("submitter_id"),
                    "cancer_type": project.get("project_id"),
                    "project_name": project.get("name"),
                    "primary_site": hit.get("primary_site"),
                    "disease_type": hit.get("disease_type"),
                }
            )
        print(f"GDC metadata: {min(start + len(chunk), len(patient_ids))}/{len(patient_ids)}")
        time.sleep(0.1)

    result = pd.DataFrame(rows).drop_duplicates("patient_id")
    missing = sorted(set(patient_ids) - set(result["patient_id"]))
    if missing and args.require_complete:
        raise RuntimeError(f"GDC returned no metadata for {len(missing)} patients: {missing[:10]}")

    # Preserve the complete input cohort while marking metadata provenance.
    cohort = pd.DataFrame({"patient_id": patient_ids})
    result = cohort.merge(result, how="left", on="patient_id")
    result["metadata_source"] = result["cancer_type"].notna().map(
        {True: "GDC cases API", False: "unavailable"}
    )
    result = result.sort_values("patient_id")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print(
        f"wrote {len(result)} rows, {result['cancer_type'].notna().sum()} GDC-matched patients, "
        f"{len(missing)} unmatched IDs, and {result['cancer_type'].nunique()} cancer types to {out}"
    )


if __name__ == "__main__":
    main()
