"""Fetch the series of the exploratory profile `exploratory-v1` from the ChEMBL API.

    python3 demo/molecular-search/experiments/fetch_exploratory.py

Selection rule: EXPLORATORY.md (committed before this script ran). Writes, next
to this script:
- exploratory_v1_series.tsv: one row per selected molecule and series
  (ChEMBL ID, series, name, max phase, molecule type, canonical SMILES);
- exploratory_v1_activities.tsv: every activity row of these molecules that
  meets the rule, with its context;
- exploratory_v1_fetch.json: the API version, the queries and the counts.
Any API failure stops the script: nothing is filled in by other means.
"""

import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "https://www.ebi.ac.uk/chembl/api/data"
USER_AGENT = "sparse-som-molecular-demos/1.0 (+https://github.com/yoch/sparse-som)"
SERIES = {"ABL1": "CHEMBL1862", "BACE1": "CHEMBL4822", "HMGCR": "CHEMBL402"}
PER_SERIES = 300
ACTIVITY_FILTER = {"assay_type": "B", "standard_type__in": "IC50,Ki", "standard_relation": "=",
                   "pchembl_value__isnull": "false", "order_by": "molecule_chembl_id", "limit": "1000"}
ACTIVITY_FIELDS = ["molecule_chembl_id", "target_chembl_id", "assay_chembl_id", "standard_type", "standard_relation",
                   "standard_value", "standard_units", "pchembl_value", "document_chembl_id", "activity_id"]


def get(path: str, params: dict) -> dict:
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001 - reported and retried, then raised
            print(f"  {url}: {e} (attempt {attempt + 1})", flush=True)
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def molecules(ids):
    out = {}
    ids = list(ids)
    for s in range(0, len(ids), 50):
        page = get("molecule.json", {"molecule_chembl_id__in": ",".join(ids[s:s + 50]), "limit": "1000"})
        for m in page["molecules"]:
            st = m.get("molecule_structures") or {}
            out[m["molecule_chembl_id"]] = {"name": (m.get("pref_name") or "").replace("\t", " ").strip(),
                                            "max_phase": m.get("max_phase"), "molecule_type": m.get("molecule_type") or "",
                                            "smiles": st.get("canonical_smiles") or ""}
    return out


def fetch_series(target: str):
    """The accepted molecules (in order) and their activity rows."""
    acts, order, info, offset, accepted = [], [], {}, 0, []
    while True:
        page = get("activity.json", {"target_chembl_id": target, **ACTIVITY_FILTER, "offset": str(offset)})
        rows = page["activities"]
        for a in rows:
            acts.append({f: a.get(f) for f in ACTIVITY_FIELDS})
            if not order or order[-1] != a["molecule_chembl_id"]:
                if a["molecule_chembl_id"] not in order:
                    order.append(a["molecule_chembl_id"])
        missing = [i for i in order if i not in info]
        info.update(molecules(missing))
        accepted = [i for i in order if i in info and info[i]["molecule_type"] == "Small molecule" and info[i]["smiles"]]
        last = rows[-1]["molecule_chembl_id"] if rows else None
        done = not page["page_meta"].get("next")
        print(f"  {target}: {len(acts)} activities read, {len(order)} molecules, {len(accepted)} accepted", flush=True)
        # every activity of the 300th accepted molecule has been read once a later molecule appears
        if done or (len(accepted) >= PER_SERIES and last != accepted[PER_SERIES - 1]):
            break
        offset += len(rows)
    keep = accepted[:PER_SERIES]
    ks = set(keep)
    return keep, info, [a for a in acts if a["molecule_chembl_id"] in ks], {"activities_read": len(acts), "molecules_seen": len(order)}


def main() -> int:
    status = get("status.json", {})
    if status.get("chembl_db_version") != "ChEMBL_37":
        print(f"the API serves {status.get('chembl_db_version')}, not ChEMBL_37: stopping")
        return 1
    meta = {"api": API, "status": status, "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "activity_filter": ACTIVITY_FILTER, "per_series": PER_SERIES, "series": {}}
    rows, acts = [], []
    for name, target in SERIES.items():
        keep, info, a, counts = fetch_series(target)
        meta["series"][name] = {"target": target, "molecules": len(keep), "activities": len(a), **counts}
        rows += [[i, name, info[i]["name"], info[i]["max_phase"] if info[i]["max_phase"] is not None else "",
                  info[i]["molecule_type"], info[i]["smiles"]] for i in keep]
        acts += a
    with open(HERE / "exploratory_v1_series.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["chembl_id", "series", "pref_name", "max_phase", "molecule_type", "raw_smiles"])
        w.writerows(rows)
    with open(HERE / "exploratory_v1_activities.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(ACTIVITY_FIELDS)
        w.writerows([[a[k] if a[k] is not None else "" for k in ACTIVITY_FIELDS] for a in acts])
    (HERE / "exploratory_v1_fetch.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta["series"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
