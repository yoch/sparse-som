"""Audit of the exploratory-v1 fetch: which molecules the selection rule left out, and why.

    python3 demo/molecular-search/experiments/audit_exploratory_fetch.py

Run after fetch_exploratory.py, with the same API and filter (imported from it).
For each series it reads again the activity rows that the fetch read, lists
every molecule seen that is not in exploratory_v1_series.tsv with the reason
(its ChEMBL molecule type, or no structure), and records the total number of
activity rows the API reports for the filter. Writes exploratory_v1_audit.json.
It changes nothing in the fetched data.
"""

import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_exploratory as fx  # noqa: E402


def main() -> int:
    fetched = json.loads((HERE / "exploratory_v1_fetch.json").read_text())
    kept = {}
    with open(HERE / "exploratory_v1_series.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            kept.setdefault(r["series"], []).append(r["chembl_id"])
    out = {"fetched_utc": fetched["fetched_utc"], "audited_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "status": fx.get("status.json", {}), "series": {}}
    for name, target in fx.SERIES.items():
        read = fetched["series"][name]["activities_read"]
        order, offset, total = [], 0, None
        while offset < read:
            page = fx.get("activity.json", {"target_chembl_id": target, **fx.ACTIVITY_FILTER, "offset": str(offset)})
            total = page["page_meta"]["total_count"]
            for a in page["activities"][: read - offset]:
                if a["molecule_chembl_id"] not in order:
                    order.append(a["molecule_chembl_id"])
            offset += len(page["activities"])
            if not page["activities"]:
                break
        last_kept = kept[name][-1]
        # a full series stops at its last kept molecule; a short one considered every molecule read
        considered = order[: order.index(last_kept) + 1] if len(kept[name]) == fx.PER_SERIES else order
        left_out = [i for i in considered if i not in set(kept[name])]
        info = fx.molecules(left_out) if left_out else {}
        reasons = {i: ("not returned by the molecule endpoint" if i not in info else
                       f"molecule_type {info[i]['molecule_type'] or 'empty'}" if info[i]["molecule_type"] != "Small molecule" else
                       "no structure" if not info[i]["smiles"] else "UNEXPLAINED") for i in left_out}
        out["series"][name] = {"target": target, "activity_rows_for_the_filter": total, "activity_rows_read": read,
                               "molecules_seen": len(order), "molecules_up_to_the_last_kept": len(considered),
                               "kept": len(kept[name]), "left_out": reasons}
        print(name, json.dumps(out["series"][name]), flush=True)
    (HERE / "exploratory_v1_audit.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    bad = [i for s in out["series"].values() for i, r in s["left_out"].items() if r == "UNEXPLAINED"]
    print("unexplained:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
