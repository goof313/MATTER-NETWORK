"""Pull EGFR potency measurements from ChEMBL, with their publication years.

Only single-protein binding and functional assays reported in nanomolar, with a
pchembl value — ChEMBL's standardised -log10 potency, which is the thing worth
predicting. Everything is written as it came back, including the year, so the
split happens later and in the open.
"""
import json, sys, time, urllib.request

BASE = "https://www.ebi.ac.uk/chembl/api/data"
TARGET = "CHEMBL203"  # EGFR, Homo sapiens
PAGE = 1000

def fetch(offset):
    q = (f"{BASE}/activity.json?target_chembl_id={TARGET}"
         f"&standard_type__in=IC50,Ki,Kd,EC50&standard_units=nM"
         f"&pchembl_value__isnull=false&limit={PAGE}&offset={offset}"
         f"&only=canonical_smiles,pchembl_value,document_year,standard_type,"
         f"molecule_chembl_id,document_chembl_id")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(q, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))

rows, offset = [], 0
while True:
    d = fetch(offset)
    got = d["activities"]
    rows.extend(got)
    total = d["page_meta"]["total_count"]
    print(f"  {len(rows)}/{total}", flush=True)
    offset += PAGE
    if offset >= total or not got:
        break

with open("egfr_raw.json", "w") as f:
    json.dump(rows, f)
print(f"wrote {len(rows)} records")
