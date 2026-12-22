"""Pull the usable cancer-panel targets, same filters as EGFR."""
import json, time, urllib.request, os

BASE = "https://www.ebi.ac.uk/chembl/api/data"
PAGE = 1000
TARGETS = [
    ("lung",       "ALK",        "CHEMBL4247"),
    ("lung",       "MET",        "CHEMBL3717"),
    ("intestinal", "BRAF",       "CHEMBL5145"),
    ("intestinal", "PI3Ka",      "CHEMBL4005"),
    ("intestinal", "VEGFR2",     "CHEMBL279"),
    ("breast",     "ERa",        "CHEMBL206"),
    ("breast",     "HER2",       "CHEMBL1824"),
    ("breast",     "aromatase",  "CHEMBL1978"),
    ("breast",     "PARP1",      "CHEMBL3105"),
    ("lymph",      "BTK",        "CHEMBL5251"),
    ("lymph",      "BCL2",       "CHEMBL4860"),
    ("lymph",      "SYK",        "CHEMBL2599"),
    ("lymph",      "PI3Kd",      "CHEMBL3130"),
    ("lymph",      "JAK1",       "CHEMBL2835"),
]

def fetch(tid, offset):
    q = (f"{BASE}/activity.json?target_chembl_id={tid}"
         f"&standard_type__in=IC50,Ki,Kd,EC50&standard_units=nM"
         f"&pchembl_value__isnull=false&limit={PAGE}&offset={offset}"
         f"&only=canonical_smiles,pchembl_value,document_year,molecule_chembl_id")
    for a in range(5):
        try:
            with urllib.request.urlopen(q, timeout=120) as r:
                return json.load(r)
        except Exception:
            if a == 4:
                raise
            time.sleep(4 * (a + 1))

os.makedirs("panel", exist_ok=True)
for disease, label, tid in TARGETS:
    out = f"panel/{label}.json"
    if os.path.exists(out):
        print(f"{label}: already have it", flush=True)
        continue
    rows, offset = [], 0
    while True:
        d = fetch(tid, offset)
        rows.extend(d["activities"])
        total = d["page_meta"]["total_count"]
        offset += PAGE
        if offset >= total or not d["activities"]:
            break
    for r in rows:
        r["_disease"] = disease
        r["_target"] = label
    json.dump(rows, open(out, "w"))
    print(f"{label} ({disease}): {len(rows)} records", flush=True)
print("panel pull complete")
