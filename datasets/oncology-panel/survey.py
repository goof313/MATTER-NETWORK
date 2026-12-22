"""Depth check across targets for lung, intestinal, breast and lymph node cancer.

A target only earns a place if it has enough pre-cutoff chemistry to train on
AND enough after it to score against. Most will fail that, as BTK and KRAS did.
"""
import json, urllib.request, time, sys

BASE = "https://www.ebi.ac.uk/chembl/api/data"
PANEL = [
    # (disease, label, chembl target id)
    ("lung",       "EGFR",       "CHEMBL203"),
    ("lung",       "ALK",        "CHEMBL4247"),
    ("lung",       "MET",        "CHEMBL3717"),
    ("lung",       "ROS1",       "CHEMBL5568"),
    ("intestinal", "KRAS",       "CHEMBL2189121"),
    ("intestinal", "BRAF",       "CHEMBL5145"),
    ("intestinal", "PI3K-alpha", "CHEMBL4005"),
    ("intestinal", "VEGFR2",     "CHEMBL279"),
    ("breast",     "ER-alpha",   "CHEMBL206"),
    ("breast",     "HER2",       "CHEMBL1824"),
    ("breast",     "CDK4",       "CHEMBL331"),
    ("breast",     "CDK6",       "CHEMBL3301385"),
    ("breast",     "aromatase",  "CHEMBL1978"),
    ("breast",     "PARP1",      "CHEMBL3105"),
    ("lymph node", "BTK",        "CHEMBL5251"),
    ("lymph node", "BCL2",       "CHEMBL4860"),
    ("lymph node", "EZH2",       "CHEMBL3764"),
    ("lymph node", "SYK",        "CHEMBL2599"),
    ("lymph node", "PI3K-delta", "CHEMBL3130"),
    ("lymph node", "JAK1",       "CHEMBL2835"),
]

def total(q, tries=4):
    for a in range(tries):
        try:
            with urllib.request.urlopen(BASE + q, timeout=90) as r:
                return json.load(r)["page_meta"]["total_count"]
        except Exception:
            if a == tries - 1:
                return None
            time.sleep(3 * (a + 1))

out = []
for disease, label, tid in PANEL:
    base = (f"/activity.json?target_chembl_id={tid}&standard_type__in=IC50,Ki,Kd,EC50"
            f"&standard_units=nM&pchembl_value__isnull=false")
    n = total(base + "&limit=1")
    if n is None:
        print(f"{disease:11} {label:11} LOOKUP FAILED", flush=True)
        continue
    best = None
    for c in (2010, 2013, 2015, 2017):
        b = total(base + f"&document_year__lt={c}&limit=1")
        if b is None:
            continue
        a = n - b
        # want real chemistry on both sides, not a token amount
        if b >= 1200 and a >= 800 and (best is None or b > best[1]):
            best = (c, b, a)
    rec = {"disease": disease, "label": label, "id": tid, "total": n, "best": best}
    out.append(rec)
    if best:
        print(f"{disease:11} {label:11} {n:>6}   cutoff {best[0]}: {best[1]:>5} / {best[2]:>5}  USABLE", flush=True)
    else:
        print(f"{disease:11} {label:11} {n:>6}   no honest split", flush=True)

json.dump(out, open("panel.json", "w"))
print("\nwrote panel.json")
