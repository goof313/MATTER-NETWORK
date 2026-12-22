"""Pool the cancer panel into one dataset.

Each target is centred on its OWN pre-cutoff median before pooling, so the model
learns what makes a compound potent rather than which protein it was measured
against. Different assays sit at different absolute levels; without per-target
centring the model would mostly learn the offsets.

Deduplication is per target: the same compound tested against EGFR and against
BTK is two real measurements, not a duplicate. Within a target it is collapsed
on structure as before, with the earliest year kept.
"""
import json, glob, statistics, calendar, sys
from collections import defaultdict
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
N_BITS, RADIUS, ONE = 1024, 2, 1 << 16
CUTOFF_Y = int(sys.argv[1]) if len(sys.argv) > 1 else 2017
gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)
chooser = rdMolStandardize.LargestFragmentChooser()
unix_year = lambda y: calendar.timegm((y, 1, 1, 0, 0, 0))

files = sorted(glob.glob("panel/*.json"))
# EGFR came from the earlier run and uses a different field layout
sources = [("EGFR", json.load(open("egfr_raw.json")))]
for f in files:
    sources.append((f.split("/")[-1][:-5], json.load(open(f))))

rows_out, summary = [], []
for label, recs in sources:
    agg = defaultdict(lambda: {"years": [], "values": []})
    for r in recs:
        smi, val, yr = r.get("canonical_smiles"), r.get("pchembl_value"), r.get("document_year")
        if not smi or val is None or not yr:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        m = chooser.choose(m)
        key = Chem.MolToSmiles(m)
        if not key:
            continue
        agg[key]["years"].append(int(yr))
        agg[key]["values"].append(float(val))

    struct = [(k, statistics.median(a["values"]), min(a["years"])) for k, a in agg.items()]
    pre = [v for _, v, y in struct if y < CUTOFF_Y]
    if len(pre) < 200:
        summary.append((label, len(struct), len(pre), "skipped: too little pre-cutoff data"))
        continue
    centre = statistics.median(pre)
    kept = 0
    for key, v, y in struct:
        m = Chem.MolFromSmiles(key)
        bits = list(gen.GetFingerprint(m).GetOnBits())
        if not bits:
            continue
        rows_out.append({"bits": bits, "value": v - centre, "year": y, "target": label})
        kept += 1
    summary.append((label, len(struct), len(pre), f"centred on {centre:.2f}"))

print(f"{'target':12} {'structures':>11} {'pre-cutoff':>11}  note")
for label, n, pre, note in summary:
    print(f"{label:12} {n:>11} {pre:>11}  {note}")

rows_out.sort(key=lambda d: (d["year"], d["target"]))
nbytes = N_BITS // 8
with open(f"pooled_{CUTOFF_Y}.csv", "w") as f:
    f.write("id,bits_hex,value_q16,published_unix\n")
    for i, r in enumerate(rows_out):
        buf = bytearray(nbytes)
        for b in r["bits"]:
            buf[b // 8] |= 0x80 >> (b % 8)
        f.write(f"{i},{buf.hex()},{int(round(r['value'] * ONE))},{unix_year(r['year'])}\n")

pre_n = sum(1 for r in rows_out if r["year"] < CUTOFF_Y)
print(f"\npooled: {len(rows_out)} rows from {len(summary)} targets")
print(f"  {pre_n} before {CUTOFF_Y}, {len(rows_out) - pre_n} after")
print(f"  cutoff unix = {unix_year(CUTOFF_Y)}")
