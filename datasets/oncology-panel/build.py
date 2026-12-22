"""Turn raw ChEMBL activities into the CSV matter-train reads.

The whole point of this test is that it can fail, so the leakage guards matter
more than the yield:

  * Compounds are deduplicated on STRUCTURE, not on ChEMBL id. The same molecule
    is often registered twice; if one copy sits each side of the cutoff the test
    is scoring a compound it was trained on.
  * A structure's year is the EARLIEST year it was published. A compound known
    in 2003 and re-measured in 2018 belongs in training. Taking the latest year
    would quietly move known chemistry into the held-out set.
  * Salts and mixtures are reduced to their largest fragment before any of that,
    so the free base and the hydrochloride don't count as two molecules.
  * A structure's value is the MEDIAN of its measurements, not the mean. Assay
    numbers for one compound can disagree by orders of magnitude.
"""
import json, statistics, sys
from collections import defaultdict
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
N_BITS, RADIUS, ONE = 1024, 2, 1 << 16

gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)
chooser = rdMolStandardize.LargestFragmentChooser()

rows = json.load(open("egfr_raw.json"))
print(f"raw records: {len(rows)}")

# structure -> {years, values}
agg = defaultdict(lambda: {"years": [], "values": [], "ids": set()})
bad_smiles = no_year = 0

for r in rows:
    smi, val, year = r.get("canonical_smiles"), r.get("pchembl_value"), r.get("document_year")
    if not smi or val is None:
        bad_smiles += 1
        continue
    if not year:
        no_year += 1
        continue
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        bad_smiles += 1
        continue
    mol = chooser.choose(mol)          # drop counter-ions
    key = Chem.MolToSmiles(mol)        # canonical: the dedup key
    if not key:
        bad_smiles += 1
        continue
    a = agg[key]
    a["years"].append(int(year))
    a["values"].append(float(val))
    a["ids"].add(r.get("molecule_chembl_id"))

print(f"unparseable or valueless: {bad_smiles}, missing year: {no_year}")
print(f"distinct structures: {len(agg)}")

dupe_ids = sum(1 for a in agg.values() if len(a["ids"]) > 1)
print(f"structures registered under >1 ChEMBL id: {dupe_ids}  <- would have leaked")

out = []
for key, a in agg.items():
    mol = Chem.MolFromSmiles(key)
    fp = gen.GetFingerprint(mol)
    bits = list(fp.GetOnBits())
    if not bits:
        continue
    out.append({
        "smiles": key,
        "bits": bits,
        "value": statistics.median(a["values"]),
        "year": min(a["years"]),           # earliest: see the note above
        "n_meas": len(a["values"]),
    })

out.sort(key=lambda d: (d["year"], d["smiles"]))
json.dump(out, open("egfr_structures.json", "w"))
print(f"usable structures with fingerprints: {len(out)}")

ys = [d["year"] for d in out]
print(f"years {min(ys)}-{max(ys)}")
for c in (2005, 2010, 2015):
    b = sum(1 for y in ys if y < c)
    print(f"  cutoff {c}: {b} before / {len(ys) - b} after")
