"""Same data, target centred on the TRAINING median only.

Centring on the whole dataset's median would leak the holdout's distribution
into training. The pre-cutoff median is public at task-posting time, so using
it is legitimate and reproducible by every node.
"""
import json, calendar, statistics
N_BITS, ONE = 1024, 1 << 16
CUTOFF_Y = 2010
rows = json.load(open("egfr_structures.json"))
unix_year = lambda y: calendar.timegm((y, 1, 1, 0, 0, 0))

train_vals = [r["value"] for r in rows if r["year"] < CUTOFF_Y]
centre = statistics.median(train_vals)
print(f"train rows {len(train_vals)}, training median pchembl {centre:.3f}")

with open("egfr_centered.csv", "w") as f:
    f.write("id,bits_hex,value_q16,published_unix\n")
    for i, r in enumerate(rows):
        buf = bytearray(N_BITS // 8)
        for b in r["bits"]:
            buf[b // 8] |= 0x80 >> (b % 8)
        v = int(round((r["value"] - centre) * ONE))
        f.write(f"{i},{buf.hex()},{v},{unix_year(r['year'])}\n")

cv = [(r["value"] - centre) for r in rows]
print(f"centred range {min(cv):+.2f} to {max(cv):+.2f} ONE (was 4.00 to 11.00)")
print(f"MAX_ERR = 4.00 ONE -> now {sum(1 for x in cv if abs(x) > 4) / len(cv) * 100:.1f}% of rows exceed it (was ~100%)")
