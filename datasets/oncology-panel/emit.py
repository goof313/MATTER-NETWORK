import json, sys, calendar
N_BITS, ONE = 1024, 1 << 16
rows = json.load(open("egfr_structures.json"))

def unix_year(y):
    return calendar.timegm((y, 1, 1, 0, 0, 0))

def emit(rows, path):
    nbytes = N_BITS // 8
    with open(path, "w") as f:
        f.write("id,bits_hex,value_q16,published_unix\n")
        for i, r in enumerate(rows):
            buf = bytearray(nbytes)
            for b in r["bits"]:
                buf[b // 8] |= 0x80 >> (b % 8)
            v = int(round(r["value"] * ONE))
            f.write(f"{i},{buf.hex()},{v},{unix_year(r['year'])}\n")
    return len(rows)

n = emit(rows, "egfr_all.csv")
print(f"egfr_all.csv: {n} rows")
print(f"cutoff 2010 = {unix_year(2010)}")
vals = [r["value"] for r in rows]
print(f"pchembl range {min(vals):.2f}-{max(vals):.2f}")
import statistics
print(f"median {statistics.median(vals):.2f}, stdev {statistics.stdev(vals):.2f}")
