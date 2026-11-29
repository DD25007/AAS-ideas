"""Seconds a card was held by the E1 runs (and the E1.3 smoke tests when --with-gates): sum over all attempt logs of (last write time - first log line time).  Prints an integer."""
import glob, os, re, sys
from datetime import datetime
pats = ["/bhallukah/dd25007/phaseE1/runs/*/s*/attempt_*.log"] + (["/bhallukah/dd25007/phaseE1/gates/smoke_*/attempt_*.log"] if "--with-gates" in sys.argv else [])
tot = 0
for p in pats:
    for f in glob.glob(p):
        with open(f, errors="replace") as fh:
            first = fh.readline()
        m = re.match(r"(\d{4}-\d\d-\d\dT[\d:]+)", first)
        if m: tot += max(0, os.path.getmtime(f) - datetime.fromisoformat(m.group(1)).timestamp())
print(int(tot))
