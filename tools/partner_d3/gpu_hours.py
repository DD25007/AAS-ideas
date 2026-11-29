"""Seconds a card was held by the D3 runs: sum over all attempt logs of (last write time - first log line time).  Prints an integer."""
import glob, os, re
from datetime import datetime
tot = 0
for f in glob.glob("/bhallukah/dd25007/phaseD3/runs/*/s*/attempt_*.log"):
    with open(f, errors="replace") as fh:
        first = fh.readline()
    m = re.match(r"(\d{4}-\d\d-\d\dT[\d:]+)", first)
    if m: tot += max(0, os.path.getmtime(f) - datetime.fromisoformat(m.group(1)).timestamp())
print(int(tot))
