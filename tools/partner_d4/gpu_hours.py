"""Seconds a card was held in Phase D4: all C_cut attempt logs plus the D4.1 replays and the cut smoke test (the 120 GPU-h phase budget covers all of them).
Per attempt log: last write time - first log line time.  Prints an integer."""
import glob, os, re
from datetime import datetime
tot = 0
for pat in ("runs/*/s*/attempt_*.log", "replay/*/attempt_*.log", "gates/*/attempt_*.log"):
    for f in glob.glob("/bhallukah/dd25007/phaseD4/" + pat):
        with open(f, errors="replace") as fh:
            first = fh.readline()
        m = re.match(r"(\d{4}-\d\d-\d\dT[\d:]+)", first)
        if m: tot += max(0, os.path.getmtime(f) - datetime.fromisoformat(m.group(1)).timestamp())
print(int(tot))
