#!/usr/bin/env python3
"""Final total human pairs (ml_total + cl_total of the last [record] line) of a finished run dir; refuses if the run has not finished."""
import json, re, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import compare_runs as C
d = sys.argv[1]
if open(os.path.join(d, "run.done")).read().strip() != "RUN_DONE":
    sys.exit(f"{d}: not RUN_DONE")
rec = C.parse_records(d)
last = max(rec)
r = rec[last][-1]
print(r["ml_total"] + r["cl_total"])
