#!/usr/bin/env python3
"""Prefix bit-identity gate: a --stop-after-epoch N run (flag off) against a reference run, through epoch N.

    prefix_gate.py <ref_run_dir> <new_run_dir> <N>

Compared, all exact: every [record] line of epochs <= N (all fields incl. ml_sha256 / cl_sha256; `cycle` and `consumed_this_cycle` are skipped
if the reference resumed, see CLAUDE.md), the `Statistics for epoch` lines and every `Epoch: [e][i/n]` loss text of epochs <= N, every
[merge-queries] line of epochs <= N (minus wall-clock keys), merge_fuse/questions_epoch<e>.jsonl for the merge epochs <= N (bytes), and the model
tensors + memory bank at the end of epoch N (new: logs/stop_epoch<N>.pth, reference: logs/resume_epoch<N>.pth).
Exit 0 iff nothing differs.
"""
import hashlib, json, os, re, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import compare_runs as C

ref, new, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
bad = []
def check(cat, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + f"[{cat}] {detail}")
    if not cond:
        bad.append((cat, detail))

# 1 records
rr, rn = C.parse_records(ref), C.parse_records(new)
for e in sorted(k for k in rr if k <= N):
    a, b = rr[e][0], rn.get(e, [None])[0]
    if b is None:
        check("record", False, f"epoch {e}: missing in new"); continue
    keys = [k for k in C.RECORD_FIELDS if k in a or k in b]
    d = [k for k in keys if a.get(k) != b.get(k)]
    check("record", not d, f"epoch {e}: {len(keys)} fields, ml_total {a.get('ml_total')} cl_total {a.get('cl_total')} ml_sha {str(a.get('ml_sha256'))[:12]} cl_sha {str(a.get('cl_sha256'))[:12]}" + (f" DIFFER {d}" if d else ""))
check("record", set(k for k in rn if k <= N) == set(k for k in rr if k <= N), "same set of cycles")

# 2 stats + loss
sa, sb = C.parse_stats(ref), C.parse_stats(new)
ks = sorted(k for k in sa if k <= N)
check("stats", all(sb.get(k, [None])[0] == sa[k][0] for k in ks), f"cluster-statistics lines of epochs {ks[0]}..{ks[-1]} ({len(ks)})")
la, lb = C.parse_loss(ref), C.parse_loss(new)
kl = sorted(k for k in la if k[0] <= N)
nd = [k for k in kl if lb.get(k, [None])[0] != la[k][0]]
check("loss", not nd, f"{len(kl)} loss lines of epochs <= {N}" + (f"; first differing {nd[:3]}" if nd else ""))

# 3 merge lines + questions
def merge_lines(d):
    out = []
    for ln in C.lines(d):
        m = re.search(r"\[merge-queries\] (\{.*\})\s*$", ln)
        if m:
            out.append(json.loads(m.group(1)))
    return out
ma, mb = merge_lines(ref), merge_lines(new)
if ma or mb:
    ma = ma[: len(mb)] if len(mb) < len(ma) else ma
    for i, (x, y) in enumerate(zip(ma, mb)):
        dk = [k for k in set(x) | set(y) if x.get(k) != y.get(k) and not re.search(r"sec|time|wall|elapsed", k)]
        check("merge-queries", not dk and len(ma) == len(mb), f"merge line {i}: asked {x.get('asked')} same {x.get('same')} order_sha {str(x.get('order_sha256'))[:12]}" + (f" DIFFER {dk}" if dk else ""))
    for e in (10, 20, 30, 40):
        if e > N:
            continue
        fa = os.path.join(ref, "logs", "merge_fuse", f"questions_epoch{e}.jsonl"); fb = os.path.join(new, "logs", "merge_fuse", f"questions_epoch{e}.jsonl")
        if os.path.exists(fa):
            h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
            check("questions", os.path.exists(fb) and h(fa) == h(fb), f"questions_epoch{e}.jsonl sha256 {h(fa)[:12]} ({sum(1 for _ in open(fa))} lines)")

# 4 weights at the end of epoch N
ra = torch.load(os.path.join(ref, "logs", f"resume_epoch{N}.pth"), map_location="cpu", weights_only=False)
rb = torch.load(os.path.join(new, "logs", f"stop_epoch{N}.pth"), map_location="cpu", weights_only=False)
n_t = 0
for k, v in ra["model"].items():
    n_t += 1
    if not torch.equal(v, rb["state_dict"][k]):
        check("weights", False, f"tensor {k} differs")
check("weights", set(ra["model"]) == set(rb["state_dict"]), f"{n_t} model tensors equal (torch.equal) at end of epoch {N}")
check("memory", torch.equal(ra["memory_features"], rb["memory_features"]) and torch.equal(ra["memory_labels"], rb["memory_labels"]), "memory bank features + labels equal")

print("\nGATE", "PASS" if not bad else f"FAIL: {bad}")
sys.exit(1 if bad else 0)
