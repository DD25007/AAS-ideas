#!/usr/bin/env python3
"""Step 4 of the 29 Nov launch: slot plan and queue of Phase UB Part 1 at 256x128 (6 bases x seeds 0-3, hook off) from the smoke gates.
  make_queue_part1_256.py --gates gates.json --use pplr=pplr[,base=smoke_key ...] [--drop base,...] -o queue_part1_256.json [--plan plan.json]
--use: which smoke run decides a base's epoch time and determinism setting (default: the base's own smoke; a re-smoke has another key).
Projection per slot = epochs x epoch-1 time (scaled from the smoke's slot by the DGX ICE per-slot epoch times) + start-up per stage + eval.
Every base is pinned to medium or small: all assignments tried; smallest makespan (slot's expected wait --offset + its load), then Purification's earliest start, then smallest
total.  --fix base=slot pins a base that is already queued or running there.  full is only the submitter's full_extra.
stall_min = max(45, 4 x smoke epoch minutes); --time = 1.5 x projection, at most 4 days."""
import os, re, glob, json, math, argparse, datetime, itertools

EPOCHS = {"clustercontrast": (50,), "ice": (40,), "pplr": (50,), "purification": (50, 50), "rtmem": (50,), "threec": (60,)}
SLOTS = ("medium", "small"); EVAL_DEFAULT_S = 340; MAX_S = 4 * 86400


def slurm_time(sec):
    sec = min(MAX_S, int(math.ceil(sec / 900.0)) * 900); d, r = divmod(sec, 86400); h, r = divmod(r, 3600); m = r // 60
    return f"{d}-{h:02d}:{m:02d}:00" if d else f"{h:02d}:{m:02d}:00"


def ts(s): return datetime.datetime.fromisoformat(s).timestamp()


def startup_s(r):
    """job start -> epoch-0 labels (imports, data lists, first feature extraction and clustering)"""
    ld = f"{r['dir']}/stage_teacher/labels" if r["base"] == "purification" else f"{r['dir']}/labels"
    st = json.load(open(f"{r['dir']}/dgx_status.json"))
    return max(0.0, os.path.getmtime(f"{ld}/epoch0_labels_post.npy") - ts(st["start"]))


def eval_s(res, base):
    """eval time measured by the base's capped run (wrapper.log), else the DGX ICE eval of 29 Nov"""
    r = res.get(f"{base}_capped")
    if r and os.path.exists(f"{r['dir']}/wrapper.log"):
        L = open(f"{r['dir']}/wrapper.log").read().splitlines()
        a = [l for l in L if " launch eval_external" in l]; z = [l for l in L if re.search(r" eval_external\(try \d\) exit 0", l)]
        if a and z: return ts(z[-1].split()[0]) - ts(a[0].split()[0]), "measured (capped run)"
    return EVAL_DEFAULT_S, "DGX ICE eval, 29 Nov"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gates", required=True); ap.add_argument("--use", default=""); ap.add_argument("--drop", default=""); ap.add_argument("-o", required=True); ap.add_argument("--plan")
    ap.add_argument("--fix", default="", help="base=slot,..."); ap.add_argument("--offset", default="", help="slot=hours before a job can start there, ...")
    a = ap.parse_args(); G = json.load(open(a.gates)); res = G["runs"]; dgx = G["dgx_ice_epoch_s"]
    use = dict(kv.split("=", 1) for kv in a.use.split(",") if kv); drop = set(x for x in a.drop.split(",") if x)
    B = {}
    for base, ep in EPOCHS.items():
        if base in drop: continue
        r = res[use.get(base, base)]; t = r["epoch1_s"]; sl = r["slice"]; ev, evsrc = eval_s(res, base); su = startup_s(r)
        T = {s: t * dgx[s] / dgx[sl] for s in ("medium", "small", "full")}
        h = {s: (sum(ep) * T[s] + len(ep) * su + ev) / 3600 for s in T}
        B[base] = dict(smoke=use.get(base, base), smoke_slot=sl, smoke_epoch_s=t, epoch_s=T, startup_s=su, eval_s=ev, eval_source=evsrc, epochs=ep, proj_h=h, det=bool(r["det_on"]),
                       stall_min=int(max(45, math.ceil(4 * t / 60))))
    fix = dict(kv.split("=", 1) for kv in a.fix.split(",") if kv); off = {s: 0.0 for s in SLOTS}; off.update({k: float(v) for k, v in (kv.split("=", 1) for kv in a.offset.split(",") if kv)})
    names = list(B); best = None
    for pins in itertools.product(SLOTS, repeat=len(names)):
        if any(fix.get(n, p) != p for n, p in zip(names, pins)): continue
        load = {s: sum(4 * B[n]["proj_h"][s] for n, p in zip(names, pins) if p == s) for s in SLOTS}
        pur = off[dict(zip(names, pins))["purification"]] if "purification" in names else 0.0
        key = (round(max(off[s] + load[s] for s in SLOTS if load[s] > 0), 1), pur, sum(load.values()))
        if best is None or key < best[0]: best = (key, dict(zip(names, pins)), load)
    _, pin, load = best
    order = sorted(names, key=lambda n: (n != "purification", B[n]["proj_h"][pin[n]]))          # Purification first, then the shortest base of each slot
    runs = []; clock = dict(off); finish = {}
    for n in order:
        s = pin[n]; start = clock[s]; clock[s] += 4 * B[n]["proj_h"][s]; finish[n] = (start, clock[s])
        env = dict(UB_MP_START="fork", **({"UB_DETERMINISTIC": "1"} if B[n]["det"] else {}))
        for k in range(4):
            runs.append(dict(id=f"{n}_256x128_off_s{k}", part="part1", base=n, recipe="256x128", mode="off", seed=k, slices=[s],
                             time={x: slurm_time(1.5 * B[n]["proj_h"][x] * 3600) for x in ("medium", "small", "full")}, proj_h={x: round(v, 2) for x, v in B[n]["proj_h"].items()},
                             env=env, stall_min=B[n]["stall_min"]))
    json.dump(dict(name="part1_256x128_off", full_extra=True, runs=runs), open(a.o, "w"), indent=1)
    span = max(clock[s] for s in SLOTS if load[s] > 0)
    plan = dict(made=datetime.datetime.now().isoformat(timespec="seconds"), pin=pin, order=order, offset_h=off, load_h=load, makespan_h=span, start_finish_h=finish, bases=B)
    if a.plan: json.dump(plan, open(a.plan, "w"), indent=1)
    print(f"{'base':16s} {'slot':7s} {'det':4s} {'smoke ep s':>10s} {'h/run med':>9s} {'small':>6s} {'full':>6s} {'stall':>5s} {'--time (slot)':>13s} {'start h':>7s} {'finish h':>8s}")
    for n in order:
        b = B[n]; s = pin[n]; x = [r for r in runs if r["base"] == n][0]
        print(f"{n:16s} {s:7s} {str(b['det']):4s} {b['smoke_epoch_s']:10.0f} {b['proj_h']['medium']:9.2f} {b['proj_h']['small']:6.2f} {b['proj_h']['full']:6.2f} {b['stall_min']:5d} {x['time'][s]:>13s} {finish[n][0]:7.1f} {finish[n][1]:8.1f}")
    print(f"offset (h): {off}  load (h): {({k: round(v, 1) for k, v in load.items()})}  makespan {span:.1f} h from now; {len(runs)} runs -> {a.o}")
