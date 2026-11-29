#!/usr/bin/env python3
"""make_queue.py --base pplr --recipe sq224 --seeds 0,1,2,3 --slices small,medium --time small=2-00:00:00,medium=1-12:00:00 [--mode off] [--part part1] [--env K=V,...] -o queue.json"""
import json, argparse
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--recipe", required=True); ap.add_argument("--mode", default="off"); ap.add_argument("--part", default="part1")
ap.add_argument("--seeds", default="0,1,2,3"); ap.add_argument("--slices", default="small,medium"); ap.add_argument("--time", required=True); ap.add_argument("--env", default="")
ap.add_argument("-o", required=True); ap.add_argument("--name", default=None)
a = ap.parse_args()
tm = dict(kv.split("=", 1) for kv in a.time.split(",")); env = dict(kv.split("=", 1) for kv in a.env.split(",") if kv)
sl = a.slices.split(","); assert all(s in tm for s in sl), "a --time per slice"
runs = [dict(id=f"{a.base}_{a.recipe}_{a.mode}_s{s}", part=a.part, base=a.base, recipe=a.recipe, mode=a.mode, seed=int(s), slices=sl, time={k: tm[k] for k in sl}, env=env) for s in a.seeds.split(",")]
json.dump(dict(name=a.name or f"{a.part}_{a.base}_{a.recipe}_{a.mode}", runs=runs), open(a.o, "w"), indent=1)
print(f"wrote {a.o}: {len(runs)} runs")
