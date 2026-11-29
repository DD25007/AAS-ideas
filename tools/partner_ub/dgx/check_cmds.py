#!/usr/bin/env python3
"""Step 2 of the 29 Nov launch: the DGX launch line + env of every base at 256x128, checked token for token against airawat's cmd.txt (read only).  Starts nothing, writes only --json.
  source ~/dgx_setup/ub_dgx/dgx_paths.sh && python check_cmds.py [--json out.json]
Lines come from run_job.Run.cmd() (what the job runs), with os.makedirs disabled."""
import os, sys, json, argparse, glob
TREE = os.environ["UB_TREE"]; sys.path.insert(0, f"{TREE}/tools/partner_ub"); sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import run_job as R, jobs as J, ub_dgx_job as U

AIR = {"/storage/dd25007/conda_envs/hitl/bin/python": R.PY, "/storage/dd25007/AAS-ideas-ub-run": TREE}
BASES = ("clustercontrast", "ice", "pplr", "purification", "rtmem", "threec")
real_makedirs = os.makedirs; os.makedirs = lambda *a, **k: None


def run(base, recipe, seed):
    r = U.SlurmRun.__new__(U.SlurmRun); r.a = U.args_from(dict(base=base, recipe=recipe, seed=seed, slice="medium")); r.tree = TREE
    r.out = J.run_dir("part1", base, recipe, "off", seed); r.smoke = None; r.probe_dir = None; r.spec = {}; return r


def translate(line, run_prefix_air, run_prefix_dgx):
    for a, b in {**AIR, run_prefix_air: run_prefix_dgx}.items(): line = line.replace(a, b)
    return line


def air_lines(path, stage):
    """unique (cwd, command) of one stage in an airawat cmd.txt"""
    out = []
    for l in open(path).read().splitlines():
        head, cmd = l.split(": ", 1)
        if f"stage {stage} " not in head: continue
        v = (head.split("cwd=", 1)[1], cmd)
        if v not in out: out.append(v)
    return out


def diff(a, b):
    import difflib
    return [l for l in difflib.ndiff(a.split(), b.split()) if l[0] in "+-"]


res = {}; ok = True
for base in BASES:
    r0 = run(base, "256x128", 0); res[base] = {}
    for stage in J.BASES[base]["stages"]:
        cmd, cwd = r0.cmd(stage); line = " ".join(cmd); e = dict(cwd=cwd, line=line)
        air = f"/bhallukah/dd25007/phaseUB/part1/{base}/256x128/off/s0/cmd.txt"; al = air_lines(air, stage) if os.path.exists(air) else []
        if al:
            assert len(al) == 1, (base, stage, "airawat's attempts differ", al)
            want = (translate(al[0][0], "/bhallukah/dd25007/phaseUB/part1", f"{J.UB}/part1"), translate(al[0][1], "/bhallukah/dd25007/phaseUB/part1", f"{J.UB}/part1"))
            e.update(source=air, identical=want == (cwd, line), diff=diff(want[1], line))
        else:
            # never launched there at 256x128: built by jobs.py/run_job.py; diff vs the same code's sq224 line, and vs airawat's smoke line of that stage when one exists
            s = run(base, "sq224", 0); c2, _ = s.cmd(stage); sq = " ".join(c2).replace("/sq224/", "/256x128/")
            e.update(source="built by run_job.cmd() (no airawat part1 line for this stage)", diff_vs_sq224=diff(sq, line))
            e["only_size_flags_differ"] = sorted(e["diff_vs_sq224"]) == sorted(["- --train-input", "- sq224", "+ --height", "+ 256", "+ --width", "+ 128"])
            sm = f"/bhallukah/dd25007/phaseUB/gates/smoke/{base}/256x128/off"
            sl = air_lines(f"{sm}/cmd.txt", stage) if os.path.exists(f"{sm}/cmd.txt") else []
            if sl:
                w = translate(sl[0][1], sm, r0.out)
                e.update(airawat_smoke_line=f"{sm}/cmd.txt", diff_vs_airawat_smoke=diff(w, line), identical=diff(w, line) == [d for d in diff(w, line) if d in ("- --epochs", "- 2", "- --iters", "- 20")])
            else: e["identical"] = e["only_size_flags_differ"]
        ok &= bool(e["identical"]); res[base][stage] = e
        for k in (1, 2, 3):          # seeds vary only --seed and the run dir
            c, w = run(base, "256x128", k).cmd(stage)
            same = " ".join(c) == line.replace("/off/s0/", f"/off/s{k}/").replace(f"/off/s0 ", f"/off/s{k} ").replace("--seed 0 ", f"--seed {k} ").replace(f"/off/s0", f"/off/s{k}") and w == cwd
            ok &= same; res[base][stage].setdefault("seeds_ok", []).append(same)
    env = r0.env(); base_env = dict(os.environ)
    res[base]["env"] = {k: v for k, v in sorted(env.items()) if base_env.get(k) != v or k in ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG", "HF_HUB_OFFLINE", "PYTHONNOUSERSITE")}
    res[base]["env_removed"] = [k for k in ("UB_BALLAST_GB",) if k not in env]
    res[base]["env_has_no_script_dir"] = env.get("UB_NO_SCRIPT_DIR")
a = argparse.ArgumentParser(); a.add_argument("--json"); a = a.parse_args()
os.makedirs = real_makedirs
if a.json: json.dump(res, open(a.json, "w"), indent=1)
for b, v in res.items():
    for st, e in v.items():
        if st.startswith("env"): continue
        print(f"== {b} [{st}] identical={e['identical']} seeds_ok={all(e['seeds_ok'])}\n   source: {e['source']}\n   cwd={e['cwd']}\n   {e['line']}")
        for k in ("diff", "diff_vs_sq224", "diff_vs_airawat_smoke"):
            if k in e: print(f"   {k}: {e[k]}")
    print("   env:", v["env"], "| removed:", v["env_removed"])
print("ALL LINES OK" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
