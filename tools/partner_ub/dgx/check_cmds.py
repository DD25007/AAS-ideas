#!/usr/bin/env python3
"""Step 2 of the 29 Nov launch: the DGX launch line + env of every base at 256x128, checked token for token against airawat's cmd.txt of seeds 0-3 (read only, every
/bhallukah read under `timeout 20`; no other airawat output is read).  Only paths, --seed and the run dir may differ.  Starts nothing, writes only --json.
  source ~/dgx_setup/ub_dgx/dgx_paths.sh && python check_cmds.py [--json out.json]
Lines come from run_job.Run.cmd() (what the job runs), with os.makedirs disabled."""
import os, sys, json, argparse, subprocess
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


def air_read(path):
    """text of an airawat file, or None when it does not exist; a read that does not answer in 20 s stops the check"""
    r = subprocess.run(["timeout", "-k", "5", "20", "cat", path], capture_output=True, text=True)
    if r.returncode == 0: return r.stdout
    assert r.returncode == 1 and "No such file" in r.stderr, (path, r.returncode, r.stderr[-200:]); return None


def air_lines(path, stage):
    """unique (cwd, command) of one stage in an airawat cmd.txt ([] when there is no file)"""
    out = []
    for l in (air_read(path) or "").splitlines():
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
        cmd0, cwd0 = r0.cmd(stage); line0 = " ".join(cmd0); e = dict(cwd=cwd0, line=line0, seeds={}); same_all = []
        for k in range(4):
            cmd, cwd = run(base, "256x128", k).cmd(stage); line = " ".join(cmd)
            # the DGX seeds among themselves: only --seed and the run dir move
            vary = [(x, y) for x, y in zip(line0.split(), line.split()) if x != y]
            assert len(line0.split()) == len(line.split()) and cwd == cwd0 and all(y == x.replace("/off/s0", f"/off/s{k}") or (x, y) == ("0", str(k)) for x, y in vary), (base, stage, k, vary)
            air = f"/bhallukah/dd25007/phaseUB/part1/{base}/256x128/off/s{k}/cmd.txt"; al = air_lines(air, stage)
            if not al: e["seeds"][f"s{k}"] = dict(airawat_line="none (stage never launched there)"); continue
            d = []; raw = set()
            for acwd, aline in al:          # every distinct line airawat used for this seed and stage
                w = (translate(acwd, "/bhallukah/dd25007/phaseUB/part1", f"{J.UB}/part1"), translate(aline, "/bhallukah/dd25007/phaseUB/part1", f"{J.UB}/part1"))
                d += diff(w[1], line) + ([f"cwd {w[0]} != {cwd}"] if w[0] != cwd else [])
                raw |= {y for x, y in zip(aline.split(), line.split()) if x != y}
                if len(aline.split()) != len(line.split()): d.append("token count differs")
            e["seeds"][f"s{k}"] = dict(airawat_line=air, distinct_airawat_lines=len(al), diff_after_path_translation=d, raw_differing_tokens=len(raw), all_raw_differences_are_paths=all(t.startswith("/home/dd25007/") for t in raw))
            same_all.append(not d and e["seeds"][f"s{k}"]["all_raw_differences_are_paths"])
        if same_all:
            e["identical"] = all(same_all); e["source"] = f"airawat cmd.txt of {len(same_all)} seed(s)"
        else:
            # never launched there at 256x128: built by jobs.py/run_job.py; diff vs the same code's sq224 line, and vs airawat's smoke line of that stage when one exists
            s2 = run(base, "sq224", 0); c2, _ = s2.cmd(stage); sq = " ".join(c2).replace("/sq224/", "/256x128/")
            e.update(source="built by run_job.cmd() (no airawat part1 line for this stage in any seed)", diff_vs_sq224=diff(sq, line0))
            e["only_size_flags_differ"] = sorted(e["diff_vs_sq224"]) == sorted(["- --train-input", "- sq224", "+ --height", "+ 256", "+ --width", "+ 128"])
            sm = f"/bhallukah/dd25007/phaseUB/gates/smoke/{base}/256x128/off"; sl = air_lines(f"{sm}/cmd.txt", stage); e["identical"] = e["only_size_flags_differ"]
            if sl:
                w = translate(sl[0][1], sm, r0.out); d = diff(w, line0)
                e.update(airawat_smoke_line=f"{sm}/cmd.txt", diff_vs_airawat_smoke=d); e["identical"] = e["identical"] and d == ["- --epochs", "- 2", "- --iters", "- 20"]
        ok &= bool(e["identical"]); res[base][stage] = e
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
        print(f"== {b} [{st}] identical={e['identical']}  source: {e['source']}\n   cwd={e['cwd']}\n   {e['line']}")
        for k, x in e["seeds"].items():
            print(f"   {k}: " + (x["airawat_line"] if "diff_after_path_translation" not in x else f"diff after path translation {x['diff_after_path_translation']} | {x['raw_differing_tokens']} raw tokens differ, all paths: {x['all_raw_differences_are_paths']} | distinct airawat lines {x['distinct_airawat_lines']}"))
        for k in ("diff_vs_sq224", "diff_vs_airawat_smoke"):
            if k in e: print(f"   {k}: {e[k]}")
    print("   env:", v["env"], "| removed:", v["env_removed"])
print("ALL LINES OK" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
