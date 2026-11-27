#!/usr/bin/env python3
"""Phase UB: evaluates the gates of prereg addendum 1 from the files the smoke / hook-off runs left, writes <UB>/gates/status/<gate>.json and the per-base flag files <UB>/gates/PASS_<base> / FAIL_<base>,
and <UB>/gates/peaks.json (VRAM peak per base for the real runs).  CPU only; safe to run any number of times (called by sched.py every few minutes).
usage: gate_check.py [--once]"""
import os, sys, json, glob, re, ast
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import jobs as J
G = f"{J.UB}/gates"; ST = f"{G}/status"; BASES = list(J.BASES)


def done(d):
    p = f"{d}/run.done"; return os.path.exists(p) and open(p).read().strip().startswith("FINISHED")


def failed(d):
    p = f"{d}/run.done"; return os.path.exists(p) and not open(p).read().strip().startswith("FINISHED")


def logs(d):
    return "".join(open(f, errors="replace").read() for f in sorted(glob.glob(f"{d}/attempt_*.log")) + sorted(glob.glob(f"{d}/stage_*/../attempt_*.log")))


def vram_peak(d):
    pk = 0
    for f in glob.glob(f"{d}/vram.csv"):
        for l in open(f):
            t = l.strip().split(",")
            if len(t) == 2 and t[1].isdigit(): pk = max(pk, int(t[1]))
    return pk


def smoke(b):
    r_ = {}; ok = True; peak = 0; pend = False
    for r in J.RECIPES:
        d = f"{G}/smoke/{b}/{r}"; why = []
        off, aas, res = f"{d}/off", f"{d}/aas", f"{d}/resume"
        if any(not done(x) and not failed(x) for x in (off, aas, res)): pend = True; r_[r] = dict(ok=None, why=["not finished yet"]); continue
        if not (done(off) and os.path.exists(f"{off}/eval_external.json") and json.load(open(f"{off}/eval_external.json")).get("n_datasets") == 13): why.append("off not finished / no 13-dataset eval")
        lg = logs(aas) if os.path.isdir(aas) else ""
        if not done(aas): why.append("aas not finished")
        else:
            for e in (0, 1):
                if f"[hook-aas] epoch {e}:" not in lg: why.append(f"no hook line epoch {e}")
                lab = glob.glob(f"{aas}/**/epoch{e}_labels_base.npy", recursive=True)
                if not lab: why.append(f"no label file epoch {e}")
        rl = logs(res) if os.path.isdir(res) else ""
        if not done(res): why.append("resume not finished")
        elif "[ub-resume] loaded" not in rl or "resuming at epoch 2" not in rl: why.append("resume log lacks loaded / resuming at epoch 2")
        if b == "threec":
            k = glob.glob(f"{off}/**/K_per_epoch.json", recursive=True)
            if not k: why.append("no K_per_epoch.json")
        for dd in (off, aas, res): peak = max(peak, vram_peak(dd))
        r_[r] = dict(ok=not why, why=why); ok &= not why
    return dict(gate="G-smoke", base=b, ok=(None if (pend and ok) else bool(ok)), recipes=r_, vram_peak_mib=peak)


def hookoff(b):
    d = f"{G}/hookoff2/{b}"; T = {}
    for tag in ("nohook_a", "off", "nohook_b"):
        f = glob.glob(f"{d}/{tag}/**/loss_trace.json", recursive=True)
        if not f: return dict(gate="G-hook-off", base=b, ok=None, why=f"no loss trace for {tag} yet")
        T[tag] = json.load(open(sorted(f, key=lambda p: ("stage_teacher" not in p, p))[0]))          # PurificationReID: the teacher stage (the student starts from the teacher's outputs)
    n = min(len(v) for v in T.values()); A, O, B = T["nohook_a"][:n], T["off"][:n], T["nohook_b"][:n]
    mx = lambda x, y: max(abs(p - q) for p, q in zip(x, y)) if n else float("nan")
    d_off, d_ab = mx(O, A), mx(A, B)
    if d_off == 0.0: return dict(gate="G-hook-off", base=b, ok=True, n_losses=n, max_abs_diff_off_vs_A=d_off, max_abs_diff_A_vs_B=d_ab, bit_equal=True, deterministic_base=bool(d_ab == 0.0))
    # off is not bit-equal to A (addendum 4, 22 Nov 2026): the base's own spread is estimated from THREE runs without the hook (A, B, C): pass iff off is as close to its nearest no-hook run as the no-hook runs are to each other
    f = glob.glob(f"{d}/nohook_c/**/loss_trace.json", recursive=True)
    if not f: return dict(gate="G-hook-off", base=b, ok=None, why="off differs from nohook_a; waiting for nohook_c (addendum 4)", max_abs_diff_off_vs_A=d_off, max_abs_diff_A_vs_B=d_ab)
    C = json.load(open(sorted(f, key=lambda p: ("stage_teacher" not in p, p))[0]))[:n]; N = dict(A=A, B=B, C=C)
    spread = max(mx(N[x], N[y]) for x, y in (("A", "B"), ("A", "C"), ("B", "C"))); near = {k: mx(O, v) for k, v in N.items()}; dmin = min(near.values())
    ok = spread > 0.0 and dmin <= spread
    return dict(gate="G-hook-off", base=b, ok=bool(ok), n_losses=n, max_abs_diff_off_vs_A=d_off, max_abs_diff_A_vs_B=d_ab, bit_equal=False, deterministic_base=bool(spread == 0.0), nohook_spread_3runs=spread, off_to_nohook=near, rule="addendum 4")


def nodgates():
    """addendum 2 gates: G-nod-port (gates/nod_port/g_nod_port.json), G-hook-nod (gates/hook_nod/g_hook_nod.json), G-guard (gates/guard/g_guard.json + the deliberate test inside a real hooked base run: gates/guard_hook).
    All three pass -> gates/NOD_OK (the NOD-Q30 arms `require` it); any False -> sched/NEEDS_DECISION.txt (the phase STOPS on a failed gate)."""
    def jl(p):
        try: return json.load(open(p))
        except Exception: return None
    port = jl(f"{G}/nod_port/g_nod_port.json"); hook = jl(f"{G}/hook_nod/g_hook_nod.json"); gd = jl(f"{G}/guard/g_guard.json")
    ht = [open(f, errors="replace").read() for f in glob.glob(f"{G}/guard_hook/**/attempt_*.log", recursive=True)]
    htp = None if not ht else (True if any("[guard-hooktest] PASS" in t for t in ht) else (False if any("[guard-hooktest] FAIL" in t for t in ht) else None))
    res = {"G-nod-port": (port or {}).get("pass"), "G-hook-nod": (hook or {}).get("pass"), "G-guard": (None if gd is None or htp is None else bool(gd.get("pass") and htp))}
    for k, v in res.items(): wj(k, dict(gate=k, ok=v, detail=dict(zip(("G-nod-port", "G-hook-nod", "G-guard"), (port, hook, dict(launchers=gd, hooked_base_run_hooktest=htp))))[k]))
    for f in (f"{G}/NOD_OK",):
        if os.path.exists(f): os.remove(f)
    if all(v is True for v in res.values()): open(f"{G}/NOD_OK", "w").write("PASS\n")
    if any(v is False for v in res.values()): open(f"{os.path.dirname(G)}/sched/NEEDS_DECISION.txt", "a").write("addendum 2 gate FAILED (STOP): " + json.dumps(res) + "\n")
    return res


def gk():
    src = open(f"{HERE}/ub_common.py").read(); t = ast.parse(src); fn = [n for n in ast.walk(t) if isinstance(n, ast.FunctionDef) and n.name == "hdc_k"][0]
    iff = [n for n in fn.body if isinstance(n, ast.If)][0]; names = {x.id for st in iff.orelse for x in ast.walk(st) if isinstance(x, ast.Name)} | {x.attr for st in iff.orelse for x in ast.walk(st) if isinstance(x, ast.Attribute)}
    bad = sorted(n for n in names if re.search(r"load_ours|train|pid|^gt|label", n))
    k = glob.glob(f"{G}/smoke/threec/*/off/**/K_per_epoch.json", recursive=True); ks = {}
    for f in k: ks[os.path.relpath(f, G)] = json.load(open(f))
    ok = (False if bad else (None if not k else all(v[e]["rule"] == "labelfree" for v in ks.values() for e in v)))
    return dict(gate="G-K", ok=ok, labelfree_branch_suspicious_names=bad, labelfree_branch_names=sorted(names), K_per_epoch=ks)


def gdata():
    import wr10k_split as W, importlib.util
    fp, L = W.fingerprints(); root = L["images_dir"]; res = {}; ok = True
    for b in BASES:
        spec = importlib.util.spec_from_file_location(f"wr10k_{b}", f"{ROOT}/baselines/{b}/adapter/wr10k.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        ds = m.Dataset(verbose=False); got = dict(pool=(len(ds.train), W.sha_paths(ds.train, root)), query=(len(ds.query), W.sha_paths(ds.query, root)), gallery=(len(ds.gallery), W.sha_paths(ds.gallery, root)))
        eq = all(got[k][0] == fp[k]["n"] and got[k][1] == fp[k]["sha256"] for k in got); res[b] = eq; ok &= eq
    return dict(gate="G-data", ok=bool(ok), per_base=res, reference={k: dict(n=v["n"], sha256=v["sha256"]) for k, v in fp.items()})


def purif_override(b, h):
    """Purification gate addendum (27 Nov 2026, reports/phaseUB_addendum_purif_gate.md): for Purification only, G-hook-off is decided by Test 2 (matched-label comparison) once gates/purif_addendum/verdict.json exists;
    the comparison of the earlier rule stays in `original`.  Same threshold (0.0578), like-with-like runs.  Before the verdict file exists nothing changes (the earlier FAIL stands)."""
    if b != "purification": return h
    v = f"{G}/purif_addendum/verdict.json"
    if not os.path.exists(v): return h
    try: d = json.load(open(v))
    except Exception: return h
    if d.get("test2") not in ("PASS", "FAIL"): return h
    return dict(gate="G-hook-off", base=b, ok=(d["test2"] == "PASS"), rule="purification gate addendum (matched labels)", verdict=d, result=f"{G}/purif_addendum/result.json", original=h)


def wj(name, d): os.makedirs(ST, exist_ok=True); json.dump(d, open(f"{ST}/{name}.json", "w"), indent=1)


def main():
    out = {}
    g_eval = os.path.exists(f"{G}/g_eval/exit_code") and open(f"{G}/g_eval/exit_code").read().strip() == "0"
    gp = {m: os.path.exists(f"{G}/g_hook_port_{m}/g_hook_port_{m}.json") and json.load(open(f"{G}/g_hook_port_{m}/g_hook_port_{m}.json")).get("pass") is True for m in ("aas",)}          # addendum 2: the old q30 hook-port gate is void (its DINOv2 runs are in superseded_dino); the NOD gates (G-nod-port, G-hook-nod, G-guard) gate the NOD-Q30 arms only (flag gates/NOD_OK), not Part 1
    lay = os.path.exists(f"{ST}/G-layout.pass")
    if not os.path.exists(f"{ST}/G-data.json"): wj("G-data", gdata())
    gd = json.load(open(f"{ST}/G-data.json"))["ok"]
    glob_ok = bool(g_eval and all(gp.values()) and lay and gd); out["global"] = dict(g_eval=g_eval, g_hook_port=gp, g_layout=lay, g_data=gd)
    peaks = json.load(open(f"{G}/peaks.json")) if os.path.exists(f"{G}/peaks.json") else {}
    for b in BASES:
        s = smoke(b); wj(f"G-smoke_{b}", s); h = purif_override(b, hookoff(b)); wj(f"G-hook-off_{b}", h)
        k = None
        if b == "threec": k = gk(); wj("G-K", k)
        if s["vram_peak_mib"] and s["ok"] is True: peaks[b] = int(-(-s["vram_peak_mib"] // 500) * 500)
        parts = [s["ok"], h["ok"]] + ([k["ok"]] if k else [])
        for f in (f"{G}/PASS_{b}", f"{G}/FAIL_{b}"):
            if os.path.exists(f): os.remove(f)
        if all(p is True for p in parts) and glob_ok: open(f"{G}/PASS_{b}", "w").write("PASS\n"); verdict = "PASS"
        elif any(p is False for p in parts) or not (g_eval and all(gp.values()) and gd): open(f"{G}/FAIL_{b}", "w").write(json.dumps(dict(smoke=s["ok"], hookoff=h["ok"], k=(k or {}).get("ok"), glob=out["global"])) + "\n"); verdict = "FAIL"
        else: verdict = "PENDING"
        out[b] = dict(smoke=s["ok"], hookoff=h["ok"], K=(k or {}).get("ok"), verdict=verdict)
    out["nod_gates"] = nodgates()
    json.dump(peaks, open(f"{G}/peaks.json", "w"), indent=1); json.dump(out, open(f"{ST}/summary.json", "w"), indent=1); print(json.dumps(out, indent=1))


main()
