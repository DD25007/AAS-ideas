#!/usr/bin/env python3
"""Step 3 smoke gates of the 29 Nov launch (read only on every run dir).  From airawat only the epoch-0 labels are read (G4, each read under `timeout 20`); its epoch times come
from the cached --air-ref file (owner update 29 Nov 14:38: airawat keeps 3C 256x128 s0 and ICE / PPLR 256x128 s0-s3 as its side of the comparison).
  smoke_gates.py [--smoke DIR] [--json out.json]
G1 the production command ran through the end of epoch 1 without error (capped runs: finished, with the teacher checkpoint loaded by the student)
G2 peak GPU memory <= 85 % of the slot's memory, peak job-cgroup RAM <= 85 % of the slot's cap
G3 epoch-1 time vs prediction = airawat median 256x128 epoch of the base x (DGX / airawat ICE sq224 epoch ratio of the same slot type); deterministic-op warnings
G4 epoch-0 cluster count within 2 % of airawat's seed-0 epoch-0 count (a seed that never got there: the next seed that did)"""
import io, os, re, glob, json, argparse, subprocess
import numpy as np

AIR = "/bhallukah/dd25007/phaseUB/part1"; BASES = ("clustercontrast", "ice", "pplr", "purification", "rtmem", "threec")
# DGX ICE sq224 epoch (s) per slot from the 29 Nov calibration jobs: (job elapsed - eval/start-up allowance) / 40 epochs; medium = mean of jobs 10168, 10202; small = 10169; full = 10194
DGX_ICE = {"medium": ((19265 - 340) / 40 + (17273 - 340) / 40) / 2, "small": (24311 - 380) / 40, "full": (17592 - 300) / 40}
CAP_RAM = {"small": 48 * 1024, "medium": 96 * 1024, "full": 192 * 1024}
SLOT_GPU = {"small": 45 * 1024, "medium": 90 * 1024, "full": 180 * 1024}          # nominal; the measured total of the slot is used where the smoke ran on it


def clusters(f):
    lab = np.load(f); return len(set(lab.tolist()) - {-1})


def air_e0(base):
    """(cluster count, seed) of airawat's epoch-0 labels at 256x128: seed 0, else the next seed that has them.  The only airawat output read (G4), under `timeout 20`."""
    for s in range(4):
        d = f"{AIR}/{base}/256x128/off/s{s}" + ("/stage_teacher" if base == "purification" else "")
        r = subprocess.run(["timeout", "-k", "5", "20", "cat", f"{d}/labels/epoch0_labels_base.npy"], capture_output=True)
        if r.returncode == 0: return clusters(io.BytesIO(r.stdout)), s
        if r.returncode != 1 or b"No such file" not in r.stderr: raise RuntimeError(f"airawat read did not answer: {d} rc={r.returncode} {r.stderr[-200:]!r}")
    return None, None


def one(d, base, capped):
    r = dict(dir=d, base=base, capped=capped)
    if not os.path.exists(f"{d}/dgx_status.json"): r["state"] = "not started"; return r
    st = json.load(open(f"{d}/dgx_status.json")); r.update(job=st.get("job"), slice=st.get("slice"), state=st.get("state"), run_done=open(f"{d}/run.done").read() if os.path.exists(f"{d}/run.done") else None)
    r["det_env"] = None
    sp = st.get("spec", {}); r["gpu_total_mib"] = st.get("gpu_total_mib")
    logs = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.search(r"attempt_(\d+)", f).group(1)))
    txt = [open(f, errors="replace").read().replace("\r", "\n") for f in logs]; whole = "\n".join(txt); r["attempts"] = len(logs)
    r["det_on"] = "[ub-det] start" in whole
    w = sorted({l.strip() for l in whole.splitlines() if "[ub-det] non-deterministic op warning" in l}); r["det_warnings"] = len(w); r["det_warning_lines"] = [x[:300] for x in w]
    r["guard_installed"] = whole.count("[nod-guard] installed")
    ld = f"{d}/stage_teacher/labels" if base == "purification" else f"{d}/labels"
    t = {int(re.search(r"epoch(-?\d+)_", os.path.basename(f)).group(1)): os.path.getmtime(f) for f in glob.glob(f"{ld}/epoch*_labels_post.npy")}
    r["epoch0_s"] = round(t[1] - t[0]) if 0 in t and 1 in t else None; r["epoch1_s"] = round(t[2] - t[1]) if 1 in t and 2 in t else None
    if os.path.exists(f"{ld}/epoch0_labels_base.npy"): r["e0_clusters"] = clusters(f"{ld}/epoch0_labels_base.npy")
    v = [int(l.split(",")[1]) for l in open(f"{d}/vram.csv")] if os.path.exists(f"{d}/vram.csv") else []
    r["gpu_peak_mib"] = max(v) if v else None
    cg = st.get("cgroup") or {}; r["ram_peak_mib"] = cg.get("peak_mib"); r["ram_cap_mib"] = cg.get("max_mib"); r["ram_anon_peak_mib"] = cg.get("anon_shmem_peak_mib_sampled")
    cut = whole.find("[ub-labels] epoch 2:") if not capped else -1; scan = whole[:cut] if cut >= 0 else whole          # errors after the stop point come from the stop itself
    r["error_lines"] = [l.strip()[:300] for l in scan.splitlines() if re.search(r"Traceback \(most recent|^\w*(Error|Exception):|out of memory|Segmentation fault|Killed", l)][:8]
    if capped:
        finals = glob.glob(f"{d}/**/logs/checkpoint_final.pth.tar", recursive=True); r["final_ckpts"] = [os.path.relpath(f, d) for f in sorted(finals)]
        r["eval_json"] = os.path.exists(f"{d}/eval_external.json")
        r["teacher_loaded"] = bool(re.search(r"=> Loaded checkpoint '[^']*stage_teacher[^']*checkpoint_final", whole)) if base == "purification" else None
        r["G1"] = r["run_done"] == "FINISHED" and r["state"] == "FINISHED" and not r["error_lines"] and (base != "purification" or (r["teacher_loaded"] and len(finals) == 2)) and r["eval_json"]
        stu = {int(re.search(r"epoch(-?\d+)_", os.path.basename(f)).group(1)): os.path.getmtime(f) for f in glob.glob(f"{d}/stage_student/labels/epoch*_labels_post.npy")}
        r["student_epochs"] = sorted(stu)
    else:
        r["G1"] = r["state"] == "FINISHED" and r["run_done"] == "FINISHED" and r["epoch1_s"] is not None and not r["error_lines"] and r["attempts"] == 1
    return r


def gates(res, air_ref):
    ref_ice = air_ref["epoch_ice_sq224"]["median_s"]
    ratio = {k: v / ref_ice for k, v in DGX_ICE.items()}
    for k, r in res.items():
        if "slice" not in r: continue
        sl = r["slice"]; base = r["base"]
        if r.get("gpu_peak_mib"):
            tot = r.get("gpu_total_mib") or SLOT_GPU[sl]; r["gpu_frac_own"] = r["gpu_peak_mib"] / tot
            r["gpu_frac"] = {s: r["gpu_peak_mib"] / (tot if s == sl else SLOT_GPU[s]) for s in SLOT_GPU}
        if r.get("ram_peak_mib"): r["ram_frac"] = {s: r["ram_peak_mib"] / CAP_RAM[s] for s in CAP_RAM}
        if r["capped"]: continue
        a = air_ref["epoch_256x128"][base]; r["air_epoch_s"] = a["median_s"]; r["air_n"] = a["n"]; r["air_p25_s"] = a["p25_s"]
        r["ratio"] = ratio[sl]; r["pred_epoch_s"] = r["air_epoch_s"] * ratio[sl]
        if r.get("epoch1_s"): r["epoch_over_pred"] = r["epoch1_s"] / r["pred_epoch_s"]; r["needs_nondet_resmoke"] = r["det_on"] and r["epoch_over_pred"] > 1.2
        n, s = air_e0(base); r["air_e0"] = n; r["air_e0_seed"] = s
        if r.get("e0_clusters") and n: r["e0_diff_pct"] = 100 * (r["e0_clusters"] - n) / n; r["G4"] = abs(r["e0_diff_pct"]) <= 2.0
    return dict(ratio=ratio, dgx_ice_epoch_s=DGX_ICE, air_ice_sq224_epoch_s=ref_ice, runs=res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", default="/home/dd25007/research/phaseUB_dgx/smoke"); ap.add_argument("--json")
    ap.add_argument("--air-ref", default="/home/dd25007/research/phaseUB_dgx/airawat_ref_20261129.json", help="cached airawat epoch times"); a = ap.parse_args()
    res = {}
    for d in sorted(glob.glob(f"{a.smoke}/*")):
        k = os.path.basename(d); base = k.split("_")[0]
        if base in BASES: res[k] = one(d, base, k.endswith("_capped"))
    out = gates(res, json.load(open(a.air_ref)))
    if a.json: json.dump(out, open(a.json, "w"), indent=1)
    print("ratios DGX/airawat ICE:", {k: round(v, 3) for k, v in out["ratio"].items()}, "| airawat ICE sq224 epoch", round(out["air_ice_sq224_epoch_s"]), "s")
    for k, r in res.items():
        print(f"== {k}: " + json.dumps({x: (round(v, 3) if isinstance(v, float) else v) for x, v in r.items() if x not in ("dir", "det_warning_lines", "gpu_frac", "ram_frac")}))
        for l in r.get("det_warning_lines", [])[:6]: print("     warn:", l[:220])
        if r.get("gpu_frac"): print("     gpu/slot:", {s: round(v, 3) for s, v in r["gpu_frac"].items()}, " ram/cap:", {s: round(v, 3) for s, v in (r.get("ram_frac") or {}).items()})
