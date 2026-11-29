"""G-layout (Phase UB): for each base, (1) upstream/ is byte-identical to its pinned commit (git status/diff against the clone's git dir kept outside the tree),
(2) sha256 manifest of the upstream tree (sorted 'sha256  relpath' lines, __pycache__ / *.pyc excluded) is written to baselines/<name>/upstream.manifest.sha256 and its own sha256 printed,
(3) apply_patches.sh (if present) applies cleanly on a fresh copy of upstream/ (--apply).
usage: layout_check.py [--write] [--apply]   exit 1 on any failure"""
import hashlib, os, subprocess, sys, shutil, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GD = "/bhallukah/dd25007/phaseUB/upstream_gitdirs"
NAMES = ["clustercontrast", "ice", "pplr", "purification", "rtmem", "threec"]


def manifest(d):
    out = []
    for r, ds, fs in os.walk(d):
        ds[:] = sorted(x for x in ds if x != "__pycache__")
        for f in sorted(fs):
            if f.endswith(".pyc"): continue
            p = os.path.join(r, f)
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            out.append(f"{h}  {os.path.relpath(p, d)}")
    return "\n".join(sorted(out, key=lambda s: s.split("  ", 1)[1])) + "\n"


def main():
    write, apply_ = "--write" in sys.argv, "--apply" in sys.argv; ok = True
    for n in NAMES:
        d = f"{ROOT}/baselines/{n}/upstream"; g = f"{GD}/{n}.git"
        st = subprocess.run(["git", f"--git-dir={g}", f"--work-tree={d}", "status", "--short", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
        df = subprocess.run(["git", f"--git-dir={g}", f"--work-tree={d}", "diff", "--stat"], capture_output=True, text=True).stdout.strip()
        head = subprocess.run(["git", f"--git-dir={g}", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        pinned = [l.split(": ", 1)[1].strip() for l in open(f"{ROOT}/baselines/{n}/UPSTREAM.txt") if l.startswith("commit: ")][0]
        m = manifest(d); mh = hashlib.sha256(m.encode()).hexdigest(); mf = f"{ROOT}/baselines/{n}/upstream.manifest.sha256"
        if write: open(mf, "w").write(m)
        same = os.path.exists(mf) and open(mf).read() == m
        res = dict(base=n, git_status_empty=(st == ""), git_diff_empty=(df == ""), head_is_pinned=(head == pinned), manifest_matches_file=same, manifest_sha256=mh, n_files=m.count("\n"))
        if apply_ and os.path.exists(f"{ROOT}/baselines/{n}/apply_patches.sh"):
            t = tempfile.mkdtemp(prefix=f"ub_{n}_", dir="/bhallukah/dd25007/phaseUB/tmp"); shutil.copytree(d, f"{t}/upstream", symlinks=True)
            r = subprocess.run(["bash", f"{ROOT}/baselines/{n}/apply_patches.sh", f"{t}/upstream"], capture_output=True, text=True)
            res["apply_patches_exit"] = r.returncode; res["apply_patches_tail"] = (r.stdout + r.stderr)[-300:]; ok &= r.returncode == 0; shutil.rmtree(t, ignore_errors=True)
        ok &= res["git_status_empty"] and res["git_diff_empty"] and res["head_is_pinned"] and res["manifest_matches_file"]
        print(res)
    print("G-layout:", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


main()
