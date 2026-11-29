"""Phase UB: reproducible patches.  Each baselines/<name>/patches/make_patches.py states its edits as exact string replacements (each must match exactly `n` times) applied in stages to a COPY of
upstream/; stage i's patch = unified diff of the tree before / after the stage (a/ b/ prefixes, `patch -p1`).  `python make_patches.py` rewrites patches/NN_*.patch; apply_patches.sh applies them in order."""
import os, shutil, difflib, subprocess, sys, tempfile


class Stager:
    def __init__(self, upstream, patches_dir, work):
        self.up, self.pd = upstream, patches_dir; self.work = work
        if os.path.exists(work): shutil.rmtree(work)
        shutil.copytree(upstream, work, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pth", "*.pth.tar", "figs")); self.n = 0
        self.prev = tempfile.mkdtemp(prefix="stage_prev_", dir=os.path.dirname(work)); shutil.rmtree(self.prev); self._snap()
        os.makedirs(patches_dir, exist_ok=True)
        for f in os.listdir(patches_dir):
            if f.endswith(".patch"): os.remove(os.path.join(patches_dir, f))

    def _snap(self):
        if os.path.exists(self.prev): shutil.rmtree(self.prev)
        shutil.copytree(self.work, self.prev, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pth", "*.pth.tar"))

    def edit(self, rel, old, new, n=1):
        p = os.path.join(self.work, rel); t = open(p).read(); c = t.count(old)
        assert c == n, f"{rel}: expected {n} match(es), found {c} for:\n{old[:200]}"
        open(p, "w").write(t.replace(old, new))

    def edit_re(self, rel, pattern, new, n=1):
        """regex edit (DOTALL), for blocks whose whitespace is irregular; must match exactly n times"""
        import re
        p = os.path.join(self.work, rel); t = open(p).read(); c = len(re.findall(pattern, t, flags=re.S))
        assert c == n, f"{rel}: expected {n} regex match(es), found {c} for: {pattern[:200]}"
        open(p, "w").write(re.sub(pattern, lambda m: new, t, flags=re.S))

    def write(self, rel, text):
        p = os.path.join(self.work, rel); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(text)

    def commit(self, name):
        """close the stage: write patches/NN_name.patch = diff(prev, work)"""
        self.n += 1; out = []
        for r, ds, fs in os.walk(self.work):
            ds[:] = [d for d in ds if d != "__pycache__"]
            for f in fs:
                if f.endswith((".pyc", ".pth", ".pt")) or f.endswith(".pth.tar"): continue
                a = os.path.join(self.prev, os.path.relpath(os.path.join(r, f), self.work)); b = os.path.join(r, f); rel = os.path.relpath(b, self.work)
                at = open(a, errors="surrogateescape").read().splitlines(True) if os.path.exists(a) else []
                bt = open(b, errors="surrogateescape").read().splitlines(True)
                if at == bt: continue
                out += list(difflib.unified_diff(at, bt, fromfile=f"a/{rel}" if at else "/dev/null", tofile=f"b/{rel}"))
        txt = "".join(l if l.endswith("\n") else l + "\n" for l in out)
        assert txt, f"stage {name} changed nothing"
        open(os.path.join(self.pd, f"{self.n:02d}_{name}.patch"), "w").write(txt); self._snap(); return txt.count("\n+") , txt.count("\n-")
