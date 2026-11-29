"""Phase UB: run ONE GPU job under the owner's rule.  Re-reads nvidia-smi immediately before the launch (free - peak >= 2 GiB, < 3 jobs on the card), claims the card in the claims file for the job's lifetime,
runs the command in its own process group (so a failed attempt's worker processes can be reaped by that group alone), samples the VRAM of the job's process tree every --dt seconds into <outdir>/vram.csv, and writes
<outdir>/exit_code.  Never kills anything except its OWN child's process group when asked to via SIGTERM on this launcher.
usage: gpu_once.py --card N --job NAME --peak MIB --out DIR [--dt 5] [--wait] -- cmd args ...     (--wait: block until the rule is satisfied, polling every 120 s; else exit 3 when it is not)"""
import os, sys, time, signal, subprocess, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_rule as G


def tree_pids(root):
    T = G.procs(); out = {root}; ch = True
    while ch:
        ch = False
        for p, (pp, st, cmd) in T.items():
            if pp in out and p not in out: out.add(p); ch = True
    return out


def vram_of(card, pids):
    s = 0
    for l in G.sh(["nvidia-smi", "--id=%d" % card, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        t = [x.strip() for x in l.split(",")]
        if len(t) == 2 and t[0].isdigit() and int(t[0]) in pids and t[1].isdigit(): s += int(t[1])
    return s


def main():
    argv = sys.argv[1:]; i = argv.index("--"); cmd = argv[i + 1:]
    ap = argparse.ArgumentParser(); ap.add_argument("--card", type=int, required=True); ap.add_argument("--job", required=True); ap.add_argument("--peak", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--dt", type=int, default=5); ap.add_argument("--wait", action="store_true"); a = ap.parse_args(argv[:i])
    os.makedirs(a.out, exist_ok=True)
    while True:
        ok, free, n = G.card_ok(a.card, a.peak)
        if ok: break
        if not a.wait: print(f"rule not satisfied on card {a.card}: free {free} MiB, peak {a.peak}, jobs {n}"); sys.exit(3)
        time.sleep(120)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.card))
    p = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=open(f"{a.out}/job.log", "ab"), stderr=subprocess.STDOUT)
    G.add_claim(p.pid, a.job, a.card)
    open(f"{a.out}/launch.txt", "a").write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} card={a.card} pid={p.pid} free_before={free}MiB peak_rule={a.peak} cmd={' '.join(cmd)}\n")
    def term(sig, fr):
        try: os.killpg(p.pid, signal.SIGTERM)       # only this launcher's own child group
        except ProcessLookupError: pass
    signal.signal(signal.SIGTERM, term)
    peak = 0
    with open(f"{a.out}/vram.csv", "a") as f:
        while p.poll() is None:
            v = vram_of(a.card, tree_pids(p.pid)); peak = max(peak, v); f.write(f"{int(time.time())},{v}\n"); f.flush(); time.sleep(a.dt)
    open(f"{a.out}/exit_code", "w").write(str(p.returncode)); open(f"{a.out}/vram_peak_mib", "w").write(str(peak))
    try: os.killpg(p.pid, signal.SIGKILL)         # reap any leftover worker of THIS job's group
    except ProcessLookupError: pass
    sys.exit(p.returncode)


main()
