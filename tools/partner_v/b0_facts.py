"""B0 facts: resume_epoch10.pth of M_FU seeds 0-3 (path, size, sha256, mtime), E1 wall time from the resume-epoch-10 write to the end of the run, and the E1 run's epoch-10 merge record.  -> /bhallukah/dd25007/phaseV/b0.json"""
import os, json, hashlib, datetime
E1 = "/bhallukah/dd25007/phaseE1/runs/M_FU"; out = {}
for s in range(4):
    d = f"{E1}/s{s}/logs"; p = f"{d}/resume_epoch10.pth"; h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    t10 = os.path.getmtime(p); t50 = os.path.getmtime(f"{d}/checkpoint_50.pth.tar"); tend = os.path.getmtime(f"{d}/log.txt"); t20 = os.path.getmtime(f"{d}/resume_epoch20.pth")
    out[str(s)] = dict(path=p, size=os.path.getsize(p), sha256=h.hexdigest(), mtime=datetime.datetime.fromtimestamp(t10).isoformat(), hist_epoch10_exists=os.path.exists(f"{d}/merge_fuse/hist_epoch10.npz"),
                       questions_epoch10_exists=os.path.exists(f"{d}/merge_fuse/questions_epoch10.jsonl"), hours_resume10_to_checkpoint50=(t50 - t10) / 3600, hours_resume10_to_end_of_log=(tend - t10) / 3600, hours_resume10_to_resume20=(t20 - t10) / 3600)
json.dump(out, open("/bhallukah/dd25007/phaseV/b0.json", "w"), indent=1); print(json.dumps(out, indent=1))
