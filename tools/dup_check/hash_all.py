import json, hashlib, sys
from concurrent.futures import ThreadPoolExecutor
S = json.load(open("/bhallukah/dd25007/dupcheck/splits.json"))
paths = sorted({p for k in S for p, _ in S[k]})
def h(p):
    m = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): m.update(b)
    return p, m.hexdigest()
with ThreadPoolExecutor(32) as ex: res = dict(ex.map(h, paths))
json.dump(res, open("/bhallukah/dd25007/dupcheck/sha256.json", "w"))
print("hashed", len(res), "unique paths;", len(set(res.values())), "unique hashes")
