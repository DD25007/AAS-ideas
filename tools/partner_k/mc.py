"""Minimum-cost multicut solver for Phase K (numpy / python, no external solver): GAEC (greedy additive edge contraction) followed by a refinement loop of
  (a) greedy single-node moves (to an adjacent cluster or to a new singleton),
  (b) multi-way Kernighan-Lin passes (every node moves at most once per pass, best (node, destination) first, negative intermediate gains allowed, best prefix kept), and
  (c) cluster joins with positive inter-cluster weight, repeated until no step improves.
Convention (nifty's): an edge weight w_e > 0 is attractive; the energy of a partition is the total weight of the edges it CUTS, E = sum_{e cut} w_e, to be minimised
(= maximise the weight kept inside clusters).  A hard 'cannot-link' is a large negative weight (-1e6).  Only nodes joined by a path of kept edges can share a cluster
in GAEC; the refinement moves a node only into a cluster it has an edge to (or an empty cluster), so clusters stay connected in the edge graph."""
import heapq
import itertools
import time
import numpy as np


def merge_parallel(eu, ev, ew):
    a = np.minimum(eu, ev).astype(np.int64); b = np.maximum(eu, ev).astype(np.int64)
    keep = a != b
    a, b, w = a[keep], b[keep], np.asarray(ew, dtype=np.float64)[keep]
    key = a * (int(max(a.max(initial=0), b.max(initial=0))) + 1) + b
    order = np.argsort(key, kind="stable"); key = key[order]
    first = np.r_[True, key[1:] != key[:-1]]
    idx = np.cumsum(first) - 1
    W = np.zeros(int(idx[-1]) + 1 if len(idx) else 0); np.add.at(W, idx, w[order])
    return a[order][first], b[order][first], W


def energy(eu, ev, ew, lab):
    lab = np.asarray(lab); eu = np.asarray(eu); ev = np.asarray(ev)
    return float(np.asarray(ew, dtype=np.float64)[lab[eu] != lab[ev]].sum())


def adjacency(n, eu, ev, ew):
    adj = [dict() for _ in range(n)]
    for u, v, w in zip(eu.tolist(), ev.tolist(), ew.tolist()):
        adj[u][v] = adj[u].get(v, 0.0) + w; adj[v][u] = adj[v].get(u, 0.0) + w
    return adj


def gaec(n, adj):
    """contract the edge of largest positive weight until none is positive; -> labels (root ids relabelled 0..)"""
    adj = [dict(a) for a in adj]
    parent = list(range(n)); ver = [0] * n
    heap = [(-w, u, v, 0, 0) for u in range(n) for v, w in adj[u].items() if u < v and w > 0]
    heapq.heapify(heap)
    while heap:
        nw, u, v, vu, vv = heapq.heappop(heap)
        if parent[u] != u or parent[v] != v or vu != ver[u] or vv != ver[v]:
            continue
        if len(adj[u]) < len(adj[v]):
            u, v = v, u
        # contract v into u
        for z, w in adj[v].items():
            if z == u:
                continue
            adj[z].pop(v, None)
            nwt = adj[u].get(z, 0.0) + w
            adj[u][z] = nwt; adj[z][u] = nwt
        adj[u].pop(v, None); adj[v] = {}
        parent[v] = u; ver[u] += 1
        for z, w in adj[u].items():
            ver[z] += 0
            if w > 0:
                a, b = (u, z) if u < z else (z, u)
                heapq.heappush(heap, (-w, a, b, ver[a], ver[b]))
    lab = np.arange(n)
    for x in range(n):
        r = x
        while parent[r] != r:
            r = parent[r]
        lab[x] = r
    return np.unique(lab, return_inverse=True)[1]


def _cluster_weights(adj, lab, u):
    """weight from node u to every cluster it touches"""
    d = {}
    for v, w in adj[u].items():
        c = lab[v]; d[c] = d.get(c, 0.0) + w
    return d


def greedy_moves(adj, lab, max_sweeps=50):
    """sweeps of single-node moves with positive gain; -> (lab, number of moves)"""
    n = len(lab); lab = lab.copy(); nxt = int(lab.max()) + 1 if n else 0; moved = 0
    for _ in range(max_sweeps):
        any_move = False
        for u in range(n):
            d = _cluster_weights(adj, lab, u); cur = lab[u]; wc = d.get(cur, 0.0)
            best, bg = None, 1e-9
            for c, w in d.items():
                if c != cur and w - wc > bg:
                    best, bg = c, w - wc
            if wc < -1e-9 and -wc > bg:                       # leave to a new singleton (gain -wc)
                best, bg = nxt, -wc
            if best is not None:
                if best == nxt:
                    nxt += 1
                lab[u] = best; moved += 1; any_move = True
        if not any_move:
            break
    return lab, moved


def kl_global(adj, lab, max_passes=30):
    """multi-way Kernighan-Lin: in a pass every node is moved at most once (locked afterwards), each step takes the best (node, destination) over all adjacent clusters and a new
    singleton, negative gains allowed; the best prefix of the sequence is kept.  Repeated until a pass gains nothing.  -> (lab, total gain)"""
    n = len(lab); lab = lab.copy(); total = 0.0
    for _ in range(max_passes):
        nxt = int(lab.max()) + 1 if n else 0
        cur = lab.copy(); wcl = [dict() for _ in range(n)]
        for u in range(n):
            for v, w in adj[u].items():
                wcl[u][cur[v]] = wcl[u].get(cur[v], 0.0) + w
        stamp = [0] * n; heap = []

        def push(u):
            own = wcl[u].get(cur[u], 0.0); best_c, best_g = None, -np.inf
            for c, w in wcl[u].items():
                if c != cur[u] and w - own > best_g:
                    best_c, best_g = c, w - own
            if -own > best_g:     # leave to a new singleton
                best_c, best_g = -1, -own
            if best_c is not None:
                heapq.heappush(heap, (-best_g, u, best_c, stamp[u]))
        for u in range(n):
            push(u)
        locked = [False] * n; seq = []; cum = 0.0; best_cum, best_len = 0.0, 0
        while heap:
            ng, u, c, st = heapq.heappop(heap)
            if locked[u] or st != stamp[u]:
                continue
            if c == -1:
                c = nxt; nxt += 1
            a = cur[u]; g = -ng
            cum += g; seq.append((u, c)); locked[u] = True; cur[u] = c
            for v, w in adj[u].items():
                d = wcl[v]; d[a] = d.get(a, 0.0) - w; d[c] = d.get(c, 0.0) + w
                if not locked[v]:
                    stamp[v] += 1; push(v)
            if cum > best_cum + 1e-9:
                best_cum, best_len = cum, len(seq)
        if best_len == 0:
            break
        for u, c in seq[:best_len]:
            lab[u] = c
        lab = np.unique(lab, return_inverse=True)[1]; total += best_cum
    return lab, total


def join_clusters(n, adj, lab):
    """GAEC on the cluster graph: join clusters whose summed inter-cluster weight is positive"""
    k = int(lab.max()) + 1; cadj = [dict() for _ in range(k)]
    for u in range(n):
        for v, w in adj[u].items():
            if u < v and lab[u] != lab[v]:
                a, b = lab[u], lab[v]; cadj[a][b] = cadj[a].get(b, 0.0) + w; cadj[b][a] = cadj[b].get(a, 0.0) + w
    cl = gaec(k, cadj)
    return cl[lab]


def _refine(n, adj, eu, ev, ew, lab, verbose=False):
    e = energy(eu, ev, ew, lab); t0 = time.time()
    for it in range(20):
        e0 = e
        lab, _ = greedy_moves(adj, lab)
        lab, _ = kl_global(adj, lab)
        lab = np.unique(join_clusters(n, adj, lab), return_inverse=True)[1]
        e = energy(eu, ev, ew, lab)
        if verbose: print(f"  refine {it}: energy {e:.3f}, {lab.max() + 1} clusters ({time.time() - t0:.0f}s)", flush=True)
        if e > e0 - 1e-9:
            break
    return lab, e


def solve(n, eu, ev, ew, refine=True, singleton_start=False, verbose=False):
    """-> labels, energy.  eu, ev, ew: edge arrays (parallel edges are summed).  GAEC, then the refinement loop; with singleton_start also the refinement from the all-singletons
    partition, and the better of the two is returned"""
    eu, ev, ew = merge_parallel(np.asarray(eu), np.asarray(ev), np.asarray(ew))
    adj = adjacency(n, eu, ev, ew)
    lab = gaec(n, adj); e = energy(eu, ev, ew, lab)
    if verbose: print(f"  GAEC energy {e:.3f}, {lab.max() + 1} clusters", flush=True)
    if refine:
        lab, e = _refine(n, adj, eu, ev, ew, lab, verbose)
        if singleton_start:
            l2, e2 = _refine(n, adj, eu, ev, ew, np.arange(n), verbose)
            if e2 < e - 1e-12:
                lab, e = l2, e2
    return lab, e


# ------------------------------------------------------------------ brute force for the exactness test
def set_partitions(n):
    """restricted growth strings of length n"""
    def rec(i, a, m):
        if i == n:
            yield a[:]; return
        for c in range(m + 1):
            a.append(c); yield from rec(i + 1, a, max(m, c + 1) if c == m else m); a.pop()
    yield from rec(0, [], 0)


def brute_force(n, eu, ev, ew):
    eu, ev, ew = np.asarray(eu), np.asarray(ev), np.asarray(ew, dtype=np.float64)
    best, bl = np.inf, None
    for p in set_partitions(n):
        p = np.array(p); e = float(ew[p[eu] != p[ev]].sum())
        if e < best - 1e-12:
            best, bl = e, p
    return bl, best
