"""CPU re-computation of the k-reciprocal Jaccard rerank matrix (k1=30, k2=6) of a saved E1 state's memory bank (float16 -> float32, L2-normalised).  The run's own matrix is not saved
(it is computed on a GPU); this is infra/fast_rerank.compute_jaccard_distance_fast with the two GPU steps replaced by CPU torch: the exact k1-nearest-neighbour search (self first) and
the per-row distance.  It is an APPROXIMATION of the in-run matrix (float16 bank, GPU-vs-CPU float noise in near-ties of the neighbour search); the check against the minlink values stored
in the history is done in e2_2b.py.  usage: rerank_cpu.py <arm> <seed> <epoch>  ->  <E2>/rerank/<arm>_s<seed>_ep<epoch>.npy (float32, N x N)"""
import sys, os, time
sys.path.insert(0, "/storage/dd25007/AAS-ideas"); sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(1)
from spcl.utils.faiss_rerank import k_reciprocal_neigh
import e2lib as L


def jaccard_cpu(f, k1=30, k2=6, BLOCK=512):
    N = f.size(0); t0 = time.time()
    init = np.zeros((N, k1), np.int64)
    for b0 in range(0, N, 1024):
        d = 2 - 2 * (f[b0:b0 + 1024] @ f.t())
        init[b0:b0 + 1024] = torch.topk(d, k1, dim=1, largest=False, sorted=True)[1].numpy()
    print(f"knn {time.time() - t0:.0f}s", flush=True)
    nn_k1 = [k_reciprocal_neigh(init, i, k1) for i in range(N)]
    nn_half = [k_reciprocal_neigh(init, i, int(np.around(k1 / 2))) for i in range(N)]
    V = np.zeros((N, N), np.float32)
    for i in range(N):
        kr = nn_k1[i]; ex = kr
        for c in kr:
            ck = nn_half[c]
            if len(np.intersect1d(ck, kr)) > 2 / 3 * len(ck): ex = np.append(ex, ck)
        ex = np.unique(ex)
        dist = 2 - 2 * torch.mm(f[i].unsqueeze(0).contiguous(), f[torch.as_tensor(ex)].t())
        V[i, ex] = F.softmax(-dist, dim=1).view(-1).numpy()
    print(f"V {time.time() - t0:.0f}s", flush=True)
    Vq = np.zeros_like(V)
    for b0 in range(0, N, BLOCK):
        b1 = min(b0 + BLOCK, N); Vq[b0:b1] = V[init[b0:b1, :k2]].mean(axis=1)
    V = Vq; del Vq
    inv = [np.where(V[:, i] != 0)[0] for i in range(N)]
    J = np.zeros((N, N), np.float32)
    for i in range(N):
        tmin = np.zeros((1, N), np.float32); nz = np.where(V[i, :] != 0)[0]; imgs = [inv[x] for x in nz]
        for j in range(len(nz)): tmin[0, imgs[j]] = tmin[0, imgs[j]] + np.minimum(V[i, nz[j]], V[imgs[j], nz[j]])
        J[i] = 1 - tmin / (2 - tmin)
    J[J < 0] = 0.0
    print(f"jaccard {time.time() - t0:.0f}s", flush=True)
    return J


if __name__ == "__main__":
    arm, s, ep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = f"{L.E2D}/rerank/{arm}_s{s}_ep{ep}.npy"; os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out): sys.exit("exists")
    f = F.normalize(torch.from_numpy(L.load_bank(arm, s, ep)), dim=1)
    J = jaccard_cpu(f); np.save(out + ".tmp.npy", J); os.replace(out + ".tmp.npy", out); print("saved", out, J.shape, J.dtype, float(J.min()), float(J.max()))
