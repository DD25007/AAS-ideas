"""extract ml/cl/labels_post from the 32 resume files (CPU); usage: extract_resume.py <arm> <seed>"""
import sys; sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
arm, s = sys.argv[1], int(sys.argv[2])
for ep in L.EPOCHS:
    ml, cl, lp = L.resume_cache(arm, s, ep); print(arm, s, ep, ml.shape, cl.shape, lp.shape, flush=True)
