"""al_hook: the argparse defaults of OUR train_al.py, without a copy.
train_al.py builds its parser inside `if __name__ == "__main__":`; this module executes exactly that block (minus the final `main()` call) from the file on disk and returns the parser, so every
default (consam_sim_thresh, consam_k, merge flags, eps, ...) is the repo's own and moves with the repo.  Used by the hook to build the `args` namespace the sampler / merge modules expect."""
import os, sys, textwrap, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def repo_parser():
    src = open(os.path.join(ROOT, "train_al.py")).read().split('if __name__ == "__main__":\n', 1)[1]
    lines = src.rstrip().split("\n")
    assert lines[-1].strip() == "main()", "train_al.py no longer ends with main()"
    body = textwrap.dedent("\n".join(lines[:-1]))
    if ROOT not in sys.path: sys.path.insert(0, ROOT)
    import os.path as osp
    from spcl import datasets, models
    from infra import merge_oracle as _merge
    from infra import merge_fuse as _mfuse
    from infra import resume as _resume
    ns = dict(argparse=argparse, osp=osp, os=os, datasets=datasets, models=models, _merge=_merge, _mfuse=_mfuse, _resume=_resume, __name__="train_al_args", __file__=os.path.join(ROOT, "train_al.py"))
    exec(compile(body, "train_al.py(parser block)", "exec"), ns)
    return ns["parser"]


def repo_args(argv=()):
    return repo_parser().parse_args(list(argv))
