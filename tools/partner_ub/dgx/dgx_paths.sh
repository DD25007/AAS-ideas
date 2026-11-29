# DGX B200 path layout for Phase UB (source AFTER ~/dgx_setup/activate_env.sh). Read by run_job.py / wr10k_split.py / eval_external.py / 3C build on branch dgx-b200.
export UB_TREE=/home/dd25007/research/AAS-ideas-ub-run
export UB_REPO=/home/dd25007/research/AAS-ideas
export UB_ROOT=/home/dd25007/research/phaseUB_dgx                  # LIVE run root (owner, 29 Nov): no /bhallukah writes during training; airawat's /bhallukah/dd25007/phaseUB is read-only
export UB_XFER_ROOT=/bhallukah/dd25007/phaseUB_dgx                 # finished runs are moved here by transfer.py (same relative path), after eval + backup
export UB_BACKUP_ROOT=/home/dd25007/research/phaseUB_dgx_ckpt     # backup of finished runs
export UB_BACKUP_FS=/home/dd25007
export UB_PY=/home/dd25007/miniconda3/envs/hitl_b200/bin/python
export UB_DATA_ROOT=$UB_REPO/dataroot                              # dataroot/wildlife -> /home/dd25007/research/dataset
export UB_GALLERY_CACHE=$UB_REPO/.cache/gallery
export UB_POOL=/home/dd25007/dgx_setup/ub_dgx/data/pool_dgx.npz    # pool.npz re-prefixed to $UB_DATA_ROOT/wildlife
export UB_TORCH_HOME=/bhallukah/dd25007/phaseV/cache/torch         # read only
export UB_CYTHON_DIR=/bhallukah/dd25007/envs/cython_build          # read only (pip --target, Cython 3.0.11 cp310)
export UB_PHASEV_ENV=/home/dd25007/dgx_setup/ub_dgx/phaseV_env_dgx.sh
export HF_HOME=/home/dd25007/cache/huggingface
export UB_TMPDIR=${SLURM_JOB_ID:+/tmp/dd25007/$SLURM_JOB_ID}
export UB_TMPDIR=${UB_TMPDIR:-/tmp/dd25007/login}
