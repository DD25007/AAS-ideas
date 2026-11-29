# DGX copy of /bhallukah/dd25007/phaseV/env.sh (original untouched). Same variables; PY = hitl_b200; every writable cache moved off /bhallukah/dd25007/phaseV (read-only for the DGX).
export PV=/bhallukah/dd25007/phaseV
export TMPDIR=${TMPDIR:-/tmp/dd25007/build}
export TORCH_HOME=$PV/cache/torch                      # read only (resnet50-0676ba61.pth)
export HF_HOME=/home/dd25007/cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=/home/dd25007/cache/xdg
export MPLCONFIGDIR=/home/dd25007/cache/mpl
export TRITON_CACHE_DIR=/home/dd25007/cache/triton
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export BECA_LOCK_DIR=
export PY=/home/dd25007/miniconda3/envs/hitl_b200/bin/python
mkdir -p $TMPDIR $XDG_CACHE_HOME $MPLCONFIGDIR $TRITON_CACHE_DIR
