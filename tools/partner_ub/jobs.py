"""Phase UB job registry: what a run of each base is (script, README recipe flags, epochs, eval loader) and the output layout.
Run directory: /bhallukah/dd25007/phaseUB/<part>/<base>/<recipe>/<mode>/s<seed>/   (cmd.txt, attempt logs, vram.csv, labels/, questions (logs_hook/merge_fuse), resume/, logs/ (final checkpoint), feats/)
Backup:        /storage/dd25007/phaseUB_ckpt/<part>/<base>/<recipe>/<mode>/s<seed>/   (no resume files)"""
import os
UB = os.environ.get("UB_ROOT", "/bhallukah/dd25007/phaseUB"); BK = os.environ.get("UB_BACKUP_ROOT", "/storage/dd25007/phaseUB_ckpt")      # the env overrides exist only for the CPU tests of the hand-off tools (tools/partner_ub/test_handoff.py)
RECIPES = ("256x128", "sq224"); MODES = ("off", "aas", "nodq30", "gt")

# README person-recipe flags of each base (single card), no input size; the recipe adds the size.  E = epochs, eps = the base's DBSCAN eps (handed to the AAS hook as the ConSam threshold).
BASES = {
    "clustercontrast": dict(script="examples/cluster_contrast_train_usl.py", flags="-b 256 -a resnet50 --iters 200 --momentum 0.1 --eps 0.6 --num-instances 16 -j 6", epochs=50, eps=0.6, k1=30, k2=6,
                            ckpt="checkpoint_final.pth.tar", stages=("main",)),
    "ice": dict(script="examples/unsupervised_train.py", flags="-b 32 -a resnet50 --iters 400 -j 6", epochs=40, eps=0.55, k1=30, k2=6, ckpt="checkpoint_final.pth.tar", stages=("main",)),
    "pplr": dict(script="examples/train_pplr.py", flags="-b 64 --iters 400 -n 4 -j 6", epochs=50, eps=0.5, k1=30, k2=6, ckpt="checkpoint_final.pth.tar", stages=("main",)),
    "purification": dict(script="examples/Purification_train_usl_teacher.py", script_student="examples/Purification_train_usl.py",
                         flags="-b 256 -a resnet50 --iters 200 --momentum 0.1 --eps 0.6 --num-instances 16 --lambda1 0.15 --lambda2 0.2 -j 6", flags_student="--mu 1.0",
                         epochs=50, eps=0.6, k1=30, k2=6, ckpt="checkpoint_final.pth.tar", stages=("teacher", "student")),
    "rtmem": dict(script="examples/RTMem_train_usl.py", flags="-b 256 -a resnet50 --iters 200 --eps 0.5 --num-instances 16 -j 6", epochs=50, eps=0.5, k1=30, k2=6, ckpt="checkpoint_final.pth.tar", stages=("main",)),
    "threec": dict(script="CCC/main.py", flags="--iters 200 --num-epochs 60 --warmup-iters 10 --warmup-with-dbscan --dbscan-eps 0.6 --arch resnet50 --resnet-pretrained V1 --pooling-type gem "
                          "--hdc-outlier --hdc-centroids --hdc-init k-means++2 --cm-mode hd_camera --loss-with-camera --num-workers 6", epochs=60, eps=0.6, k1=30, k2=6, epochs_flag="--num-epochs",
                   ckpt="checkpoint_final.pth.tar", stages=("main",)),
}


def run_dir(part, base, recipe, mode, seed): return f"{UB}/{part}/{base}/{recipe}/{mode}/s{seed}"
def backup_dir(part, base, recipe, mode, seed): return f"{BK}/{part}/{base}/{recipe}/{mode}/s{seed}"
