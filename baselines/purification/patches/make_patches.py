"""PurificationReID (de659b8): the four patches of Phase UB for BOTH scripts (teacher: examples/Purification_train_usl_teacher.py, student: examples/Purification_train_usl.py).
  01_compat_data_eval   WR10k adapter; ImageNet weights from the torchvision cache (the repo loads ./pretrained/resnet50-19c8e357.pth relative to the cwd; same tensors, checked); no in-training evaluation /
                        best-on-test selection; the final model is saved
  02_sq224              `--train-input sq224`
  03_resume             default-off per-epoch resume (the student starts at epoch -1)
  04_hook               the AL hook after DBSCAN on the combined (global + up + down) Jaccard distance; teacher: mode of the run; student: `aas_frozen` (constraints of the teacher, no new questions) when the mode is aas / q30"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "partner_ub"))
from patchlib import Stager
S = Stager(os.path.join(HERE, "..", "upstream"), HERE, "/bhallukah/dd25007/phaseUB/tmp/work_purification")
T, ST = "examples/Purification_train_usl_teacher.py", "examples/Purification_train_usl.py"
EVAL = r"        if \(epoch \+ 1\) % args\.eval_step == 0 or \(epoch == args\.epochs - 1\):.*?format\(epoch, mAP, best_mAP, ' \*' if is_best else ''\)\)\s*\n"
FINAL = r"    print\('==> Test with the best model:'\)\n    checkpoint = load_checkpoint\(osp\.join\(args\.logs_dir, 'model_best\.pth\.tar'\)\)\n    model\.load_state_dict\(checkpoint\['state_dict'\]\)\n    evaluator\.evaluate\(test_loader, dataset\.query, dataset\.gallery, cmc_flag=True\)\n"
for F in (T, ST):
    S.edit(F, "from Purification.utils.serialization import load_checkpoint, save_checkpoint, copy_state_dict\n", "from Purification.utils.serialization import load_checkpoint, save_checkpoint, copy_state_dict\nimport ub_common as UB  # Phase UB\n")
    S.edit(F, "    root = osp.join(data_dir, name)\n    dataset = datasets.create(name, root)\n    return dataset\n", "    # Phase UB: WildlifeReID-10k through our repo's own split code (pool = train, camera id 0 for every image)\n    return UB.wr10k()\n")
    S.edit(F, "    test_loader = get_test_loader(dataset, args.height, args.width, args.batch_size, args.workers)\n", "    # Phase UB: no in-training evaluation (tools/partner_ub/eval_external.py evaluates the final checkpoint)\n")
    S.edit(F, "    # Evaluator\n    evaluator = Evaluator(model)\n\n", "")
    S.edit_re(F, EVAL, "")
    S.edit_re(F, FINAL, "    # Phase UB: the final-epoch model is the result (no best-on-test selection)\n    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n")
S.edit(T, "    parser.add_argument('--lambda2', type=float, default=0.0)\n", "    parser.add_argument('--lambda2', type=float, default=0.0)\n    UB.add_args(parser)\n")
S.edit(ST, "    parser.add_argument('--mu', type=float, default=0.0)\n", "    parser.add_argument('--mu', type=float, default=0.0)\n    UB.add_args(parser)\n")
S.edit("Purification/models/resnet.py", "        resnet.load_state_dict(torch.load('./pretrained/resnet50-19c8e357.pth'))\n",
       "        # Phase UB: the same ImageNet tensors from the torchvision cache (the repo's ./pretrained/ path depends on the cwd)\n        import os as _os\n        resnet.load_state_dict(torch.load(_os.path.join(_os.environ.get('TORCH_HOME', _os.path.expanduser('~/.cache/torch')), 'hub/checkpoints/resnet50-0676ba61.pth')))\n")
S.commit("compat_data_eval")

for F in (T, ST):
    S.edit(F, "start_epoch = best_mAP = 0\n", "start_epoch = best_mAP = 0\n_RESIZE_KW = {'interpolation': 3}  # Phase UB: --train-input sq224 empties it (torchvision's default interpolation)\n")
    S.edit(F, "T.Resize((height, width), interpolation=3)", "T.Resize((height, width), **_RESIZE_KW)", n=2)
    S.edit(F, "    args = parser.parse_args()\n\n    if args.seed is not None:", "    args = parser.parse_args()\n    if args.train_input == 'sq224':  # Phase UB\n        args.height, args.width = 224, 224\n        _RESIZE_KW.clear()\n\n    if args.seed is not None:")
S.commit("sq224")

# teacher: epochs 0..E-1
S.edit(T, "    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=0.1)\n", "    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=0.1)\n    hook = UB.make_hook(args, args.epochs, args.eps, args.k1, args.k2)  # Phase UB\n    start_epoch, _ = UB.load_resume(args, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n")
S.edit(T, "    for epoch in range(args.epochs):\n", "    for epoch in range(start_epoch, args.epochs):\n")
S.edit(T, "            if epoch == 0:\n                # DBSCAN cluster", "            if epoch == start_epoch:\n                # DBSCAN cluster")
S.edit(T, "        lr_scheduler.step()\n", "        lr_scheduler.step()\n        UB.save_resume(args, epoch, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n")
# student: epochs -1..E-1
S.edit(ST, "    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=0.1)\n", "    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=0.1)\n    hook = UB.make_hook(args, args.epochs, args.eps, args.k1, args.k2)  # Phase UB\n    _st, _ex = UB.load_resume(args, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n    start_epoch = -1 if _ex is None else _st  # Phase UB: the student's first epoch is -1 (clustering with the teacher)\n")
S.edit(ST, "    for epoch in range(-1, args.epochs):\n", "    for epoch in range(start_epoch, args.epochs):\n")
S.edit(ST, "            if epoch == -1:\n                # DBSCAN cluster", "            if epoch == start_epoch:\n                # DBSCAN cluster")
S.edit(ST, "        lr_scheduler.step()\n", "        lr_scheduler.step()\n        UB.save_resume(args, epoch, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n")
S.commit("resume")

for F in (T, ST):
    S.edit(F, "            pseudo_labels = cluster.fit_predict(rerank_dist)\n", "            pseudo_labels = cluster.fit_predict(rerank_dist)\n            pseudo_labels = UB.apply_hook(hook, args, epoch, features, pseudo_labels, rerank_dist)  # Phase UB: the AL hook (off = unchanged labels); features = the global feature, rerank_dist = the combined distance\n")
    S.edit(F, "    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n", "    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n    UB.finish_hook(hook, args)  # Phase UB: the hook closes its record and writes its final constraints\n")
S.commit("hook")
print("patches written:", sorted(f for f in os.listdir(HERE) if f.endswith(".patch")))
