"""RTMem (c0220e1): the four patches of Phase UB (pattern of ../../clustercontrast/patches/make_patches.py).
  01_compat_data_eval   WR10k adapter; no in-training evaluation / best-on-test selection (the script evaluates every epoch by default); the final model is saved
  02_sq224              `--train-input sq224`
  03_resume             default-off per-epoch resume; extra state = the instance memory's features (initialised once from the ImageNet model, never updated by the released training step)
  04_hook               the AL hook after DBSCAN"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "partner_ub"))
from patchlib import Stager
S = Stager(os.path.join(HERE, "..", "upstream"), HERE, "/bhallukah/dd25007/phaseUB/tmp/work_rtmem")
F = "examples/RTMem_train_usl.py"

S.edit(F, "from RTMem.utils.serialization import load_checkpoint, save_checkpoint, copy_state_dict\n", "from RTMem.utils.serialization import load_checkpoint, save_checkpoint, copy_state_dict\nimport ub_common as UB  # Phase UB\n")
S.edit(F, "    root = osp.join(data_dir, name)\n    dataset = datasets.create(name, root)\n    return dataset\n", "    # Phase UB: WildlifeReID-10k through our repo's own split code (pool = train, camera id 0 for every image)\n    return UB.wr10k()\n")
S.edit(F, "    test_loader = get_test_loader(dataset, args.height, args.width, args.batch_size, args.workers)\n", "    # Phase UB: no in-training evaluation (tools/partner_ub/eval_external.py evaluates the final checkpoint)\n")
S.edit(F, "    # Evaluator\n    evaluator = Evaluator(model)\n\n", "")
S.edit_re(F, r"        if \(epoch \+ 1\) % args\.eval_step == 0 or \(epoch == args\.epochs - 1\):.*?format\(epoch, mAP, best_mAP, ' \*' if is_best else ''\)\)\s*\n\n", "")
S.edit_re(F, r"    print\('==> Test with the best model:'\)\n    checkpoint = load_checkpoint\(osp\.join\(args\.logs_dir, 'model_best\.pth\.tar'\)\)\n    model\.load_state_dict\(checkpoint\['state_dict'\]\)\n    for i in range\(1\):\n        evaluator\.evaluate\(test_loader, dataset\.query, dataset\.gallery, cmc_flag=True\)\n",
          "    # Phase UB: the final-epoch model is the result (no best-on-test selection)\n    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n")
S.edit(F, "    parser.add_argument('--enable_tb', action='store_true', help='enable tensorboard logging')\n", "    parser.add_argument('--enable_tb', action='store_true', help='enable tensorboard logging')\n    UB.add_args(parser)\n")
S.commit("compat_data_eval")

S.edit(F, "start_epoch = best_mAP = 0\n", "start_epoch = best_mAP = 0\n_RESIZE_KW = {'interpolation': 3}  # Phase UB: --train-input sq224 empties it (torchvision's default interpolation)\n")
S.edit(F, "T.Resize((height, width), interpolation=3)", "T.Resize((height, width), **_RESIZE_KW)", n=2)
S.edit(F, "    args = parser.parse_args()\n\n    if args.seed is not None:", "    args = parser.parse_args()\n    if args.train_input == 'sq224':  # Phase UB\n        args.height, args.width = 224, 224\n        _RESIZE_KW.clear()\n\n    if args.seed is not None:")
S.commit("sq224")

S.edit(F, "    for epoch in range(args.epochs):\n", "    hook = UB.make_hook(args, args.epochs, args.eps, args.k1, args.k2)  # Phase UB\n    start_epoch, _ex = UB.load_resume(args, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n    if _ex: memory_instance.features = _ex['instance_features'].cuda()\n    for epoch in range(start_epoch, args.epochs):\n")
S.edit(F, "            if epoch == 0:\n                # DBSCAN cluster", "            if epoch == start_epoch:\n                # DBSCAN cluster")
S.edit(F, "        lr_scheduler.step()\n", "        lr_scheduler.step()\n        UB.save_resume(args, epoch, args.epochs, dict(model=model, optimizer=optimizer, lr_scheduler=lr_scheduler), hook, extra=dict(instance_features=memory_instance.features.detach().cpu()))\n")
S.commit("resume")

S.edit(F, "            pseudo_labels = cluster.fit_predict(rerank_dist)\n", "            pseudo_labels = cluster.fit_predict(rerank_dist)\n            pseudo_labels = UB.apply_hook(hook, args, epoch, features, pseudo_labels, rerank_dist)  # Phase UB: the AL hook (off = unchanged labels)\n")
S.edit(F, "    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n", "    torch.save({'state_dict': model.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n    UB.finish_hook(hook, args)  # Phase UB: the hook closes its record\n")
S.commit("hook")
print("patches written:", sorted(f for f in os.listdir(HERE) if f.endswith(".patch")))
