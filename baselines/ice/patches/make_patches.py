"""ICE (a206eb9): the four patches of Phase UB (see ../../clustercontrast/patches/make_patches.py for the pattern).
  01_compat_data_eval   WR10k adapter; no in-training evaluation / best-on-test selection; the final EMA model is saved (the model ICE clusters with and evaluates)
  02_sq224              `--train-input sq224` at the three Resize calls (train, weak view, cluster / test loader)
  03_resume             default-off per-epoch resume (student, EMA, optimiser, scheduler, RNG, hook state)
  04_hook               the AL hook after DBSCAN on the EMA features"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "partner_ub"))
from patchlib import Stager
S = Stager(os.path.join(HERE, "..", "upstream"), HERE, "/bhallukah/dd25007/phaseUB/tmp/work_ice")
F = "examples/unsupervised_train.py"

S.edit(F, "from ice.utils.lr_scheduler import WarmupMultiStepLR\n", "from ice.utils.lr_scheduler import WarmupMultiStepLR\nimport ub_common as UB  # Phase UB\n")
S.edit(F, "    root = osp.join(data_dir, name)\n    dataset = datasets.create(name, root)\n    return dataset\n", "    # Phase UB: WildlifeReID-10k through our repo's own split code (pool = train, camera id 0 for every image)\n    return UB.wr10k()\n")
S.edit(F, "    test_loader_target = get_test_loader(dataset_target, args.height, args.width, 256, args.workers)\n", "    # Phase UB: no in-training evaluation (tools/partner_ub/eval_external.py evaluates the final checkpoint)\n")
S.edit(F, "    # Evaluator\n    evaluator_1_ema = Evaluator(model_1_ema)\n\n", "")
S.edit(F, """        if (epoch+1)%args.eval_step==0:
            cmc, mAP_1 = evaluator_1_ema.evaluate(test_loader_target, dataset_target.query, dataset_target.gallery, cmc_flag=True)
            is_best = mAP_1 > best_mAP
            best_mAP = max(mAP_1, best_mAP)
            save_checkpoint({
                'state_dict': model_1_ema.state_dict(),
                'epoch': epoch + 1,
                'best_mAP': best_mAP,
            }, is_best, fpath=osp.join(args.logs_dir, args.dataset_target+'_unsupervised','checkpoint.pth.tar'))

    checkpoint = load_checkpoint(osp.join(args.logs_dir, args.dataset_target+'_unsupervised', 'model_best.pth.tar'))
    model_1_ema.load_state_dict(checkpoint['state_dict'])
    evaluator_1_ema.evaluate(test_loader_target, dataset_target.query, dataset_target.gallery, cmc_flag=True)
""", """    # Phase UB: the final-epoch EMA model is the result (no best-on-test selection)
    torch.save({'state_dict': model_1_ema.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))
""")
S.edit(F, "    parser.add_argument('--init', type=str,\n                        default='',\n                        metavar='PATH')\n", "    parser.add_argument('--init', type=str,\n                        default='',\n                        metavar='PATH')\n    UB.add_args(parser)\n")
S.edit("ice/utils/faiss_utils.py", "    return faiss.cast_integer_to_long_ptr(\n        x.storage().data_ptr() + x.storage_offset() * 8)\n", "    return faiss.cast_integer_to_idx_t_ptr(  # Phase UB: the faiss 1.14 name of cast_integer_to_long_ptr (what the other bases' copies of this file already use)\n        x.data_ptr())\n")
S.commit("compat_data_eval")

S.edit(F, "start_epoch = best_mAP = 0\n", "start_epoch = best_mAP = 0\n_RESIZE_KW = {'interpolation': 3}  # Phase UB: --train-input sq224 empties it (torchvision's default interpolation)\n")
S.edit(F, "T.Resize((height, width), interpolation=3)", "T.Resize((height, width), **_RESIZE_KW)", n=3)
S.edit(F, "    args = parser.parse_args()\n\n    if args.seed is not None:", "    args = parser.parse_args()\n    if args.train_input == 'sq224':  # Phase UB\n        args.height, args.width = 224, 224\n        _RESIZE_KW.clear()\n\n    if args.seed is not None:")
S.commit("sq224")

S.edit(F, "    for epoch in range(args.epochs):\n", "    hook = UB.make_hook(args, args.epochs, args.eps, 30, 6)  # Phase UB\n    start_epoch, _ = UB.load_resume(args, args.epochs, dict(model_1=model_1, model_1_ema=model_1_ema, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n\n    for epoch in range(start_epoch, args.epochs):\n")
S.edit(F, "        lr_scheduler.step()\n", "        lr_scheduler.step()\n        UB.save_resume(args, epoch, args.epochs, dict(model_1=model_1, model_1_ema=model_1_ema, optimizer=optimizer, lr_scheduler=lr_scheduler), hook)\n")
S.commit("resume")

S.edit(F, "        labels = cluster.fit_predict(rerank_dist)\n", "        labels = cluster.fit_predict(rerank_dist)\n        labels = UB.apply_hook(hook, args, epoch, cf, labels, rerank_dist)  # Phase UB: the AL hook (off = unchanged labels)\n")
S.edit(F, "    torch.save({'state_dict': model_1_ema.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n", "    torch.save({'state_dict': model_1_ema.state_dict(), 'epoch': args.epochs}, osp.join(args.logs_dir, 'checkpoint_final.pth.tar'))\n" + '    UB.finish_hook(hook, args)  # Phase UB: the hook closes its record\n')
S.commit("hook")
print("patches written:", sorted(f for f in os.listdir(HERE) if f.endswith(".patch")))
