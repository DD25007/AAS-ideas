"""The only entry points train_al.py calls into `ours` (default-off flags; with every flag absent nothing in this package runs).
   enable(args)               once, before infra.merge_dump.enable: --merge-no-dino -> runtime guard; --msi-dump-rounds -> dump redirection
   setting_guard(args, ds)    once the training set exists: L0 only, exactly the 20,565 pool images / 1,488 identities (with --merge-no-dino)
   nod_cycle_step(...)        the DINOv2-free replacement of infra.merge_fuse.cycle_step
"""


def enable(args):
    if getattr(args, "merge_no_dino", False):
        from ours.nod import cycle, guard
        cycle.check_args(args)
        guard.install()
    if getattr(args, "msi_dump_rounds", None):
        from ours.dump import hook
        hook.install(args)


def setting_guard(args, dataset):
    if getattr(args, "merge_no_dino", False):
        from ours.nod import setting
        setting.check(args, dataset)


def nod_cycle_step(*a, **kw):
    from ours.nod import cycle
    return cycle.cycle_step(*a, **kw)
