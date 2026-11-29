"""mode `off`: the labels come back unchanged (the same object); the hook is a no-op."""


class OffHook:
    mode = "off"
    def __init__(self, **cfg): pass
    def __call__(self, epoch, features, labels, rerank_dist=None): return labels
    def state_dict(self): return {}
    def load_state_dict(self, d): pass
    def finish(self): pass
