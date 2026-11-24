"""Runtime guard of the DINOv2-free arm (Phase MS0 prereg, "Runtime guard"):
  - opening any path that contains "dino" (case-insensitive), or phaseD3/dino_pool.npy, raises DinoAccessError (builtins.open, io.open, os.open, pathlib via io.open);
  - constructing a DINOv2 model through torch.hub / timm / transformers with a name containing "dinov2" raises;
  - every attempt is counted before it raises; `round_end(epoch)` logs `[nod-guard] DINO_ACCESS=<n>` (n = blocked attempts + loaded modules whose name contains dinov2).
Installed in the training process only when --merge-no-dino is given (ours/hooks.py).  Forkserver DataLoader workers do not inherit the patches (they never open such paths)."""
import builtins
import io
import os
import sys

_S = {"installed": False, "blocked": [], "orig": {}}


class DinoAccessError(RuntimeError):
    pass


def is_dino(x):
    try:
        s = os.fspath(x) if not isinstance(x, int) else ""
    except TypeError:
        return False
    if isinstance(s, bytes):
        s = s.decode(errors="replace")
    s = s.lower()
    return "dino" in s or "phased3/dino_pool.npy" in s


def _block(what):
    _S["blocked"].append(str(what)[:300])
    raise DinoAccessError(f"DINOv2 access blocked in a --merge-no-dino run: {what}")


def install():
    if _S["installed"]:
        return
    o_open, o_osopen = builtins.open, os.open

    def g_open(file, *a, **kw):
        if is_dino(file):
            _block(f"open({file!r})")
        return o_open(file, *a, **kw)

    def g_osopen(path, *a, **kw):
        if is_dino(path):
            _block(f"os.open({path!r})")
        return o_osopen(path, *a, **kw)
    _S["orig"] = dict(open=o_open, io_open=io.open, os_open=o_osopen)
    builtins.open = g_open; io.open = g_open; os.open = g_osopen
    try:
        import torch
        o_hub = torch.hub.load

        def g_hub(repo_or_dir, model, *a, **kw):
            if is_dino(repo_or_dir) or "dinov2" in str(model).lower() or "dino" in str(model).lower():
                _block(f"torch.hub.load({repo_or_dir!r}, {model!r})")
            return o_hub(repo_or_dir, model, *a, **kw)
        torch.hub.load = g_hub
        _S["orig"]["hub"] = o_hub
    except Exception:  # noqa: BLE001
        pass
    for modname, attr in (("timm", "create_model"),):
        try:
            m = __import__(modname)
            o = getattr(m, attr)

            def g(name, *a, _o=o, **kw):
                if "dino" in str(name).lower():
                    _block(f"{modname}.{attr}({name!r})")
                return _o(name, *a, **kw)
            setattr(m, attr, g)
        except Exception:  # noqa: BLE001
            pass
    try:                                                     # transformers is imported lazily by some libraries: patch from_pretrained when it is already loaded
        if "transformers" in sys.modules:
            from transformers import modeling_utils as mu
            o = mu.PreTrainedModel.from_pretrained.__func__

            def gfp(cls, name, *a, **kw):
                if is_dino(name) or "dino" in str(name).lower():
                    _block(f"transformers from_pretrained({name!r})")
                return o(cls, name, *a, **kw)
            mu.PreTrainedModel.from_pretrained = classmethod(gfp)
    except Exception:  # noqa: BLE001
        pass
    _S["installed"] = True


def uninstall():
    if not _S["installed"]:
        return
    builtins.open = _S["orig"]["open"]; io.open = _S["orig"]["io_open"]; os.open = _S["orig"]["os_open"]
    if "hub" in _S["orig"]:
        import torch
        torch.hub.load = _S["orig"]["hub"]
    _S["installed"] = False


def access_count():
    loaded = [m for m in list(sys.modules) if "dinov2" in m.lower()]
    return len(_S["blocked"]) + len(loaded)


def round_end(epoch):
    n = access_count()
    print(f"[nod-guard] DINO_ACCESS={n} epoch={int(epoch)} blocked={_S['blocked']}", flush=True)
    return n
