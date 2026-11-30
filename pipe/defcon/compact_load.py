"""torch.load wrapper: a file in the compact_graphs.pack format ({"n", "x"}) is unpacked and returned in the original format (list of Data). Other files are returned as they are."""
import torch

_orig = torch.load


def _load(f, *a, **k):
    obj = _orig(f, *a, **k)
    if isinstance(obj, dict) and set(obj.keys()) == {"n", "x"}:
        from compact_graphs import unpack
        return unpack(obj)
    return obj


def install():
    if torch.load is not _load:
        torch.load = _load
