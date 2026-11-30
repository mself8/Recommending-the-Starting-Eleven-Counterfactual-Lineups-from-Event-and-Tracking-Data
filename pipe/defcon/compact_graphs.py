"""Compact storage of graph features: only the node features x are stored, and the edges are rebuilt when reading (about 1/7 of the disk space).

Edges are built with the same rule as construct_graph_features of the original code: complete graph including self-loops,
edge features = [distance between node positions (x[:, 3:5]), same-team flag (equal x[:, 0])]. verify() checks that the result equals the original file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse


def pack(graphs: list) -> dict:
    n = torch.tensor([0 if g is None else g.x.shape[0] for g in graphs], dtype=torch.int16)
    xs = [g.x for g in graphs if g is not None]
    x = torch.cat(xs) if xs else torch.zeros((0, 25))
    return {"n": n, "x": x}


def unpack(d: dict) -> list:
    out, off = [], 0
    for k in d["n"].tolist():
        if k == 0:
            out.append(None)
            continue
        x = d["x"][off:off + k]
        off += k
        # the original code computes the distances on a tensor padded to 24 nodes (the maximum count) and then crops it; pad the same way to get the same values.
        pad = torch.cat([x, -torch.ones((24 - k, x.shape[1]))]) if k < 24 else x
        dist = torch.cdist(pad[None, :, 3:5], pad[None, :, 3:5], p=2)[0][:k, :k]
        team = (x[:, 0].unsqueeze(-1) == x[:, 0].unsqueeze(-2)).float()
        ei, _ = dense_to_sparse(torch.ones_like(dist))
        ea = torch.stack([dist[ei[0], ei[1]], team[ei[0], ei[1]]], dim=-1)
        out.append(Data(x=x, edge_index=ei.clone(), edge_attr=ea))
    return out


def verify(path: str) -> dict:
    g0 = torch.load(path, weights_only=False)
    g1 = unpack(pack(g0))
    bad = 0
    for a, b in zip(g0, g1):
        if (a is None) != (b is None):
            bad += 1
            continue
        if a is None:
            continue
        if not (torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index) and torch.equal(a.edge_attr, b.edge_attr)):
            bad += 1
    return dict(n=len(g0), mismatched=bad)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(Path(p).parent.name, Path(p).name, verify(p))
