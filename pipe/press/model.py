"""exPressV2 model (LSTMGNN): the LSTMGNN of model.py in the public exPress-V2 code, set to the values of the paper.

Paper (MLSA 2025) Sec. 3.2: per player a bidirectional 2-layer GRU (hidden 128, dropout 0.4) -> 2-layer GATv2 on the complete graph (4 heads, hidden 128, dropout 0.4)
-> mean pooling -> linear classifier (the sigmoid is inside the loss). Same as the public code: 4-dim event-type embedding + input FC, concatenation of the
forward and backward hidden states of the last GRU layer, add_self_loops=False in the first GATv2 layer, ReLU after every layer (including the last), GATv2 uses no edge features.
Changed (same values): instead of building one Data graph per sample, the edge indices of the complete 23-node graph are built once per batch.
Event types are the 23 SPADL types of the earlier pipeline (+1, 0 = none) -> 24 embeddings (the public code uses its own 18 types -> 20).
"""
from __future__ import annotations
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch_geometric.nn import GATv2Conv

NA = 23


class LSTMGNN(nn.Module):
    def __init__(self, n_cont=18, n_types=24, emb=4, hid=128, gru_layers=2, gru_dropout=0.4, gnn_layers=2, heads=4, gat_dropout=0.4):
        super().__init__()
        self.embed = nn.Embedding(n_types, emb, padding_idx=0)
        self.input_fc = nn.Linear(n_cont + emb, hid)
        self.rnn = nn.GRU(input_size=hid, hidden_size=hid, num_layers=gru_layers, batch_first=True, dropout=gru_dropout, bidirectional=True)
        layers = []; in_c = 2 * hid
        for i in range(gnn_layers):
            if i < gnn_layers - 1:
                layers.append(GATv2Conv(in_c, hid, heads=heads, concat=True, add_self_loops=False, dropout=gat_dropout)); in_c = hid * heads
            else:
                layers.append(GATv2Conv(in_c, hid, heads=1, concat=False, dropout=gat_dropout)); in_c = hid
        self.gnn = nn.ModuleList(layers)
        self.classifier = nn.Linear(hid, 1)
        ii, jj = torch.meshgrid(torch.arange(NA), torch.arange(NA), indexing="ij")
        m = ii != jj
        self.register_buffer("base_edges", torch.stack([ii[m], jj[m]]), persistent=False)   # [2, 506] (same order as dense_to_sparse in the original)

    def edges(self, B):
        off = (torch.arange(B, device=self.base_edges.device) * NA).view(1, B, 1)
        return (self.base_edges.view(2, 1, -1) + off).reshape(2, -1)

    def forward(self, x, ty, seq_len):
        """x [B, T, 23, 18] float, ty [B, T, 23] long, seq_len [B] long → logit [B]."""
        B, T, A, _ = x.shape
        h = self.input_fc(torch.cat([x, self.embed(ty)], -1))                  # [B, T, A, H]
        h = h.permute(0, 2, 1, 3).reshape(B * A, T, -1)
        if bool((seq_len < T).any()):
            h = pack_padded_sequence(h, seq_len.repeat_interleave(A).cpu(), batch_first=True, enforce_sorted=False)
        _, hn = self.rnn(h)
        z = torch.cat([hn[-2], hn[-1]], 1)                                      # [B*A, 2H]
        ei = self.edges(B)
        for conv in self.gnn:
            z = torch.relu(conv(z, ei))
        g = z.view(B, A, -1).mean(1)                                            # mean pooling
        return self.classifier(g).squeeze(-1)
