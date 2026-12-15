import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch_geometric.nn import TransformerConv

try:
    from .id_rename import normalize_id_series
except ImportError:
    from id_rename import normalize_id_series


class PedigreeGraphTransformer(nn.Module):
    """
    Learned per-animal embedding table refined by graph attention over the
    pedigree. Randomly initialised and trained only by the joint phenotype
    loss (no pretraining).
    """
    def __init__(self, num_nodes, embedding_dim, heads, num_layers, dropout=0.1, init_std=0.02):
        super().__init__()
        self.node_embed = nn.Embedding(num_nodes, embedding_dim)
        # Small init: the default N(0,1) gives every animal a large unique random
        # vector that the model can simply memorise phenotypes with.
        nn.init.normal_(self.node_embed.weight, std=init_std)
        self.convs = nn.ModuleList([
            TransformerConv(
                in_channels=embedding_dim,
                out_channels=embedding_dim // heads,
                heads=heads,
                concat=True,
                dropout=dropout
            ) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(embedding_dim) for _ in range(num_layers)])

    def forward(self, edge_index):
        x = self.node_embed.weight
        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, edge_index)
            x = norm(x + h)
        return x


def compute_max_pedigree_depth(df, id_col, dam_col, sire_col):
    parents = {}
    for _, row in df.iterrows():
        c, d, s = str(row[id_col]), str(row[dam_col]), str(row[sire_col])
        p_list = []
        if d != "0": p_list.append(d)
        if s != "0": p_list.append(s)
        parents[c] = p_list

    memo = {}
    def get_depth(node, path=None):
        if path is None: path = set()
        if node in memo: return memo[node]
        if node in path or node not in parents or not parents[node]: return 0
        path.add(node)
        depth = 1 + max(get_depth(p, path) for p in parents[node])
        path.remove(node)
        memo[node] = depth
        return depth

    for node in parents:
        get_depth(node)
    return max(memo.values()) if memo else 1


def build_pedigree_graph(
    pedigree_df,
    embedding_dim=512,
    heads=8,
    num_layers="auto",
    max_layer_cap=10,
    dropout=0.1,
    node_init_std=0.02,
    device=None,
    verbose=True,
):
    """
    Builds the pedigree graph and a freshly initialised PedigreeGraphTransformer
    (NO pretraining). The model is trained only later, end to end, by
    joint_training.run_joint_training.

    Returns a dict with: model, edge_index_bi, ped_ids (node order of the
    model's embedding table), num_nodes, embedding_dim, id_to_idx, idx_to_id.
    """
    df = pedigree_df.copy()
    id_col, dam_col, sire_col = df.columns[0], df.columns[1], df.columns[2]

    # Strip any incoming formatting ("ID1234", "id_1234", "1234.0", ...)
    # down to a bare digit string, and keep the "0" sentinel for
    # missing/unknown parents.
    for col in [id_col, dam_col, sire_col]:
        df[col] = normalize_id_series(df[col])

    all_nodes = pd.unique(df[[id_col, dam_col, sire_col]].values.ravel())
    all_nodes = np.array([n for n in all_nodes if n != "0"])

    id_to_idx = {raw_id: i for i, raw_id in enumerate(all_nodes)}
    idx_to_id = {i: raw_id for raw_id, i in id_to_idx.items()}
    num_nodes = len(all_nodes)

    if num_layers == "auto" or num_layers is None:
        computed_depth = compute_max_pedigree_depth(df, id_col, dam_col, sire_col)
        num_layers = max(2, min(computed_depth, max_layer_cap))
        if verbose:
            print(f"Pedigree Max Depth: {computed_depth} generations -> Automated {num_layers} GNN layers.")

    # Directed parent -> child edges, then made bidirectional for message passing
    src, dst = [], []
    for _, row in df.iterrows():
        child, dam, sire = row[id_col], row[dam_col], row[sire_col]
        if child in id_to_idx:
            c_idx = id_to_idx[child]
            for parent in (dam, sire):
                if parent != "0" and parent in id_to_idx:
                    src.append(id_to_idx[parent])
                    dst.append(c_idx)

    edge_index_dir = torch.tensor([src, dst], dtype=torch.long)
    edge_index_bi = torch.cat([edge_index_dir, edge_index_dir.flip(0)], dim=1)

    model = PedigreeGraphTransformer(
        num_nodes=num_nodes,
        embedding_dim=embedding_dim,
        heads=heads,
        num_layers=num_layers,
        dropout=dropout,
        init_std=node_init_std,
    ).to(device)

    return {
        "model": model,
        "edge_index_bi": edge_index_bi,
        "ped_ids": all_nodes.astype(str),
        "num_nodes": num_nodes,
        "embedding_dim": embedding_dim,
        "id_to_idx": id_to_idx,
        "idx_to_id": idx_to_id,
    }
