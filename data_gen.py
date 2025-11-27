# data_gen.py
"""
Data generator for graph -> QAOA parameter regression.
Includes richer node features and always appends a family-id scalar feature.

Usage examples:
python data_gen.py --num_graphs 5000 --min_n 8 --max_n 14 --p 2 \
  --families erdos_renyi barabasi_albert random_regular \
  --append_node2vec --node2vec_dim 16 --out data/graphs_with_family.pt
"""
import argparse
import os
import random
import numpy as np
import torch
import networkx as nx
from time import time

# Optional Node2Vec (gensim)
try:
    from gensim.models import Word2Vec
    GENSIM_AVAILABLE = True
except Exception:
    GENSIM_AVAILABLE = False

def graph_to_adjvec(G, n):
    A = nx.to_numpy_array(G, nodelist=range(n))
    iu = np.triu_indices(n, k=1)
    return A[iu].astype(np.float32)

def make_label_from_graph(G, p=2):
    # synthetic label generator producing multi-regime labels depending on graph stats
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = 0.0 if n <= 1 else (2.0 * m) / (n * (n - 1))
    avgdeg = sum(dict(G.degree()).values()) / max(1, n)
    # create betas and gammas in [0, pi]
    base = (density * 1.5 + (avgdeg / max(1, n)) * 0.5)
    betas = [((base + 0.12 * i) % 1.0) * np.pi for i in range(p)]
    gammas = [((0.5 * base + 0.07 * i) % 1.0) * np.pi for i in range(p)]
    return np.array(betas + gammas, dtype=np.float32)

def node2vec_embeddings(G, walk_length=10, walks_per_node=20, dim=16, window=5, min_count=1, workers=1):
    # random walks + Word2Vec
    n = G.number_of_nodes()
    if not GENSIM_AVAILABLE:
        return np.zeros((n, dim), dtype=np.float32)
    walks = []
    nodes = list(G.nodes())
    for _ in range(walks_per_node):
        random.shuffle(nodes)
        for v in nodes:
            walk = [str(v)]
            cur = v
            for _ in range(walk_length - 1):
                nbrs = list(G.neighbors(cur))
                if len(nbrs) == 0:
                    break
                cur = random.choice(nbrs)
                walk.append(str(cur))
            walks.append(walk)
    model = Word2Vec(walks, vector_size=dim, window=window, min_count=min_count, workers=workers, epochs=5)
    emb = np.zeros((n, dim), dtype=np.float32)
    for i in range(n):
        token = str(i)
        if token in model.wv:
            emb[i] = model.wv[token]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    return emb

def gen_graphs(num_graphs=1000, min_n=8, max_n=12, p_qaoa=2, families=None, append_node2vec=False, node2vec_dim=16, seed=None):
    if families is None:
        families = ['erdos_renyi']
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    graphs = []
    t0 = time()
    for i in range(num_graphs):
        n = random.randint(min_n, max_n)
        family = random.choice(families)
        if family == 'erdos_renyi':
            p_edge = random.uniform(0.2, 0.6)
            G = nx.erdos_renyi_graph(n, p_edge)
        elif family == 'barabasi_albert':
            m = max(1, min(n-1, int(max(1, 0.1 * n))))
            try:
                G = nx.barabasi_albert_graph(n, m)
            except Exception:
                G = nx.erdos_renyi_graph(n, 0.3)
        elif family == 'random_regular':
            d = max(1, min(n-1, int(max(1, 0.1 * n))))
            try:
                G = nx.random_regular_graph(d, n)
            except Exception:
                G = nx.erdos_renyi_graph(n, 0.3)
        else:
            G = nx.erdos_renyi_graph(n, random.uniform(0.2, 0.6))

        # ensure connected for small graphs
        if not nx.is_connected(G) and n > 1:
            comps = list(nx.connected_components(G))
            for a, b in zip(comps[:-1], comps[1:]):
                u = random.choice(list(a)); v = random.choice(list(b)); G.add_edge(u, v)

        # compute node features
        degs = np.array([G.degree(i) for i in range(n)], dtype=np.float32)
        max_deg = float(max(1.0, degs.max()))
        deg_norm = (degs / max_deg).astype(np.float32)

        clust = np.array([nx.clustering(G, i) for i in range(n)], dtype=np.float32)

        pr = nx.pagerank(G, alpha=0.85)
        pr_arr = np.array([pr.get(i, 0.0) for i in range(n)], dtype=np.float32)
        if pr_arr.max() > 0:
            pr_arr = pr_arr / (pr_arr.max())

        try:
            eig = nx.eigenvector_centrality_numpy(G)
            eig_arr = np.array([eig.get(i, 0.0) for i in range(n)], dtype=np.float32)
            if eig_arr.max() > 0:
                eig_arr = eig_arr / (eig_arr.max())
        except Exception:
            eig_arr = np.zeros((n,), dtype=np.float32)

        # family-id scalar (0=ER,1=BA,2=RR)
        family_map = {'erdos_renyi': 0.0, 'barabasi_albert': 1.0, 'random_regular': 2.0}
        fam_id = family_map.get(family, 0.0)
        fam_arr = np.full((n,), fam_id, dtype=np.float32)

        node_feat = np.stack([deg_norm, clust, pr_arr, eig_arr, fam_arr], axis=1).astype(np.float32)

        # optional Node2Vec
        if append_node2vec:
            try:
                n2v = node2vec_embeddings(G, dim=node2vec_dim)
                node_feat = np.concatenate([node_feat, n2v.astype(np.float32)], axis=1)
            except Exception:
                pass

        x_adj = graph_to_adjvec(G, n)
        y = make_label_from_graph(G, p=p_qaoa)

        graphs.append({"n": n, "edges": list(G.edges()), "node_feat": node_feat, "adjvec": x_adj, "label": y, "family": family})

    t1 = time()
    labels = np.vstack([g['label'] for g in graphs])
    mean = labels.mean(axis=0).astype(np.float32)
    std = labels.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    return graphs, mean, std

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_graphs', type=int, default=2000)
    parser.add_argument('--min_n', type=int, default=8)
    parser.add_argument('--max_n', type=int, default=12)
    parser.add_argument('--p', type=int, default=2)
    parser.add_argument('--families', nargs='+', default=['erdos_renyi', 'barabasi_albert', 'random_regular'])
    parser.add_argument('--out', type=str, default='data/graphs.pt')
    parser.add_argument('--append_node2vec', action='store_true')
    parser.add_argument('--node2vec_dim', type=int, default=16)
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    graphs, mean, std = gen_graphs(num_graphs=args.num_graphs, min_n=args.min_n, max_n=args.max_n,
                                   p_qaoa=args.p, families=args.families, append_node2vec=args.append_node2vec,
                                   node2vec_dim=args.node2vec_dim, seed=args.seed)
    torch.save({'graphs': graphs, 'p': args.p, 'label_mean': mean, 'label_std': std}, args.out)
    print(f"Saved {len(graphs)} graphs to {args.out} with label mean/std saved.")
