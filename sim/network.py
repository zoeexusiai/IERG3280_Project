import networkx as nx
import numpy as np


def make_grid_digraph(n: int, m: int, seed: int = 0, base_time: float = 3.0):
    """
    n x m grid, directed edges both ways.
    Each edge has 't0' free-flow travel time.
    """
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    for i in range(n):
        for j in range(m):
            G.add_node((i, j))

    def add_bi(u, v):
        # randomize slightly to create heterogeneity
        t0 = float(base_time * (0.7 + 0.6 * rng.random()))
        G.add_edge(u, v, t0=t0)
        G.add_edge(v, u, t0=t0)

    for i in range(n):
        for j in range(m):
            if i + 1 < n:
                add_bi((i, j), (i + 1, j))
            if j + 1 < m:
                add_bi((i, j), (i, j + 1))

    return G


def neighbors(G: nx.DiGraph, node):
    return list(G.successors(node))