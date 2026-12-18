from itertools import combinations

import networkx as nx


def joined_cliques():
    graph = nx.Graph()
    graph.add_nodes_from(range(8))
    graph.add_edges_from(combinations(range(4), 2))
    graph.add_edges_from(combinations(range(4, 8), 2))
    graph.add_edges_from([(0, 4), (0, 5), (2, 6)])
    return graph
