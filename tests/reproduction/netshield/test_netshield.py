from itertools import combinations

import networkx as nx
import numpy as np

from graph_tiger.attacks import run_attack_method
from tests.reproduction.netshield.run import check_atlas, proxy, verify


def test_all_connected_atlas_graphs_through_five_vertices():
    assert check_atlas(5)['graphs'] == 30


def test_greedy_shield_is_not_a_joint_radius_optimum():
    graph = nx.graph_atlas(122)
    chosen = run_attack_method(graph, 'ns_node', k=2)
    verify(graph, chosen)

    def radius(pair):
        return np.linalg.eigvalsh(nx.to_numpy_array(graph.subgraph(set(graph) - set(pair))))[-1]

    assert np.isclose(radius(chosen), np.sqrt(2))
    assert np.isclose(min(map(radius, combinations(graph, 2))), 1)


def test_proxy_correlation():
    result = proxy(nx.karate_club_graph())
    assert result[1] > .95 and result[1] > result[20]
