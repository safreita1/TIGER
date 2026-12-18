from collections import defaultdict

import networkx as nx
import numpy as np
import pytest

from graph_tiger.attacks import get_edge_netmelt, run_attack_method
from graph_tiger.defenses import add_edge_netgel, run_defense_method
from graph_tiger.edge_manipulation import (
    get_edge_spectral_scores,
    leading_eigenpair,
)


def _spectral_radius(graph):
    nodes = list(graph.nodes)
    matrix = nx.to_numpy_array(graph, nodelist=nodes, weight=None)
    return float(np.max(np.linalg.eigvals(matrix).real))


def _dense_scores(graph, candidates):
    nodes = list(graph.nodes)
    matrix = nx.to_numpy_array(graph, nodelist=nodes, weight=None)
    values, right_vectors = np.linalg.eig(matrix)
    leading = int(np.argmax(values.real))
    right = np.real(right_vectors[:, leading])
    if right.sum() < 0:
        right = -right

    if graph.is_directed():
        left_values, left_vectors = np.linalg.eig(matrix.T)
        left_leading = int(np.argmin(np.abs(left_values - values[leading])))
        left = np.real(left_vectors[:, left_leading])
        if left.sum() < 0:
            left = -left
    else:
        left = right.copy()

    scale = 1.0 / float(left @ right)
    index = {node: position for position, node in enumerate(nodes)}
    scores = {}
    for source, target in candidates:
        i, j = index[source], index[target]
        score = scale * left[i] * right[j]
        if not graph.is_directed():
            score += scale * left[j] * right[i]
        scores[(source, target)] = score
    return scores


directed = nx.DiGraph([
    ('a', 'b'), ('b', 'c'), ('c', 'a'), ('a', 'c'), ('c', 'd'),
    ('d', 'a'), ('d', 'b'),
])
directed.add_node('kept-in-order')
directed.add_edge('b', 'kept-in-order')
directed.add_edge('kept-in-order', 'a')


def test_leading_eigenpair_matches_independent_dense_solver():
    value, left, right, nodes = leading_eigenpair(directed)
    matrix = nx.to_numpy_array(directed, nodelist=nodes, weight=None)

    assert value == pytest.approx(_spectral_radius(directed), rel=1e-9)
    assert np.linalg.norm(matrix @ right - value * right) < 1e-8
    assert np.linalg.norm(matrix.T @ left - value * left) < 1e-8
    assert float(left @ right) == pytest.approx(1.0)
    assert np.all(left >= 0)
    assert np.all(right >= 0)


def test_netmelt_scores_and_selection_match_dense_reference():
    expected = _dense_scores(directed, list(directed.edges))
    observed = get_edge_spectral_scores(directed, list(directed.edges))
    order = {edge: position for position, edge in enumerate(directed.edges)}
    ranked = sorted(expected, key=lambda edge: (-expected[edge], order[edge]))

    assert observed == pytest.approx(expected, rel=1e-8, abs=1e-10)
    assert get_edge_netmelt(directed, k=3) == ranked[:3]
    assert run_attack_method(directed, 'netmelt_edge', k=3) == ranked[:3]


def test_undirected_edge_score_accounts_for_both_adjacency_entries():
    graph = nx.Graph([('a', 'b'), ('b', 'c'), ('c', 'd'), ('d', 'a'),
                      ('a', 'c')])
    candidates = [('a', 'b'), ('b', 'd')]

    assert get_edge_spectral_scores(graph, candidates) == pytest.approx(
        _dense_scores(graph, candidates), rel=1e-8, abs=1e-10
    )


def test_netgel_pruned_search_matches_exhaustive_nonedges():
    directed_random = nx.gnp_random_graph(9, 0.35, seed=1, directed=True)
    graphs = [
        nx.gnp_random_graph(12, 0.28, seed=3),
        nx.gnp_random_graph(12, 0.28, seed=11),
        directed_random,
    ]
    for graph in graphs:
        candidates = list(nx.non_edges(graph))
        expected_scores = _dense_scores(graph, candidates)
        order = {edge: position for position, edge in enumerate(candidates)}
        expected = sorted(
            candidates,
            key=lambda edge: (-expected_scores[edge], order[edge])
        )[:4]

        assert add_edge_netgel(graph, k=4)['added'] == expected
        assert run_defense_method(graph, 'add_edge_netgel', k=4)['added'] == expected


def test_netmelt_lowers_and_netgel_raises_spectral_radius_without_mutation():
    graph = nx.watts_strogatz_graph(18, 4, 0.25, seed=7)
    original_edges = set(graph.edges)
    before = _spectral_radius(graph)

    deleted = get_edge_netmelt(graph, k=3)
    melted = graph.copy()
    melted.remove_edges_from(deleted)
    added = add_edge_netgel(graph, k=3)['added']
    gelled = graph.copy()
    gelled.add_edges_from(added)

    assert _spectral_radius(melted) < before
    assert _spectral_radius(gelled) > before
    assert set(graph.edges) == original_edges


def test_edge_manipulation_input_validation_and_empty_budget():
    disconnected = nx.Graph([(0, 1), (2, 3)])
    multigraph = nx.MultiGraph([(0, 1), (0, 1)])
    self_loop = nx.Graph([(0, 0), (0, 1)])
    complete = nx.complete_graph(4)

    assert get_edge_netmelt(nx.cycle_graph(4), k=0) == []
    assert add_edge_netgel(nx.path_graph(4), k=0)['added'] == []
    assert run_defense_method(
        nx.path_graph(4), 'add_edge_netgel', k=0
    ) == defaultdict(list)
    with pytest.raises(ValueError, match='connected'):
        get_edge_netmelt(disconnected, k=1)
    with pytest.raises(ValueError, match='simple'):
        get_edge_netmelt(multigraph, k=1)
    with pytest.raises(ValueError, match='self-loops'):
        get_edge_netmelt(self_loop, k=1)
    with pytest.raises(ValueError, match='available edges'):
        get_edge_netmelt(nx.cycle_graph(4), k=5)
    with pytest.raises(ValueError, match='available nonedges'):
        add_edge_netgel(complete, k=1)
