"""Boundary cases for sampling, service, edge edits and electrical measures."""

import math

import networkx as nx
import pytest
from scipy import sparse

from graph_tiger.edge_manipulation import (
    _apply_edge_edit, _fiedler, get_edge_spectral_scores, get_edge_netgel,
    get_edge_netmelt, spectral_candidates
)
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.indices import natural_bounds, resistance_estimates
from graph_tiger.measures import run_measure
from graph_tiger.service import alternative_paths, delivery, pair_service


def test_failure_sampling_domains():
    graph = nx.path_graph(3)
    for options in [dict(count=1, asset='group'), dict(count=1, trials=-1), dict(count=1, intensity=.4),
                    dict(probability=.2, weights=[1, 1, 1]), dict(radius=-1),
                    dict(radius=1, positions={}, centers=[(0, 0)]),
                    dict(radius=1, positions={v: (v,) for v in graph}, centers=[(0, 0)]),
                    dict(regimes=[(0, .5)]), dict(count=1, weights=[1, -1, 1])]:
        with pytest.raises(ValueError):
            sample_failures(graph, **options)


def test_service_requires_valid_trips_and_lengths():
    graph = nx.path_graph(3)
    trips = [(0, 2, 1)]
    directed = graph.to_directed()
    assert delivery(directed, trips)['delivery_fraction'] == 1
    directed.remove_edge(1, 2)
    assert delivery(directed, trips)['delivery_fraction'] == 0
    assert delivery(directed, [(2, 0, 1)])['delivery_fraction'] == 1
    with pytest.raises(ValueError, match='simple'):
        delivery(nx.MultiDiGraph(directed), trips)
    with pytest.raises(ValueError, match='undirected'):
        pair_service(graph, graph.to_directed())
    with pytest.raises(ValueError, match='distance'):
        delivery(graph, trips, edge_fields={'distance': 'length'})
    with pytest.raises(ValueError, match='distance'):
        pair_service(graph, graph, edge_fields={'distance': 'length'})
    with pytest.raises(ValueError, match='stretch'):
        pair_service(graph, graph, stretch=.9)
    with pytest.raises(ValueError, match='endpoints'):
        delivery(graph, [(0, 0, 1)])
    with pytest.raises(ValueError, match='per trip'):
        delivery(graph, trips, routes=[])
    with pytest.raises(ValueError, match='simple route'):
        delivery(graph, trips, routes=[[[0, 1, 1, 2]]])
    graph[0][1]['capacity'] = -1
    with pytest.raises(ValueError, match='capacities'):
        delivery(graph, trips)
    with pytest.raises(ValueError, match='count'):
        alternative_paths(graph, 0, 2, count=-1)
    assert alternative_paths(nx.empty_graph(2), 0, 1) == []


def test_pair_service_validates_even_without_reference_pairs():
    for graph in [nx.Graph(), nx.empty_graph(1)]:
        with pytest.raises(ValueError, match='undirected'):
            pair_service(graph.to_directed(), graph)
        with pytest.raises(ValueError, match='undirected'):
            pair_service(graph, nx.MultiGraph())
        with pytest.raises(ValueError, match='distance'):
            pair_service(graph, nx.path_graph(2), edge_fields={'distance': 'cost'})
        assert all(value is None for value in pair_service(graph, graph).values())


def test_atomic_edits_and_spectral_candidate_bounds():
    graph = nx.path_graph(4)
    for removed, added in [([(0, 1), (1, 0)], []), ([(0, 2)], []),
                           ([(0, 1)], [(1, 4)]), ([(0, 1)], [(2, 3)])]:
        with pytest.raises(ValueError):
            _apply_edge_edit(graph, removed, added)
        assert nx.utils.graphs_equal(graph, nx.path_graph(4))
    for select in (get_edge_netgel, get_edge_netmelt):
        with pytest.raises(ValueError, match='nonnegative'):
            select(graph, k=-1)
        with pytest.raises(ValueError, match='nonempty'):
            select(nx.Graph())
    for edge in [(0,), (0, 5)]:
        with pytest.raises(ValueError):
            get_edge_spectral_scores(graph, [edge])
    with pytest.raises(ValueError, match='connected'):
        spectral_candidates(nx.empty_graph(6))
    with pytest.raises(ValueError, match='bounds'):
        spectral_candidates(graph, modes=4)
    with pytest.raises(ValueError, match='repeated'):
        _fiedler(sparse.csr_matrix(nx.laplacian_matrix(nx.cycle_graph(6)), dtype=float))


def test_spectral_domains_and_disconnection():
    with pytest.raises(ValueError):
        natural_bounds(nx.path_graph(4), 0)
    with pytest.raises(ValueError):
        resistance_estimates(nx.empty_graph(4), [])
    with pytest.raises(ValueError):
        resistance_estimates(nx.path_graph(4), [], probes=0)
    for options in [dict(timeout=-1), dict(backend='unknown'), dict(use_gpu=True, backend='auto'), dict(k=0)]:
        with pytest.raises(ValueError):
            run_measure(nx.path_graph(4), 'natural_connectivity', **options)
    assert run_measure(nx.empty_graph(1), 'number_spanning_trees') == 1
    for n, pair, trees in [(0, None, None), (1, math.inf, 0.), (2, math.inf, -math.inf)]:
        options = dict(effective_resistance=dict(source=0, target=1), number_spanning_trees=dict(log=True))
        values = evaluate(nx.empty_graph(n), metrics=['effective_resistance', 'number_spanning_trees'],
                          measure_options=options)['scores']
        assert values == dict(effective_resistance=pair, number_spanning_trees=trees)
    assert evaluate(nx.path_graph(2), metrics='effective_resistance',
                    measure_options={'effective_resistance': dict(source=1, target=1)})['scores']['effective_resistance'] == 0


def test_empty_outages_and_weighted_routes():
    for probability in [-.1, 1.1, math.nan]:
        with pytest.raises(ValueError):
            sample_failures(nx.Graph(), probability=probability)
    graph = nx.path_graph(3)
    graph.add_edge(0, 0)
    with pytest.raises(ValueError):
        sample_failures(graph, asset='edge', count=1)
    for length in [None, 0, -1, math.nan]:
        graph = nx.path_graph(3)
        nx.set_edge_attributes(graph, length, 'distance')
        with pytest.raises(ValueError):
            alternative_paths(graph, 0, 2, edge_fields={'distance': 'distance'})


def test_sparse_edgeless_measures_and_netshield():
    from graph_tiger.attacks import run_attack_method
    for n in [4, 100, 105]:
        graph = nx.empty_graph(n)
        for metric in ['spectral_radius', 'spectral_gap']:
            assert run_measure(graph, metric) == 0
        assert run_attack_method(graph, 'ns_node', k=2) == [0, 1]


def test_netshield_replay_on_symmetric_graph():
    from graph_tiger.attacks import run_attack_method
    graph = nx.cycle_graph(120)
    for _ in range(3):
        assert run_attack_method(graph, 'ns_node', k=3, seed=17) == [0, 2, 4]


def test_line_graph_self_loops_and_directed_edges():
    from graph_tiger.attacks import _line_graph

    for graph in [nx.Graph([(1, 1), (1, 2)]), nx.DiGraph([(1, 2), (2, 1)]),
                  nx.MultiGraph([(0, 1), (0, 1)])]:
        assert nx.utils.graphs_equal(_line_graph(graph), nx.line_graph(graph))


def test_defense_helpers_report_exhausted_candidate_pools():
    from unittest.mock import patch
    from graph_tiger import defenses

    for method in [defenses.add_edge_rnd, defenses.add_edge_pref, defenses.rewire_edge_pref,
                   defenses.rewire_edge_pref_rnd]:
        with pytest.raises(ValueError, match='nonedges'):
            method(nx.complete_graph(4), k=1)
    for method in [defenses.rewire_edge_rnd, defenses.rewire_edge_rnd_neighbor,
                   defenses.rewire_edge_pref, defenses.rewire_edge_pref_rnd]:
        with pytest.raises(ValueError, match='edges'):
            method(nx.empty_graph(4), k=1)
    with pytest.raises(ValueError, match='not implemented'):
        defenses.get_central_edges(nx.path_graph(4), 1, method='unknown')
    error = nx.PowerIterationFailedConvergence(1)
    directed = nx.DiGraph([(0, 1), (1, 2)])
    with patch.object(nx, 'eigenvector_centrality', side_effect=error) as solver:
        with pytest.raises(ValueError, match='strongly connected'):
            defenses.get_central_edges(directed, 1)
        solver.assert_not_called()
        with pytest.raises(nx.PowerIterationFailedConvergence):
            defenses._eigenvector_centrality(directed, 'cpu', None)
        assert len(defenses.get_central_edges(nx.path_graph(4), 1)) == 1
