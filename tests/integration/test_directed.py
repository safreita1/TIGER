"""Independent checks for ordered links, directed scores and plan replay."""

from itertools import combinations, permutations

import networkx as nx
import numpy as np
import pytest

from graph_tiger.attacks import Attack, run_attack_method, get_attack_methods
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, run_defense_method, get_defense_methods
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.graphs import rewired_graph
from graph_tiger.measures import get_measures, run_measure
from graph_tiger.optimization import optimize


def test_directed_pagerank():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([('a', 'b', 3), ('a', 'c', 1), ('b', 'a', 1)])
    graph.add_node('d')
    fields = {'strength': 'weight'}
    # Solve the stationary equations independently, including two dangling vertices.
    transitions = np.array([[0, .75, .25, 0], [1, 0, 0, 0], [.25] * 4, [.25] * 4])
    scores = np.linalg.solve(np.eye(4) - .85 * transitions.T, np.full(4, .15 / 4))
    options = dict(kind='pagerank', edge_fields=fields, tol=1e-12, raw=True)
    actual = [run_measure(graph, 'vertex_score', node=v, **options) for v in graph]
    assert np.allclose(actual, scores, atol=1e-10, rtol=0)
    ranking = [list(graph)[i] for i in np.argsort(-scores)]
    for select in [run_attack_method, run_defense_method]:
        assert select(graph, 'pr_node', 4, edge_fields=fields) == ranking
    assert run_attack_method(nx.DiGraph([(0, 1)]), 'pr_node', 1) == [1]
    assert run_attack_method(nx.DiGraph([(1, 0)]), 'pr_node', 1) == [0]
    assert run_attack_method(nx.DiGraph([(0, 1), (1, 2)]), 'pr_line_edge', 1) == [(1, 2)]


def test_directed_scores():
    graph = nx.path_graph(4, create_using=nx.DiGraph)
    for key, raw, scaled in [('reachable_pairs', 6, .5), ('component_count', 1, 0),
                             ('largest_connected_component', 4, 1), ('average_vertex_betweenness', 1, 1/6),
                             ('average_edge_betweenness', 10/3, 10/36)]:
        assert np.isclose(run_measure(graph, key, raw=True), raw)
        assert np.isclose(run_measure(graph, key, normalized=True, raw=True), scaled)
    assert evaluate(graph)['scores'] == {'largest_connected_component': 4}
    assert run_measure(graph, 'edge_connectivity') == run_measure(graph, 'node_connectivity') == 0
    with pytest.raises(ValueError, match='same direction'):
        run_measure(graph, 'reachable_pair_retention', reference=graph.to_undirected())
    reverse = graph.reverse()
    for key in ['reachable_pair_retention', 'operating_edge_fraction']:
        assert run_measure(reverse, key, reference=graph) == 0
    assert run_measure(reverse, 'reference_pair_fraction', reference=graph) == .5
    assert run_measure(graph, 'vertex_score', kind='strength', node=1, normalized=True) == 1/3
    assert run_measure(graph, 'edge_score', kind='degree', edge=(1, 2)) == 2
    assert run_measure(graph, 'edge_score', kind='degree', edge=(2, 1)) is None
    assert run_measure(graph, 'vertex_score', kind='harmonic', node=0) == 0
    assert run_measure(graph, 'vertex_score', kind='harmonic', node=3) > 1
    assert run_measure(graph, 'diameter') is None
    assert evaluate(graph, metrics='diameter')['scores']['diameter'] is None
    cycle = nx.cycle_graph(4, create_using=nx.DiGraph)
    for metric in ['node_connectivity', 'edge_connectivity']:
        assert run_measure(cycle, metric, raw=True) == 1
        assert np.isclose(run_measure(cycle, metric, normalized=True, raw=True), 1/3)


def test_directed_cuts():
    # Two complete groups share just one vertex despite minimum in- and out-degree two.
    joined = nx.DiGraph()
    for group in [(0, 1, 2), (2, 3, 4)]:
        joined.add_edges_from(permutations(group, 2))
    assert run_measure(joined, 'node_connectivity', raw=True) == 1
    joined.add_edges_from([(0, 3), (3, 0)])
    assert run_measure(joined, 'node_connectivity', raw=True) == 2

    # Exhaust all three-vertex digraphs and check each possible one-asset cut.
    edges = list(permutations(range(3), 2))
    for k in range(7):
        for arcs in combinations(edges, k):
            graph = nx.DiGraph()
            graph.add_nodes_from(range(3))
            graph.add_edges_from(arcs)
            for name, assets in [('node_connectivity', graph.nodes), ('edge_connectivity', graph.edges)]:
                expected = 0
                if nx.is_strongly_connected(graph):
                    expected = 2
                    for asset in assets:
                        after = graph.copy()
                        if name == 'node_connectivity':
                            after.remove_node(asset)
                        else:
                            after.remove_edge(*asset)
                        if not nx.is_strongly_connected(after):
                            expected = 1
                            break
                assert run_measure(graph, name, raw=True) == expected


def test_opposite_arcs():
    graph = nx.DiGraph([(0, 1), (1, 0), (2, 0)])
    failed = sample_failures(graph, asset='edge', count=3, seed=3)[0]
    assert set(failed['remove_edges']) == set(graph.edges)
    for method in ['add_edge_random', 'add_edge_pr', 'add_edge_deg', 'add_edge_preferential']:
        choices = run_defense_method(graph, method, k=2, excluded=[(1, 2)], seed=17)
        assert set(choices['added']) == {(2, 1), (0, 2)}
    assert Attack(graph, steps=1, runs=1, attack='pr_node').run_simulation() == [3, 1]
    assert len(Defense(graph, steps=1, runs=1, defense='add_edge_random', k_d=1).run_simulation()) == 2


def test_directed_search():
    graph = nx.DiGraph([(0, 1), (2, 3)])
    before = graph.copy()
    for mode in ['fixed_endpoint', 'degree_preserving', 'replacement']:
        for method, solver in [('ranked', None), ('greedy', None), ('joint', 'enumerate'), ('joint', 'beam')]:
            unit = 'swaps' if mode == 'degree_preserving' else 'replacements'
            plan = optimize(graph, 'rewire_edge', 1, 'reachable_pairs', 'maximize', mode=mode, method=method,
                            solver=solver, spend='exact', budget_unit=unit)
            report = evaluate(graph, plan, metrics='reachable_pairs', trace='graph')
            final = report['cases'][0]['trace'][-1]['graph']
            assert final.is_directed() and final.size() == 2
            assert plan['after'] == sum(len(nx.descendants(final, v)) for v in final)
            if mode == 'degree_preserving':
                assert set(final.edges) == {(0, 3), (2, 1)}
            if mode == 'fixed_endpoint':
                (u, v), = plan['actions'][0]['removed']
                (a, b), = plan['actions'][0]['added']
                assert (u == a) != (v == b)
    assert set(rewired_graph(graph, seed=2).edges) == {(0, 3), (2, 1)}
    assert nx.utils.graphs_equal(rewired_graph(graph, swaps=2, seed=2), before)
    with pytest.raises(ValueError, match='swaps'):
        rewired_graph(nx.DiGraph([(0, 1), (0, 2)]), max_tries=5, seed=2)
    assert nx.utils.graphs_equal(graph, before)
    bad = [{'removed': [(0, 1), (2, 3)], 'added': [(0, 2), (1, 3)]}]
    with pytest.raises(ValueError, match='degree'):
        optimize(graph, 'rewire_edge', 2, 'reachable_pairs', 'maximize', mode='degree_preserving', candidates=bad)


def test_directed_processes():
    graph = nx.path_graph(3, create_using=nx.DiGraph)
    models = [('SIR', dict(infected=[0], b=1, d=0), 'infected_count'),
              ('SIS', dict(infected=[0], b=1, d=0), 'infected_count'),
              ('independent_cascade', dict(seeds=[0], probability=1), 'active_count'),
              ('linear_threshold', dict(seeds=[0], threshold=.5), 'active_count')]
    for network, count in [(graph, 3), (graph.reverse(), 1)]:
        for name, params, metric in models:
            case = {'timeline': [dict(start=name, **params), {'advance': 2}]}
            assert evaluate(network, metrics=metric, scenarios=case)['scores'][metric] == count
        load = Cascading(network, attack=None, k_a=0, trips=[(0, 2, 7)], runs=1)
        assert load.capacity_og[1] == (7 if count == 3 else 0)
        for rule in ['degree', 'greedy', 'proportional', 'max_flow']:
            options = dict(start='local_load_sharing', initial_load={0: 3, 1: 0, 2: 0},
                           capacities={0: 3, 1: 4, 2: 4}, allocation=rule)
            events = [options, {'remove_nodes': [0]}, {'advance': 1}]
            scores = evaluate(network, scenarios={'timeline': events}, metrics=['served_load', 'lost_load'])['scores']
            assert scores['served_load'] == (3 if count == 3 else 0)
            assert scores['served_load'] + scores['lost_load'] == 3
    case = {'timeline': [{'start': 'crucitti'}, {'advance': 1}]}
    assert np.isclose(evaluate(graph, scenarios=case, metrics='network_efficiency')['scores']['network_efficiency'], 2.5/6)


def test_policy_connectivity_after_edits():
    graph = nx.cycle_graph(4, create_using=nx.DiGraph)
    nx.set_edge_attributes(graph, 1, 'flow')
    fields = {'strength': 'flow'}
    for action in [{'attack': 'eig_node'}, {'defense': 'add_edge_eig'},
                   {'attack': 'netmelt_edge'}, {'defense': 'add_edge_netgel'}]:
        for split in [{'remove_edges': [(0, 1)]}, {'set_edges': [(0, 1, {'flow': 0})]}]:
            with pytest.raises(ValueError, match='strongly connected'):
                evaluate(graph, scenarios={'timeline': [split, action]}, edge_fields=fields,
                         edge_attributes={'flow': 1})
        assert graph[0][1]['flow'] == 1
    result = evaluate(graph, scenarios={'timeline': [{'remove_edges': [(0, 1)]}, {'attack': 'pr_node'}]})
    assert result['scores']['largest_connected_component'] == 3


def test_directed_registry():
    with pytest.raises(TypeError, match='boolean'):
        get_attack_methods(directed='no')
    assert set(get_attack_methods(directed=True)) == set(get_attack_methods()) - {'ns_node', 'ns_line_edge'}
    assert set(get_defense_methods(directed=True)) == set(get_defense_methods()) - {'ns_node'}
    graph = nx.DiGraph([(0, 1), (1, 2)])
    with pytest.raises(ValueError, match='simple'):
        get_attack_methods(graph=nx.MultiDiGraph(graph))
    with pytest.raises(ValueError, match='edge_fields'):
        get_defense_methods(edge_fields={'strength': 'traffic'})
    with pytest.raises(ValueError, match='directed'):
        get_attack_methods(graph=nx.Graph(), directed=True)
    assert 'pr_node' in get_attack_methods(graph=graph)
    assert 'add_edge_pr' in get_defense_methods(graph=graph)
    assert not {'ns_node', 'netmelt_edge', 'eig_node', 'eig_line_edge'}.intersection(get_attack_methods(graph=graph))
    assert not {'ns_node', 'add_edge_netgel', 'add_edge_eig'}.intersection(get_defense_methods(graph=graph))
    graph.add_edge(2, 0)
    nx.set_edge_attributes(graph, 1, 's')
    graph[2][0]['s'] = 0
    assert 'netmelt_edge' in get_attack_methods(graph=graph)
    weighted = get_attack_methods(graph=graph, edge_fields={'strength': 's'})
    assert 'netmelt_edge' not in weighted and 'eig_line_edge' in weighted
    assert 'add_edge_netgel' not in get_defense_methods(graph=graph, edge_fields={'strength': 's'})
    scores = get_measures(include_options=True, directed=True)
    assert {'vertex_score', 'edge_score', 'reachable_pairs', 'reachable_pair_fraction'} <= set(scores)
    assert not {'natural_connectivity', 'spectral_gap', 'number_spanning_trees'}.intersection(scores)


def main():
    test_directed_pagerank()
    test_directed_scores()
    test_directed_cuts()
    test_opposite_arcs()
    test_directed_search()
    test_directed_processes()
    test_policy_connectivity_after_edits()
    test_directed_registry()


if __name__ == '__main__':
    main()
