"""Unit changes must not alter the ordering of centralities or remove spectral modes."""

import math

import networkx as nx
import numpy as np

from graph_tiger.attacks import run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.edge_manipulation import spectral_candidates
from graph_tiger.evaluation import evaluate
from graph_tiger.indices import natural_bounds, resistance_bounds, resistance_estimates
from graph_tiger.influence import Influence
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize
from graph_tiger.structure import conductance, edge_score, vertex_score


def test_conductance_units():
    n = 101
    graph = nx.path_graph(n)
    fields = {'conductance': 'g'}
    for g in [1e-9, 1e9]:
        nx.set_edge_attributes(graph, g, 'g')
        modes = 2 * g * (1 - np.cos(np.arange(1, 5) * math.pi / n))
        expected = {'algebraic_connectivity': modes[0],
                    'effective_resistance': n * sum(1 / modes),
                    'number_spanning_trees': math.prod(modes) / n}
        for name, value in expected.items():
            rank = np.inf if name == 'algebraic_connectivity' else 5
            found = run_measure(graph, name, k=rank, raw=True, edge_fields=fields)
            assert math.isclose(found, value, rel_tol=1e-7), (g, name, found, value)
        lower, upper = resistance_bounds(graph, 5, edge_fields=fields)
        assert 0 < lower <= (n ** 3 - n) / (6 * g) <= upper


def test_unsigned_conductance():
    graph = nx.complete_graph(4)
    nx.set_edge_attributes(graph, np.uint8(80), 'g')
    scores = evaluate(graph, edge_fields={'conductance': 'g'},
                      metrics=['link_resistance', 'effective_resistance', 'number_spanning_trees'],
                      measure_options={'link_resistance': dict(measure='effective_resistance', source=0, target=1)})['scores']
    assert math.isclose(scores['effective_resistance'], 3 / 80)
    assert math.isclose(scores['link_resistance'], 2 / 320)
    assert math.isclose(scores['number_spanning_trees'], 16 * 80 ** 3)


def test_strength_units():
    graph = nx.path_graph(5)
    fields = {'strength': 'x'}
    for scale in [1e-12, 1., 1e9]:
        nx.set_edge_attributes(graph, scale, 'x')
        assert run_attack_method(graph, 'eig_node', k=1, edge_fields=fields) == [2]
        assert math.isclose(vertex_score(graph, 2, 'eigenvector', edge_fields=fields), 1 / math.sqrt(3),
                            rel_tol=1e-5)


def test_odd_walk_support():
    graph = nx.path_graph(5)
    nx.set_edge_attributes(graph, .5, 'x')
    graph.add_edge(0, 2, x=0.)
    for name in ['spectral_scaling', 'generalized_robustness_index']:
        assert run_measure(graph, name, edge_fields={'strength': 'x'}, raw=True) is None


def test_small_odd_walks():
    graph = nx.complete_graph(3)
    for strength in [1e-3, 1e-9]:
        nx.set_edge_attributes(graph, strength, 'x')
        expected = 0.5 * math.log10(math.cosh(strength) / (2 * math.sinh(strength / 2) ** 2))
        found = run_measure(graph, 'spectral_scaling', edge_fields={'strength': 'x'}, raw=True)
        assert math.isclose(found, expected, rel_tol=1e-10)


def test_small_natural_connectivity():
    graph = nx.path_graph(2)
    for value in [1e-9, 1e-12]:
        nx.set_edge_attributes(graph, value, 'x')
        fields = {'strength': 'x'}
        expected = math.log1p(2 * math.sinh(value / 2) ** 2)
        assert math.isclose(run_measure(graph, 'natural_connectivity', raw=True, edge_fields=fields), expected)
        assert all(math.isclose(bound, expected) for bound in natural_bounds(graph, 2, fields))


def test_small_improvements():
    graph = nx.path_graph(5)
    scale = 1e-12
    nx.set_edge_attributes(graph, scale, 'x')
    for method in ['greedy', 'ranked', 'joint']:
        plan = optimize(graph, 'add_edge', 1, 'spectral_radius', 'maximize', method=method,
                        edge_fields={'strength': 'x'}, edge_attributes={'x': scale})
        assert plan['spent'] == 1
        assert math.isclose(plan['after'] / scale, (1 + math.sqrt(13)) / 2)


def test_rewiring_units():
    graph = nx.path_graph(7)
    graph.add_edge(1, 5)
    for scale in [1e-12, 1e10]:
        for u, v in graph.edges:
            graph[u][v]['x'] = (u + v + 1) * scale
        options = dict(edge_fields={'conductance': 'x'},
                       edge_attributes=lambda u, v: {'x': (4 + u * v % 5) * scale})
        plan = optimize(graph, 'rewire_edge', 2, 'algebraic_connectivity', 'maximize',
                        method='edgerewire', mode='degree_preserving', **options)
        assert plan['spent'] == 2
        edited = graph.copy()
        move = plan['actions'][0]
        edited.remove_edges_from(move['removed'])
        for (u, v), data in zip(move['added'], move['attributes']):
            edited.add_edge(u, v, **data)
        a = nx.to_numpy_array(edited, weight='x') / scale
        assert math.isclose(plan['after'] / scale, np.linalg.eigvalsh(np.diag(a.sum(1)) - a)[1])
        assert spectral_candidates(graph, modes=2, minimum_degree=1, **options)['replacements']


def test_efficiency_units():
    graph = nx.Graph([(0, 1), (1, 2), (0, 3), (3, 2), (0, 4), (4, 5), (5, 2)])
    case = {'timeline': [{'start': 'crucitti', 'r': .2}, {'remove_nodes': [1]}, {'advance': 3}]}
    for scale in [1., 2. ** -48]:
        nx.set_edge_attributes(graph, scale, 'efficiency')
        nx.set_edge_attributes(graph, 2., '_tiger_efficiency')
        fields = {'efficiency': 'efficiency', 'strength': '_tiger_efficiency'}
        sim = Cascading(graph, model='crucitti', attack=None, edge_fields=fields, _prepare_plots=False)
        sim.load[0] = 2 * sim.capacity[0]
        assert sim.run_crucitti_step()
        assert sim.graph[0][1]['_tiger_efficiency'] == 2.
        result = evaluate(graph, metrics='retained_efficiency', scenarios=case, edge_fields=fields)
        assert result['cases'][0]['period'] == 2
        assert round(result['scores']['retained_efficiency'] * 100, 1) == 57.1


def test_fixed_width_fields():
    graph = nx.star_graph(4)
    nx.set_edge_attributes(graph, np.uint8(80), 'x')
    fields = {'strength': 'x', 'distance': 'x'}
    assert vertex_score(graph, 0, 'degree', edge_fields=fields) == 80
    assert run_attack_method(graph, 'id_node', k=1, edge_fields=fields) == [0]
    sim = Cascading(graph, model='local_load_sharing', attack=None, edge_fields=fields, _prepare_plots=False)
    assert sim.load[0] == 320
    path = nx.path_graph(5)
    nx.set_edge_attributes(path, np.uint8(80), 'x')
    assert run_measure(path, 'diameter', raw=True, edge_fields=fields) == 320
    assert isinstance(graph[0][1]['x'], np.uint8)


def test_signed_resistance_units():
    graph = nx.path_graph(3)
    for scale in [1e13, 1e180, 1e-180]:
        nx.set_edge_attributes(graph, scale, 'g')
        options = dict(edge_fields={'conductance': 'g'}, edge_attributes={'g': scale})
        plan = {'actions': [{'added': [(0, 2)]}]}
        result = evaluate(graph, plan, metrics='resistance_decrease', **options)
        # The three pair resistances sum to 4 / g on the path and 2 / g on the triangle.
        assert math.isclose(result['scores']['resistance_decrease'] * scale, 2.)


def test_resistance_probe_units():
    graph = nx.path_graph(3)
    baseline = resistance_estimates(graph, [(0, 2)], probes=20, seed=7)
    for scale in [1e180, 1e-180]:
        nx.set_edge_attributes(graph, scale, 'g')
        estimate = resistance_estimates(graph, [(0, 2)], probes=20, seed=7,
                                        edge_fields={'conductance': 'g'}, edge_attributes={'g': scale})
        for name in ['total', 'resistance', 'decrease']:
            np.testing.assert_allclose(estimate[name] * scale, baseline[name])
        np.testing.assert_allclose(estimate['log_tree_gain'], baseline['log_tree_gain'])


def test_replacement_estimate_units():
    graph = nx.path_graph(5)
    baseline = spectral_candidates(graph, modes=3, minimum_degree=1)
    for scale in [1e180, 1e-180]:
        nx.set_edge_attributes(graph, scale, 'g')
        result = spectral_candidates(graph, modes=3, minimum_degree=1,
                                     edge_fields={'conductance': 'g'}, edge_attributes={'g': scale})
        for row, expected in zip(result['estimates'], baseline['estimates']):
            assert math.isclose(row['effective_resistance'] * scale, expected['effective_resistance'],
                                abs_tol=1e-10)


def test_mixed_strength_types():
    graph = nx.Graph()
    graph.add_edge(0, 1, s=1e180)
    graph.add_edge(2, 3, s=2 * 10 ** 180)
    assert run_attack_method(graph, 'id_edge', 1, edge_fields={'strength': 's'}) == [(2, 3)]


def test_neighbor_strength():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 1., 's')
    graph[1][2]['s'] = 1e17
    assert edge_score(graph, (1, 2), 'degree', edge_fields={'strength': 's'}) == 2.


def test_large_strength_rankings():
    graph = nx.Graph()
    graph.add_nodes_from(range(4))
    graph.add_edges_from([(0, 3), (1, 3), (2, 3)])
    nx.set_edge_attributes(graph, 1e308, 's')
    fields = {'strength': 's'}
    assert run_attack_method(graph, 'ns_node', 1, edge_fields=fields) == [3]
    assert math.isclose(vertex_score(graph, 3, 'pagerank', fields), vertex_score(graph, 3, 'pagerank'))
    assert conductance(graph, [3], edge_fields=fields) == 1.


def test_voter_units():
    graph = nx.star_graph(3)
    curves = []
    for scale in [1., 1e308]:
        nx.set_edge_attributes(graph, scale, 'traffic')
        sim = Influence(graph, model='voter', initial_state={0: 1, 1: 0, 2: 0, 3: 0},
                        steps=50, seed=2, edge_fields={'strength': 'traffic'}, _prepare_plots=False)
        curves.append(sim.run_single_sim())
    assert curves[0] == curves[1]


def test_strength_shared_with_cost():
    graph = nx.Graph()
    graph.add_edge(0, 1, price=100)
    graph.add_edge(2, 3, price=99)
    fields = {'strength': 'price', 'cost': 'price'}
    score = vertex_score(graph, 0, 'eigenvector', fields)
    assert math.isclose(score, 1 / math.sqrt(2))
    for method in ['eig_node', 'ns_node']:
        assert run_attack_method(graph, method, 1, edge_fields=fields) == [0]
    assert graph[0][1]['price'] == 100


def main():
    test_strength_shared_with_cost()
    test_signed_resistance_units()
    test_resistance_probe_units()
    test_replacement_estimate_units()
    test_mixed_strength_types()
    test_neighbor_strength()
    test_large_strength_rankings()
    test_voter_units()
    test_fixed_width_fields()
    test_small_natural_connectivity()
    test_small_improvements()
    test_rewiring_units()
    test_efficiency_units()
    test_small_odd_walks()
    test_conductance_units()
    test_unsigned_conductance()
    test_strength_units()
    test_odd_walk_support()


if __name__ == '__main__':
    main()
