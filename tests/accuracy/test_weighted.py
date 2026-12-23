"""Independent numerical checks for methods using edge attributes."""

from itertools import combinations
import math

import networkx as nx
import numpy as np
import pytest

from graph_tiger.attacks import run_attack_method
from graph_tiger.defenses import run_defense_method
from graph_tiger.edge_manipulation import spectral_candidates
from graph_tiger.evaluation import evaluate
from graph_tiger.indices import natural_bounds, resistance_bounds, resistance_estimates
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize
from graph_tiger.structure import alternative_betweenness, edge_score, vertex_score


def matrix_scores(graph, fields):
    """Dense reference calculations on small graphs. The first node roots directed trees."""
    n = len(graph)
    adjacency = nx.to_numpy_array(graph, weight=fields.get('strength'))
    matrix = nx.to_numpy_array(graph, weight=fields.get('conductance'))
    laplacian = np.diag(matrix.sum(axis=0)) - matrix
    paths = np.asarray(nx.floyd_warshall_numpy(graph, weight=fields.get('distance')))[~np.eye(n, dtype=bool)]
    connected = np.isfinite(paths).all()
    scores = dict(diameter=paths.max() if connected else None,
                  average_distance=paths.mean() if connected else None,
                  average_inverse_distance=np.mean(1 / paths),
                  number_spanning_trees=np.linalg.det(laplacian[1:, 1:]))
    if graph.is_directed():
        scores['spectral_radius'] = max(abs(np.linalg.eigvals(adjacency)))
    else:
        spectrum = np.linalg.eigvalsh(adjacency)
        positive = np.linalg.eigvalsh(laplacian)[1:]
        scores.update(spectral_radius=spectrum[-1], spectral_gap=spectrum[-1] - spectrum[-2],
                      natural_connectivity=np.log(np.mean(np.exp(spectrum))),
                      algebraic_connectivity=positive[0] if connected else 0,
                      effective_resistance=n * sum(1 / positive) if connected else np.inf)
    return scores


def test_weighted_spectra_and_distances():
    fields = dict(strength='s', conductance='g', distance='t')
    for n in [5, 9, 103]:
        graph = nx.path_graph(n)
        graph.add_edge(0, n - 1)
        for u, v in graph.edges:
            graph[u][v].update(s=1 + u % 4, g=.5 + (v % 5), t=1 + (u + v) % 3, weight=50)
        expected = matrix_scores(graph, fields)
        scores = evaluate(graph, metrics=list(expected), edge_fields=fields)['scores']
        for name, value in expected.items():
            assert math.isclose(scores[name], value, rel_tol=1e-7), (n, name)
            assert math.isclose(run_measure(graph, name, raw=True, edge_fields=fields), value, rel_tol=1e-7)
        lo, hi = natural_bounds(graph, 3, edge_fields=fields)
        assert lo <= expected['natural_connectivity'] <= hi
        lo, hi = resistance_bounds(graph, 3, edge_fields=fields)
        assert lo <= expected['effective_resistance'] <= hi
        assert math.isclose(run_measure(graph, 'spectral_radius', raw=True), 2)
        assert run_measure(graph, 'diameter', timeout=5, edge_fields=fields) == expected['diameter']


def test_weighted_normalization():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 2, 'x')
    fields = dict(distance='x', conductance='x', strength='x')
    expected = dict(node_connectivity=1 / 3, edge_connectivity=1 / 3, largest_connected_component=1,
                    effective_resistance=5 / 6, number_spanning_trees=math.log(8) / 4,
                    average_vertex_betweenness=1 / 3, average_edge_betweenness=5 / 9)
    options = {name: {'normalized': True} for name in expected}
    options['number_spanning_trees']['log'] = True
    scores = evaluate(graph, metrics=list(expected), edge_fields=fields, measure_options=options)['scores']
    for name, value in expected.items():
        assert math.isclose(scores[name], value), name
    # A weighted tree sum can be below one. Its logarithm is still a valid score.
    light = nx.path_graph(4)
    nx.set_edge_attributes(light, 0.25, 'x')
    name = 'number_spanning_trees'
    plan = optimize(light, 'add_edge', 1, name, 'maximize', edge_fields={'conductance': 'x'},
                    edge_attributes={'x': 0.25}, measure_options={name: dict(normalized=True, log=True)},
                    numerics={'update': 'low_rank'})
    assert math.isclose(plan['after'], math.log(4 * 0.25 ** 3) / 4)
    assert plan['metadata']['fallbacks'] == 0
    for name, divisor in [('average_vertex_betweenness', 3), ('average_edge_betweenness', 6)]:
        args = dict(k=2, seed=7, edge_fields=fields, raw=True)
        assert math.isclose(run_measure(graph, name, normalized=True, **args),
                            run_measure(graph, name, **args) / divisor)
    for name in ['diameter', 'average_distance', 'spectral_radius', 'natural_connectivity']:
        with np.testing.assert_raises_regex(ValueError, 'unweighted'):
            run_measure(graph, name, normalized=True, edge_fields=fields)
        assert run_measure(graph, name, normalized=True, edge_fields={'conductance': 'x'}) == run_measure(
            graph, name, normalized=True)
    graph.remove_edge(0, 1)
    with np.testing.assert_raises_regex(ValueError, 'unweighted'):
        evaluate(graph, metrics='diameter', edge_fields=fields, measure_options={'diameter': {'normalized': True}})


def test_weighted_shortlists_and_updates():
    graph = nx.path_graph(7)
    graph.add_edge(1, 5)
    for u, v in graph.edges:
        graph[u][v]['x'] = u + v + 1
    fields = {'conductance': 'x', 'strength': 'x', 'distance': 'x'}

    def attributes(u, v):
        return {'x': 4 + (u * v) % 5}

    options = dict(edge_fields=fields, edge_attributes=attributes, seed=23)
    for name, log in [('effective_resistance', False), ('number_spanning_trees', True),
                      ('number_spanning_trees', False)]:
        direction = 'minimize' if name == 'effective_resistance' else 'maximize'
        for action, mode in [('add_edge', None), ('remove_edge', None), ('rewire_edge', 'fixed_endpoint')]:
            args = (graph, action, 1, {name: dict(log=True)} if log else name, direction)
            exact = optimize(*args, mode=mode, connectivity='require', **options)
            update = optimize(*args, mode=mode, connectivity='require', numerics={'update': 'low_rank'}, **options)
            assert math.isclose(exact['after'], update['after'], rel_tol=1e-8)
            if action == 'add_edge':
                assert update['metadata']['updates'] > 0
                screen = {'method': 'probes', 'keep': 4, 'probes': 8}
                plan = optimize(*args, numerics={'screen': screen, 'update': 'low_rank'}, **options)
                value = evaluate(graph, plan, metrics=name)['scores'][name]
                assert math.isclose(plan['after'], value)
                if log or name == 'effective_resistance':
                    settings = dict(log=True, normalized=True) if log else dict(normalized=True)
                    scaled = optimize(graph, action, 1, {name: settings}, direction,
                                      numerics={'screen': screen, 'update': 'low_rank'}, **options)
                    divisor = 21 if name == 'effective_resistance' else 7
                    assert scaled['metadata']['updates'] > 0 and not scaled['metadata']['fallbacks']
                    assert math.isclose(scaled['after'], value / divisor)
                    assert math.isclose(evaluate(graph, scaled, metrics=name)['scores'][name], scaled['after'])

    for name in ['natural_connectivity', 'spectral_gap', 'spectral_radius', 'algebraic_connectivity']:
        screen = {'method': 'first_order', 'keep': 4}
        plan = optimize(graph, 'add_edge', 1, name, 'maximize', numerics={'screen': screen}, **options)
        assert math.isclose(evaluate(graph, plan, metrics=name)['scores'][name], plan['after'])
    for method, action, mode, name in [('edgerewire', 'rewire_edge', 'degree_preserving', 'algebraic_connectivity'),
                                        ('miobi', 'add_edge', None, 'natural_connectivity')]:
        plan = optimize(graph, action, 2, name, 'maximize', method=method, mode=mode, **options)
        assert plan['after'] > plan['before']
        assert math.isclose(evaluate(graph, plan, metrics=name)['scores'][name], plan['after'])

    proposals = spectral_candidates(graph, modes=2, minimum_degree=1,
                                    edge_fields=fields, edge_attributes=attributes)
    assert proposals['replacements']
    for move in proposals['replacements']:
        assert move['attributes'] == [attributes(*move['added'][0])]


def test_weighted_probes_and_resistance_change():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 2., 'g')
    fields = {'conductance': 'g'}
    estimate = resistance_estimates(graph, [(0, 3)], probes=2048, modes=3, seed=21,
                                    edge_fields=fields, edge_attributes={'g': 4})
    # On a path, series resistances add. A new link multiplies tree weight by 1 + g R.
    assert math.isclose(estimate['total'], 5)
    assert math.isclose(estimate['resistance'][0], 1.5, rel_tol=.08)
    assert math.isclose(estimate['log_tree_gain'][0], math.log(7), rel_tol=.08)
    move = {'added': [(0, 3)], 'attributes': [{'g': 4}]}
    scores = evaluate(graph, {'actions': [move]}, edge_fields=fields,
                      metrics=['effective_resistance', 'resistance_decrease'])['scores']
    assert math.isclose(scores['resistance_decrease'], 5 - scores['effective_resistance'])
    assert math.isclose(estimate['decrease'][0], scores['resistance_decrease'], rel_tol=.08)


@pytest.mark.quick
def test_weighted_paths_and_rankings():
    graph = nx.complete_graph(3)
    graph[0][1].update(length=1, flow=1)
    graph[1][2].update(length=1, flow=4)
    graph[0][2].update(length=4, flow=2)
    fields = {'distance': 'length', 'strength': 'flow'}
    assert vertex_score(graph, 1, 'betweenness', edge_fields=fields) == 1
    assert edge_score(graph, (0, 1), 'degree', edge_fields=fields) == 6
    assert alternative_betweenness(graph, 1, k=1, edge_fields=fields) == 1
    assert alternative_betweenness(graph, 1, k=1, q=3, seed=1, edge_fields=fields) == 1
    assert run_attack_method(graph, 'ib_node', k=1, edge_fields=fields) == [1]
    assert run_attack_method(graph, 'netmelt_edge', k=1, edge_fields=fields) == [(1, 2)]
    result = evaluate(graph, metrics=['boundary_size', 'edge_expansion', 'eccentricity'], edge_fields=fields,
                      measure_options={'boundary_size': {'group': [0]}, 'eccentricity': {'node': 0}})
    assert result['scores'] == {'boundary_size': 3, 'edge_expansion': 3, 'eccentricity': 2}

    graph = nx.path_graph(8)
    nx.set_edge_attributes(graph, 2, 'flow')
    fields = {'strength': 'flow'}
    options = dict(edge_fields=fields, edge_attributes=lambda u, v: {'flow': 100 if (u, v) == (0, 7) else 1})
    assert run_defense_method(graph, 'add_edge_netgel', k=1, **options)['added'] == [(0, 7)]
    matrix = nx.to_numpy_array(graph, weight='flow')
    _, vectors = np.linalg.eigh(matrix)
    x = vectors[:, -1]
    scores = {(u, v): x[u] * x[v] * options['edge_attributes'](u, v)['flow']
              for u, v in combinations(graph, 2) if not graph.has_edge(u, v)}
    chosen = run_defense_method(graph, 'add_edge_netgel', k=3, **options)['added']
    np.testing.assert_allclose([scores[e] for e in chosen], sorted(scores.values(), reverse=True)[:3])


def test_priced_degree_preserving_swaps():
    graph = nx.path_graph(8)
    graph.add_edges_from([(1, 5), (1, 3), (0, 6)])

    def score(g):
        incidence = nx.incidence_matrix(g, oriented=True).toarray()
        weights = [d['flow'] for _, _, d in g.edges(data=True)]
        return np.linalg.eigvalsh((incidence * weights) @ incidence.T)[1]

    def cost(u, v):
        return dict(flow=1 + (u + v) / 10, price=1 + u * v % 3)

    for u, v in graph.edges:
        graph[u][v].update(cost(u, v))
    options = dict(mode='degree_preserving', method='edgerewire', budget_unit='cost',
                   edge_fields={'conductance': 'flow', 'cost': 'price'}, edge_attributes=cost)
    for budget in [1, 4, 9]:
        plan = optimize(graph, 'rewire_edge', budget, 'algebraic_connectivity', 'maximize', **options)
        current = graph.copy()
        spent = 0
        for move in plan['actions']:
            before = score(current)
            current.remove_edges_from(move['removed'])
            for (u, v), data in zip(move['added'], move['attributes']):
                assert data == cost(u, v)
                current.add_edge(u, v, **data)
                spent += data['price']
            assert dict(current.degree()) == dict(graph.degree())
            assert nx.is_connected(current) and score(current) > before
        assert spent <= budget and bool(spent) == (budget > 1)
        assert math.isclose(score(current), plan['after'], rel_tol=1e-9)


def main():
    test_weighted_spectra_and_distances()
    test_weighted_normalization()
    test_weighted_shortlists_and_updates()
    test_priced_degree_preserving_swaps()
    test_weighted_probes_and_resistance_change()
    test_weighted_paths_and_rankings()


if __name__ == '__main__':
    main()
