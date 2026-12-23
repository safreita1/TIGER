"""The same graph and options must give the same score in every interface."""

import math

import networkx as nx
import numpy as np
import pytest

from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense
from graph_tiger.evaluation import evaluate
from graph_tiger.measures import get_measures, num_spanning_trees, run_measure
from graph_tiger.optimization import optimize


def test_named_degrees():
    graph = nx.Graph()
    graph.add_weighted_edges_from([('a', 'b', 2), ('b', 'c', 3)], weight='count')
    graph.add_node('d')
    fields = {'strength': 'count'}
    options = dict(degree=dict(node='b'), weighted_degree=dict(node='b'),
                   edge_degree=dict(edge=('b', 'a')), weighted_edge_degree=dict(edge=('b', 'a')))
    expected = dict(degree=2, weighted_degree=5, edge_degree=1, weighted_edge_degree=3)
    scaled = dict(degree=2/3, weighted_degree=5/12, edge_degree=1/4, weighted_edge_degree=3/16)
    for name, settings in options.items():
        assert run_measure(graph, name, edge_fields=fields, **settings) == expected[name]
        if name.startswith('weighted_'):
            settings['weight_bound'] = 4
        settings['normalized'] = True
        assert math.isclose(run_measure(graph, name, edge_fields=fields, **settings), scaled[name])
    result = evaluate(graph, metrics=list(options), measure_options=options, edge_fields=fields)
    assert result['scores'] == scaled
    # Existing objectives and saved plans keep the original centrality convention.
    assert run_measure(graph, 'vertex_score', kind='degree', node='b', edge_fields=fields) == 5/3
    assert run_measure(graph, 'edge_score', kind='degree', edge=('a', 'b'), edge_fields=fields) == 3
    assert run_measure(graph, 'degree', node='absent') is None
    assert run_measure(graph, 'edge_degree', edge=('a', 'd')) is None
    assert run_measure(nx.empty_graph(1), 'degree', node=0) == 0
    assert run_measure(nx.empty_graph(1), 'degree', node=0, normalized=True) is None
    assert run_measure(nx.path_graph(2), 'edge_degree', edge=(0, 1), normalized=True) is None


def test_named_endpoint_scores():
    # The reverse arc counts as a separate connection. Only a -> b is excluded from edge degree.
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([('a', 'b', 4), ('b', 'a', 1), ('b', 'c', 3), ('d', 'a', 2)])
    fields = {'strength': 'weight'}
    for direction, counts, weights in [('in', (2, 1), (3, 4)), ('out', (1, 2), (4, 4)),
                                       ('total', (3, 3), (7, 8))]:
        factor = 2 if direction == 'total' else 1
        for prefix, pair, bound in [('', counts, 1), ('weighted_', weights, 4)]:
            a, b = pair
            limit = 3 * factor * bound
            options = dict(direction=direction, edge_fields=fields)
            scale = dict(normalized=True)
            if prefix:
                scale['weight_bound'] = bound
            assert run_measure(graph, prefix + 'degree', node='a', **options) == a
            assert math.isclose(run_measure(graph, prefix + 'degree', node='a', **options, **scale), a / limit)
            for suffix, value, divisor in [('', a + b - factor * bound, 2 * limit - factor * bound),
                                           ('_sum', a + b, 2 * limit), ('_product', a * b, limit ** 2),
                                           ('_min', min(a, b), limit), ('_max', max(a, b), limit)]:
                name = prefix + 'edge_degree' + suffix
                assert run_measure(graph, name, edge=('a', 'b'), **options) == value
                scaled = run_measure(graph, name, edge=('a', 'b'), **options, **scale)
                assert math.isclose(scaled, value / divisor), (name, direction)

    graph['a']['b']['weight'] = 1e308
    assert run_measure(graph, 'weighted_edge_degree', edge=('a', 'b'), edge_fields=fields) == 7
    assert run_measure(graph, 'weighted_edge_degree', edge_fields=fields)['a', 'b'] == 7
    assert run_measure(graph, 'weighted_edge_degree_product', edge=('a', 'b'), edge_fields=fields,
                       weight_bound=1e308, normalized=True) == (1/6) ** 2


def test_named_centralities():
    # On a square, opposite nodes split their shortest paths equally between two routes.
    graph = nx.cycle_graph(4)
    expected = dict(core_number=2, pagerank=.25, harmonic=2.5, eigenvector=.5,
                    katz=.5, betweenness=1/6, edge_betweenness=1/3)
    for name, value in expected.items():
        target = dict(edge=(0, 1)) if name == 'edge_betweenness' else dict(node=0)
        assert math.isclose(run_measure(graph, name, raw=True, **target), value), name
    assert run_measure(graph, 'betweenness', node=0, normalized=False) == .5
    assert run_measure(graph, 'edge_betweenness', edge=(1, 0), normalized=False) == 2


def test_degree_plan_replay():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 1, 'traffic')
    options = dict(weighted_degree=dict(node=0, normalized=True, weight_bound=4),
                   degree=dict(node=0), edge_degree=dict(edge=(0, 1)))
    settings = dict(measure_options=options, edge_fields={'strength': 'traffic'})
    plan = optimize(graph, 'add_edge', 1, 'weighted_degree', 'maximize',
                    edge_attributes={'traffic': 3}, **settings)
    assert plan['before'] == 1/12 and plan['after'] == 1/3
    scores = evaluate(graph, plan, metrics=list(options))['scores']
    assert scores == dict(weighted_degree=1/3, degree=2, edge_degree=2)
    assert graph.degree[0] == 1
    with np.testing.assert_raises_regex(ValueError, 'weight_bound'):
        optimize(graph, 'add_edge', 1, 'weighted_degree', 'maximize',
                 edge_attributes={'traffic': 5}, **settings)


def test_measure_variants():
    graph = nx.cycle_graph(4)
    assert math.isclose(num_spanning_trees(graph, log=True, raw=True), math.log(4))
    cases = [
        ('number_spanning_trees', dict(log=True), 'log_spanning_trees', math.log(4)),
        ('effective_resistance', dict(source=0, target=1), 'pair_resistance', .75),
        ('algebraic_connectivity', dict(laplacian='normalized'), 'normalized_laplacian_connectivity', 1),
        ('spectral_gap', dict(relative=True), 'relative_spectral_gap', 1),
        ('reachable_pairs', dict(normalized=True), 'reachable_pair_fraction', 1),
        ('largest_connected_component', dict(normalized=True), 'largest_component_fraction', 1)]
    for name, options, alias, expected in cases:
        settings = {name: options}
        assert alias not in get_measures(include_options=True)
        assert math.isclose(run_measure(graph, name, raw=True, **options), expected)
        with np.testing.assert_raises(ValueError):
            run_measure(graph, alias, raw=True, **options)
        scores = evaluate(graph, metrics=settings)['scores']
        assert set(scores) == {name}
        assert all(math.isclose(value, expected) for value in scores.values())
        plan = optimize(graph, 'add_edge', 1, name, 'maximize', measure_options=settings, spend='exact')
        assert math.isclose(plan['before'], expected)
        assert math.isclose(evaluate(graph, plan, metrics=name)['scores'][name], plan['after'])
        sim = Attack(graph, runs=1, steps=0, robust_measure=name, measure_options={name: options}, raw=True)
        assert math.isclose(sim.run_simulation()[0], expected)


def test_measure_validation():
    graph = nx.path_graph(4)
    for name, options, error in [
            ('diameter', dict(normlized=True), TypeError),
            ('diameter', dict(k=1), ValueError),
            ('diameter', dict(log=True), ValueError),
            ('number_spanning_trees', dict(log='yes'), TypeError),
            ('number_spanning_trees', dict(log=True, k=2), ValueError),
            ('number_spanning_trees', dict(weight_unit=1), ValueError),
            ('log_spanning_trees', dict(log=False), ValueError),
            ('algebraic_connectivity', dict(laplacian=True), TypeError),
            ('algebraic_connectivity', dict(laplacian='scaled'), ValueError),
            ('effective_resistance', dict(source=0), ValueError),
            ('pair_resistance', {}, ValueError),
            ('vertex_score', dict(node=0), TypeError),
            ('vertex_score', dict(node=0, kind=1), TypeError),
            ('vertex_score', dict(node=0, kind='pagerank', alpha=1), ValueError),
            ('vertex_score', dict(node=0, kind='eigenvector', tol=0), ValueError),
            ('degree', dict(node=None), TypeError),
            ('weighted_degree', dict(node=0, weight_bound=2), ValueError),
            ('degree', dict(node=0, normalized=True, weight_bound=2), ValueError),
            ('pagerank', dict(node=0, kind='degree'), ValueError),
            ('edge_degree', dict(node=0), TypeError),
            ('edge_degree', dict(edge='01'), TypeError),
            ('weighted_edge_degree', dict(edge=None), TypeError),
            ('edge_betweenness', dict(edge=(0, 1, 2)), TypeError),
            ('edge_betweenness', dict(edge=(0, 1), endpoints=True), ValueError),
            ('subgraph_size', dict(kind='truss', k=1), ValueError),
            ('disjoint_paths', dict(source=0, target=1, kind='both'), ValueError),
            ('component_count', dict(alpha=.1), ValueError),
            ('diameter', dict(timeout=True), TypeError),
            ('spectral_gap', dict(relative=True, normalized=True), ValueError)]:
        settings = {name: options}
        with np.testing.assert_raises(error):
            run_measure(graph, name, **options)
        with np.testing.assert_raises(error):
            evaluate(graph, metrics=name, measure_options=settings)
        with np.testing.assert_raises(error):
            optimize(graph, 'add_edge', 1, name, 'maximize', measure_options=settings)
        with np.testing.assert_raises(error):
            Attack(graph, robust_measure=name, measure_options=settings)
    for name, target in [('pagerank', 'node'), ('edge_betweenness', 'edge')]:
        with np.testing.assert_raises_regex(TypeError, name + '.*' + target):
            evaluate(graph, metrics=name)
    with np.testing.assert_raises(TypeError):
        num_spanning_trees(graph, normlized=True)
    with np.testing.assert_raises(TypeError):
        run_measure(graph, 'resistance_decrease')
    with np.testing.assert_raises(ValueError):
        run_measure(graph, 'diameter', reference=graph)
    with np.testing.assert_raises(TypeError):
        run_measure(graph, 'operating_fraction', reference=1)
    with np.testing.assert_raises(TypeError):
        run_measure(graph, 'diameter', raw='false')
    with np.testing.assert_raises(ValueError):
        evaluate(graph, metrics='diameter', measure_options={'diamter': {'normalized': True}})


def test_reference_scores():
    reference = nx.path_graph(4)
    graph = nx.cycle_graph(4)
    assert run_measure(graph, 'reachable_pairs') == 6
    assert run_measure(graph, 'component_count') == 1
    assert math.isclose(run_measure(graph, 'resistance_decrease', reference=reference), 5)
    assert run_measure(graph, 'operating_fraction', reference=reference) == 1
    assert 'resistance_decrease' in get_measures(include_options=True)


def test_every_scalar_on_one_graph():
    # K4 minus one edge has eight spanning trees and one nonadjacent pair.
    graph = nx.complete_graph(4)
    graph.remove_edge(0, 3)
    nx.set_edge_attributes(graph, 2, 'seats')
    fields = {'capacity': 'seats'}
    options = dict(vertex_score=dict(node=1, kind='degree'), edge_score=dict(edge=(0, 1), kind='degree'),
                   eccentricity=dict(node=0), specified_pair_reachability=dict(pairs=[(0, 3)]),
                   disjoint_paths=dict(source=0, target=3), alternative_betweenness=dict(node=1, k=2),
                   triangle_support=dict(edge=(0, 1)), fault_tolerant_routes=dict(hops=2, failures=1),
                   subgraph_size=dict(kind='core', k=2), boundary_size=dict(group=[0, 1]),
                   modularity=dict(communities=[[0, 1], [2, 3]]))
    for name in ('degree', 'weighted_degree', 'eigenvector', 'katz', 'pagerank', 'harmonic',
                 'betweenness', 'core_number'):
        options[name] = dict(node=1)
    options['edge_betweenness'] = dict(edge=(0, 1))
    for name in ('k_core_size', 'k_shell_size', 'k_truss_size', 'k_vertex_connected_size', 'k_edge_connected_size'):
        options[name] = dict(k=2)
    for name in ('node_disjoint_paths', 'edge_disjoint_paths'):
        options[name] = dict(source=0, target=3)
    for prefix in ('edge_degree', 'weighted_edge_degree'):
        for suffix in ('', '_product', '_sum', '_min', '_max'):
            options[prefix + suffix] = dict(edge=(0, 1))
    for name in ('requested', 'delivered', 'lost_demand', 'reachable_demand', 'delivery_fraction'):
        options[name] = dict(trips=[(0, 3, 5)])
    comparisons = {'reference_pair_fraction', 'reachable_pair_retention', 'reference_efficiency_ratio',
                   'operating_fraction', 'operating_edge_fraction', 'available_capacity_fraction',
                   'resistance_decrease', 'detour_fraction', 'retained_efficiency'}
    names = get_measures(include_options=True)
    assert set(options).issubset(names)
    scores = evaluate(graph, metrics=names, measure_options=options, edge_fields=fields)['scores']
    for name in names:
        settings = options.get(name, {})
        base = graph if name in comparisons else None
        score = run_measure(graph, name, raw=True, reference=base, edge_fields=fields, **settings)
        assert math.isclose(score, scores[name], abs_tol=1e-12), name
        plan = optimize(graph, 'add_edge', 0, name, 'maximize', measure_options={name: settings},
                        edge_fields=fields, edge_attributes={'seats': 2})
        assert math.isclose(plan['before'], score, abs_tol=1e-12), name
        for cls in (Attack, Defense, Cascading):
            args = {} if cls is Attack else {'k_a': 0}
            sim = cls(graph, runs=1, steps=0, attack=None, robust_measure=name, edge_fields=fields,
                      measure_options={name: settings}, raw=True, **args)
            assert math.isclose(sim.run_simulation()[0], score, abs_tol=1e-12), (cls, name)
    expected = dict(reachable_pairs=6, number_spanning_trees=8, delivered=2, requested=5, delivery_fraction=.4, lost_demand=3,
                    disjoint_paths=2, reachable_pair_retention=1, boundary_size=3, resistance_decrease=0)
    for name, value in expected.items():
        assert math.isclose(scores[name], value), name
    assert math.isclose(run_measure(graph, 'number_spanning_trees', log=True, raw=True), math.log(8))
    assert math.isclose(run_measure(graph, 'effective_resistance', source=0, target=3), 1)


def test_log_tree_updates_and_limits():
    graph = nx.cycle_graph(4)
    nx.set_edge_attributes(graph, 3., 'g')
    fields = dict(conductance='g')
    name = 'number_spanning_trees'
    settings = dict(log=True, normalized=True, weight_unit=3.)
    with np.testing.assert_raises(ValueError):
        run_measure(graph, name, edge_fields=fields, log=True, normalized=True, weight_unit=0)
    plan = optimize(graph, 'add_edge', 1, name, 'maximize', edge_fields=fields,
                    measure_options={name: settings}, edge_attributes={'g': 3.},
                    numerics={'update': 'low_rank'})
    assert math.isclose(plan['before'], math.log(4) / 4)
    assert math.isclose(plan['after'], math.log(8) / 4)
    assert plan['metadata']['fallbacks'] == 0 and plan['metadata']['updates'] > 0
    assert math.isclose(evaluate(graph, plan, metrics=name)['scores'][name], plan['after'])
    assert run_measure(nx.Graph(), name, log=True) is None
    assert run_measure(nx.empty_graph(2), name, log=True) == -math.inf
    assert run_measure(nx.empty_graph(1), name, log=True) == 0
    # The count exceeds the largest representable float.
    assert math.isclose(run_measure(nx.complete_graph(160), name, log=True, raw=True), 158 * math.log(160))


def test_simulation_measure_settings():
    graph = nx.path_graph(4)
    for cls in (Attack, Defense, Cascading):
        args = dict(runs=1, steps=1, attack=None, raw=True)
        if cls is not Attack:
            args['k_a'] = 0
        assert cls(graph, robust_measure='reachable_pairs', **args).run_simulation()[0] == 6
        assert cls(graph, robust_measure='operating_fraction', **args).run_simulation()[0] == 1
        with np.testing.assert_raises(TypeError):
            cls(graph, robust_measure='diameter', measure_options={'diameter': {'normlized': True}}, **args)
        with np.testing.assert_raises(TypeError):
            cls(graph, robust_mesure='diameter', **args)


def test_option_errors_before_running():
    from graph_tiger.attacks import run_attack_method
    from graph_tiger.structure import vertex_score

    graph = nx.path_graph(4)

    def unexpected(history):
        raise AssertionError('a trial ran before option validation')

    with np.testing.assert_raises_regex(TypeError, 'normalized'):
        evaluate(graph, metrics='diameter', trials=2, reducers={'check': unexpected},
                 measure_options={'diameter': {'normlized': True}})
    with np.testing.assert_raises_regex(TypeError, 'alpha'):
        vertex_score(graph, 99, 'pagerank', alpha='bad')
    with np.testing.assert_raises(ValueError):
        run_attack_method(graph, 'id_node', approx=2)
    with np.testing.assert_raises(ValueError):
        Cascading(graph, model='crucitti', attack=None, k_a=0, robust_measure='diameter')
    with pytest.warns(FutureWarning):
        assert run_measure(graph, 'diameter', use_gpu=False) == 3
    with pytest.warns(UserWarning):
        assert run_measure(graph, 'effective_resistance', k=1) == 0


def main():
    test_named_degrees()
    test_named_endpoint_scores()
    test_named_centralities()
    test_degree_plan_replay()
    test_option_errors_before_running()
    test_every_scalar_on_one_graph()
    test_log_tree_updates_and_limits()
    test_simulation_measure_settings()
    test_measure_variants()
    test_measure_validation()
    test_reference_scores()


if __name__ == '__main__':
    main()
