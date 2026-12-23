"""Small graph checks for comparisons with a fixed population or weight scale."""

import math

import networkx as nx
import numpy as np

from graph_tiger.evaluation import evaluate
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize


def test_fixed_weight_bounds():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 2, 'x')
    fields = dict(distance='x', conductance='x', strength='x')
    options = dict(edge_fields=fields, normalized=True, raw=True)
    for name in ('diameter', 'average_distance', 'spectral_radius', 'natural_connectivity',
                 'algebraic_connectivity'):
        for cap in [None, 0, -1, 1, math.nan, math.inf, True]:
            with np.testing.assert_raises(ValueError):
                run_measure(graph, name, weight_bound=cap, **options)
        value = run_measure(graph, name, weight_bound=4, **options)
        if name == 'natural_connectivity':
            raw = run_measure(graph, name, edge_fields=fields, raw=True)
            assert math.isclose(value, raw / math.log((math.exp(12) + 3 * math.exp(-4)) / 4))
        else:
            assert math.isclose(value, run_measure(graph, name, normalized=True, raw=True) / 2)
    assert all(data == {'x': 2} for _, _, data in graph.edges(data=True))
    for strength in [1e-9, 0.1, 1, 3, 400]:
        graph = nx.complete_graph(4)
        nx.set_edge_attributes(graph, strength, 'x')
        for name in ['natural_connectivity', 'algebraic_connectivity', 'spectral_radius']:
            assert math.isclose(run_measure(graph, name, weight_bound=strength, **options), 1)
    with np.testing.assert_raises(ValueError):
        run_measure(graph, 'diameter', weight_bound=500)


def test_reference_and_relative_scores():
    graph = nx.complete_graph(4)
    nx.set_edge_attributes(graph, 2, 'x')
    fields = dict(distance='x', strength='x', conductance='x')
    options = dict(spectral_gap=dict(normalized=True),
                   average_inverse_distance=dict(normalized=True, ideal_efficiency=1),
                   average_clustering_coefficient=dict(normalized=True, weight_bound=4),
                   number_spanning_trees=dict(log=True, normalized=True, weight_unit=2),
                   relative_gap=dict(measure='spectral_gap', relative=True),
                   scaled_laplacian=dict(measure='algebraic_connectivity', laplacian='normalized'),
                   relative_conductance=dict(weight_bound=4))
    expected = dict(spectral_gap=1, average_inverse_distance=0.5, average_clustering_coefficient=0.5,
                    number_spanning_trees=math.log(16) / 4, relative_gap=4 / 3,
                    relative_conductance=0.5, scaled_laplacian=4 / 3)
    scores = evaluate(graph, metrics=list(expected), measure_options=options, edge_fields=fields)['scores']
    for key, value in expected.items():
        assert math.isclose(scores[key], value), key
    assert evaluate(nx.empty_graph(3), metrics={'spectral_gap': dict(relative=True)})['scores']['spectral_gap'] is None
    with np.testing.assert_raises(ValueError):
        run_measure(graph, 'average_inverse_distance', normalized=True, ideal_efficiency=0)


def test_normalized_spectral_gap():
    from graph_tiger.measures import spectral_gap

    name = 'spectral_gap'
    options = dict(normalized=True, raw=True)
    for graph, expected in [(nx.complete_graph(2), 1), (nx.complete_graph(4), 1),
                            (nx.cycle_graph(4), 3 / 4), (nx.star_graph(4), 4 / 5),
                            (nx.disjoint_union(nx.path_graph(2), nx.path_graph(2)), 0)]:
        assert math.isclose(spectral_gap(graph, **options), expected, abs_tol=1e-14)
        assert math.isclose(run_measure(graph, name, **options), expected, abs_tol=1e-14)

    for n in (0, 1, 5):
        graph = nx.empty_graph(n)
        assert run_measure(graph, name, **options) is None
        assert run_measure(graph, name) == 0
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 0., 's')
    assert spectral_gap(graph, edge_fields={'strength': 's'}, **options) is None
    for invalid in (nx.DiGraph(graph), nx.MultiGraph(graph), nx.Graph([(0, 0)])):
        with np.testing.assert_raises(ValueError):
            spectral_gap(invalid, **options)
    with np.testing.assert_raises(ValueError):
        run_measure(graph, name, edge_fields={'strength': 's'}, weight_bound=1, **options)

    graph = nx.complete_graph(4)
    nx.set_edge_attributes(graph, 1e308, 's')
    scores = evaluate(graph, edge_fields={'strength': 's'}, metrics={
        name: dict(normalized=True), 'relative_gap': dict(measure=name, relative=True)})['scores']
    assert math.isclose(scores[name], 1)
    assert math.isclose(scores['relative_gap'], 4 / 3)

    for n in (5, 99, 100, 101):
        graph = nx.path_graph(n)
        weights = {(u, v): 1 + u % 3 for u, v in graph.edges()}
        nx.set_edge_attributes(graph, weights, 's')
        second, first = np.linalg.eigvalsh(nx.to_numpy_array(graph, weight='s'))[-2:]
        expected = (n - 1) / n * (1 - second / first)
        for scale in (1e-12, 1., 1e12):
            scaled = {e: w * scale for e, w in weights.items()}
            nx.set_edge_attributes(graph, scaled, 's')
            result = run_measure(graph, name, edge_fields={'strength': 's'}, **options)
            assert 0 <= result <= 1 and math.isclose(result, expected, abs_tol=1e-12)
            assert nx.get_edge_attributes(graph, 's') == scaled


def test_normalized_gap_screen_and_replay():
    graph = nx.complete_bipartite_graph(2, 4)
    graph.remove_edge(0, 2)
    name = 'spectral_gap'
    options = {name: dict(normalized=True)}
    screen = dict(screen=dict(method='first_order', keep=1))
    # The raw gap favors the link between the two hubs. Normalization favors restoring K2,4.
    raw = optimize(graph, 'add_edge', 1, name, 'maximize', numerics=screen)
    assert raw['actions'][0]['added'] == [(0, 1)]
    for numerics in [None, screen]:
        plan = optimize(graph, 'add_edge', 1, name, 'maximize', numerics=numerics, measure_options=options)
        assert plan['actions'][0]['added'] == [(0, 2)]
        assert math.isclose(plan['after'], 5 / 6)
        assert math.isclose(evaluate(graph, plan, metrics=name)['scores'][name], 5 / 6)
    for scale in [1e-300, 1e308]:
        nx.set_edge_attributes(graph, scale, 's')
        plan = optimize(graph, 'add_edge', 1, name, 'maximize', numerics=screen, measure_options=options,
                        edge_fields={'strength': 's'}, edge_attributes={'s': scale})
        assert plan['actions'][0]['added'] == [(0, 2)]
        assert math.isclose(plan['after'], 5 / 6)


def test_normalized_profiles():
    graph = nx.path_graph(4)
    graph.add_edge(0, 2)
    expected = dict(component_count=0, vertex_integrity=3 / 4, bridges=1 / 4,
                    articulation_points=1 / 4, triangle_support=1 / 2)
    options = {key: dict(normalized=True) for key in expected}
    options['triangle_support']['edge'] = (0, 2)
    assert evaluate(graph, metrics=list(expected), measure_options=options)['scores'] == expected
    graph.remove_edge(2, 3)
    assert evaluate(graph, metrics='component_count', measure_options=options)['scores']['component_count'] == 1 / 3
    assert evaluate(nx.empty_graph(3), metrics='bridges', measure_options=options)['scores']['bridges'] is None


def test_weighted_normalized_replay():
    graph = nx.path_graph(5)
    nx.set_edge_attributes(graph, 2, 'x')
    name = 'natural_connectivity'
    config = dict(edge_fields={'strength': 'x'}, edge_attributes={'x': 3}, seed=7)
    for method in ('joint', 'miobi'):
        plan = optimize(graph, 'add_edge', 1, name, 'maximize', method=method,
                        measure_options={name: dict(normalized=True, weight_bound=3)}, **config)
        result = evaluate(graph, plan, metrics=name)
        assert 0 < plan['before'] < plan['after'] < 1
        assert math.isclose(result['scores'][name], plan['after'])



def test_support_and_strength_conventions():
    graph = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])
    nx.set_edge_attributes(graph, 2, 'x')
    graph[2][3]['x'] = 4
    fields = {'strength': 'x', 'distance': 'x'}
    def scalar(kind, **options):
        return evaluate(graph, metrics='vertex_score', edge_fields=fields, measure_options={
            'vertex_score': dict(node=0, kind=kind, **options)})['scores']['vertex_score']
    assert math.isclose(scalar('strength', normalized=True, weight_bound=4), 1 / 3)
    assert math.isclose(scalar('harmonic', normalized=True), (1 / 2 + 1 / 2 + 1 / 6) / 3)
    assert math.isclose(scalar('harmonic', normalized=True, ideal_efficiency=0.5), 7 / 9)
    assert math.isclose(evaluate(graph, metrics='weighted_transitivity', edge_fields=fields)
                        ['scores']['weighted_transitivity'], 0.5)
    for kind in ['eigenvector', 'katz']:
        total = sum(evaluate(graph, metrics='vertex_score', edge_fields=fields, measure_options={
            'vertex_score': dict(node=i, kind=kind, sum_one=True)})['scores']['vertex_score'] for i in graph)
        assert math.isclose(total, 1)
    graph.remove_edge(2, 3)
    settings = {'triangle_support': dict(edge=(0, 1), normalized=True)}
    assert evaluate(graph, metrics='triangle_support', measure_options=settings)['scores']['triangle_support'] == 0.5


def test_rankings_depend_on_comparator():
    graph = nx.Graph([('A', 'B'), ('B', 'C'), ('C', 'A'), ('C', 'D'), ('A', 'E')])
    scores = []
    for link in [('D', 'E'), ('C', 'E')]:
        changed = graph.copy()
        changed.add_edge(*link)
        row = evaluate(changed, metrics={
            'algebraic_connectivity': dict(normalized=True),
            'scaled_laplacian': dict(measure='algebraic_connectivity', laplacian='normalized')})['scores']
        scores.append(row)
    assert scores[0]['algebraic_connectivity'] > scores[1]['algebraic_connectivity']
    assert scores[0]['scaled_laplacian'] < scores[1]['scaled_laplacian']



def test_service_reference_populations():
    from graph_tiger.service import service_over_time

    graph = nx.path_graph(3)
    graph[0][1]['u'] = 1
    graph[1][2]['u'] = 3
    scores = evaluate(graph, metrics=['operating_edge_fraction', 'available_capacity_fraction'],
                      edge_fields={'capacity': 'u'}, scenarios=[{'remove_edges': [(1, 2)]}])['scores']
    assert scores == dict(operating_edge_fraction=0.5, available_capacity_fraction=0.25)
    assert graph.number_of_edges() == 2
    # First observation starts at disruption. Amounts are totals per interval.
    result = service_over_time([10, 20, 10], [5, 20, 10], 0.8, durations=[2, 1, 1], deadline=1)
    assert result == dict(availability=0.5, recovery_time=2, recovery_ratio=2,
                          unmet_demand=5, unmet_share=0.125)
    result = service_over_time([10, 10], [1, 2], 0.5, deadline=3)
    assert result['recovery_time'] is None and result['recovery_ratio'] is None
    for served in [[1, 1], [11], [-1], [float('nan')]]:
        with np.testing.assert_raises(ValueError):
            service_over_time([10], served, 0.5)


def test_unit_reference_and_screening():
    graph = nx.cycle_graph(4)
    nx.set_edge_attributes(graph, 0.25, 'g')
    opt = {'number_spanning_trees': dict(log=True, normalized=True, weight_unit=.25)}
    plan = optimize(graph, 'add_edge', 1, 'number_spanning_trees', 'maximize', measure_options=opt,
                    edge_fields={'conductance': 'g'}, edge_attributes={'g': .25}, numerics={'update': 'low_rank'})
    assert math.isclose(plan['before'], math.log(4) / 4)
    assert math.isclose(plan['after'], math.log(8) / 4)
    assert math.isclose(evaluate(graph, plan, metrics='number_spanning_trees')['scores']['number_spanning_trees'],
                        plan['after'])
    with np.testing.assert_raises(ValueError):
        evaluate(graph, metrics='diameter', edge_fields={'distance': 'g'},
                 measure_options={'diameter': dict(normalized=True, weight_bound=.1)})


def test_score_scale_and_option_validation():
    graph = nx.path_graph(5)
    fields = {'strength': 'x'}
    for x in [1e-9, 1, 1000]:
        nx.set_edge_attributes(graph, x, 'x')
        options = dict(node=3, kind='eigenvector', sum_one=True)
        plan = optimize(graph, 'add_edge', 1, 'vertex_score', 'maximize', edge_fields=fields,
                        edge_attributes={'x': x}, measure_options={'vertex_score': options})
        assert plan['actions'][0]['added'] == [(1, 3)]
        assert math.isclose(plan['after'], .26759188, rel_tol=1e-5)
    zero = dict(node=0, kind='katz', beta=0, sum_one=True)
    assert evaluate(graph, metrics='vertex_score', measure_options={'vertex_score': zero})['scores']['vertex_score'] is None
    for options in [dict(kind='eigenvector', sum_one='False'), dict(kind='strength', weight_bound=-1),
                    dict(kind='degree', weight='x'), dict(kind='strength', sum_one=True)]:
        error = TypeError if options.get('sum_one') == 'False' else ValueError
        with np.testing.assert_raises(error):
            evaluate(graph, metrics='vertex_score', measure_options={'vertex_score': dict(options, node=0)},
                     edge_fields=fields)
    for graph in [nx.path_graph(3), nx.empty_graph(3), nx.Graph()]:
        with np.testing.assert_raises(ValueError):
            evaluate(graph, metrics='diameter', measure_options={'diameter': dict(weight_bound=-1)})
    pair = nx.path_graph(2)
    nx.set_edge_attributes(pair, 1, 'x')
    for mapping in [fields, None]:
        assert evaluate(pair, metrics='weighted_transitivity', edge_fields=mapping)['scores']['weighted_transitivity'] == 0


def test_fixed_bound_before_screening():
    graph = nx.path_graph(10)
    nx.set_edge_attributes(graph, 1, 'x')
    name = 'natural_connectivity'
    for method, numerics in [('greedy', {}), ('greedy', dict(screen=dict(method='first_order', keep=1))),
                             ('miobi', {})]:
        with np.testing.assert_raises(ValueError):
            optimize(graph, 'add_edge', 1, name, 'maximize', method=method, numerics=numerics,
                     edge_fields={'strength': 'x'}, edge_attributes=lambda u, v: {'x': 1.001 if {u, v} == {0, 9} else 1},
                     measure_options={name: dict(normalized=True, weight_bound=1)})
    with np.testing.assert_raises(ValueError):
        evaluate(graph, metrics=name, edge_fields={'strength': 'x'}, scenarios={'remove_nodes': list(graph)},
                 measure_options={name: dict(normalized=True, weight_bound=.5)})


def test_shared_reference_fields():
    graph = nx.complete_graph(4)
    nx.set_edge_attributes(graph, 2, 'x')
    fields = dict(strength='x', conductance='x', distance='x', cost='x')
    options = {name: dict(normalized=True, weight_bound=4) for name in [
        'spectral_radius', 'algebraic_connectivity', 'average_distance', 'diameter']}
    options['relative_conductance'] = dict(weight_bound=4)
    scores = evaluate(graph, metrics=list(options), edge_fields=fields, measure_options=options)['scores']
    for name, target in zip(options, [.5, .5, .3, 1 / 6, .5]):
        assert math.isclose(scores[name], target)
    assert all(data['x'] == 2 for _, _, data in graph.edges(data=True))
    for length in [1e-308, 1e308]:
        graph = nx.path_graph(4)
        nx.set_edge_attributes(graph, length, 'x')
        value = run_measure(graph, 'average_inverse_distance', edge_fields={'distance': 'x'},
                            raw=True, normalized=True, ideal_efficiency=1 / length)
        assert math.isclose(value, 13 / 18)


def test_signed_shares_and_missing_vertices():
    graph = nx.path_graph(2)
    for beta, expected in [({0: 1, 1: -1}, None), ({0: 2, 1: -1}, 2)]:
        options = dict(kind='katz', node=0, alpha=0, beta=beta, sum_one=True)
        assert evaluate(graph, metrics='vertex_score', measure_options={'vertex_score': options}
                        )['scores']['vertex_score'] == expected
    for name, options in [('vertex_score', dict(kind='strength', node=9, weight='x')),
                          ('diameter', dict(weight_unit=-1)), ('node_connectivity', dict(sum_one=True))]:
        with np.testing.assert_raises(ValueError):
            evaluate(nx.Graph(), metrics=name, measure_options={name: options})


def test_log_tree_ties():
    name = 'number_spanning_trees'
    for method, numerics in [('greedy', {}), ('greedy', {'update': 'low_rank'}), ('joint', {})]:
        for spend in ['up_to', 'exact']:
            graph = nx.path_graph(7)
            plan = optimize(graph, 'rewire_edge', 1, name, 'maximize', method=method, numerics=numerics,
                            mode='fixed_endpoint', connectivity='require', spend=spend,
                            measure_options={name: dict(log=True, normalized=True)})
            assert plan['before'] == plan['after'] == 0
            assert plan['spent'] == (spend == 'exact')
    for unit in [1e-150, 1., 1e150]:
        nx.set_edge_attributes(graph, unit, 'g')
        options = {name: dict(log=True, normalized=True, weight_unit=unit)}
        plan = optimize(graph, 'rewire_edge', 1, name, 'maximize', mode='fixed_endpoint',
                        edge_attributes={'g': unit}, edge_fields={'conductance': 'g'},
                        measure_options=options, connectivity='require')
        assert plan['spent'] == plan['before'] == plan['after'] == 0


def test_service_numeric_limits():
    from graph_tiger.service import service_over_time

    for dtype in [np.float16, np.float64]:
        d = np.array([40000, 40000], dtype=dtype)
        assert service_over_time(iter(d), d / 2, .5, durations=d) == dict(
            availability=1, recovery_time=0, recovery_ratio=None, unmet_demand=40000, unmet_share=.5)
    assert service_over_time([10**18], [10**18 - 1], 1)['availability'] == 0
    for args in [([True], [1], 1), ([1], [np.bool_(True)], 1), ([1], [1], False),
                 ([1], [1], 1, [True]), ([1], [1], 1, [1], True)]:
        with np.testing.assert_raises(ValueError):
            service_over_time(*args)
    huge = service_over_time([1e308] * 2, [5e307] * 2, .5, durations=[1e308] * 2)
    assert huge['availability'] == 1 and huge['unmet_share'] == .5
    graph = nx.complete_graph(4)
    nx.set_edge_attributes(graph, 4e307, 'x')
    scores = evaluate(graph, metrics=['average_distance', 'available_capacity_fraction'],
                      edge_fields=dict(distance='x', capacity='x'),
                      measure_options={'average_distance': dict(normalized=True, weight_bound=4e307)})['scores']
    assert math.isclose(scores['average_distance'], .6)
    assert scores['available_capacity_fraction'] == 1


def main():
    test_signed_shares_and_missing_vertices()
    test_shared_reference_fields()
    test_log_tree_ties()
    test_score_scale_and_option_validation()
    test_fixed_bound_before_screening()
    test_service_numeric_limits()
    test_service_reference_populations()
    test_unit_reference_and_screening()
    test_support_and_strength_conventions()
    test_rankings_depend_on_comparator()
    test_fixed_weight_bounds()
    test_reference_and_relative_scores()
    test_normalized_spectral_gap()
    test_normalized_gap_screen_and_replay()
    test_normalized_profiles()
    test_weighted_normalized_replay()


if __name__ == '__main__':
    main()
