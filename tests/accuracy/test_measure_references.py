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
    options = dict(average_inverse_distance=dict(normalized=True, ideal_efficiency=1),
                   average_clustering_coefficient=dict(normalized=True, weight_bound=4),
                   log_spanning_trees=dict(normalized=True, weight_unit=2),
                   relative_conductance=dict(weight_bound=4))
    expected = dict(average_inverse_distance=0.5, average_clustering_coefficient=0.5,
                    log_spanning_trees=math.log(16) / 4, relative_spectral_gap=4 / 3,
                    relative_conductance=0.5, normalized_laplacian_connectivity=4 / 3)
    scores = evaluate(graph, metrics=list(expected), measure_options=options, edge_fields=fields)['scores']
    for key, value in expected.items():
        assert math.isclose(scores[key], value), key
    assert evaluate(nx.empty_graph(3), metrics='relative_spectral_gap')['scores']['relative_spectral_gap'] is None
    with np.testing.assert_raises(ValueError):
        run_measure(graph, 'average_inverse_distance', normalized=True, ideal_efficiency=0)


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
        row = evaluate(changed, metrics=['algebraic_connectivity', 'normalized_laplacian_connectivity'],
                       measure_options={'algebraic_connectivity': {'normalized': True}})['scores']
        scores.append(row)
    assert scores[0]['algebraic_connectivity'] > scores[1]['algebraic_connectivity']
    assert scores[0]['normalized_laplacian_connectivity'] < scores[1]['normalized_laplacian_connectivity']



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
    opt = {'log_spanning_trees': dict(normalized=True, weight_unit=.25)}
    plan = optimize(graph, 'add_edge', 1, 'log_spanning_trees', 'maximize', measure_options=opt,
                    edge_fields={'conductance': 'g'}, edge_attributes={'g': .25}, numerics={'update': 'low_rank'})
    assert math.isclose(plan['before'], math.log(4) / 4)
    assert math.isclose(plan['after'], math.log(8) / 4)
    assert math.isclose(evaluate(graph, plan, metrics='log_spanning_trees')['scores']['log_spanning_trees'],
                        plan['after'])
    with np.testing.assert_raises(ValueError):
        evaluate(graph, metrics='diameter', edge_fields={'distance': 'g'},
                 measure_options={'diameter': dict(normalized=True, weight_bound=.1)})


def main():
    test_service_reference_populations()
    test_unit_reference_and_screening()
    test_support_and_strength_conventions()
    test_rankings_depend_on_comparator()
    test_fixed_weight_bounds()
    test_reference_and_relative_scores()
    test_normalized_profiles()
    test_weighted_normalized_replay()


if __name__ == '__main__':
    main()
