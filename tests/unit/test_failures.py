import networkx as nx
import numpy as np

from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures


def test_failure_samples():
    graph = nx.path_graph(5)
    fixed = sample_failures(graph, count=2, trials=4, seed=29)
    assert fixed == sample_failures(graph, count=2, trials=4, seed=29)
    for case in fixed:
        assert len(set(case['remove_nodes'])) == 2
    longer = sample_failures(graph, count=3, trials=4, seed=29)
    assert all(a['remove_nodes'] == b['remove_nodes'][:2] for a, b in zip(fixed, longer))
    unequal = sample_failures(graph, count=2, weights=[0, 1, 1, 0, 0], seed=29)
    assert set(unequal[0]['remove_nodes']) == {1, 2}
    cases = sample_failures(graph, probability=[0, 1, 0, 0], asset='edge', seed=1)
    assert cases == [{'remove_edges': [(1, 2)]}]
    assert evaluate(graph, metrics='reachable_pairs', scenarios=cases)['scores']['reachable_pairs'] == 4


def test_common_causes():
    graph = nx.path_graph(5)
    groups = [[0, 1], [1, 2], [3, 4]]
    cases = sample_failures(graph, groups=groups, probability=[1, 1, 0], seed=1)
    assert cases == [{'remove_nodes': [0, 1, 2]}]
    for options in [dict(probability=-1), dict(probability=0.3, count=1), dict(count=6),
                    dict(count=2, weights=[0, 0, 0, 0, 1]), dict(groups=[[8]], probability=1)]:
        try:
            sample_failures(graph, **options)
        except ValueError:
            continue
        raise AssertionError(options)


def test_probability_vectors_match_the_sampling_units():
    import pytest

    graph = nx.path_graph(4)
    groups = [[0, 1], [2, 3]]
    for rates in [[.5], [.5, .5, .5, .5], [0., 2.], [1., float('nan')]]:
        with pytest.raises(ValueError, match='sampling units'):
            sample_failures(graph, probability=rates, groups=groups, seed=7)


def test_outage_weights_are_relative():
    graph = nx.path_graph(4)
    for scale in [1e-320, 1e308]:
        assert sample_failures(graph, count=2, weights=[scale] * 4, trials=32, seed=5) == sample_failures(
            graph, count=2, trials=32, seed=5)
        assert sample_failures(graph, regimes=[(scale, 0), (scale, 1)], trials=32, seed=5) == sample_failures(
            graph, regimes=[(1, 0), (1, 1)], trials=32, seed=5)


def test_midpoint_outages():
    graph = nx.path_graph(2)
    for a, b, center in [(np.uint8(160), np.uint8(180), 170), (1e308, 1e308, 1e308)]:
        cases = sample_failures(graph, 'edge', positions={0: [a], 1: [b]},
                                centers=[[center]], radius=0, seed=1)
        assert cases == [{'remove_edges': [(0, 1)]}]


def test_route_boundary():
    graph = nx.path_graph(2)
    for target, center, radius in [((2, 2), (1, 1), 0), ((6, 8), (-1, 2), 2),
                                   ((2, 2, 2), (1, 1, 1), 0), ((6e-200, 8e-200), (-1e-200, 2e-200), 2e-200)]:
        origin = (0,) * len(target)
        for points in [(origin, target), (target, origin)]:
            settings = dict(asset='edge', edge_location='route', positions=dict(enumerate(points)),
                            centers=[center], seed=1)
            case, = sample_failures(graph, radius=radius, **settings)
            assert case['remove_edges'] == [(0, 1)]
            assert evaluate(graph, scenarios=case, metrics='reachable_pairs')['scores']['reachable_pairs'] == 0
            if radius:
                case, = sample_failures(graph, radius=np.nextafter(radius, 0.), **settings)
                assert case['remove_edges'] == []


def main():
    test_route_boundary()
    test_midpoint_outages()
    test_outage_weights_are_relative()
    test_probability_vectors_match_the_sampling_units()
    test_failure_samples()
    test_common_causes()


if __name__ == '__main__':
    main()
