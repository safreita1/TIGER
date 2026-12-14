"""Component, route and shared-site exposure under the same event."""

import networkx as nx
import pytest

from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures


def test_route_exposure():
    graph = nx.path_graph(2)
    args = dict(positions={0: (0, 0), 1: (10, 0)}, centers=[(1, 0)], radius=.5)
    assert sample_failures(graph, 'edge', **args)[0]['remove_edges'] == []
    assert sample_failures(graph, 'edge', edge_location='route', **args)[0]['remove_edges'] == [(0, 1)]
    route = {(1, 0): [(10, 0), (10, 3), (0, 3), (0, 0)]}
    assert sample_failures(graph, 'edge', routes=route, **args)[0]['remove_edges'] == []
    args.update(centers=[(1, 3)], radius=0)
    assert sample_failures(graph, 'edge', routes=route, **args)[0]['remove_edges'] == [(0, 1)]


def test_polygon():
    graph = nx.path_graph(4)
    coords = {0: (-2, 0), 1: (4, 0), 2: (1, 1), 3: (0, 0)}
    polygon = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    case = sample_failures(graph, 'both', positions=coords, polygon=polygon, edge_location='route')[0]
    assert case == {'remove_nodes': [2, 3], 'remove_edges': [(0, 1), (1, 2), (2, 3)]}
    assert evaluate(graph, metrics='reachable_pairs', scenarios=case)['scores']['reachable_pairs'] == 0


def test_fragility_and_shared_center():
    graph = nx.path_graph(3)
    positions = {i: (i, 0) for i in graph}
    args = dict(positions=positions, hazard=lambda d: max(0, 2 - d),
                fragility=lambda item, x: float(x >= 1.5), centers=[(0, 0), (2, 0)])
    cases = sample_failures(graph, 'both', trials=20, seed=29, **args)
    assert {tuple(c['remove_nodes']) for c in cases} == {(0,), (2,)}
    for case in cases:
        assert len(case['remove_edges']) == 1
        assert case['remove_nodes'][0] in case['remove_edges'][0]


def test_mixed_groups():
    from graph_tiger.failures import nearby_groups

    graph = nx.path_graph(['a', ('site', 1), 'b', 'c'])
    groups = [[('node', ('site', 1)), ('edge', ('c', 'b'))], [('edge', ('b', 'c'))]]
    case = sample_failures(graph, 'both', groups=groups, probability=[1, 1])[0]
    assert case == {'remove_nodes': [('site', 1)], 'remove_edges': [('c', 'b')]}
    assert nearby_groups(graph, 2, order=list(graph)) == [['a', ('site', 1)], ['b', 'c']]


def test_hazard_validation():
    graph = nx.path_graph(2)
    from graph_tiger.failures import nearby_groups

    with pytest.raises(ValueError):
        nearby_groups(graph, 1, [0, 0])
    nx.set_edge_attributes(graph, .2, 'x')
    for opts in [dict(count=1, weights=[1], edge_fields={'strength': 'x'}),
                 dict(probability=1, edge_fields={'probability': 'x'}),
                 dict(groups=[[]], count=1)]:
        with pytest.raises(ValueError):
            sample_failures(graph, 'edge', **opts)
    for opts in [dict(polygon=[(0, 0), (1, 0), (2, 0)]), dict(centers=[], radius=2),
                 dict(centers=[(0, 0)], radius=-1), dict(centers=[(0, 0)], hazard=2),
                 dict(centers=[(0, 0)], radius=1, fragility=True), dict(centers=[(0, 0)], hazard=lambda d: -1),
                 dict(polygon=[(0, 0)]), dict(centers=[(0, 0)], hazard=lambda d: 2.),
                 dict(centers=[(0, 0)], radius=1, routes={(0, 1): [(0, 0)]}),
                 dict(centers=[(0, 0)], radius=1, edge_location='invalid')]:
        try:
            sample_failures(graph, 'edge', positions={0: (0, 0), 1: (2, 0)}, **opts)
        except ValueError:
            continue
        raise AssertionError(opts)


def main():
    test_route_exposure()
    test_polygon()
    test_fragility_and_shared_center()
    test_mixed_groups()
    test_hazard_validation()


if __name__ == '__main__':
    main()
