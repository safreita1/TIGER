"""Compare early exits with full enumeration of legal single edits."""

from itertools import combinations
import warnings

import networkx as nx
import numpy as np

from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize


def test_warning_and_exact_budget():
    from graph_tiger.optimization import OptimizationWarning

    graph = nx.cycle_graph(4)
    graph.add_edge(0, 2)
    for method in ('greedy', 'joint', 'ranked'):
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter('always', OptimizationWarning)
            plan = optimize(graph, 'remove_edge', 1, 'algebraic_connectivity', 'maximize',
                            method=method, max_evaluations=1)
            assert len(messages) == 1 and messages[0].category is OptimizationWarning
            assert 'spend' in str(messages[0].message) and 'exact' in str(messages[0].message)
            assert plan['actions'] == [] and plan['spent'] == 0 and plan['remaining'] == 1
            assert plan['stop_reason'] == 'no_improvement'
            assert plan['metadata']['evaluations'] == 0 and plan['metadata']['optimal']
            assert plan['metadata']['explanation'] == str(messages[0].message)
            assert np.isclose(plan['before'], 2) and plan['before'] == plan['after']
        with warnings.catch_warnings():
            warnings.simplefilter('error', OptimizationWarning)
            plan = optimize(graph, 'remove_edge', 1, 'algebraic_connectivity', 'maximize',
                            method=method, spend='exact')
            assert plan['actions'][0]['removed'] == [(0, 2)]
            assert np.isclose(plan['after'], 2)
    assert graph.size() == 5
    for objective in ('log_spanning_trees', {'number_spanning_trees': {'log': True}}):
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter('always', OptimizationWarning)
            plan = optimize(graph, 'remove_edge', 2, maximize=objective)
            assert len(messages) == 1 and messages[0].category is OptimizationWarning
            assert plan['metadata']['evaluations'] == 0 and plan['spent'] == 0
    graph = nx.path_graph(100)
    nx.set_edge_attributes(graph, 1, 'g')
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always', OptimizationWarning)
        plan = optimize(graph, 'add_edge', 2, minimize='algebraic_connectivity', edge_fields={'conductance': 'g'},
                        edge_attributes={'g': 2}, max_evaluations=1)
        assert plan['metadata']['candidates'] == 0 and len(messages) == 1
    with np.testing.assert_raises(ValueError):
        optimize(graph, 'add_edge', 2, minimize='algebraic_connectivity', edge_fields={'conductance': 'g'})
    with np.testing.assert_raises(ValueError):
        optimize(graph, 'add_edge', 1, minimize='algebraic_connectivity', candidates=[(0, 2), (0, 3)],
                 edge_fields={'conductance': 'g'}, edge_attributes=lambda u, v: {'g': 1} if v == 2 else {})


def test_registered_directions():
    from graph_tiger._metrics import EDGE_MONOTONICITY
    from graph_tiger.optimization import OptimizationWarning

    for weighted in (False, True):
        fields = dict(strength='w', distance='w', conductance='w') if weighted else {}
        for graph in (nx.path_graph(4), nx.cycle_graph(4), nx.star_graph(3)):
            nx.set_edge_attributes(graph, {e: i + 1 for i, e in enumerate(graph.edges)}, 'w')
            for name, sign in EDGE_MONOTONICITY.items():
                before = run_measure(graph, name, raw=True, edge_fields=fields)
                for u, v in combinations(graph, 2):
                    other = graph.copy()
                    remove = graph.has_edge(u, v)
                    if remove:
                        other.remove_edge(u, v)
                    else:
                        other.add_edge(u, v, w=2)
                    if not nx.is_connected(other):
                        continue
                    after = run_measure(other, name, raw=True, edge_fields=fields)
                    assert sign * (before - after if remove else after - before) >= -1e-9, (name, u, v)
                for action, delta in [('add_edge', sign), ('remove_edge', -sign)]:
                    direction = 'minimize' if delta == 1 else 'maximize'
                    with warnings.catch_warnings(record=True) as messages:
                        warnings.simplefilter('always', OptimizationWarning)
                        plan = optimize(graph, action, 1, name, direction, edge_fields=fields,
                                        edge_attributes={'w': 2} if weighted else None)
                    assert any(m.category is OptimizationWarning for m in messages)
                    assert plan['metadata']['evaluations'] == 0 and not plan['actions']


def test_no_unsafe_shortcut():
    from graph_tiger.optimization import OptimizationWarning

    graph = nx.Graph([(0, 3), (1, 2), (1, 3), (2, 3)])
    with warnings.catch_warnings():
        warnings.simplefilter('error', OptimizationWarning)
        for name in ('normalized_laplacian_connectivity', {'algebraic_connectivity': {'laplacian': 'normalized'}}):
            plan = optimize(graph, 'remove_edge', 1, name, 'maximize')
            assert plan['after'] > plan['before']
        for options in [dict(scenarios={'remove_nodes': [1]}), dict(disconnected='largest_component'),
                        dict(method='joint', floors={'component_count': 2})]:
            plan = optimize(graph, 'remove_edge', 1, 'reachable_pairs', 'maximize', **options)
            assert plan['metadata']['evaluations'] > 0
        assert plan['spent'] == 1
        plan = optimize(graph, 'remove_edge', 1, 'natural_connectivity', 'maximize',
                        measure_options={'natural_connectivity': {'k': 2}})
        assert plan['metadata']['evaluations'] > 0
        assert optimize(graph, 'remove_edge', 0, 'reachable_pairs', 'maximize')['spent'] == 0
        with np.testing.assert_raises(ValueError):
            optimize(graph, 'remove_edge', 1, 'reachable_pairs', 'maximize', candidates=[(8, 9)])


def main():
    test_warning_and_exact_budget()
    test_registered_directions()
    test_no_unsafe_shortcut()


if __name__ == '__main__':
    main()
