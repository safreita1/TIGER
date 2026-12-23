"""Compare early exits with full enumeration of legal single edits."""

from itertools import combinations, permutations, product
import warnings

import networkx as nx
import numpy as np

from graph_tiger.evaluation import evaluate
from graph_tiger.measures import run_measure
from graph_tiger.optimization import OptimizationWarning, optimize


def test_warning_and_exact_budget():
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
    for objective in ({'log_count': dict(measure='number_spanning_trees', log=True)}, {'number_spanning_trees': dict(log=True)}):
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
    graph = nx.Graph([(0, 3), (1, 2), (1, 3), (2, 3)])
    with warnings.catch_warnings():
        warnings.simplefilter('error', OptimizationWarning)
        for name in ({'scaled': dict(measure='algebraic_connectivity', laplacian='normalized')},
                     {'algebraic_connectivity': dict(laplacian='normalized')}):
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


def test_connectivity_against_enumeration():
    # All 64 labeled graphs in each family, including isolates and empty edge sets.
    for n, kind, connected in [(4, 'weak', nx.is_connected), (3, 'weak', nx.is_weakly_connected),
                               (3, 'strong', nx.is_strongly_connected)]:
        pairs = list((combinations if n == 4 else permutations)(range(n), 2))
        for edges in product([False, True], repeat=len(pairs)):
            graph = nx.empty_graph(n, create_using=nx.Graph if n == 4 else nx.DiGraph)
            graph.add_edges_from(e for e, present in zip(pairs, edges) if present)
            alternatives = []
            for edge in pairs:
                if not graph.has_edge(*edge):
                    other = graph.copy()
                    other.add_edge(*edge)
                    alternatives.append(other)
            for rule, spend in product(['allow', 'require'], ['up_to', 'exact']):
                choices = alternatives + ([graph] if spend == 'up_to' else [])
                scores = [sum(nx.has_path(h, u, v) for u, v in pairs) for h in choices
                          if rule == 'allow' or connected(h)]
                for sense, best in [('minimize', min), ('maximize', max)]:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', OptimizationWarning)
                        plan = optimize(graph, 'add_edge', 1, 'reachable_pairs', sense, method='joint',
                                        connectivity=rule, connectivity_kind=kind, spend=spend)
                    assert plan['feasible'] is bool(scores)
                    assert plan['metadata']['optimal'] is bool(scores)
                    if not scores:
                        assert plan['stop_reason'] == 'infeasible' and plan['after'] is None
                        continue
                    final = graph.copy()
                    for move in plan['actions']:
                        final.add_edges_from(move['added'])
                    assert rule == 'allow' or connected(final)
                    assert final.size() - graph.size() == plan['spent']
                    assert spend == 'up_to' or plan['spent'] == 1
                    assert sum(nx.has_path(final, u, v) for u, v in pairs) == plan['after'] == best(scores)


def test_required_decision():
    graph = nx.Graph([(0, 1), (2, 3)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', OptimizationWarning)
        for method in ('greedy', 'ranked', 'joint'):
            plan = optimize(graph, 'add_edge', 1, minimize='reachable_pairs', connectivity='require',
                            method=method, max_evaluations=1)
            assert plan['before'] == 2 and plan['after'] == 6 and plan['spent'] == 1
            assert plan['feasible'] and plan['metadata']['optimal']
            assert evaluate(graph, plan, metrics='reachable_pairs')['scores']['reachable_pairs'] == 6
            # This objective varies across connected graphs. The baseline still cannot win.
            plan = optimize(graph, 'add_edge', 1, minimize='algebraic_connectivity',
                            connectivity='require', method=method)
            assert plan['after'] > plan['before'] and plan['spent'] == 1
    assert not any(issubclass(w.category, OptimizationWarning) for w in caught)
    assert graph.size() == 2


def test_bounds_and_fixed_scores():
    graph = nx.empty_graph(['a', 'b', 'c', 'd'])
    options = dict(connectivity='require', method='joint', max_evaluations=1)
    for action, budget in [('add_edge', 2), ('remove_edge', 1), ('protect_node', 1), ('protect_edge', 1)]:
        plan = optimize(graph, action, budget, maximize='largest_connected_component', **options)
        assert plan['feasible'] is False and plan['stop_reason'] == 'infeasible'
        assert plan['metadata']['evaluations'] == 0 and plan['after'] is None
    for metric, expected in [('reachable_pairs', 1), ('component_count', 1),
                             ('binary_connectivity', 1), ('largest_connected_component', 4)]:
        objective = {metric: dict(normalized=True)} if metric == 'reachable_pairs' else metric
        plan = optimize(graph, 'add_edge', 3, minimize=objective, **options)
        assert plan['spent'] == 3 and plan['after'] == expected and plan['metadata']['optimal']
        assert evaluate(graph, plan, metrics=metric)['scores'][metric] == expected
    plan = optimize(graph, 'add_edge', 3, minimize={'pairs': dict(measure='reachable_pairs')}, **options)
    assert plan['spent'] == 3 and plan['after'] == 6 and plan['metadata']['optimal']
    plan = optimize(nx.cycle_graph(8), 'remove_edge', 2, minimize='reachable_pairs', spend='exact', **options)
    assert plan['feasible'] is False and plan['metadata']['evaluations'] == 0
    assert plan['after'] is None and not plan['metadata']['optimal']
    cycle = nx.cycle_graph(8)
    plan = optimize(cycle, 'remove_edge', 1, minimize='reachable_pairs', spend='exact', **options)
    assert plan['spent'] == 1 and plan['after'] == 28
    assert evaluate(cycle, plan, metrics='reachable_pairs')['scores']['reachable_pairs'] == 28
    plan = optimize(graph, 'add_edge', 5, maximize='reachable_pairs', spend='exact', **options)
    assert plan['spent'] == 5 and len(set(plan['actions'][0]['added'])) == 5
    # One link can join many strongly connected components in a directed chain.
    chain = nx.path_graph(4, create_using=nx.DiGraph)
    plan = optimize(chain, 'add_edge', 1, minimize='reachable_pairs', connectivity='require',
                    connectivity_kind='strong', method='joint')
    assert plan['after'] == 12 and plan['actions'][0]['added'] == [(3, 0)]
    plan = optimize(nx.DiGraph([(0, 1), (0, 2)]), 'add_edge', 1, maximize='component_count',
                    connectivity_kind='strong', **options)
    assert plan['feasible'] is False and plan['metadata']['evaluations'] == 0


def test_unknown_feasibility():
    # Neither candidate connects all three nodes alone, but the pair does.
    options = dict(candidates=[(0, 1), (1, 2)], connectivity='require', maximize='reachable_pairs')
    graph = nx.empty_graph(3)
    plan = optimize(graph, 'add_edge', 2, **options)
    assert plan['feasible'] is None and plan['stop_reason'] == 'incomplete'
    plan = optimize(graph, 'add_edge', 2, method='joint', **options)
    assert plan['feasible'] and plan['after'] == 3 and plan['metadata']['optimal']

    graph = nx.path_graph(4)
    moves = [dict(added=[(0, 2)], cost=2), dict(added=[(0, 3)], cost=2)]
    for method, solver in [('greedy', None), ('ranked', None), ('joint', 'beam'), ('joint', 'enumerate')]:
        plan = optimize(graph, 'portfolio', 3, minimize='diameter', candidates=moves, method=method,
                        solver=solver, spend='exact')
        assert plan['after'] is None and not plan['metadata']['optimal']
        assert plan['feasible'] is (False if solver == 'enumerate' else None)
        assert plan['stop_reason'] == ('infeasible' if solver == 'enumerate' else 'incomplete')
    plan = optimize(graph, 'remove_edge', 1, minimize='diameter', method='joint', spend='exact')
    assert plan['metadata']['skipped'] == 3 and plan['feasible'] is None
    assert plan['after'] is None and plan['stop_reason'] == 'incomplete'


def test_constrained_search():
    graph = nx.Graph([(0, 1), (2, 3)])
    nx.set_edge_attributes(graph, 1, 'price')
    options = dict(connectivity='require', method='joint', minimize='reachable_pairs')
    plan = optimize(graph, 'add_edge', 1, candidates=[(1, 3)], **options)
    assert plan['actions'][0]['added'] == [(1, 3)]
    plan = optimize(graph, 'add_edge', 1, budget_unit='cost', edge_fields={'cost': 'price'},
                    edge_attributes=lambda u, v: {'price': 1 if (u, v) == (1, 2) else 2}, **options)
    assert plan['actions'][0]['added'] == [(1, 2)] and plan['after'] == 6
    plan = optimize(graph, 'add_edge', 1, floors={'reachable_pairs': 7}, **options)
    assert plan['metadata']['evaluations'] == 4 and plan['feasible'] is False
    plan = optimize(graph, 'add_edge', 1, minimize='diameter', connectivity='require', method='joint')
    assert plan['before'] is None and plan['after'] == 3 and plan['metadata']['optimal']


def test_connectivity_at_decision():
    graph = nx.path_graph(4)
    events = [{'remove_edges': [(1, 2)]}, {'decision': 'connect'}]
    for timeline, spent, after in [(events, 1, 6), (events[::-1], 0, 2)]:
        plan = optimize(graph, 'add_edge', 1, minimize='reachable_pairs', connectivity='require',
                        scenarios={'timeline': timeline}, method='joint', trials=2)
        assert plan['feasible'] and plan['spent'] == spent and plan['after'] == after
        assert plan['metadata']['evaluations'] == 3
    assert nx.is_connected(graph)

    # Only a failure of the bridge (2, 3) disconnects this graph. A plan
    # must meet the constraint in every trial, even when most stay connected.
    graph.add_edge(0, 2)
    events = [{'attack': 'rnd_edge'}, {'decision': 'connect'}]
    plan = optimize(graph, 'add_edge', 1, minimize='reachable_pairs', connectivity='require',
                    scenarios={'timeline': events}, method='joint', trials=24, seed=3)
    assert 3 < plan['before'] < 6 and not plan['metadata']['baseline_feasible']
    assert plan['spent'] == 1 and plan['after'] == 6 and plan['feasible']


def main():
    test_warning_and_exact_budget()
    test_registered_directions()
    test_no_unsafe_shortcut()
    test_connectivity_against_enumeration()
    test_required_decision()
    test_bounds_and_fixed_scores()
    test_unknown_feasibility()
    test_constrained_search()
    test_connectivity_at_decision()


if __name__ == '__main__':
    main()
