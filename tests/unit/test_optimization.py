import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize


def test_ranked_greedy_joint():
    graph = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 4), (1, 5)])
    for method, expected in [('ranked', 1), ('greedy', 1), ('joint', 2)]:
        plan = optimize(graph, 'add_edge', 3, 'algebraic_connectivity', 'maximize',
                        method=method, spend='exact')
        assert abs(plan['after'] - expected) < 1e-10
        assert plan['spent'] == 3 and plan['remaining'] == 0
        assert plan['metadata']['optimal'] == (method == 'joint')
        if method == 'ranked':
            assert [move['added'][0] for move in plan['actions']] == [(1, 3), (0, 3), (3, 4)]
        if method == 'greedy':
            assert [move['added'][0] for move in plan['actions']] == [(1, 3), (0, 2), (0, 3)]
        if method == 'joint':
            assert plan['metadata']['evaluations'] == 120
            assert set(plan['actions'][0]['added']) == {(0, 3), (3, 4), (3, 5)}
        scores = evaluate(graph, plan, metrics='algebraic_connectivity')['scores']
        assert abs(scores['algebraic_connectivity'] - plan['after']) < 1e-10

    screened = optimize(graph, 'add_edge', 1, 'algebraic_connectivity', 'maximize',
                        numerics={'screen': {'method': 'first_order', 'keep': 3},
                                  'update': 'auto', 'verify': 'direct'})
    assert screened['after'] < 0.8
    assert screened['metadata']['evaluations'] == 3
    assert graph.number_of_edges() == 5


def test_plateau_and_budget():
    graph = nx.star_graph(3)
    one = optimize(graph, 'add_edge', 2, 'edge_connectivity', 'maximize')
    both = optimize(graph, 'add_edge', 2, 'edge_connectivity', 'maximize', method='joint')
    assert one['spent'] == 0 and one['stop_reason'] == 'no_improvement'
    assert both['spent'] == 2 and both['after'] == 2
    swaps = optimize(nx.cycle_graph(8), 'rewire_edge', 5, nx.transitivity, 'maximize',
                     mode='degree_preserving')
    assert swaps['spent'] % 2 == 0 and swaps['remaining'] >= 1
    for invalid in [dict(mode='degree_preserving', spend='exact'), dict(mode='unknown')]:
        try:
            optimize(graph, 'rewire_edge', 3, 'spectral_radius', 'maximize', **invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)


def test_protection_and_replay():
    graph = nx.path_graph(4)
    cases = [{'remove_edges': [(1, 2)]}, {'remove_edges': [(2, 3)]}]
    plan = optimize(graph, 'protect_edge', 1, 'reachable_pair_retention', 'maximize',
                    scenarios=cases, aggregate='min', seed=29)
    assert plan['actions'][0]['protected_edges'] == [(1, 2)]
    assert plan['after'] == 0.5
    report = evaluate(graph, plan, metrics='reachable_pair_retention',
                      scenarios=cases, aggregate='min', trace=True)
    assert report['cases'][0]['trace'][-1]['blocked'] == [(1, 2)]


def test_joint_limit_and_restricted_pool():
    graph = nx.path_graph(7)
    plan = optimize(graph, 'add_edge', 1, 'diameter', 'minimize', candidates=[(0, 3)])
    # The longest route is 1-0-3-4-5-6 or 1-2-3-4-5-6.
    assert plan['after'] == 5
    try:
        optimize(graph, 'add_edge', 3, 'diameter', 'minimize', method='joint', max_evaluations=10)
    except ValueError as error:
        assert 'max_evaluations' in str(error)
    else:
        raise AssertionError('joint search ignored the evaluation cap')


def test_large_verified_swaps():
    graph = nx.barabasi_albert_graph(3010, 2, seed=134)
    plan = optimize(graph, 'rewire_edge', 1, 'algebraic_connectivity', 'maximize',
                    mode='degree_preserving', budget_unit='swaps', method='edgerewire')
    assert plan['spent'] == 1 and plan['after'] > plan['before']
    edited = graph.copy()
    edited.remove_edges_from(plan['actions'][0]['removed'])
    edited.add_edges_from(plan['actions'][0]['added'])
    assert dict(edited.degree()) == dict(graph.degree())
    assert abs(plan['after'] - nx.algebraic_connectivity(edited, method='lanczos', seed=72)) < 1e-7


def test_verified_swaps():
    graph = nx.path_graph(10)
    graph.add_edges_from([(0, 2), (7, 9), (1, 3), (6, 8)])
    plan = optimize(graph, 'rewire_edge', 2, 'algebraic_connectivity', 'maximize',
                    mode='degree_preserving', connectivity='require', method='edgerewire')
    assert plan['spent'] == 2
    assert plan['after'] > plan['before'] + 1e-10
    edited = graph.copy()
    for action in plan['actions']:
        edited.remove_edges_from(action['removed'])
        edited.add_edges_from(action['added'])
    assert dict(edited.degree()) == dict(graph.degree())
    assert nx.is_connected(edited)
    assert abs(nx.algebraic_connectivity(edited, seed=29) - plan['after']) < 1e-8


def test_signed_updates_and_miobi():
    graph = nx.path_graph('ABCD')
    pool = [{'removed': [('A', 'B')], 'added': [('A', 'C')]}]
    for metric, direction in [('effective_resistance', 'minimize'), ('number_spanning_trees', 'maximize')]:
        plan = optimize(graph, 'rewire_edge', 1, metric, direction, mode='replacement',
                        connectivity='require', candidates=pool, spend='exact',
                        numerics={'update': 'low_rank'})
        assert plan['metadata']['updates'] == 1
        assert abs(plan['after'] - (9 if direction == 'minimize' else 1)) < 1e-10

    for action, direction in [('add_edge', 'maximize'), ('remove_edge', 'minimize')]:
        plan = optimize(graph, action, 1, 'natural_connectivity', direction, method='miobi')
        fresh = evaluate(graph, plan, metrics='natural_connectivity')
        assert plan['spent'] == 1
        assert abs(fresh['scores']['natural_connectivity'] - plan['after']) < 1e-10

    for method, metric in [('miobi', 'natural_connectivity'), ('greedy', 'spectral_radius')]:
        numerics = {'screen': {'method': 'first_order', 'keep': 2}} if method == 'greedy' else {}
        args = dict(method=method, numerics=numerics, seed=17)
        direct = optimize(graph, 'add_edge', 1, metric, 'maximize', **args)
        scaled = optimize(graph, 'add_edge', 1, metric, 'maximize',
                          measure_options={metric: {'normalized': True}}, **args)
        assert direct['actions'] == scaled['actions']
        assert 0 < scaled['before'] < scaled['after'] < direct['after']
        assert abs(evaluate(graph, scaled, metrics=metric)['scores'][metric] - scaled['after']) < 1e-10


def test_search_bounds_and_undefined_baseline():
    import pytest

    graph = nx.path_graph(6)
    with pytest.raises(ValueError, match='joint search exceeds'):
        optimize(graph, 'add_edge', 2, 'diameter', 'minimize', method='joint', max_evaluations=10)
    pool = [dict(added=[(0, i)]) for i in (2, 3, 4)]
    with pytest.raises(ValueError, match='set search exceeds'):
        optimize(graph, 'portfolio', 2, 'diameter', 'minimize', method='joint',
                 candidates=pool, max_evaluations=3)
    with pytest.raises(ValueError, match='baseline objective'):
        optimize(nx.empty_graph(3), 'add_edge', 1, 'diameter', 'minimize')
    screen = dict(method='first_order', keep=1)
    with pytest.raises(ValueError, match='2000'):
        optimize(nx.path_graph(2001), 'add_edge', 1, 'spectral_radius', 'maximize',
                 numerics={'screen': screen})
    plan = optimize(nx.cycle_graph(5), 'add_edge', 1, 'algebraic_connectivity', 'minimize',
                    numerics={'screen': screen})
    assert plan['metadata']['evaluations'] == 5
    assert plan['spent'] == 0 and plan['stop_reason'] == 'shortlist_exhausted'


def test_ranked_skips_incompatible_earlier_choices():
    graph = nx.path_graph(5)

    def score(current):
        return None if current.has_edge(0, 4) and current.has_edge(0, 2) else current.size()

    pool = [(0, 4), (0, 2), (1, 4)]
    plan = optimize(graph, 'add_edge', 2, score, 'maximize', candidates=pool, method='ranked')
    assert plan['metadata']['skipped'] == 1
    assert [move['added'][0] for move in plan['actions']] == [pool[0], pool[2]]
    assert plan['after'] == 6


def test_verified_swap_exhaustion_and_validation():
    import pytest

    options = dict(action='rewire_edge', budget=2, objective='algebraic_connectivity',
                   direction='maximize', method='edgerewire', mode='degree_preserving')
    path = nx.path_graph(7)
    for invalid in [dict(trials=0), dict(connectivity='unknown')]:
        with pytest.raises(ValueError, match='connectivity or trial'):
            optimize(path, **options, **invalid)
    plan = optimize(path, **options)
    assert plan['spent'] == 0 and plan['before'] == plan['after']
    assert plan['stop_reason'] == 'shortlist_exhausted'

    swap = dict(removed=[(0, 1), (3, 4)], added=[(0, 3), (1, 4)])
    plan = optimize(path, 'rewire_edge', 2, 'reachable_pairs', 'maximize', mode='degree_preserving',
                    candidates=[swap], spend='exact')
    assert plan['spent'] == 2 and plan['after'] == 21


def main():
    test_search_bounds_and_undefined_baseline()
    test_ranked_skips_incompatible_earlier_choices()
    test_verified_swap_exhaustion_and_validation()
    test_ranked_greedy_joint()
    test_plateau_and_budget()
    test_protection_and_replay()
    test_joint_limit_and_restricted_pool()
    test_large_verified_swaps()
    test_verified_swaps()
    test_signed_updates_and_miobi()


if __name__ == '__main__':
    main()
