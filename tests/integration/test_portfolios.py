import networkx as nx
import numpy as np
import pytest

from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.optimization import optimize
from graph_tiger.service import delivery


def test_weighted_distance_and_relay():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 2, 'length')
    move = dict(relays=['R'], added=[(0, 'R'), ('R', 2)], attributes=[{'length': 1}, {'length': 1}])
    result = evaluate(graph, {'actions': [move]}, edge_fields={'distance': 'length'},
                      metrics=['retained_efficiency', 'reachable_pair_retention', 'operating_fraction'])
    assert result['scores'] == {'retained_efficiency': 1.2, 'reachable_pair_retention': 1,
                                'operating_fraction': 1}
    with pytest.raises(ValueError):
        evaluate(graph, {'actions': [{'added': [(0, 2)]}]}, edge_fields={'distance': 'length'})
    assert 'R' not in graph
    result = evaluate(graph, edge_fields={'distance': 'length'}, metrics=['diameter', 'average_distance'])
    assert result['scores'] == {'diameter': 4, 'average_distance': 8 / 3}


def test_capacity_budget_and_backup():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 2, 'capacity')
    options = {'delivered': {'trips': [(0, 2, 4), (1, 3, 4)]}}
    pool = [{'capacity': [(0, 1, 2)], 'cost': 1}, {'capacity': [(1, 2, 2)], 'cost': 2},
            {'added': [(0, 2)], 'attributes': [{'capacity': 4}], 'cost': 3}]
    for solver in ['enumerate', 'beam']:
        plan = optimize(graph, 'portfolio', 3, 'delivered', 'maximize', candidates=pool,
                        method='joint', solver=solver, measure_options=options)
        assert plan['spent'] == 3 and plan['after'] == 6 and plan['before'] == 2
        assert plan['metadata']['optimal'] == (solver == 'enumerate')
        assert evaluate(graph, plan, metrics='delivered')['scores']['delivered'] == 6
    assert delivery(graph, [(0, 3, 4)], routes=[[[0, 3], [0, 1, 2, 3]]])['delivered'] == 2
    assert graph[0][1]['capacity'] == 2
    with pytest.raises(ValueError):
        optimize(graph, 'portfolio', 2, 'reachable_pairs', 'maximize',
                 candidates=[dict(pool[0], cost=0)])


def test_observed_repair_and_reduction():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 3, 'length')

    def respond(observation):
        assert observation == ((1, 2),)
        return [{'repaired': list(observation)}]

    case = {'timeline': [{'remove_edges': [(1, 2)]}, {'observe': lambda g: tuple(nx.non_edges(g.subgraph([1, 2])))},
                         {'policy': respond, 'budget': 1}, {'remove_nodes': [0]}]}
    out = evaluate(graph, scenarios=case, metrics=['smallest', 'diameter'], edge_fields={'distance': 'length'},
                   reducers={'smallest': lambda history: min(s['edges'] for s in history)})
    assert out['scores'] == {'smallest': 2, 'diameter': 6}
    assert not out['cases'][0]['trace']
    case['timeline'][2]['budget'] = 0
    with pytest.raises(ValueError):
        evaluate(graph, scenarios=case, edge_fields={'distance': 'length'})


def test_monitor_block_and_regimes():
    graph = nx.path_graph(4)
    case = {'timeline': [{'decision': 'before'}, {'start': 'SIS', 'infected': [0], 'b': 1, 'd': 0},
                         {'advance': 4}]}
    pool = [{'blocked_edges': [(1, 2)]}, {'monitors': [1]}]
    plan = optimize(graph, 'portfolio', 2, 'infected_count', 'minimize', scenarios=case,
                    method='joint', spend='exact', candidates=pool, seed=3)
    out = evaluate(graph, plan, scenarios=case, metrics=['detection_delay', 'infected_count', 'reachable_pairs'],
                   measure_options={'detection_delay': {'miss': 7}})
    assert out['scores'] == {'detection_delay': 1, 'infected_count': 2, 'reachable_pairs': 6}
    out = evaluate(graph, scenarios=case, metrics='detection_delay', measure_options={'detection_delay': {'miss': 7}})
    assert out['scores']['detection_delay'] == 7
    cases = sample_failures(graph, regimes=[(1, 0), (2, 1)], trials=100, seed=29)
    assert {len(c['remove_nodes']) for c in cases} == {0, 4}
    positions = {i: (i, 0) for i in graph}
    cases = sample_failures(graph, positions=positions, radius=0.6, centers=[(0.5, 0)], seed=29)
    assert cases == [{'remove_nodes': [0, 1]}]


def test_efficiency_and_cycles():
    graph = nx.Graph([('S', 'A'), ('A', 'T'), ('S', 'B'), ('B', 'T'),
                      ('S', 'C'), ('C', 'D'), ('D', 'T')])
    for model, expected in [('crucitti', [68.2, 57.1, 51.4, 57.1]), ('motter_lai', [68.2, 39.4, 0., 0.])]:
        for steps, target in enumerate(expected):
            case = {'timeline': [{'start': model, 'r': .2}, {'remove_nodes': ['A']}, {'advance': steps}]}
            result = evaluate(graph, metrics='retained_efficiency', scenarios=case, trace=True)
            assert round(result['scores']['retained_efficiency'] * 100, 1) == target
        assert result['cases'][0]['period'] == (2 if model == 'crucitti' else 1)
    case['timeline'].extend([{'actions': [{'protected_nodes': ['S']}]}, {'advance': 1}])
    result = evaluate(graph, scenarios=case, trace=True)
    assert result['cases'][0]['trace'][-1]['time'] == 4


def test_portfolio_floors_and_conductance():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 2, 'g')
    options = dict(edge_fields={'conductance': 'g'})
    result = evaluate(graph, metrics=['effective_resistance', 'number_spanning_trees'], **options)
    assert result['scores']['effective_resistance'] == pytest.approx(2)
    assert result['scores']['number_spanning_trees'] == pytest.approx(4)
    assert evaluate(graph, metrics='average_distance', **options)['scores']['average_distance'] == pytest.approx(4 / 3)
    plan = optimize(graph, 'add_edge', 1, 'reachable_pairs', 'maximize',
                    method='joint', floors={'reachable_pairs': 4})
    assert plan['after'] is None and plan['stop_reason'] == 'infeasible'
    plan = optimize(graph, 'add_edge', 1, 'reachable_pairs', 'maximize',
                    method='joint', floors={'reachable_pairs': 3}, scenarios={'remove_edges': [(0, 1)]})
    assert plan['after'] == 3 and plan['spent'] == 1


def test_failed_site_and_concurrent_links():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 2, 'length')
    events = [{'remove_edges': [(0, 1)]}, {'remove_nodes': [1, 2]}, {'decision': 'repair'}]
    move = {'repaired_nodes': [1, 2]}
    report = evaluate(graph, {'actions': [move]}, scenarios={'timeline': events},
                      edge_fields={'distance': 'length'}, metrics=['reachable_pairs', 'retained_efficiency'])
    assert report['scores']['reachable_pairs'] == 3
    assert report['scores']['retained_efficiency'] == pytest.approx(15 / 26)
    move['repaired'] = [(1, 0)]
    report = evaluate(graph, {'actions': [move]}, scenarios={'timeline': events},
                      edge_fields={'distance': 'length'}, metrics='diameter')
    assert report['scores']['diameter'] == 6
    with pytest.raises(ValueError):
        evaluate(graph, {'actions': [move]}, edge_fields={'distance': 'length'})


def test_degradation_and_replay():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 4, 'capacity')
    case = {'timeline': [{'decision': 'invest'}, {'degrade': [(0, 1, .5)]}]}
    options = {'delivered': {'trips': [(0, 2, 4)]}}
    plan = optimize(graph, 'portfolio', 1, 'delivered', 'maximize', scenarios=case, measure_options=options,
                    candidates=[{'capacity': [(0, 1, 4)]}, {'capacity': [(1, 2, 4)]}])
    assert (plan['before'], plan['after']) == (2, 4)
    assert graph[0][1]['capacity'] == 4
    graph[0][1]['capacity'] = 5
    with pytest.raises(ValueError):
        evaluate(graph, plan, metrics='delivered', scenarios=case)


def test_load_comparison_boundary():
    graph = nx.path_graph(2)
    # Decimal equality fills the site. A real excess requires an explicit tolerance.
    below = np.nextafter(.3, 0)
    for capacity, tolerance, expected in [(.3, 0, 1), (below, 0, 0), (below, 1e-10, 1)]:
        start = dict(start='local_load_sharing', initial_load={0: .1, 1: .2},
                     capacities={0: 1, 1: capacity}, overload_tolerance=tolerance)
        case = {'timeline': [start, {'remove_nodes': [0]}, {'advance': 1}]}
        result = evaluate(graph, metrics=['served_load', 'pending_load', 'lost_load'], scenarios=case)
        assert result['cases'][0]['observed_nodes'] == expected
        assert sum(result['scores'].values()) == pytest.approx(.3)


def test_local_margin_type():
    from graph_tiger.cascading import Cascading

    graph = nx.barabasi_albert_graph(72, 2, seed=35)
    failures = []
    for spare in [.4, np.float64(.4)]:
        model = Cascading(graph, model='local_load_sharing', initial_failures=[0, 4],
                          allocation='max_flow', r=spare, seed=17, _prepare_plots=False)
        failures.append(model.run_local_load_sharing_step())
    assert failures[0] == failures[1]


def test_weighted_replacement_and_missing_trip():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 2, 'length')
    move = dict(removed=[(1, 2)], added=[(0, 3)], attributes=[{'length': 1}])
    plan = optimize(graph, 'rewire_edge', 1, 'diameter', 'minimize', candidates=[move],
                    mode='replacement', edge_fields={'distance': 'length'})
    assert (plan['before'], plan['after']) == (6, 5)
    assert evaluate(graph, plan, metrics='diameter')['scores']['diameter'] == 5
    with pytest.raises(ValueError, match='edge_fields'):
        evaluate(graph, plan, metrics='spectral_radius', edge_fields={'strength': 'length'})
    report = evaluate(graph, metrics='lost_demand', scenarios={'remove_nodes': [0]},
                      measure_options=dict(delivered=dict(trips=[(0, 3, 12)])))
    assert report['scores']['lost_demand'] == 12


def test_ranked_cost_and_incompatible_moves():
    graph = nx.path_graph(5)
    pool = [dict(added=[(0, 4)], cost=2), dict(added=[(4, 0)], cost=1),
            dict(added=[(1, 4)], cost=2), dict(added=[(0, 2)], cost=1)]
    plan = optimize(graph, 'portfolio', 3, 'diameter', 'minimize', method='ranked',
                    candidates=pool, spend='exact')
    assert plan['spent'] == 3 and plan['actions'] == [pool[0], pool[3]]
    for method in ['ranked', 'greedy', 'joint']:
        plan = optimize(graph, 'portfolio', 4, 'diameter', 'minimize', method=method,
                        candidates=pool[:2], spend='exact')
        assert plan['spent'] < 4 and not plan['metadata']['optimal']
        assert plan['stop_reason'] == ('infeasible' if method == 'joint' else 'incomplete')


def main():
    test_weighted_replacement_and_missing_trip()
    test_ranked_cost_and_incompatible_moves()
    test_weighted_distance_and_relay()
    test_capacity_budget_and_backup()
    test_observed_repair_and_reduction()
    test_monitor_block_and_regimes()
    test_efficiency_and_cycles()
    test_portfolio_floors_and_conductance()
    test_degradation_and_replay()
    test_failed_site_and_concurrent_links()
    test_load_comparison_boundary()
    test_local_margin_type()


if __name__ == '__main__':
    main()
