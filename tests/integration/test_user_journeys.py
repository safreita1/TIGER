from functools import partial

import networkx as nx
import pytest

from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize


def transfer(graph, events):
    initial = {v: int(v == 0) for v in graph}
    start = dict(start='local_load_sharing', initial_load=initial, capacities=dict.fromkeys(graph, 10))
    case = {'timeline': [start] + events + [{'advance': 1}]}
    metrics = ['served_load', 'pending_load', 'lost_load']
    result = evaluate(graph, scenarios=case, metrics=metrics, trace=True)
    for point in result['cases'][0]['trace']:
        assert sum(point['outcomes'][key] for key in metrics) == 1
    return result['scores']['lost_load']


def test_cascade_uses_links_available_at_transfer():
    graph = nx.path_graph(4)
    cut = {'remove_edges': [(0, 1)]}
    trigger = {'remove_nodes': [0]}
    assert transfer(graph, [cut, trigger]) == 1
    assert transfer(graph, [trigger, cut]) == 1
    assert transfer(graph, [cut, {'actions': [{'repaired': [(0, 1)]}]}, trigger]) == 0
    assert transfer(graph, [{'actions': [{'removed': [(0, 1)]}, {'removed_nodes': [0]}]}]) == 1
    assert graph.has_edge(0, 1)


def test_cascade_can_use_new_link():
    graph = nx.empty_graph(2)
    assert transfer(graph, [{'actions': [{'added': [(0, 1)]}]}, {'remove_nodes': [0]}]) == 0
    assert graph.size() == 0


def test_outage_during_pending_transfer():
    graph = nx.path_graph(3)
    start = dict(start='local_load_sharing', initial_load={0: 2, 1: 0, 2: 0},
                 capacities={0: 3, 1: 1, 2: 4})
    overloaded = [{'remove_nodes': [0]}, {'advance': 1}, {'remove_edges': [(1, 2)]}]
    retired = [{'actions': [{'removed_nodes': [0]}]}, {'remove_edges': [(0, 1)]}]
    for events in [overloaded, retired]:
        case = {'timeline': [start] + events + [{'advance': 2}]}
        metrics = ['lost_load', 'pending_load', 'served_load']
        result = evaluate(graph, scenarios=case, metrics=metrics, trace=True)
        assert result['scores'] == dict(lost_load=2, pending_load=0, served_load=0)
        assert result['cases'][0]['trace'][-3]['failed'] == events[-1]['remove_edges']


def test_repeat_iterated_outages():
    graph = nx.path_graph(4)
    case = {'timeline': iter([{'remove_nodes': iter([1])}])}
    result = evaluate(graph, scenarios=case, metrics='reachable_pairs', trials=3)
    assert result['scores']['reachable_pairs'] == 1
    case = {'remove_nodes': iter([1])}
    plan = optimize(graph, 'protect_node', 1, 'reachable_pairs', 'maximize', scenarios=case, trials=2)
    assert plan['before'] == 1 and plan['after'] == 6
    assert plan['actions'][0]['protected_nodes'] == [1]


def test_streamed_plan_replay():
    graph = nx.path_graph(5)
    for case in [{'remove_nodes': iter([2])}, iter([{'remove_nodes': [2]}]),
                 {'timeline': iter([{'decision': 'edit'}, {'remove_nodes': iter([2])}])}]:
        plan = optimize(graph, 'add_edge', 1, 'reachable_pairs', 'maximize', scenarios=case, seed=1)
        assert plan['after'] == 6
        with pytest.raises(ValueError, match='empty iterator'):
            evaluate(graph, plan, metrics='reachable_pairs', scenarios=case)
        for _ in range(2):
            replay = evaluate(graph, plan, metrics='reachable_pairs', scenarios=plan['scenarios'])
            assert replay['scores']['reachable_pairs'] == 6
        intact = evaluate(graph, plan, metrics='reachable_pairs', scenarios={'remove_nodes': []})
        assert intact['scores']['reachable_pairs'] == 10


def test_plan_edge_order():
    graph = nx.Graph()
    graph.add_nodes_from(range(7))
    graph.add_edges_from([(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (4, 6)])
    other = nx.create_empty_copy(graph)
    other.add_edges_from(reversed(list(graph.edges)))
    for event, metric in [([dict(attack='rnd_edge')], 'reachable_pairs'),
                          ([dict(start='voter', initial_state={v: v % 2 for v in graph}),
                            dict(advance=4)], 'active_count')]:
        case = {'timeline': [dict(decision='edit')] + event}
        plan = optimize(graph, 'add_edge', 1, metric, 'maximize', candidates=[(1, 3), (1, 4)],
                        spend='exact', scenarios=case, seed=0)
        replay = evaluate(graph.copy(), plan, metrics=metric, scenarios=case)
        assert replay['scores'][metric] == plan['after']
        with pytest.raises(ValueError, match='edge order'):
            evaluate(other, plan, metrics=metric, scenarios=case)


def test_previous_plan_format():
    graph = nx.Graph()
    graph.add_nodes_from(range(4))
    graph.add_edges_from([(0, 2), (0, 1), (1, 3)])
    # A saved reference from before plans recorded edge order.
    plan = {'actions': [{'added': [[0, 3]], 'cost': 1}],
            'metadata': {'reference': '187cfa9d0f33721d8704f28fe332b542b920b5bbe3fc41d221c47127f7ebdd99'}}
    assert evaluate(graph, plan, metrics='diameter')['scores']['diameter'] == 2
    graph.remove_edge(0, 2)
    with pytest.raises(ValueError, match='reference graph'):
        evaluate(graph, plan)


def test_repeat_infected_seeds():
    case = {'timeline': [dict(start='SIS', infected=iter([0]), b=1, d=0), {'advance': 1}]}
    result = evaluate(nx.path_graph(4), scenarios=case, metrics='infected_count', trials=3)
    assert result['scores']['infected_count'] == 2


def test_repeat_trip_table():
    graph = nx.path_graph(4)
    options = {'delivered': {'trips': iter([(0, 3, 9)])}}
    result = evaluate(graph, metrics='delivered', measure_options=options, trials=3)
    assert result['scores']['delivered'] == 9
    options = {'delivered': {'trips': iter([(0, 3, 9)])}}
    plan = optimize(graph, 'remove_edge', 1, 'delivered', 'minimize', measure_options=options)
    assert plan['before'] == 9 and plan['after'] == 0
    assert evaluate(graph, plan, metrics='delivered')['scores']['delivered'] == 0


def test_delivery_metrics_share_inputs():
    graph = nx.path_graph(4)
    options = {'delivered': {'trips': [(0, 3, 9)]}, 'reachable_demand': {'trips': [(0, 1, 3)]}}
    metrics = ['delivered', 'lost_demand', 'delivery_fraction', 'reachable_demand']
    scores = evaluate(graph, metrics=metrics, measure_options=options)['scores']
    assert scores == dict(delivered=9, lost_demand=0, delivery_fraction=1, reachable_demand=3)


def test_reused_inputs_do_not_change_results():
    graph = nx.path_graph(4)
    case = {'timeline': [{'remove_nodes': [1]}]}
    result = evaluate(graph, scenarios=case, trace=True)
    case['timeline'][0]['remove_nodes'].clear()
    assert result['cases'][0]['trace'][0]['event'] == {'remove_nodes': [1]}
    choices = [{'added': [(0, 3)]}]
    plan = optimize(graph, 'portfolio', 1, 'diameter', 'minimize', candidates=choices)
    choices[0]['added'].clear()
    assert plan['actions'][0]['added'] == [(0, 3)]


def test_callback_attributes_are_private():
    node = object()
    graph = nx.path_graph([node, 1])
    graph.nodes[node]['pos'] = [1, 2]

    def move(copy):
        assert copy.nodes[node]['pos'][0] == 1
        copy.nodes[node]['pos'][0] = 999
        return 1

    case = {'timeline': [{'observe': move}]}
    evaluate(graph, metrics=move, scenarios=case)
    assert graph.nodes[node]['pos'] == [1, 2]


def test_bound_objective_and_floor():
    graph = nx.path_graph(4)
    plan = optimize(graph, 'add_edge', 1, partial(nx.diameter), 'minimize',
                    method='joint', floors={'diameter': 1})
    assert plan['after'] == 2 and plan['metadata']['objective'] == 'diameter'


def test_observed_node_identity():
    node = object()
    graph = nx.path_graph([node, 1])
    case = {'timeline': [{'observe': lambda g: next(iter(g))},
                         {'policy': lambda v: [{'protected_nodes': [v]}], 'budget': 1},
                         {'remove_nodes': [node]}]}
    result = evaluate(graph, scenarios=case, metrics='reachable_pairs')
    assert result['scores']['reachable_pairs'] == 1


def test_shared_trip_iterator():
    rows = iter([(0, 1, 5)])
    options = {'delivered': {'trips': rows}, 'delivery_fraction': {'trips': rows}}
    result = evaluate(nx.path_graph(2), metrics=list(options), measure_options=options)
    assert result['scores'] == {'delivered': 5, 'delivery_fraction': 1}


def test_measure_inputs_survive_steps_and_repeated_runs():
    graph = nx.cycle_graph(5)
    for model in (Attack, Defense):
        for jobs in (1, 2):
            options = {'requested': {'trips': iter([(0, 2, 5)])}}
            sim = model(graph, runs=2, steps=2, attack='id_edge', robust_measure='requested',
                        measure_options=options, _prepare_plots=False)
            assert sim.run_simulation(n_jobs=jobs) == [5, 5, 5]
    for name, options in [('boundary_size', {'group': [0, 1]}),
                          ('specified_pair_reachability', {'pairs': [(0, 1), (1, 2)]}),
                          ('modularity', {'communities': [{0, 1}, {2, 3, 4}]})]:
        def curve(settings):
            return Attack(graph, runs=1, steps=2, attack='id_edge', robust_measure=name,
                          measure_options={name: settings}, _prepare_plots=False).run_single_sim()
        assert curve({k: iter(v) for k, v in options.items()}) == curve(options)


def test_cascade_and_measure_share_one_trip_stream():
    graph = nx.path_graph(4)
    for mode in ('evaluate', 'optimize', 'simulation'):
        rows = iter([(0, 3, 7)])
        options = {'requested': {'trips': rows}}
        case = {'timeline': [{'start': 'motter_lai', 'trips': rows}, {'decision': 'edit'}, {'advance': 1}]}
        if mode == 'evaluate':
            report = evaluate(graph, scenarios=case, metrics='requested', measure_options=options)
            assert report['scores']['requested'] == 7
        elif mode == 'optimize':
            plan = optimize(graph, 'add_edge', 1, 'requested', 'maximize', scenarios=case, measure_options=options)
            assert plan['before'] == plan['after'] == 7
        else:
            sim = Cascading(graph, model='motter_lai', trips=rows, runs=1, steps=2, attack=None, k_a=0,
                            robust_measure='requested', measure_options=options, _prepare_plots=False)
            assert sim.run_single_sim() == [7, 7, 7]


def test_recovery_history_is_a_snapshot():
    sim = Diffusion(nx.path_graph(4), model='SIR', runs=1, steps=2, seed=1)
    sim.track_simulation(0)
    sim.vaccinated.add(1)
    assert not sim.sim_info[0]['protected']


def main():
    test_previous_plan_format()
    test_streamed_plan_replay()
    test_plan_edge_order()
    test_cascade_uses_links_available_at_transfer()
    test_cascade_can_use_new_link()
    test_outage_during_pending_transfer()
    test_repeat_iterated_outages()
    test_repeat_infected_seeds()
    test_repeat_trip_table()
    test_delivery_metrics_share_inputs()
    test_reused_inputs_do_not_change_results()
    test_callback_attributes_are_private()
    test_bound_objective_and_floor()
    test_observed_node_identity()
    test_shared_trip_iterator()
    test_measure_inputs_survive_steps_and_repeated_runs()
    test_cascade_and_measure_share_one_trip_stream()
    test_recovery_history_is_a_snapshot()


if __name__ == '__main__':
    main()
