"""Compare timed disruptions against explicit paths and synchronous support loss."""

import networkx as nx
import pytest

from graph_tiger.cascading import Cascading
from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize
from graph_tiger.service import delivery


def run(graph, events, metrics='reachable_pairs', **kwargs):
    return evaluate(graph, scenarios={'timeline': events}, metrics=metrics, trace='graph', **kwargs)['cases'][0]


def test_trip_load():
    graph = nx.Graph([(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 5), (4, 6), (5, 6)])
    graph.add_node(7)
    trips = [(0, 6, 9), (0, 4, 2), (5, 2, 3), (0, 6, 3), (7, 0, 10)]
    nx.set_edge_attributes(graph, 1, 'minutes')
    for minutes in [1, 4]:
        graph[0][3]['minutes'] = minutes
        expected = dict.fromkeys(graph, 0.)
        for u, v, demand in trips[:-1]:
            paths = list(nx.all_shortest_paths(graph, u, v, weight='minutes'))
            for path in paths:
                for node in path[1:-1]:
                    expected[node] += demand / len(paths)
        sim = Cascading(graph, attack=None, trips=trips, edge_fields={'distance': 'minutes'})
        assert sim.load == pytest.approx(expected)
    for options in [dict(c=1), dict(model='local_load_sharing'), dict(backend='gpu')]:
        with pytest.raises(ValueError, match='trips'):
            Cascading(graph, attack=None, trips=trips, **options)
    for invalid in [[(0, 1, -1)], [(0, 0, 2)], [(0, 50, 1)]]:
        with pytest.raises(ValueError):
            Cascading(graph, attack=None, trips=invalid)


def test_rerouting_and_recovery():
    graph = nx.cycle_graph(4)
    for model in ['motter_lai', 'crucitti']:
        start = dict(start=model, trips=[(0, 2, 6)], r=.2)
        events = [start, dict(remove_nodes=[1]), dict(advance=1)]
        case = run(graph, events)
        if model == 'motter_lai':
            assert case['trace'][-1]['failed'] == [3]
            events += [dict(actions=[dict(repaired_nodes=[1, 3])]), dict(advance=1)]
            assert run(graph, events)['scores']['reachable_pairs'] == 6
        else:
            assert case['trace'][-1]['outcomes']['network_efficiency'] < .8


def test_partial_service():
    graph = nx.cycle_graph(4)
    nx.set_node_attributes(graph, 8, 'berths')
    nx.set_edge_attributes(graph, 1, 'time')
    options = dict(trips=[(0, 2, 6), (1, 2, 4)], node_capacity='berths', blocked_edges=[(0, 3)])
    assert delivery(graph, **options)['delivered'] == pytest.approx(8)
    assert delivery(graph, blocked_nodes=[1], **options)['delivered'] == 0
    events = [dict(set_nodes=[(2, {'berths': 4})]), dict(set_edges=[(1, 2, {'time': 9})])]
    result = run(graph, events, ['delivered', 'reachable_demand'], edge_fields={'distance': 'time'},
                 measure_options={'delivered': options})
    assert result['scores'] == pytest.approx({'delivered': 4, 'reachable_demand': 10})
    assert delivery(result['trace'][-1]['graph'], [(0, 2, 1)], edge_fields={'distance': 'time'})['paths'] == [[0, 3, 2]]
    assert graph[1][2]['time'] == 1 and graph.nodes[2]['berths'] == 8
    with pytest.raises(ValueError):
        run(graph, [dict(set_edges=[(1, 2, {'time': -1})])], edge_fields={'distance': 'time'})
    with pytest.raises(ValueError):
        delivery(graph, options['trips'], node_capacity='missing')


def test_derating():
    graph = nx.path_graph(3)
    events = [dict(start='local_load_sharing', r=2), dict(degrade_nodes=[(1, .2)]), dict(advance=2),
              dict(actions=[dict(repaired_nodes=[1])]), dict(advance=1)]
    case = run(graph, events, ['served_load', 'lost_load'])
    assert case['trace'][2]['failed'] == [1]
    assert case['scores'] == {'served_load': 4, 'lost_load': 0}
    assert case['trace'][-1]['nodes'] == 3
    with pytest.raises(ValueError):
        run(graph, [dict(degrade_nodes=[(0, .5)])])


def test_support():
    graph = nx.path_graph(6)
    rules = [dict(target=2, providers=[0, 1]), dict(target=3, providers=[2]),
             dict(target=4, providers={0: 2, 1: 1}, minimum=2, delay=1),
             dict(target=5, providers=[0, 1], minimum=2)]
    start = dict(start='coupled', dependencies=rules)
    events = [start, dict(remove_nodes=[0]), dict(advance=1), dict(actions=[dict(repaired_nodes=[0])]),
              dict(advance=1), dict(remove_nodes=[0, 1]), dict(advance=2)]
    trace = run(graph, events)['trace']
    assert [row['failed'] for row in trace] == [[], [0], [5], [], [], [0, 1], [2], [3, 4]]
    start = dict(start='SIS', infected=[0], b=1, d=0, dependencies=[dict(target=1, providers=[5])])
    case = run(graph, [start, dict(remove_nodes=[5]), dict(advance=2)], 'infected_count')
    assert case['scores']['infected_count'] == 1
    for rule in [dict(target=0, providers=[]), dict(target=1, providers=[0], minimum=2),
                 dict(target=1, providers=[0], delay=-1), dict(target=1, providers=[20])]:
        with pytest.raises(ValueError):
            run(graph, [dict(start='coupled', dependencies=[rule])])


def test_solver():
    def solve(graph, step):
        value = nx.maximum_flow_value(graph, 0, 2, capacity='lanes')
        graph.clear()
        return dict(outcomes={'throughput': value}, failed_edges=[(0, 1)] if step == 1 else [])

    graph = nx.cycle_graph(4)
    nx.set_edge_attributes(graph, 3, 'lanes')
    events = [dict(start='coupled', solver=solve), dict(advance=2),
              dict(actions=[dict(repaired=[(1, 0)])]), dict(advance=1)]
    case = run(graph, events, 'solver_throughput')
    assert [row['outcomes'].get('solver_throughput') for row in case['trace']] == [None, 6, 3, 3, 6]
    assert graph.size() == 4
    for invalid in [dict(unknown=[]), dict(failed_edges=[(0, 2)]), dict(failed_nodes=[8]),
                    dict(outcomes={'throughput': float('nan')})]:
        with pytest.raises(ValueError):
            run(graph, [dict(start='coupled', solver=lambda g, t: invalid), dict(advance=1)])


def test_joint_plan():
    graph = nx.path_graph(5)
    rules = [dict(target=2, providers=[0]), dict(target=3, providers=[2])]
    events = [dict(decision='initial'), dict(start='coupled', dependencies=rules),
              dict(remove_nodes=[0]), dict(advance=2)]
    options = dict(scenarios=dict(timeline=events), seed=9, n_jobs=2)
    plan = optimize(graph, 'protect_node', 1, 'reachable_pairs', 'maximize', **options)
    report = evaluate(graph, plan=plan, metrics='reachable_pairs', **options)
    assert report['scores']['reachable_pairs'] == 10


def test_repaired_states():
    graph = nx.path_graph(3)
    restore = [dict(remove_nodes=[0]), dict(advance=1), dict(actions=[dict(repaired_nodes=[0])])]
    events = [dict(start='SIR', infected=[0], b=0, d=1), dict(advance=1)] + restore
    assert run(graph, events, 'recovered_count')['scores']['recovered_count'] == 1
    events = [dict(start='independent_cascade', seeds=[0], probability=1)] + restore + [dict(advance=1)]
    assert run(graph, events, 'active_count')['scores']['active_count'] == 1
    events = [dict(remove_nodes=[0]), dict(start='motter_lai', trips=[(0, 2, 4)]), dict(advance=1)]
    assert run(graph, events)['scores']['reachable_pairs'] == 1
    with pytest.raises(ValueError):
        run(graph, [dict(start='motter_lai', trips=[(9, 2, 4)])])


def test_live_links():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 8, 'lanes')
    start = dict(start='local_load_sharing', r=5)
    events = [start, dict(set_edges=[(0, 1, {'lanes': 0})]), dict(remove_nodes=[0]), dict(advance=1)]
    result = run(graph, events, 'lost_load', edge_fields={'capacity': 'lanes'})
    assert result['scores']['lost_load'] == 1
    events = [dict(start, solver=lambda g, t: {'failed_edges': [(0, 1)], 'failed_nodes': [0]} if t == 1 else {}),
              dict(advance=2)]
    case = run(graph, events, 'lost_load')
    assert case['trace'][1]['failed_edges'] == [(0, 1)] and case['scores']['lost_load'] == 1
    graph = nx.path_graph(2)
    nx.set_edge_attributes(graph, 1., 'speed')
    events = [dict(start='crucitti'), dict(set_edges=[(0, 1, {'speed': .4})])]
    case = run(graph, events, 'network_efficiency', edge_fields={'efficiency': 'speed'})
    assert case['scores']['network_efficiency'] == pytest.approx(.4)


def test_live_probabilities():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 1., 'chance')
    fields = {'probability': 'chance'}
    start = dict(start='independent_cascade', seeds=[0])
    with pytest.raises(ValueError, match='use edge_fields'):
        run(graph, [dict(start, probability='chance')])
    for chance, expected in [(0., 1), (1., 3)]:
        events = [start, dict(set_edges=[(0, 1, {'chance': chance})]), dict(advance=2)]
        case = run(graph, events, edge_fields=fields)
        assert case['trace'][-1]['outcomes']['active_count'] == expected
        assert graph[0][1]['chance'] == 1.
    with pytest.raises(ValueError, match='invalid probability'):
        run(graph, [start, dict(set_edges=[(0, 1, {'chance': 2})])], edge_fields=fields)


def test_bad_options():
    graph = nx.path_graph(3)
    for options in [{}, dict(solver=4), dict(unknown=1, solver=lambda g, t: {}),
                    dict(dependencies=[dict(target=-1, providers=[0])])]:
        with pytest.raises(ValueError):
            run(graph, [dict(start='coupled', **options)])
    with pytest.raises(ValueError, match='CPU'):
        run(graph, [dict(start='coupled', solver=lambda g, t: {})], backend='gpu')
    for event in [dict(degrade_nodes=[(0, -1)]), dict(set_nodes=[(1, {})])]:
        with pytest.raises(ValueError):
            run(graph, [dict(start='local_load_sharing'), event])


def main():
    test_trip_load()
    test_rerouting_and_recovery()
    test_partial_service()
    test_derating()
    test_support()
    test_solver()
    test_joint_plan()
    test_repaired_states()
    test_live_links()
    test_live_probabilities()
    test_bad_options()


if __name__ == '__main__':
    main()
