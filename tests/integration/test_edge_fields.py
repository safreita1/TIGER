"""Exercise multiple edge roles through the public experiment interfaces."""

import math

import networkx as nx
import numpy as np
import pytest

from graph_tiger.attacks import get_attack_methods, run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import get_defense_methods, run_defense_method
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.influence import Influence
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize
from graph_tiger.simulations import Simulation


def test_multiple_roles():
    graph = nx.Graph()
    graph.add_edge(0, 1, minutes=1, seats=3, flow=2, g=2)
    graph.add_edge(1, 2, minutes=2, seats=4, flow=2, g=3)
    graph.add_edge(0, 2, minutes=7, seats=5, flow=2, g=1)
    fields = dict(distance='minutes', capacity='seats', strength='flow', conductance='g')
    scores = evaluate(graph, metrics=['delivered', 'diameter', 'spectral_radius', 'number_spanning_trees'],
                      edge_fields=fields, measure_options={'delivered': {'trips': [(0, 2, 5)]}})['scores']
    assert scores['delivered'] == 3
    assert scores['diameter'] == 3
    assert math.isclose(scores['spectral_radius'], 4)
    assert math.isclose(scores['number_spanning_trees'], 11)


def test_edits_and_replay():
    graph = nx.path_graph(4)
    fields = {'distance': 'minutes', 'capacity': 'seats', 'cost': 'price'}
    nx.set_edge_attributes(graph, 1, 'minutes')
    nx.set_edge_attributes(graph, 5, 'seats')
    nx.set_edge_attributes(graph, 2, 'price')
    calls = []

    def link(u, v):
        calls.append((u, v))
        return dict(minutes=.5, seats=9, price=v - u)

    for method in ['ranked', 'joint', 'greedy']:
        calls.clear()
        plan = optimize(graph, 'add_edge', 2, 'average_distance', 'minimize', method=method,
                        edge_fields=fields, edge_attributes=link, budget_unit='cost')
        assert plan['spent'] == 2 and plan['actions'][0]['attributes'][0]['price'] == 2
        assert len(calls) == len(set(calls)) == 3
        score = evaluate(graph, plan, metrics='average_distance')['scores']['average_distance']
        assert math.isclose(score, plan['after'])
        with pytest.raises(ValueError):
            evaluate(graph, plan, edge_fields={})
        for key in fields.values():
            copy = graph.copy()
            copy[0][1][key] += 1
            with pytest.raises(ValueError):
                evaluate(copy, plan)
    assert graph.size() == 3

    timeline = [{'degrade': [(0, 1, .4)]}, {'remove_edges': [(0, 1)]},
                {'actions': [{'repaired': [(0, 1)]}, {'capacity': [(0, 1, 1)]}]}]
    result = evaluate(graph, metrics='delivered', scenarios={'timeline': timeline}, edge_fields=fields,
                      measure_options={'delivered': {'trips': [(0, 3, 10)]}})
    assert result['edge_fields'] == fields
    assert result['scores']['delivered'] == 3 and graph[0][1]['seats'] == 5


def test_simulation_roles():
    graph = nx.path_graph(3)
    graph[0][1].update(p=1., share=.6, seats=1)
    graph[1][2].update(p=0., share=.4, seats=2)
    fields = dict(probability='p', strength='share', capacity='seats')
    for model in ['SIS', 'SIR']:
        events = [{'start': model, 'infected': [0], 'd': 0}, {'advance': 2}]
        result = evaluate(graph, metrics='infected_count', edge_fields=fields, scenarios={'timeline': events})
        assert result['scores']['infected_count'] == 2
        events.insert(2, {'actions': [{'added': [(0, 2)], 'attributes': [dict(p=1, share=.7, seats=3)]}]})
        result = evaluate(graph, metrics='infected_count', edge_fields=fields, scenarios={'timeline': events + [{'advance': 1}]})
        assert result['scores']['infected_count'] == 3
    for model in ['linear_threshold', 'independent_cascade']:
        options = dict(threshold=.5) if model == 'linear_threshold' else {}
        sim = Influence(graph, model=model, edge_fields=fields, seeds=[0], steps=3, runs=1,
                        seed=2, _prepare_plots=False, **options)
        assert sim.run_single_sim()[-1] == 2
    with pytest.raises(ValueError):
        Diffusion(graph, edge_fields=fields, b=.3)
    with pytest.raises(ValueError):
        Influence(graph, edge_fields=fields, probability=.3)
    assert sample_failures(graph, 'edge', edge_fields=fields) == [{'remove_edges': [(0, 1)]}]
    for allocation in ['degree', 'greedy', 'proportional', 'max_flow']:
        sim = Cascading(graph, model='local_load_sharing', initial_failures=[1],
                        allocation=allocation, edge_fields=fields, attack=None,
                        capacities={0: 10, 1: 10, 2: 10}, initial_load={0: 0, 1: 6, 2: 0},
                        runs=1, steps=1, _prepare_plots=False)
        sim.run_local_load_sharing_step()
        assert all(value <= graph[u][v]['seats'] for (u, v), value in sim.last_transfers.items())
        assert math.isclose(sum(sim.load.values()) + sim.lost_load, 6)
        assert sim.lost_load >= 3


def test_prepared_graph_roles():
    graph = nx.complete_graph(3)
    for u, v in graph.edges:
        graph[u][v].update(short=1, long=10 if (u, v) == (0, 2) else 1, p=1, off=0)
    prepared = Simulation.prepare_graph(graph)
    for key, expected in [('short', 0), ('long', 1), ('short', 0)]:
        sim = Cascading(prepared, model='motter_lai', attack=None, runs=1, steps=2,
                        edge_fields={'distance': key}, _prepare_plots=False)
        assert sim.capacity_og[1] == expected
    for key in ['p', 'off', 'p']:
        options = dict(model='SIS', c=.5, d=0, runs=4, steps=3, seed=42,
                       edge_fields={'probability': key}, _prepare_plots=False)
        expected = 3 if key == 'p' else 1
        for workers in [1, 2]:
            scores = Diffusion(prepared, **options).run_simulation(n_jobs=workers)
            assert scores[-1] == expected
    graph[0][1]['efficiency'] = 1
    graph[1][2]['efficiency'] = 1
    graph[0][2]['efficiency'] = .25
    fields = {'efficiency': 'efficiency'}
    sim = Cascading(graph, model='crucitti', edge_fields=fields, attack=None, steps=2, _prepare_plots=False)
    assert sim.capacity_og[1] == 1
    events = [{'start': 'crucitti'}, {'advance': 2}]
    scores = evaluate(graph, metrics=['network_efficiency', 'retained_efficiency'],
                      edge_fields=fields, scenarios={'timeline': events})['scores']
    assert math.isclose(scores['network_efficiency'], 5 / 6)
    assert math.isclose(scores['retained_efficiency'], 1)


def test_weighted_policies():
    graph = nx.path_graph(6)
    for u, v in graph.edges:
        graph[u][v].update(flow=8 if u == 4 else 1, time=u + 1)
    fields = {'strength': 'flow', 'distance': 'time'}
    assert run_attack_method(graph, 'id_node', k=1, edge_fields=fields) == [4]
    assert run_defense_method(graph, 'id_node', k=1, edge_fields=fields) == [4]
    for method in get_attack_methods():
        result = run_attack_method(graph, method, k=2, seed=4, edge_fields=fields)
        assert len(set(result)) == 2
    for method in get_defense_methods():
        result = run_defense_method(graph, method, k=2, seed=4, edge_fields=fields,
                                    edge_attributes={'flow': 2, 'time': 3})
        if isinstance(result, dict):
            assert result['attributes'] == [{'flow': 2, 'time': 3}] * 2
        else:
            assert len(set(result)) == 2
    case = {'timeline': [{'attack': 'id_node'}, {'defense': 'add_edge_deg'}]}
    record = evaluate(graph, edge_fields=fields, scenarios=case, trace=True,
                      edge_attributes={'flow': 2, 'time': 3})['cases'][0]
    assert record['trace'][0]['failed'] == [4]
    assert record['trace'][1]['event']['selected'][0]['attributes'][0]['flow'] == 2


def test_reject_invalid_fields():
    graph = nx.path_graph(2)
    for role, values in [('probability', [-1, 1.1]), ('distance', [0]), ('conductance', [0]),
                         ('cost', [0, 1.5]), ('efficiency', [0]), ('strength', [-1]), ('capacity', [-1])]:
        for value in values + [None, math.nan, math.inf, True, '1']:
            graph[0][1]['data'] = value
            with pytest.raises(ValueError, match=role):
                evaluate(graph, edge_fields={role: 'data'})
    for fields in ['data', {1: 'a'}, {'strength': ''}, {'cost': 4}]:
        with pytest.raises(ValueError):
            evaluate(graph, edge_fields=fields)
    graph[0][1]['data'] = 2
    with pytest.raises(ValueError, match='distance'):
        evaluate(graph, edge_fields={'capacity': 'data', 'distance': 'data'},
                 scenarios={'timeline': [{'degrade': [(0, 1, 0)]}]})


def test_direct_additions_and_grouped_failures():
    from graph_tiger.defenses import add_edge_netgel, add_edge_pref, rewire_edge_pref, rewire_edge_pref_rnd

    graph = nx.cycle_graph(7)
    nx.set_edge_attributes(graph, 2, 's')
    nx.set_edge_attributes(graph, .4, 'p')
    fields = dict(strength='s', probability='p')
    for method in [add_edge_netgel, add_edge_pref, rewire_edge_pref, rewire_edge_pref_rnd]:
        data = {'s': 3, 'p': .7}
        options = {'rng': np.random.RandomState(24)} if method in [rewire_edge_pref, rewire_edge_pref_rnd] else {}
        result = method(graph, k=2, edge_fields=fields, edge_attributes=data, **options)
        assert result['attributes'] == [data, data]
    cases = sample_failures(graph, 'edge', edge_fields=fields, regimes=[(1., 0.)])
    assert cases == [{'remove_edges': []}]


def test_zero_strength_support():
    graph = nx.cycle_graph(5)
    nx.set_edge_attributes(graph, 0, 'x')
    fields = {'strength': 'x'}
    assert run_measure(graph, 'average_clustering_coefficient', edge_fields=fields) == 0
    assert run_measure(graph, 'spectral_radius', edge_fields=fields) == 0
    assert run_measure(graph, 'largest_connected_component', edge_fields=fields) == 5
    with pytest.raises(ValueError, match='connected'):
        run_attack_method(graph, 'netmelt_edge', edge_fields=fields, k=1)
    with pytest.raises(ValueError, match='connected'):
        run_defense_method(graph, 'add_edge_netgel', edge_fields=fields, k=1, edge_attributes={'x': 2})
    for u, v in nx.path_graph(5).edges:
        graph[u][v]['x'] = 2
    assert run_attack_method(graph, 'netmelt_edge', edge_fields=fields, k=1)[0] != (0, 4)


def main():
    test_direct_additions_and_grouped_failures()
    test_zero_strength_support()
    test_multiple_roles()
    test_edits_and_replay()
    test_simulation_roles()
    test_prepared_graph_roles()
    test_weighted_policies()
    test_reject_invalid_fields()


if __name__ == '__main__':
    main()
