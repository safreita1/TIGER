"""Lateral movement across disruption, protection and recovery events."""

from itertools import product

import networkx as nx
import pytest

from graph_tiger.attacks import get_attack_methods
from graph_tiger.defenses import get_defense_methods
from graph_tiger.evaluation import evaluate
from graph_tiger.graphs import graph_loader
from graph_tiger.lateral import LateralMovement
from graph_tiger.optimization import optimize


def start(graph, **options):
    settings = dict(source=0, targets=[len(graph) - 1], steal=1,
                    credentials={'a': {'stored': [0], 'opens': list(graph)}})
    return dict(start='lateral_movement', **dict(settings, **options))


def test_interrupted_run():
    for graph in [nx.path_graph(4), nx.path_graph(4, create_using=nx.DiGraph)]:
        events = [start(graph), {'advance': 1}, {'decision': 'response'}, {'advance': 2}]
        scenario = {'timeline': events}
        metrics = ['reached', 'compromised_count', 'caught']
        result = evaluate(graph, metrics=metrics, scenarios=scenario, trace=True)
        assert result['scores'] == dict(reached=1, compromised_count=4, caught=0)
        assert [r['outcomes']['reached'] for r in result['cases'][0]['trace']] == [0, 0, 0, 0, 1]
        for method in ['ranked', 'greedy', 'joint']:
            plan = optimize(graph, 'portfolio', 1, 'reached', 'minimize', method=method, scenarios=scenario,
                            candidates=[{'blocked_edges': [(0, 1)]}, {'blocked_nodes': [2]}])
            assert plan['before'] == 1 and plan['after'] == 0 and plan['spent'] == 1
            result = evaluate(graph, plan, metrics=metrics, scenarios=scenario, trace='graph')
            assert result['scores'] == dict(reached=0, compromised_count=2, caught=0)
            assert result['cases'][0]['termination'] == 'stuck'
            assert result['cases'][0]['trace'][-1]['graph'].size() == 3
        assert list(graph.edges) == [(0, 1), (1, 2), (2, 3)]


def test_policy_pairs():
    # The only possible visit is the opposite endpoint. Query the operating graph
    # independently so the expected result does not depend on a particular tie break.
    graph = nx.circulant_graph(9, [1, 2])
    directed = graph.to_directed()
    directed.remove_edges_from([(8, 0), (1, 2)])
    for network in [graph, directed]:
        original = network.copy()
        check_policy_pairs(network)
        assert nx.utils.graphs_equal(network, original)


def check_policy_pairs(graph):
    edge = (0, 8)
    access = {0: {'stored': [0], 'opens': [8]}}
    for attack in get_attack_methods():
        for defense in get_defense_methods():
            a, d = {'attack': attack}, {'defense': defense}
            for method in sorted(LateralMovement.methods):
                initial = start(graph, method=method, credentials=access)
                for events in [[a, initial, d], [d, initial, a]]:
                    case = {'timeline': events + [{'decision': 'response'}, {'advance': 1}]}
                    options = dict(candidates=[{'blocked_edges': [edge]}], scenarios=case, seed=17)
                    if graph.is_directed() and (attack in ('ns_node', 'ns_line_edge') or defense == 'ns_node'):
                        with pytest.raises(ValueError, match='undirected'):
                            evaluate(graph, scenarios=case, seed=17)
                        with pytest.raises(ValueError, match='undirected'):
                            optimize(graph, 'portfolio', 1, 'reached', 'minimize', **options)
                        continue
                    result = evaluate(graph, metrics=['reached', 'compromised_count'], scenarios=case,
                                      trace='graph', seed=17)
                    trace = result['cases'][0]['trace']
                    reached = int(trace[-1]['graph'].has_edge(*edge))
                    visited = int(0 in trace[1]['graph']) + reached
                    assert result['scores'] == dict(reached=reached, compromised_count=visited)
                    plan = optimize(graph, 'portfolio', 1, 'reached', 'minimize', **options)
                    assert plan['before'] == reached and plan['after'] == 0
                    assert plan['spent'] == reached
                    if graph.is_directed():
                        assert evaluate(graph, plan, scenarios=case)['scores']['reached'] == 0


def test_directed_policy_search():
    graph = nx.DiGraph()
    graph.add_nodes_from(range(9))
    graph.add_edges_from((i, (i + offset) % 9) for i in graph for offset in (1, 2, 4))
    graph.add_edge(0, 8)
    original = graph.copy()
    searches = [('ranked', None), ('greedy', None), ('joint', 'enumerate'), ('joint', 'beam')]
    policies = [{'attack': 'netmelt_edge'}, {'defense': 'add_edge_netgel'}]
    for rule, order, slot in product(sorted(LateralMovement.methods), [policies, policies[::-1]], range(3)):
        events = order.copy()
        events.insert(slot, start(graph, method=rule, credentials={0: {'stored': [0], 'opens': [8]}}))
        scenario = {'timeline': events + [{'decision': 'edit'}, {'advance': 1}]}
        initial = evaluate(graph, scenarios=scenario, trace='graph', seed=17)
        current = initial['cases'][0]['trace'][-1]['graph']
        reached = int(current.has_edge(0, 8))
        # Restrict the search to links available both initially and at the decision.
        old = [e for e in graph.edges if current.has_edge(*e)][:2]
        new = [e for e in nx.non_edges(graph) if not current.has_edge(*e)][:2]
        actions = dict(remove_node=[2, 4], protect_node=[2, 4], remove_edge=old, protect_edge=old, add_edge=new,
                       rewire_edge=[dict(removed=[u], added=[v]) for u, v in zip(old, new)],
                       portfolio=[dict(blocked_nodes=[8]), dict(monitors=[8])])
        for (method, solver), action in product(searches, actions):
            mode = 'replacement' if action == 'rewire_edge' else None
            plan = optimize(graph, action, 1, 'reached', 'minimize', scenarios=scenario, mode=mode,
                            method=method, solver=solver, spend='exact', candidates=actions[action], seed=17)
            replay = evaluate(graph, plan, scenarios=scenario)
            assert plan['before'] == reached and plan['spent'] == 1
            assert plan['after'] == replay['scores']['reached'] == (0 if action == 'portfolio' else reached)
    assert nx.utils.graphs_equal(graph, original)


def test_reference_endpoints_and_account_sets():
    graph = nx.path_graph(4)
    for node, outcome, count in [(0, 'unavailable', 0), (1, 'stuck', 1), (3, 'stuck', 3)]:
        failure = {'remove_nodes': [node]}
        for events, expected, visits in [([failure, start(graph)], outcome, count),
                                         ([start(graph), failure], 'stuck', max(1, count))]:
            case = {'timeline': events + [{'advance': 4}]}
            row = evaluate(graph, scenarios=case, metrics=['reached', 'compromised_count'])['cases'][0]
            assert row['scores'] == dict(reached=0, compromised_count=visits)
            assert row['termination'] == expected

    for options, state in [(dict(source=3), 'reached'), (dict(detection=1), 'caught'), (dict(steal=0), 'stuck')]:
        case = {'timeline': [start(graph, **options), {'advance': 3}, {'remove_nodes': [3]}, {'advance': 1}]}
        row = evaluate(graph, scenarios=case, metrics=['reached', 'caught'])['cases'][0]
        assert row['scores'] == dict(reached=int(state == 'reached'), caught=int(state == 'caught'))
        assert row['termination'] == state

    for options in [dict(source=10), dict(targets=[10]), dict(runs=1), dict(steps=1), dict(seed=2),
                    dict(credentials={0: {'stored': [10], 'opens': []}})]:
        with pytest.raises(ValueError):
            evaluate(graph, scenarios={'timeline': [start(graph, **options)]})


def test_repairs_and_direction():
    graph = nx.path_graph(4, create_using=nx.DiGraph)
    graph.add_edge(2, 1)
    events = [start(graph), {'advance': 1}, {'remove_nodes': [1]}, {'actions': [{'repaired_nodes': [1]}]},
              {'remove_edges': [(2, 1)]}, {'actions': [{'blocked_edges': [(2, 1)]}]}]
    with pytest.raises(ValueError, match='operating assets'):
        evaluate(graph, scenarios={'timeline': events})
    events[-1] = {'actions': [{'repaired': [(2, 1)], 'blocked_edges': [(2, 1)], 'monitors': [2]}]}
    case = {'timeline': events + [{'advance': 2}]}
    values = evaluate(graph, scenarios=case, metrics=['reached', 'detected_at'], trace='graph')
    assert values['scores'] == dict(reached=1, detected_at=2)
    assert set(values['cases'][0]['trace'][-1]['graph'].edges) == set(graph.edges)
    events[-1] = {'actions': [{'blocked_nodes': [3]}]}
    assert evaluate(graph, scenarios={'timeline': events + [{'advance': 2}]})['scores']['reached'] == 0

    # A new link to an isolated vertex has no original degree weight.
    graph.remove_edge(2, 3)
    events = [start(graph, method='id_node'), {'advance': 2}, {'decision': 'edit'}, {'advance': 1}]
    scenario = {'timeline': events}
    plan = optimize(graph, 'add_edge', 1, 'reached', 'maximize', candidates=[(3, 2), (2, 3)],
                    scenarios=scenario, seed=17)
    assert plan['before'] == 0 and plan['after'] == 1
    assert plan['actions'][0]['added'] == [(2, 3)]
    with pytest.raises(ValueError, match='different reference'):
        evaluate(graph.reverse(), plan, scenarios=scenario)
    mixed = [scenario, {'timeline': [{'start': 'SIR', 'infected': [0]}, {'advance': 1}]}]
    assert evaluate(graph, scenarios=mixed, aggregate='mean')['scores'] == {'largest_connected_component': 3}


def test_directed_search_and_replay():
    graph = nx.cycle_graph(5).to_directed()
    for u, v in graph.edges:
        graph[u][v]['cost'] = 1
    events = [start(graph), {'decision': 'edit'}, {'advance': 1}]
    case = {'timeline': events}
    options = dict(scenarios=case, seed=3, edge_fields={'cost': 'cost'}, spend='exact', method='joint')
    for solver in ['enumerate', 'beam']:
        plan = optimize(graph, 'remove_edge', 2, 'reached', 'minimize', candidates=[(4, 0), (0, 4)],
                        solver=solver, budget_unit='cost', **options)
        assert plan['spent'] == 2 and plan['after'] == 0
        result = evaluate(graph, plan, scenarios=case, trace='graph')
        assert result['scores'] == {'reached': 0}
        assert result['cases'][0]['trace'][-1]['graph'].size() == graph.size() - 2
    case = {'timeline': [start(graph), {'attack': 'netmelt_edge'}, {'defense': 'add_edge_netgel'}, {'advance': 1}]}
    result = evaluate(graph, scenarios=case, seed=3, trace='graph')
    history = result['cases'][0]['trace']
    assert not history[2]['graph'].has_edge(*history[1]['failed'][0])
    assert history[2]['graph'].size() == graph.size()


def test_trials_and_standalone_agree():
    graph = graph_loader('ENT', n=32, seed=17)
    for method in sorted(LateralMovement.methods):
        for hygiene in ['low', 'medium', 'high']:
            options = dict(method=method, hygiene=hygiene, detection=.1)
            events = [dict(start='lateral_movement', **options), {'advance': 2}, {'advance': 3}]
            kwargs = dict(scenarios={'timeline': events}, metrics=['reached', 'compromised_count', 'caught'],
                          seed=23, trials=4, trace=True)
            result = evaluate(graph, **kwargs)
            assert result == evaluate(graph, n_jobs=2, **kwargs)
            for trial in result['cases'][0]['trials']:
                sim = LateralMovement(graph, seed=trial['seed'], steps=5, runs=1, **options)
                assert sim.run_single_sim() == [row['outcomes']['reached'] for row in trial['trace']]
                assert trial['scores']['compromised_count'] == len(sim.compromised)
                assert trial['scores']['caught'] == int(sim.outcome == 'caught')


def test_weighted_cases_and_response():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 2, 'minutes')
    initial = start(graph)
    options = dict(metrics=['reached', 'compromised_count', 'diameter', 'detection_delay'],
                   measure_options={'detection_delay': {'miss': 7}}, edge_fields={'distance': 'minutes'},
                   trials=2, aggregate='mean', seed=8)
    cases = []
    for node, weight in [(1, 1), (3, 3)]:
        events = [initial, {'advance': 1}, {'actions': [{'monitors': [node]}]},
                  {'observe': lambda g: g.size()},
                  {'policy': lambda size: [{'blocked_edges': [(2, 3)]}] if size == 3 else [], 'budget': 1},
                  {'advance': 2}]
        cases.append({'timeline': events, 'weight': weight})
    result = evaluate(graph, scenarios=cases, **options)
    assert result['scores'] == dict(reached=0, compromised_count=3, diameter=6, detection_delay=5.5)
    assert evaluate(graph, scenarios=cases, n_jobs=2, **options) == result


def test_search_actions():
    graph = nx.path_graph(4, create_using=nx.DiGraph)
    events = [start(graph), {'advance': 1}, {'decision': 'edit'}, {'advance': 2}]
    case = {'timeline': events}
    for action in ['protect_node', 'protect_edge', 'remove_node', 'remove_edge', 'add_edge', 'rewire_edge']:
        mode = 'replacement' if action == 'rewire_edge' else None
        for method in ['greedy', 'ranked', 'joint']:
            plan = optimize(graph, action, 1, 'compromised_count', 'minimize', spend='exact', mode=mode,
                            method=method, scenarios=case, seed=4)
            result = evaluate(graph, plan, scenarios=case, metrics='compromised_count')
            assert plan['before'] == 4 and plan['spent'] == 1
            assert result['scores']['compromised_count'] == plan['after']
    plan = optimize(graph, 'rewire_edge', 1, 'reached', 'minimize', scenarios=case,
                    mode='degree_preserving', budget_unit='swaps', spend='exact')
    assert evaluate(graph, plan, scenarios=case)['scores']['reached'] == plan['after']

    events = [start(graph), {'decision': 'guard'}, {'remove_edges': [(1, 2)]}, {'advance': 3}]
    case = {'timeline': events}
    candidates = [{'protected_edges': [(1, 2)]}, {'protected_edges': [(0, 1)]}]
    plan = optimize(graph, 'portfolio', 1, 'reached', 'minimize', candidates=candidates,
                    scenarios=case, trials=3, seed=17, n_jobs=2, spend='exact')
    assert plan['actions'][0]['protected_edges'] == [(0, 1)]
    assert evaluate(graph, plan, scenarios=case)['scores'] == {'reached': 0}
