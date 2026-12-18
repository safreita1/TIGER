"""Exercise the full attack, defense, process and scheduling matrix."""

from itertools import combinations, product
import math
from random import Random

import networkx as nx

from graph_tiger.attacks import get_attack_methods, get_attack_category
from graph_tiger.defenses import get_defense_methods, get_defense_category
from graph_tiger.evaluation import evaluate
from graph_tiger.measures import get_measures, run_measure
from graph_tiger.optimization import optimize


def processes(graph):
    return [dict(start='SIS', infected=[0], b=1, d=0),
            dict(start='SIR', infected=[0], b=1, d=1),
            dict(start='independent_cascade', seeds=[0], probability=1),
            dict(start='linear_threshold', seeds=[0], threshold=1),
            dict(start='competitive_cascade', message_seeds={1: [0], 2: [8]}, probability=1),
            dict(start='voter', initial_state={v: v % 2 for v in graph}),
            dict(start='motter_lai', r=.25), dict(start='crucitti', r=.25),
            dict(start='local_load_sharing', initial_load=dict.fromkeys(graph, 1),
                 capacities=dict.fromkeys(graph, 10))]


def check(graph, start, attack, defense, reverse, staggered):
    events = [{'attack': attack}, {'defense': defense}]
    if reverse:
        events.reverse()
    if staggered:
        events.insert(1, {'advance': 1})
    timeline = [start] + events + [{'advance': 2}]
    metrics = ['reachable_pairs', 'component_count', 'largest_connected_component',
               'average_inverse_distance', 'bridges', 'operating_fraction']
    model = start['start']
    try:
        result = evaluate(graph, metrics=metrics, scenarios={'timeline': timeline}, seed=635, trace=True)
    except ValueError as error:
        if 'NetMelt and NetGel require a connected graph' not in str(error):
            raise
        # Verify the policy's precondition on the prefix before counting a rejection.
        target = next(i for i, event in enumerate(timeline) if event.get('attack') == 'netmelt_edge'
                      or event.get('defense') == 'add_edge_netgel')
        prefix = evaluate(graph, metrics='component_count', scenarios={'timeline': timeline[:target]}, seed=635)
        assert prefix['scores']['component_count'] > 1
        return False
    current = graph.copy()
    infected, recovered = {0}, set()
    protected = set()
    for step in result['cases'][0]['trace']:
        event = step['event']
        if 'attack' in event:
            assert len(step['failed']) + len(step['blocked']) == 1
            if get_attack_category(attack) == 'node':
                assert set(step['blocked']) <= protected
                assert not protected.intersection(step['failed'])
                current.remove_nodes_from(step['failed'])
            else:
                for edge in step['failed']:
                    current.remove_edge(*edge)
        if 'defense' in event:
            if get_defense_category(defense) == 'node':
                protected.update(event['selected'])
            else:
                for move in event['selected']:
                    for edge in move['removed']:
                        current.remove_edge(*edge)
                    for edge in move['added']:
                        assert not current.has_edge(*edge)
                        current.add_edge(*edge)
        infected.intersection_update(current)
        recovered.intersection_update(current)
        if 'advance' in event:
            current.remove_nodes_from(step['failed'])
            if model in ['SIS', 'SIR']:
                new = {v for u in infected for v in current[u]} - infected - recovered
                if model == 'SIR':
                    recovered.update(infected)
                    infected = new
                else:
                    infected.update(new)
        outcomes = step['outcomes']
        if model in ['SIS', 'SIR']:
            assert outcomes['infected_count'] == len(infected)
            assert outcomes['recovered_count'] == len(recovered)
        if model == 'local_load_sharing':
            assert math.isclose(sum(outcomes[k] for k in ['served_load', 'lost_load', 'pending_load']), len(graph))
        if 'active_count' in outcomes:
            assert 0 <= outcomes['active_count'] <= len(current)
        assert (step['nodes'], step['edges']) == (len(current), current.size())
    components = list(nx.connected_components(current))
    expected = [sum(len(c) * (len(c) - 1) // 2 for c in components), len(components),
                max(map(len, components), default=0), nx.global_efficiency(current),
                len(list(nx.bridges(current))), len(current) / len(graph)]
    for name, value in zip(metrics, expected):
        assert math.isclose(value, result['scores'][name], abs_tol=1e-10), (name, value, result['scores'][name])
    return True


def independent(graph, moves, metric, k):
    target = graph.copy()
    for move in moves:
        target.remove_edges_from(move.get('removed', []))
        target.add_edges_from(move.get('added', []))
    if not nx.is_connected(target):
        return None
    if metric in ('spectral_scaling', 'generalized_robustness_index') and nx.is_bipartite(target):
        return None
    return run_measure(target, metric, k=k, raw=True, seed=Random(52).randrange(2**31))


def check_objective(graph, action, metric, direction, k, method):
    key = 'added' if action == 'add_edge' else 'removed'
    pairs = list(nx.non_edges(graph) if key == 'added' else graph.edges)
    candidates = [{key: [pair]} for pair in pairs]
    options = dict(seed=52, method=method, connectivity='require', spend='exact', candidates=pairs)
    if math.isfinite(k):
        options['measure_options'] = {metric: {'k': k}}
    result = optimize(graph, action, 2, metric, direction, **options)
    replay = evaluate(graph, result, metrics=metric)['scores'][metric]
    edited = independent(graph, result['actions'], metric, k)
    assert math.isclose(replay, result['after'], abs_tol=1e-8)
    assert math.isclose(edited, replay, abs_tol=1e-8)
    assert result['spent'] == 2
    if method == 'joint':
        values = [independent(graph, group, metric, k) for group in combinations(candidates, 2)]
        best = (min if direction == 'minimize' else max)(v for v in values if v is not None and math.isfinite(v))
        assert math.isclose(replay, best, abs_tol=1e-8), (replay, best)


def objectives():
    exact = [(m, float('inf')) for m in get_measures()]
    sampled = [(m, 3) for m in ('average_vertex_betweenness', 'average_edge_betweenness',
                                 'effective_resistance', 'number_spanning_trees', 'natural_connectivity')]
    graph = nx.cycle_graph(6)
    graph.add_edges_from([(0, 2), (1, 4), (3, 5)])
    count = 0
    for (metric, k), action, direction, method in product(exact + sampled, ['add_edge', 'remove_edge'],
                                                          ['minimize', 'maximize'], ['ranked', 'greedy', 'joint']):
        check_objective(graph, action, metric, direction, k, method)
        count += 1
    assert count == 264
    print(count, 'objective and replay checks')


def labeled_policies():
    """Replay every two-policy ordering on string and mixed node labels."""

    original = nx.watts_strogatz_graph(17, 6, .2, seed=892)
    count = 0
    for mixed in [False, True]:
        labels = {v: ('port', v) if mixed and v % 2 else 'port-{}'.format(v) for v in original}
        graph = nx.relabel_nodes(original, labels)
        baseline = graph.copy()
        for attack, defense, reverse in product(get_attack_methods(), get_defense_methods(), [False, True]):
            events = [dict(attack=attack, budget=2, budget_rule='successes' if reverse else 'attempts'),
                      dict(defense=defense, budget=2)]
            if reverse:
                events.reverse()
            options = dict(metrics=['reachable_pairs', 'operating_fraction', 'average_inverse_distance'],
                           scenarios=dict(timeline=events), trials=3, seed=82, trace=True)
            runs = evaluate(graph, **options)
            assert runs == evaluate(graph, n_jobs=3, **options), events
            assert nx.utils.graphs_equal(graph, baseline)
            for trial in runs['cases'][0]['trials']:
                current = graph.copy()
                for step in trial['trace']:
                    if 'attack' in step['event']:
                        for asset in step['failed']:
                            if get_attack_category(attack) == 'edge':
                                current.remove_edge(*asset)
                            else:
                                current.remove_node(asset)
                    elif get_defense_category(defense) == 'edge':
                        for move in step['event']['selected']:
                            for edge in move.get('removed', []):
                                current.remove_edge(*edge)
                            for u, v in move['added']:
                                assert u in current and v in current and u != v and not current.has_edge(u, v)
                                current.add_edge(u, v)
                    assert (len(current), current.size()) == (step['nodes'], step['edges'])
                pairs = sum(len(c) * (len(c) - 1) // 2 for c in nx.connected_components(current))
                assert pairs == trial['scores']['reachable_pairs']
                assert len(current) / len(graph) == trial['scores']['operating_fraction']
                assert math.isclose(nx.global_efficiency(current), trial['scores']['average_inverse_distance'])
            count += 1
    assert count == 1296
    print(count, 'labeled policy and worker comparisons')


def main():
    objectives()
    labeled_policies()
    graph = nx.circular_ladder_graph(5)
    accepted = rejected = 0
    for start in processes(graph):
        for attack, defense, reverse, staggered in product(get_attack_methods(), get_defense_methods(),
                                                          [False, True], [False, True]):
            if check(graph, start, attack, defense, reverse, staggered):
                accepted += 1
            else:
                rejected += 1
        print(start['start'], accepted, 'completed so far,', rejected, 'verified precondition failures')
    assert accepted + rejected == 11664
    assert nx.utils.graphs_equal(graph, nx.circular_ladder_graph(5))


if __name__ == '__main__':
    main()
