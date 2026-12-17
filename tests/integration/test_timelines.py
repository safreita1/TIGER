import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.influence import Influence
from graph_tiger.optimization import optimize


def test_epidemic_clock_and_intervention():
    graph = nx.path_graph(4)
    for model in ['SIS', 'SIR']:
        events = [{'start': model, 'infected': [0], 'b': 1, 'd': 0},
                  {'advance': 1}, {'decision': 'cut'}, {'advance': 2}]
        plan = optimize(graph, 'remove_edge', 1, 'infected_count', 'minimize',
                        at='cut', scenarios={'timeline': events}, seed=29)
        assert plan['actions'][0]['removed'] == [(1, 2)]
        assert plan['before'] == 4 and plan['after'] == 2
        result = evaluate(graph, plan, metrics=['infected_count', 'peak_infected'],
                          scenarios={'timeline': events}, trials=3, trace=True, seed=29)
        assert result['scores'] == {'infected_count': 2, 'peak_infected': 2}
        assert len(result['cases'][0]['trials']) == 3


def test_influence_trial_seed_replays_the_whole_curve():
    graph = nx.DiGraph([(0, 1), (2, 1), (1, 3), (3, 4), (0, 4)])
    nx.set_edge_attributes(graph, .6, 'chance')
    for model, options in [('independent_cascade', dict(seeds=[0, 2])),
                           ('competitive_cascade', dict(message_seeds={1: [0], 2: [2]}))]:
        events = [dict(start=model, **options), {'advance': 1}, {'advance': 3}]
        fields = {'probability': 'chance'}
        report = evaluate(graph, metrics='active_count', scenarios={'timeline': events}, edge_fields=fields,
                          trials=8, seed=13, trace=True)
        for trial in report['cases'][0]['trials']:
            direct = Influence(graph, model, runs=1, steps=4, seed=trial['seed'], edge_fields=fields,
                               _prepare_plots=False, **options)
            assert [row['outcomes']['active_count'] for row in trial['trace']] == direct.run_single_sim()


def test_influence_after_node_repair():
    graph = nx.path_graph(4)
    for start in [dict(start='independent_cascade', seeds=[0]),
                  dict(start='competitive_cascade', message_seeds={1: [0], 2: [3]})]:
        events = [dict(start, probability=1), {'remove_nodes': [2]}, {'advance': 1},
                  {'actions': [{'repaired_nodes': [2]}]}, {'advance': 1}, {'remove_nodes': list(graph)},
                  {'advance': 1}]
        report = evaluate(graph, metrics='active_count', scenarios={'timeline': events}, trace=True)
        assert [r['outcomes']['active_count'] for r in report['cases'][0]['trace']] == [1, 1, 2, 2, 3, 0, 0]


def test_influence_timelines():
    graph = nx.path_graph(4)
    cases = [({'start': 'independent_cascade', 'seeds': [0], 'probability': 1}, 3),
             ({'start': 'linear_threshold', 'seeds': [0], 'threshold': 1}, 3),
             ({'start': 'voter', 'initial_state': dict.fromkeys(graph, 1)}, 4),
             ({'start': 'competitive_cascade', 'message_seeds': {'a': [0], 'b': [3]},
               'tracked_state': 'a', 'probability': 1}, 2)]
    for start, count in cases:
        events = [start, {'advance': 2}]
        result = evaluate(graph, metrics='active_count', scenarios={'timeline': events}, seed=29)
        assert result['scores']['active_count'] == count


def test_cascade_timelines():
    graph = nx.path_graph(3)
    start = {'start': 'local_load_sharing', 'initial_load': {0: 0, 1: 2, 2: 0},
             'capacities': {0: 3, 1: 3, 2: 3}}
    events = [start, {'remove_nodes': [1]}, {'advance': 1}]
    result = evaluate(graph, metrics=['lost_load', 'served_load'], scenarios={'timeline': events})
    assert result['scores'] == {'lost_load': 0, 'served_load': 2}
    events = [{'start': 'crucitti', 'r': 0.2}, {'remove_nodes': [1]}, {'advance': 2}]
    result = evaluate(graph, metrics='network_efficiency', scenarios={'timeline': events})
    assert result['scores']['network_efficiency'] == 0


def test_split_runs_and_matching_seeds():
    graph = nx.path_graph(12)
    events = [{'start': 'SIS', 'infected': [0, 5], 'b': 0.4, 'd': 0.2}]
    trajectories = []
    for steps in [[{'advance': 8}], [{'advance': 3}, {'advance': 5}]]:
        result = evaluate(graph, metrics='infected_count', scenarios={'timeline': events + steps},
                          trials=8, seed=29)
        trajectories.append([case['scores'] for case in result['cases'][0]['trials']])
    assert trajectories[0] == trajectories[1]
    assert len({row['infected_count'] for row in trajectories[0]}) > 1


def test_delayed_response_and_original_graph():
    graph = nx.path_graph(5)
    case = {'timeline': [{'remove_nodes': [1]}, {'decision': 'response'}]}
    plan = optimize(graph, 'add_edge', 1, 'reachable_pairs', 'maximize',
                    scenarios=case, at='response', seed=29)
    assert plan['before'] == 3 and plan['after'] == 6
    assert 1 not in plan['actions'][0]['added'][0]
    graph.add_edge(0, 3)
    try:
        evaluate(graph, plan, metrics='reachable_pairs', scenarios=case)
    except ValueError as error:
        assert 'reference graph' in str(error)
    else:
        raise AssertionError('a different reference graph was accepted')


def test_zero_budget_does_not_consume_random_draws():
    graph = nx.path_graph(13)
    protected = dict(actions=[dict(protected_nodes=[0])])
    attack = dict(attack='rnd_node', budget=3)

    def selected(events):
        timeline = [protected] + events + [attack]
        result = evaluate(graph, scenarios=dict(timeline=timeline), trace=True, seed=29)
        return result['cases'][0]['trace'][-1]['failed']

    expected = selected([])
    assert selected([dict(defense='rnd_node', budget=0)]) == expected
    assert selected([dict(attack='rnd_node', budget=0, budget_rule='successes')]) == expected


def test_trace_includes_failed_relays():
    graph = nx.path_graph(2)
    add = dict(relays=['new'], added=[(0, 'new')])
    events = [dict(actions=[add]), dict(start='local_load_sharing',
              capacities={0: 10, 1: 10, 'new': 0}), dict(advance=1)]
    result = evaluate(graph, scenarios=dict(timeline=events), trace=True)
    assert result['cases'][0]['trace'][-1]['failed'] == ['new']
    assert len(graph) == 2


def test_sequential_repairs_protection_and_response():
    graph = nx.path_graph(5)
    nx.set_edge_attributes(graph, 4, 'capacity')
    outages = {1, 3}
    events = [dict(remove_nodes=outages), dict(actions=[dict(repaired_nodes=[1])]),
              dict(degrade=[(2, 3, 0)]), dict(observe=lambda g: set(graph) - set(g)),
              dict(policy=lambda nodes: {'actions': [dict(repaired_nodes=list(nodes))]}, budget=1),
              dict(actions=[dict(protected_edges=[(0, 1)])]), dict(degrade=[(0, 1, 0)])]
    options = dict(delivered=dict(trips=[(0, 4, 4)]))
    report = evaluate(graph, scenarios=dict(timeline=events), metrics=['delivered', 'reachable_pairs'],
                      measure_options=options, trace=True)
    assert report['scores'] == {'delivered': 4, 'reachable_pairs': 10}
    assert report['cases'][0]['trace'][1]['edges'] == 2
    assert outages == {1, 3} and graph[0][1]['capacity'] == 4


def test_process_boundaries_after_site_failures():
    import pytest

    graph = nx.path_graph(3)
    events = [dict(start='SIS', infected=[0], b=1, d=0), dict(remove_nodes=[0, 1, 2]), dict(advance=2)]
    report = evaluate(graph, metrics='infected_count', scenarios=dict(timeline=events))
    assert report['scores']['infected_count'] == 0
    restored = events + [dict(actions=[dict(repaired_nodes=[0])]), dict(advance=1)]
    assert evaluate(graph, metrics='infected_count', scenarios=dict(timeline=restored))['scores']['infected_count'] == 0
    with pytest.raises(ValueError, match='before initializing'):
        evaluate(graph, scenarios=dict(timeline=events + [dict(actions=[dict(relays=[5], added=[(0, 5)])])]))

    events[0] = dict(start='voter', initial_state={0: 1, 1: 0, 2: 0})
    report = evaluate(graph, metrics='active_count', scenarios=dict(timeline=events), trace=True)
    assert [row['outcomes']['active_count'] for row in report['cases'][0]['trace']] == [1, 0, 0, 0]

    events = [dict(actions=[dict(protected_nodes=[0])]),
              dict(attack='id_node', budget=1, budget_rule='successes')]
    report = evaluate(graph, scenarios=dict(timeline=events), trace=True)
    assert report['cases'][0]['trace'][-1]['failed'] == [1]


def test_split_process_around_timed_block_and_detection():
    graph = nx.cycle_graph(8)
    for start, outcome in [(dict(start='SIR', infected=[0], b=.7, d=.3), 'infected_count'),
                           (dict(start='independent_cascade', seeds=[0], probability=.7), 'active_count')]:
        scores = []
        for partition in [[3], [0, 1, 2], [1, 1, 0, 1]]:
            steps = [dict(advance=n) for n in partition]
            events = [dict(actions=[dict(monitors=[2])]), start] + steps
            events += [dict(actions=[dict(blocked_edges=[(3, 4)])])] + steps
            result = evaluate(graph, scenarios=dict(timeline=events), metrics=[outcome, 'detection_delay'],
                              measure_options=dict(detection_delay=dict(miss=7)), trials=4, seed=17)
            scores.append([run['scores'] for run in result['cases'][0]['trials']])
        assert scores[0] == scores[1] == scores[2]


def main():
    test_influence_trial_seed_replays_the_whole_curve()
    test_influence_after_node_repair()
    test_sequential_repairs_protection_and_response()
    test_process_boundaries_after_site_failures()
    test_split_process_around_timed_block_and_detection()
    test_zero_budget_does_not_consume_random_draws()
    test_trace_includes_failed_relays()
    test_epidemic_clock_and_intervention()
    test_influence_timelines()
    test_cascade_timelines()
    test_split_runs_and_matching_seeds()
    test_delayed_response_and_original_graph()


if __name__ == '__main__':
    main()
