import networkx as nx

from graph_tiger.evaluation import evaluate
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


def test_influence_timelines():
    graph = nx.path_graph(4)
    cases = [({'start': 'independent_cascade', 'seeds': [0], 'probability': 1}, 3),
             ({'start': 'linear_threshold', 'seeds': [0], 'threshold': 1, 'weight': None}, 3),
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


def main():
    test_epidemic_clock_and_intervention()
    test_influence_timelines()
    test_cascade_timelines()
    test_split_runs_and_matching_seeds()
    test_delayed_response_and_original_graph()


if __name__ == '__main__':
    main()
