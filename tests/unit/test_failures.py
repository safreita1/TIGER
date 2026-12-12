import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures


def test_failure_samples():
    graph = nx.path_graph(5)
    fixed = sample_failures(graph, count=2, trials=4, seed=29)
    assert fixed == sample_failures(graph, count=2, trials=4, seed=29)
    for case in fixed:
        assert len(set(case['remove_nodes'])) == 2
    longer = sample_failures(graph, count=3, trials=4, seed=29)
    assert all(a['remove_nodes'] == b['remove_nodes'][:2] for a, b in zip(fixed, longer))
    unequal = sample_failures(graph, count=2, weights=[0, 1, 1, 0, 0], seed=29)
    assert set(unequal[0]['remove_nodes']) == {1, 2}
    cases = sample_failures(graph, probability=[0, 1, 0, 0], asset='edge', seed=1)
    assert cases == [{'remove_edges': [(1, 2)]}]
    assert evaluate(graph, metrics='reachable_pairs', scenarios=cases)['scores']['reachable_pairs'] == 4


def test_common_causes():
    graph = nx.path_graph(5)
    groups = [[0, 1], [1, 2], [3, 4]]
    cases = sample_failures(graph, groups=groups, probability=[1, 1, 0], seed=1)
    assert cases == [{'remove_nodes': [0, 1, 2]}]
    for options in [dict(probability=-1), dict(probability=0.3, count=1), dict(count=6),
                    dict(count=2, weights=[0, 0, 0, 0, 1]), dict(groups=[[8]], probability=1)]:
        try:
            sample_failures(graph, **options)
        except ValueError:
            continue
        raise AssertionError(options)


def main():
    test_failure_samples()
    test_common_causes()


if __name__ == '__main__':
    main()
