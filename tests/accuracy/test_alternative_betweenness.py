"""Check endpoint sampling against direct enumeration on small graphs."""

from itertools import combinations
from math import isclose
from random import Random, getstate
from unittest.mock import patch

import networkx as nx
import pytest

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize
from graph_tiger.structure import alternative_betweenness


def test_pair_sampling_matches_independent_reference():
    # A cycle with an isolate has at most two simple routes per pair.
    graph = nx.cycle_graph(['a', 3, ('x', 1), 'b', 5])
    graph.add_node('isolated')
    original = graph.copy()
    pairs = list(combinations(graph, 2))
    state = getstate()
    for q in [1, 7, len(pairs), len(pairs) + 1]:
        sample = Random(19).sample(pairs, min(q, len(pairs)))
        nodes = dict.fromkeys(graph, 0.)
        links = dict.fromkeys((frozenset(e) for e in graph.edges), 0.)
        for u, v in sample:
            paths = list(nx.all_simple_paths(graph, u, v))
            for path in paths:
                credit = len(pairs) / len(sample) / len(paths)
                for node in path[1:-1]:
                    nodes[node] += credit
                for edge in zip(path, path[1:]):
                    links[frozenset(edge)] += credit
        options = dict(k=2, q=q, seed=19)
        scores = alternative_betweenness(graph, **options)
        assert list(scores) == list(graph)
        for v in graph:
            assert isclose(scores[v], nodes[v] / 10)
            assert isclose(alternative_betweenness(graph, v, normalized=False, **options), nodes[v])
        for u, v in graph.edges:
            expected = links[frozenset((u, v))]
            assert isclose(alternative_betweenness(graph, edge=(v, u), **options), expected / 15)
            assert isclose(alternative_betweenness(graph, edge=(u, v), normalized=False, **options), expected)
    assert getstate() == state
    assert nx.utils.graphs_equal(graph, original)


def test_sampling_convergence_and_work_limit():
    graph = nx.star_graph(4)
    assert alternative_betweenness(graph, 0, 3) == 1
    # A pair containing the center contributes zero. A leaf pair contributes
    # one, scaled by all ten pairs and divided by the six eligible pairs.
    assert alternative_betweenness(graph, 0, 3, q=1, seed=2) == 0
    assert isclose(alternative_betweenness(graph, 0, 3, q=1, seed=0), 10 / 6)
    assert alternative_betweenness(graph, k=3, q=10) == alternative_betweenness(graph, k=3)
    graph = nx.path_graph(10000)
    with patch('graph_tiger.structure.nx.shortest_simple_paths') as search:
        # Use a fresh direct route per call without constructing all pairs.
        search.side_effect = lambda g, u, v, weight=None: iter([[u, v]])
        assert not any(alternative_betweenness(graph, k=1, q=5, seed=13).values())
        assert search.call_count == 5
        assert len({frozenset(call.args[1:]) for call in search.call_args_list}) == 5


def test_sampling_plan_seed_and_exact_rescore():
    graph = nx.path_graph(7)
    metric = 'alternative_betweenness'
    options = {metric: dict(node=2, k=2, q=5)}
    result = evaluate(graph, metrics=metric, measure_options=options, seed=31)
    child = result['cases'][0]['seed']
    assert result['scores'][metric] == alternative_betweenness(graph, 2, 2, q=5, seed=child)
    plan = optimize(graph, 'add_edge', 1, metric, 'minimize', measure_options=options, seed=31)
    assert plan['before'] == result['scores'][metric]
    assert plan['after'] == evaluate(graph, plan, metrics=metric)['scores'][metric]
    edited = graph.copy()
    for action in plan['actions']:
        edited.add_edges_from(action['added'])
    exact = evaluate(graph, plan, metrics=metric, measure_options={metric: dict(node=2, k=2)})
    assert exact['scores'][metric] == alternative_betweenness(edited, 2, 2)
    edge = {metric: dict(edge=(1, 2), k=2, q=5)}
    observed = evaluate(graph, metrics=metric, measure_options=edge, seed=31)
    assert observed['scores'][metric] == alternative_betweenness(graph, edge=(2, 1), k=2, q=5, seed=child)


def test_three_routes_with_mixed_pair_counts():
    graph = nx.complete_bipartite_graph(2, 3)
    graph.add_edge(0, 5)
    # Three tied two-hop routes between 0 and 1, one mandatory bridge
    # between 0 and 5. With all pairs selected, raw bridge credit is five.
    assert alternative_betweenness(graph, edge=(0, 5), k=3, q=15, normalized=False) == 5
    for q in [4, 15]:
        scores = alternative_betweenness(graph, k=3, q=q, seed=17)
        for node in graph:
            assert isclose(scores[node], alternative_betweenness(graph, node, 3, q=q, seed=17))


def test_sampling_domains():
    assert alternative_betweenness(nx.Graph(), k=1, q=1) == {}
    assert alternative_betweenness(nx.path_graph(2), 1, 1, q=1) == 0
    assert alternative_betweenness(nx.path_graph(2), edge=(1, 0), k=1, q=1) == 1
    assert alternative_betweenness(nx.path_graph(2), edge=(0, 2), k=1, q=1) is None
    for q in [False, 0, -1, 1.2]:
        with pytest.raises(ValueError):
            alternative_betweenness(nx.path_graph(3), 1, 2, q=q)
    with pytest.raises(ValueError):
        alternative_betweenness(nx.path_graph(3), 1, 2, edge=(1, 2))
    assert alternative_betweenness(nx.DiGraph(), k=2) == {}
    graph = nx.DiGraph([(0, 1), (1, 2), (1, 0)])
    assert alternative_betweenness(graph, edge=(0, 1), k=2) == 2/6
    assert alternative_betweenness(graph, edge=(1, 0), k=2) == 1/6
    assert alternative_betweenness(graph, node=1, k=2) == .5
    assert alternative_betweenness(graph, k=1, q=4, seed=43) == alternative_betweenness(graph, k=1, q=4, seed=43)
    with pytest.raises(ValueError):
        evaluate(nx.path_graph(3), metrics='alternative_betweenness',
                 measure_options={'alternative_betweenness': dict(k=2)})


def main():
    test_pair_sampling_matches_independent_reference()
    test_sampling_convergence_and_work_limit()
    test_sampling_plan_seed_and_exact_rescore()
    test_three_routes_with_mixed_pair_counts()
    test_sampling_domains()


if __name__ == '__main__':
    main()
