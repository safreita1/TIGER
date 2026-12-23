"""Compare small plans and complete failure histories with independent graph calculations."""

from itertools import combinations
import math
from random import Random
import sys

import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize


def network(seed):
    graph = nx.cycle_graph(6, create_using=nx.DiGraph if seed % 2 else nx.Graph)
    rng = Random(seed)
    for u, v in graph.edges:
        graph[u][v].update(length=rng.randint(1, 8), limit=16)
    return graph


def check_portfolios(seed):
    graph = network(seed)
    original = graph.copy()
    rng = Random(seed)
    links = rng.sample(list(nx.non_edges(graph)), 5)
    pool = [dict(added=[edge], attributes=[dict(length=rng.randint(1, 5))], cost=cost)
            for edge, cost in zip(links, [1, 2, 3, 1, 2])]
    cases = [dict(remove_edges=rng.sample(list(graph.edges), 2), weight=w) for w in [1, 3]]

    # Enumerate every affordable subset without calling a TIGER measure or plan helper.
    options = []
    for size in range(4):
        for moves in combinations(pool, size):
            if sum(move['cost'] for move in moves) > 3:
                continue
            scores, pairs = [], []
            for case in cases:
                current = graph.copy()
                for move in moves:
                    current.add_edge(*move['added'][0], **move['attributes'][0])
                current.remove_edges_from(case['remove_edges'])
                paths = nx.all_pairs_dijkstra_path_length(current, weight='length')
                lengths = [d for u, row in paths for v, d in row.items() if u != v]
                pairs.append(len(lengths) if graph.is_directed() else len(lengths) // 2)
                scores.append(sum(1 / d for d in lengths) / (len(graph) * (len(graph) - 1)))
            options.append((min(pairs), (scores[0] + 3 * scores[1]) / 4))
    floor = max(pairs for pairs, _ in options)
    best = max(score for pairs, score in options if pairs >= floor)
    metric = 'average_inverse_distance'
    plan = optimize(graph, 'portfolio', 3, metric, 'maximize', method='joint', candidates=pool,
                    scenarios=cases, aggregate='mean', floors={'reachable_pairs': floor},
                    edge_fields={'distance': 'length'}, seed=seed)
    assert plan['metadata']['optimal'] and plan['spent'] <= 3, seed
    assert math.isclose(plan['after'], best), seed
    replay = evaluate(graph, plan, scenarios=cases, metrics=[metric, 'reachable_pairs'])
    assert math.isclose(replay['scores'][metric], best), seed
    assert all(case['scores']['reachable_pairs'] >= floor for case in replay['cases']), seed
    assert nx.utils.graphs_equal(graph, original), seed


def check_history(seed):
    graph = network(seed)
    original = graph.copy()
    rng = Random(seed)
    node, edge = rng.choice(list(graph)), rng.choice(list(graph.edges))
    events = [dict(actions=[dict(protected_nodes=[node], protected_edges=[edge])])]
    expected = [graph.copy()]
    offline, broken = set(), set()
    intact = graph.copy()
    for _ in range(40):
        v = rng.choice(list(graph))
        link = rng.choice(list(graph.edges))
        u, w = link
        operation = rng.randrange(3)
        if operation == 0:
            if v in offline:
                events.append(dict(actions=[dict(repaired_nodes=[v])]))
                offline.remove(v)
            else:
                events.append(dict(remove_nodes=[v]))
                if v != node:
                    offline.add(v)
        elif operation == 1:
            events.append(dict(degrade=[(u, w, .5)]))
            if link != edge and expected[-1].has_edge(u, w):
                intact[u][w]['limit'] *= .5
        elif link in broken and u not in offline and w not in offline:
            events.append(dict(actions=[dict(repaired=[link])]))
            broken.remove(link)
        else:
            events.append(dict(remove_edges=[link]))
            if link != edge:
                broken.add(link)
        # Rebuild each state from intact assets, independent of the order of repairs.
        current = intact.copy()
        current.remove_nodes_from(offline)
        current.remove_edges_from(broken)
        expected.append(current)
    report = evaluate(graph, scenarios={'timeline': events}, trace='graph', edge_fields={'capacity': 'limit'})
    history = report['cases'][0]['trace']
    assert len(history) == len(expected)
    for i, (row, target) in enumerate(zip(history, expected)):
        assert nx.utils.graphs_equal(row['graph'], target), (seed, i, events[i])
    assert nx.utils.graphs_equal(graph, original), seed


def test_weighted_portfolios():
    for seed in range(4):
        check_portfolios(seed)


def test_failure_histories():
    for seed in range(4):
        check_history(seed)


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for seed in range(count):
        check_portfolios(seed)
        check_history(seed)
    print(count, 'portfolio searches and', count * 41, 'graph snapshots verified')


if __name__ == '__main__':
    main()
