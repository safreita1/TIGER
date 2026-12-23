"""Equivalent network inputs across graph shapes, numeric types and experiment interfaces."""

from itertools import combinations, permutations, product
import math

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.structure import specified_pair_reachability


def test_four_node_demand():
    nodes = range(4)
    trips = [(u, v, 120 - 20 * ((u + 2 * v) % 4)) for u, v in permutations(nodes, 2)]
    tables = []
    for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64,
                  np.float16, np.float32, np.float64):
        # Each request fits, but some origin totals exceed the storage type.
        scale = 256 if np.issubdtype(dtype, np.floating) else 1
        tables.append(np.array([(u, v, scale * amount) for u, v, amount in trips], dtype=dtype))
    for directed in (False, True):
        edges = list(permutations(nodes, 2) if directed else combinations(nodes, 2))
        for mask in range(1 << len(edges)):
            graph = nx.DiGraph() if directed else nx.Graph()
            graph.add_nodes_from(nodes)
            graph.add_edges_from(edge for i, edge in enumerate(edges) if mask & (1 << i))

            # Compute transitive closure independently of the component and descendant routines.
            reach = [[i == j or graph.has_edge(i, j) for j in nodes] for i in nodes]
            for k, i, j in product(nodes, repeat=3):
                reach[i][j] |= reach[i][k] and reach[k][j]
            reached = sum(amount for u, v, amount in trips if reach[u][v])
            expected = reached / sum(amount for _, _, amount in trips)
            for table in tables:
                for pairs in (table, iter(table[::-1])):
                    assert specified_pair_reachability(graph, pairs) == expected, (directed, mask, table.dtype)


def test_discovered_measures():
    seen = set()
    fields = dict(strength='s', distance='d', conductance='g', capacity='c')
    for directed in (False, True):
        baseline = {}
        for dtype in (int, np.uint8, np.float16):
            graph = nx.wheel_graph(6)
            if directed:
                graph = graph.to_directed()
            for _, _, data in graph.edges(data=True):
                data.update(s=dtype(2), d=dtype(100), g=dtype(3), c=dtype(120))
            trips = [(0, v, dtype(120)) for v in (1, 2, 3)]
            values = dict(source=0, target=2, root=1, group=[1, 2], hops=3, failures=1, weight_bound=3,
                          k=2, node=1, edge=(1, 2), pairs=trips, trips=trips, communities=[[0, 1, 2], [3, 4, 5]])
            for weights in ({}, fields):
                options = dict(edge_fields=weights, seed=2)
                for name, info in tiger.get_measures(graph, details=True, edge_fields=weights).items():
                    seen.add(name)
                    keys = info['scalar_required'] + info.get('scalar_one_of', ())[:1]
                    settings = {key: values[key] for key in keys}
                    reference = dict(reference=graph) if 'reference' in info['required'] else {}
                    metric = {name: settings}
                    direct = tiger.measure(graph, name, **options, **reference, **settings)
                    expected = baseline.setdefault((name, bool(weights)), direct)
                    inline = tiger.measure(graph, metric, **options, **reference)
                    report = tiger.evaluate(graph, metrics=metric, **options)
                    sim = tiger.simulate(graph, 'attack', attack_budget=0, metric=metric, trials=1, **options)
                    plan = tiger.optimize(graph, 'protect_node', 1, maximize=metric, **options)
                    replay = tiger.evaluate(graph, plan)
                    scores = direct, inline, report.scores[name], sim.scores[name], plan['before'], replay.scores[name]
                    for score in scores:
                        assert math.isclose(score, expected, rel_tol=1e-6, abs_tol=1e-8), (name, dtype, weights)
    assert seen == set(tiger.get_measures()), seen ^ set(tiger.get_measures())
