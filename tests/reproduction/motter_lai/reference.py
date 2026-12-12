"""Small-graph geodesic reference for hard and soft overload models."""

from fractions import Fraction
from itertools import combinations

import networkx as nx


def routes(graph, efficiency):
    """Enumerate simple routes and split one unit evenly over tied minimizers."""

    load = dict.fromkeys(graph, Fraction(0))
    service = Fraction(0)
    for u, v in combinations(graph, 2):
        distances = {}
        for path in nx.all_simple_paths(graph, u, v):
            factors = [efficiency[frozenset(e)] for e in zip(path, path[1:])]
            if all(factors):
                distances[tuple(path)] = sum(1 / f for f in factors)
        if distances:
            shortest = min(distances.values())
            service += 1 / shortest
            tied = [p for p, length in distances.items() if length == shortest]
            for path in tied:
                for node in path[1:-1]:
                    load[node] += Fraction(1, len(tied))
    return load, service


def reference(graph, trigger, margin, rounds, soft=False):
    """Return newly failed sets and the sum of reciprocal unordered distances."""

    current = graph.copy()
    efficiency = {frozenset(e): Fraction(1) for e in graph.edges}
    initial, _ = routes(graph, efficiency)
    capacity = {v: (1 + Fraction(str(margin))) * x for v, x in initial.items()}
    current.remove_node(trigger)
    for _ in range(rounds):
        load, _ = routes(current, efficiency)
        overloaded = {v for v in current if load[v] > capacity[v]}
        if soft:
            factor = {v: capacity[v] / load[v] if v in overloaded else Fraction(1) for v in current}
            efficiency = {frozenset((u, v)): min(factor[u], factor[v]) for u, v in current.edges}
        else:
            current.remove_nodes_from(overloaded)
        _, service = routes(current, efficiency)
        yield overloaded, float(service)
