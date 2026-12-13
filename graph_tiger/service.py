"""Demand, routes and pair service for simple undirected graphs."""

from collections import defaultdict
from itertools import islice
import math
from numbers import Real

import networkx as nx
import numpy as np


def _positive(value):
    return isinstance(value, Real) and math.isfinite(value) and value > 0


def _validate_lengths(graph, weight):
    if weight is not None and any(not _positive(data.get(weight)) for _, _, data in graph.edges(data=True)):
        raise ValueError('each edge requires a positive length')


def delivery(graph, trips, routes=None, weight=None, capacity='capacity'):
    """Route each demand once and share each overloaded link proportionally.

    :param graph: operating undirected graph, with optional edge capacities
    :param trips: triples (source, destination, positive demand)
    :param routes: ordered primary and backup paths per trip, or None for shortest paths
    :param weight: positive length attribute, or None for hop count
    :param capacity: nonnegative capacity attribute, missing means unlimited
    :return: requested, reachable, delivered, lost, delivery_fraction and chosen paths

    Paths use the first available alternative. Each routed demand receives
    the smallest proportional share on its route. Unused capacity is not
    reassigned in a second pass.
    """

    if graph.is_directed() or graph.is_multigraph():
        raise ValueError('delivery requires a simple undirected graph')
    trips = list(trips)
    if routes is not None and len(routes) != len(trips):
        raise ValueError('supply one list of routes per trip')
    _validate_lengths(graph, weight)
    for _, _, data in graph.edges(data=True):
        if capacity in data and not (_positive(data[capacity]) or data[capacity] == 0):
            raise ValueError('capacities must be finite and nonnegative')

    load, paths = defaultdict(float), []
    for i, (u, v, amount) in enumerate(trips):
        if not _positive(amount) or u == v:
            raise ValueError('trips require distinct endpoints and positive demand')
        path = []
        if routes is None:
            if u in graph and v in graph:
                try:
                    path = nx.shortest_path(graph, u, v, weight=weight)
                except nx.NetworkXNoPath:
                    pass
        else:
            for route in routes[i]:
                if not route or route[0] != u or route[-1] != v or len(set(route)) != len(route):
                    raise ValueError('each backup must be a simple route between the trip endpoints')
                if not path and all(graph.has_edge(a, b) for a, b in zip(route, route[1:])):
                    path = list(route)
        paths.append(path)
        for a, b in zip(path, path[1:]):
            load[frozenset((a, b))] += amount

    requested = sum(t[2] for t in trips)
    reachable = served = 0
    for path, (_, _, amount) in zip(paths, trips):
        if path:
            reachable += amount
            ratios = [graph[a][b].get(capacity, math.inf) / load[frozenset((a, b))]
                      for a, b in zip(path, path[1:])]
            served += amount * min(1, min(ratios))
    return dict(requested=requested, reachable_demand=reachable, delivered=served,
                lost_demand=requested - served, delivery_fraction=served / requested if requested else None,
                paths=paths)


def alternative_paths(graph, source, target, count=3, weight=None):
    """Return up to count shortest simple routes, in increasing length order."""

    if not isinstance(count, int) or count < 0:
        raise ValueError('count must be a nonnegative integer')
    _validate_lengths(graph, weight)
    try:
        return list(islice(nx.shortest_simple_paths(graph, source, target, weight=weight), count))
    except nx.NetworkXNoPath:
        return []


def pair_service(reference, graph, weight=None, stretch=1.5, block_size=256):
    """Measure service on originally connected pairs, allowing new intermediate sites.

    :param reference: original simple undirected graph
    :param graph: operating graph after decisions and disruptions
    :param weight: edge length field, or None for unit lengths
    :param stretch: maximum surviving distance divided by the original distance
    :param block_size: number of sources in one shortest-path batch
    :return: pair retention, detour fraction and retained efficiency
    """

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    if not _positive(stretch) or stretch < 1 or not isinstance(block_size, int) or block_size < 1:
        raise ValueError('stretch must be at least one and block_size a positive integer')
    n = len(reference)
    nodes = list(reference) + [v for v in graph if v not in reference]

    for source in (reference, graph):
        if source.is_directed() or source.is_multigraph():
            raise ValueError('pair service requires simple undirected graphs')
        _validate_lengths(source, weight)

    def matrix(source):
        working = source.copy()
        working.add_nodes_from(nodes)
        convert = getattr(nx, 'to_scipy_sparse_array', None) or nx.to_scipy_sparse_matrix
        result = csr_matrix(convert(working, nodelist=nodes, weight=weight, dtype=float))
        # Older SciPy shortest-path kernels require C int indices even
        # when NetworkX returns sparse arrays with 64-bit indices.
        if max(len(nodes), result.nnz) <= np.iinfo(np.int32).max:
            result.indices = result.indices.astype(np.int32, copy=False)
            result.indptr = result.indptr.astype(np.int32, copy=False)
        return result

    total = reachable = within = 0
    before = after = 0.
    if n > 1:
        base, current = matrix(reference), matrix(graph)
        for start in range(0, n, block_size):
            rows = np.arange(start, min(start + block_size, n), dtype=np.int32)
            old = dijkstra(base, directed=False, indices=rows)[:, :n]
            new = dijkstra(current, directed=False, indices=rows)[:, :n]
            pairs = np.isfinite(old) & (old > 0)
            active = pairs & np.isfinite(new)
            total += int(pairs.sum())
            reachable += int(active.sum())
            within += int((active & (new <= stretch * old)).sum())
            before += float(np.reciprocal(old[pairs]).sum())
            after += float(np.reciprocal(new[active]).sum())
    return dict(reachable_pair_retention=reachable / total if total else None,
                detour_fraction=within / total if total else None,
                retained_efficiency=after / before if before else None)
