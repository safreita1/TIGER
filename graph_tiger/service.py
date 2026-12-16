"""Demand, routes and pair service for simple undirected graphs."""

from collections import defaultdict
from itertools import islice
import math
from numbers import Real

import networkx as nx
import numpy as np

from graph_tiger._edge_fields import native_number, validated_graph


def _positive(value):
    return isinstance(value, Real) and math.isfinite(value) and value > 0


def service_over_time(demand, served, target, durations=None, deadline=None):
    """Summarize service observed at each interval start, beginning at disruption.

    :param demand: positive amounts requested per interval, not rates
    :param served: amounts delivered from those requests in the same intervals
    :param target: minimum acceptable fraction served
    :param durations: positive durations, default one time unit per observation
    :param deadline: optional positive time allowed for recovery
    :return: duration share, first observed recovery time and deadline ratio,
        cumulative unmet amount and its demand share. Unobserved recovery is None.
    """

    def number(value):
        value = native_number(value)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError('service observations and references must be finite numbers')
        return value

    demand, served = list(map(number, demand)), list(map(number, served))
    durations = [1] * len(demand) if durations is None else list(map(number, durations))
    target = number(target)
    deadline = None if deadline is None else number(deadline)
    if not demand or len(demand) != len(served) or len(demand) != len(durations):
        raise ValueError('supply one demand, amount served and duration per interval')
    if not 0 <= target <= 1 or (deadline is not None and deadline <= 0):
        raise ValueError('supply a target in [0, 1] and a positive deadline')
    available = []
    for d, s, dt in zip(demand, served, durations):
        if d <= 0 or dt <= 0 or not 0 <= s <= d:
            raise ValueError('positive demand and duration and a served amount within demand are required')
        available.append(s == d if target == 1 else s / d >= target)
    # Only ratios require total duration and demand. Express both in bounded units.
    time_scale, amount_scale = max(durations), max(demand)
    elapsed = math.fsum(dt / time_scale for dt in durations)
    uptime = math.fsum(dt / time_scale for dt, ok in zip(durations, available) if ok)
    requested = math.fsum(d / amount_scale for d in demand)
    try:
        recovery = math.fsum(durations[:available.index(True)]) if any(available) else None
        unmet = math.fsum(d - s for d, s in zip(demand, served))
    except OverflowError as error:
        raise ValueError('rescale amounts or durations to represent service totals') from error
    ratio = recovery / deadline if recovery is not None and deadline is not None else None
    if ratio is not None and not math.isfinite(ratio):
        raise ValueError('recovery ratio exceeds the representable range')
    return dict(availability=uptime / elapsed, recovery_time=recovery, recovery_ratio=ratio,
                unmet_demand=unmet, unmet_share=unmet / amount_scale / requested)


def _trips(trips):
    result = []
    for u, v, amount in trips:
        if u == v or isinstance(amount, bool) or not _positive(amount):
            raise ValueError('trips require distinct endpoints and positive demand')
        result.append((u, v, native_number(amount)))
    return result


def delivery(graph, trips, routes=None, edge_fields=None, blocked_nodes=(), blocked_edges=(), node_capacity=None):
    """Route each demand once and share each overloaded link proportionally.

    :param graph: operating undirected graph, with optional edge capacities
    :param trips: triples (source, destination, positive demand)
    :param routes: ordered primary and backup paths per trip, or None for shortest paths
    :param blocked_nodes: sites closed to this class of trips, including endpoints
    :param blocked_edges: links closed to this class of trips in either direction
    :param node_capacity: optional site attribute limiting demand, including at endpoints
    :param edge_fields: distance and capacity names. Without a capacity mapping,
        use the conventional capacity attribute where present, unlimited elsewhere.
    :return: requested, reachable, delivered, lost, delivery_fraction and chosen paths

    Paths use the first available alternative. Each routed demand receives
    the smallest proportional share on its route. Unused capacity is not
    reassigned in a second pass.
    """

    if graph.is_directed() or graph.is_multigraph():
        raise ValueError('delivery requires a simple undirected graph')
    trips = _trips(trips)
    if blocked_nodes or blocked_edges:
        graph = graph.copy()
        graph.remove_nodes_from(blocked_nodes)
        graph.remove_edges_from(blocked_edges)
    if routes is not None and len(routes) != len(trips):
        raise ValueError('supply one list of routes per trip')
    graph, fields = validated_graph(graph, edge_fields)
    weight = fields.get('distance')
    capacity = fields.get('capacity', 'capacity')
    for _, _, data in graph.edges(data=True):
        if capacity in data and not (_positive(data[capacity]) or data[capacity] == 0):
            raise ValueError('capacities must be finite and nonnegative')

    if node_capacity is not None:
        for _, data in graph.nodes(data=True):
            value = data.get(node_capacity)
            if isinstance(value, bool) or not (_positive(value) or value == 0):
                raise ValueError('each site needs a finite nonnegative capacity')

    load, site_load, paths = defaultdict(float), defaultdict(float), []
    for i, (u, v, amount) in enumerate(trips):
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
        if node_capacity is not None:
            for site in path:
                site_load[site] += amount
        for a, b in zip(path, path[1:]):
            load[frozenset((a, b))] += amount

    requested = sum(t[2] for t in trips)
    reachable = served = 0
    for path, (_, _, amount) in zip(paths, trips):
        if path:
            reachable += amount
            ratios = [graph[a][b].get(capacity, math.inf) / load[frozenset((a, b))]
                      for a, b in zip(path, path[1:])]
            if node_capacity is not None:
                ratios.extend(graph.nodes[v][node_capacity] / site_load[v] for v in path)
            served += amount * min(1, min(ratios))
    return dict(requested=requested, reachable_demand=reachable, delivered=served,
                lost_demand=requested - served, delivery_fraction=served / requested if requested else None,
                paths=paths)


def alternative_paths(graph, source, target, count=3, edge_fields=None):
    """Return up to count shortest simple routes, in increasing length order."""

    if not isinstance(count, int) or count < 0:
        raise ValueError('count must be a nonnegative integer')
    graph, fields = validated_graph(graph, edge_fields)
    weight = fields.get('distance')
    try:
        return list(islice(nx.shortest_simple_paths(graph, source, target, weight=weight), count))
    except nx.NetworkXNoPath:
        return []


def pair_service(reference, graph, edge_fields=None, stretch=1.5, block_size=256):
    """Measure service on originally connected pairs, allowing new intermediate sites.

    :param reference: original simple undirected graph
    :param graph: operating graph after decisions and disruptions
    :param edge_fields: optional distance attribute for both graphs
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
        _, fields = validated_graph(source, edge_fields)
    weight = fields.get('distance')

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
