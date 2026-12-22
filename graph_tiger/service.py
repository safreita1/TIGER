"""Demand, routes and pair service for simple directed and undirected graphs."""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from fractions import Fraction
from itertools import islice
import math
import sys

import networkx as nx
import numpy as np

from graph_tiger._edge_fields import distance_scale, require_graph, routing_graph, validated_graph
from graph_tiger._validation import (_Ratio, canonical_number, check_bool, exact_number, finite, integer, native_number,
                                     nonnegative, positive, reported_number)
from graph_tiger.utils import _items


def _target_fraction(target):
    """Recover a ratio such as 5/6 only if it rounds back to the supplied target."""
    fraction = exact_number(target)
    if isinstance(target, (float, np.floating)) and 0 < target < 1:
        ratio = fraction.limit_denominator()
        if float(ratio) == target:
            # Equality with either the given decimal or its source ratio meets an inclusive target.
            return min(fraction, ratio)
    return fraction


def service_over_time(demand, served, target, durations=None, deadline=None):
    """Summarize service observed at each interval start, beginning at disruption.

    :param demand: positive amounts requested per interval, not rates
    :param served: amounts delivered from those requests in the same intervals
    :param target: minimum acceptable fraction served in [0, 1]
    :param durations: positive durations, default one time unit per observation
    :param deadline: optional positive time allowed for recovery
    :return: dictionary with availability (time fraction meeting the target), recovery_time
        (first interval start meeting it), recovery_ratio (recovery time divided by deadline),
        unmet_demand and unmet_share. Missing recovery gives None for both time and ratio.
        Without a deadline only the ratio is omitted from the calculation and set to None.
    """

    def number(value):
        value = canonical_number(value)
        if not finite(value):
            raise ValueError('service observations and references must be finite numbers')
        return value

    demand = [exact_number(number(d)) for d in demand]
    served = [exact_number(number(s)) for s in served]
    durations = [1] * len(demand) if durations is None else list(map(number, durations))
    target = number(target)
    deadline = None if deadline is None else number(deadline)
    if not demand or len(demand) != len(served) or len(demand) != len(durations):
        raise ValueError('supply one demand, amount served and duration per interval')
    if not 0 <= target <= 1 or (deadline is not None and deadline <= 0):
        raise ValueError('supply a target in [0, 1] and a positive deadline')
    # Compare amounts before rounding the served fraction, including for large counts.
    fraction = _target_fraction(target)
    available = []
    for d, s, dt in zip(demand, served, durations):
        if d <= 0 or dt <= 0 or not 0 <= s <= d:
            raise ValueError('positive demand and duration and a served amount within demand are required')
        available.append(s >= d * fraction)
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


def _trips(trips, convert=native_number):
    result = []
    for u, v, amount in _items(trips, 'trips'):
        if u == v or not positive(amount):
            raise ValueError('trips require distinct endpoints and positive demand')
        result.append((u, v, convert(amount)))
    return result


def _routes(routes):
    """Read routes in trip order, including when trips share one backup iterator."""
    if isinstance(routes, Mapping):
        if not all(integer(i) and 0 <= i < len(routes) for i in routes):
            raise ValueError('route keys must be consecutive trip indices starting at zero')
        routes = [routes[i] for i in range(len(routes))]

    streams = {}

    def read(items):
        if not isinstance(items, Iterator):
            return items
        if id(items) not in streams:
            streams[id(items)] = (items, list(items))
        return streams[id(items)][1]

    return [[read(path) for path in read(group)] for group in routes]


def delivery(graph, trips, routes=None, edge_fields=None, blocked_nodes=(), blocked_edges=(),
             node_capacity=None, shared_capacity=False):
    """Route each demand once and share each overloaded link proportionally.

    :param graph: simple operating graph. Undirected links always share capacity.
    :param shared_capacity: on digraphs, pool opposite arcs with equal limits. Otherwise
        each direction has its own capacity. See Orlowski et al., SNDlib (2010), doi:10.1002/net.20371.
    :param trips: triples (source, destination, positive demand)
    :param routes: lists or finite iterators of paths in trip order, or a mapping from zero-based trip
        index to that trip's paths. Use the first available path per trip, or pass None to compute shortest paths
    :param blocked_nodes: sites closed to this class of trips, including endpoints
    :param blocked_edges: links or directed arcs closed to this class of trips
    :param node_capacity: optional site attribute limiting demand, including at endpoints
    :param edge_fields: distance and capacity names. Without a capacity mapping,
        use the conventional capacity attribute where present, unlimited elsewhere.
    :return: dictionary with requested, reachable_demand, delivered, lost_demand, delivery_fraction
        and paths. The fraction is None for zero requested demand.

    Automatic routes visit neighbors in node order to break ties. Explicit routes
    use the first available alternative. Each routed demand receives
    the smallest proportional share on its route. Unused capacity is not
    reassigned in a second pass.
    """

    values = _delivery(graph, trips, routes, edge_fields, blocked_nodes, blocked_edges, node_capacity, shared_capacity)
    return {key: reported_number(value) for key, value in values.items()}


def _delivery(graph, trips, routes=None, edge_fields=None, blocked_nodes=(), blocked_edges=(),
              node_capacity=None, shared_capacity=False):
    """Keep proportional shares exact through objective and constraint comparisons."""
    require_graph(graph)
    if graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('delivery requires a simple graph')
    check_bool(shared_capacity, 'shared_capacity', ValueError)
    directional = graph.is_directed() and not shared_capacity

    def resource(u, v):
        return (u, v) if directional else frozenset((u, v))

    graph, fields = validated_graph(graph, edge_fields)
    trips = _trips(trips, exact_number)
    if routes is not None:
        routes = _routes(routes)
    blocked_nodes = list(_items(blocked_nodes, 'blocked_nodes'))
    blocked_edges = list(_items(blocked_edges, 'blocked_edges', edges=True))
    if blocked_nodes or blocked_edges:
        graph = graph.copy()
        graph.remove_nodes_from(blocked_nodes)
        graph.remove_edges_from(blocked_edges)
    if routes is not None and len(routes) != len(trips):
        raise ValueError('supply one list of routes per trip')
    capacity = fields.get('capacity', 'capacity')
    for _, _, data in graph.edges(data=True):
        if capacity in data and not nonnegative(data[capacity]):
            raise ValueError('capacities must be finite and nonnegative')
    if shared_capacity and graph.is_directed():
        for u, v, data in graph.edges(data=True):
            if graph.has_edge(v, u) and exact_number(data.get(capacity)) != exact_number(graph[v][u].get(capacity)):
                raise ValueError('opposite arcs sharing capacity must have equal limits')

    if node_capacity is not None:
        for _, data in graph.nodes(data=True):
            value = data.get(node_capacity)
            if not nonnegative(value):
                raise ValueError('each site needs a finite nonnegative capacity')

    requested = sum(t[2] for t in trips)
    if requested > sys.float_info.max:
        raise ValueError('rescale demand to represent the requested total')
    if routes is None and trips:
        network, weight = routing_graph(graph, fields)
    load, site_load, paths = defaultdict(int), defaultdict(int), []
    for i, (u, v, amount) in enumerate(trips):
        path = []
        if routes is None:
            if u in graph and v in graph:
                try:
                    path = nx.shortest_path(network, u, v, weight=weight)
                except nx.NetworkXNoPath:
                    pass
        else:
            for route in routes[i]:
                if not len(route) or route[0] != u or route[-1] != v or len(set(route)) != len(route):
                    raise ValueError('each backup must be a simple route between the trip endpoints')
                if not path and all(graph.has_edge(a, b) for a, b in zip(route, route[1:])):
                    path = list(route)
        paths.append(path)
        if node_capacity is not None:
            for site in path:
                site_load[site] += amount
        for a, b in zip(path, path[1:]):
            load[resource(a, b)] += amount

    def share(amount, limit, total):
        if limit == math.inf:
            return amount
        limit = exact_number(limit)
        if limit >= total:
            return amount
        return Fraction(amount * limit, total)

    reachable = served = lost = 0
    for path, (_, _, amount) in zip(paths, trips):
        if path:
            reachable += amount
            shares = [share(amount, graph[a][b].get(capacity, math.inf), load[resource(a, b)])
                      for a, b in zip(path, path[1:])]
            if node_capacity is not None:
                shares.extend(share(amount, graph.nodes[v][node_capacity], site_load[v]) for v in path)
            supplied = min(shares)
            served += supplied
            lost += amount - supplied
        else:
            lost += amount
    return dict(requested=requested, reachable_demand=reachable, delivered=served, lost_demand=lost,
                delivery_fraction=_Ratio(served, requested) if requested else None, paths=paths)


def alternative_paths(graph, source, target, count=3, edge_fields=None):
    """Return up to count shortest simple routes, in increasing length order.

    :param graph: simple Graph or DiGraph. Directed routes follow outgoing arcs.
    :param count: nonnegative maximum number of routes to return
    :return: list of vertex lists, empty when no route exists
    """

    if not integer(count) or count < 0:
        raise ValueError('count must be a nonnegative integer')
    graph, fields = validated_graph(graph, edge_fields)
    network, weight = routing_graph(graph, fields)
    try:
        paths = nx.shortest_simple_paths(network, source, target, weight=weight)
        return list(islice(paths, int(count)))
    except nx.NetworkXNoPath:
        return []


def pair_service(reference, graph, edge_fields=None, stretch=1.5, block_size=256):
    """Measure service on originally connected pairs, allowing new intermediate sites.

    :param reference: original simple graph. Digraphs use ordered pairs reachable in the reference.
    :param graph: operating graph after decisions and disruptions
    :param edge_fields: optional distance attribute for both graphs
    :param stretch: maximum surviving distance divided by the original distance
    :param block_size: number of sources in one shortest-path batch
    :return: dictionary with reachable_pair_retention, detour_fraction and retained_efficiency. A
        zero denominator gives None.
    """

    scores = _pair_service(reference, graph, edge_fields, stretch, block_size)
    return {name: reported_number(value) for name, value in scores.items()}


def _pair_service(reference, graph, edge_fields=None, stretch=1.5, block_size=256):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    if not positive(stretch) or stretch < 1 or not integer(block_size) or block_size < 1:
        raise ValueError('stretch must be at least one and block_size a positive integer')
    block_size = int(block_size)
    require_graph(reference)
    require_graph(graph)
    n = len(reference)
    nodes = list(reference) + [v for v in graph if v not in reference]

    directed = reference.is_directed()
    for source in (reference, graph):
        if source.is_directed() != directed or source.is_multigraph() or nx.number_of_selfloops(source):
            raise ValueError('pair service requires two simple directed graphs or two simple undirected graphs')
        _, fields = validated_graph(source, edge_fields)
    weight = fields.get('distance')
    scale = distance_scale(weight, reference, graph)

    def matrix(source):
        working = source.copy()
        working.add_nodes_from(nodes)
        convert = getattr(nx, 'to_scipy_sparse_array', None) or nx.to_scipy_sparse_matrix
        result = csr_matrix(convert(working, nodelist=nodes, weight=weight, dtype=float))
        if scale != 1:
            result.data /= scale
            if not np.all((result.data > 0) & np.isfinite(result.data)):
                raise ValueError('rescale distances to represent both networks in common units')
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
            old = dijkstra(base, directed=directed, indices=rows)[:, :n]
            new = dijkstra(current, directed=directed, indices=rows)[:, :n]
            pairs = np.isfinite(old) & (old > 0)
            active = pairs & np.isfinite(new)
            total += int(pairs.sum())
            reachable += int(active.sum())
            # Include the boundary even when length units shift the last few bits.
            limit = old[active]
            length = new[active] / native_number(stretch)
            boundary = np.isclose(length, limit, rtol=8 * np.finfo(float).eps, atol=0)
            within += int(((length <= limit) | boundary).sum())
            before += float(np.reciprocal(old[pairs]).sum())
            after += float(np.reciprocal(new[active]).sum())
    return dict(reachable_pair_retention=_Ratio(reachable, total) if total else None,
                detour_fraction=_Ratio(within, total) if total else None,
                retained_efficiency=after / before if before else None)
