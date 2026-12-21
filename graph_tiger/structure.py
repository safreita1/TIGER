"""Structural measures for simple graphs."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from itertools import combinations, islice, permutations
from math import fsum, isfinite
from random import Random

import networkx as nx
import numpy as np

from graph_tiger._direction import check_policy, components, degree_view, fully_connected, oriented
from graph_tiger._edge_fields import require_undirected, normalized_strength, route_weight, routing_graph, validated_graph
from graph_tiger._parallel import ordered, workers
from graph_tiger.measures import _betweenness, _normalized, _bound, _positive_reference
from graph_tiger.utils import _items
from graph_tiger._validation import check_bool, integer, native_number, nonnegative


def _count(value, minimum=1):
    if not integer(value) or value < minimum:
        raise ValueError('expected an integer >= {}'.format(minimum))
    return int(value)


def specified_pair_reachability(graph, pairs):
    """Find the fraction of specified demand that can still travel. Missing endpoints are unreachable.

    :param graph: available network. Directed requests follow arcs from origin to destination.
    :param pairs: endpoint pairs or (source, target, nonnegative demand) triples. Pairs carry one
        unit.
    :return: fraction in [0, 1], or None for zero total demand
    """

    directed = graph.is_directed()
    if directed:
        by_origin = defaultdict(list)
    else:
        groups = {v: i for i, c in enumerate(nx.connected_components(graph)) for v in c}
    reached = total = 0
    for pair in _items(pairs, 'pairs'):
        _items(pair, 'pair')
        if len(pair) not in (2, 3):
            raise ValueError('expected (source, target[, demand])')
        u, v = pair[:2]
        demand = native_number(pair[2]) if len(pair) == 3 else 1
        if u == v or not nonnegative(demand):
            raise ValueError('expected distinct endpoints and nonnegative finite demand')
        total += demand
        if directed:
            if u in graph and v in graph:
                by_origin[u].append((v, demand))
        elif u in groups and groups[u] == groups.get(v):
            reached += demand
    if not integer(total) and not isfinite(total):
        raise ValueError('rescale demand to represent the requested total')
    if directed:
        for u, requests in by_origin.items():
            destinations = nx.descendants(graph, u)
            reached += sum(amount for v, amount in requests if v in destinations)
    return reached / total if total else None


def disjoint_paths(graph, source, target, kind='vertex'):
    """Count internally vertex-disjoint or edge-disjoint routes.

    :param graph: simple Graph or DiGraph. Directed paths follow arcs from source to target.
    :param kind: vertex for distinct internal vertices or edge for distinct links
    :return: integer from 0 to n − 1, zero for missing or disconnected endpoints
    """

    if source == target or kind not in ('vertex', 'edge'):
        raise ValueError('choose distinct endpoints and vertex or edge disjointness')
    if source not in graph or target not in graph or not nx.has_path(graph, source, target):
        return 0
    paths = nx.node_disjoint_paths if kind == 'vertex' else nx.edge_disjoint_paths
    return sum(1 for _ in paths(graph, source, target))


def _sample_pairs(graph, q, seed):
    """Sample indices in combinations(graph, 2) without building the pair list."""

    nodes = list(graph)
    n = len(nodes)
    if graph.is_directed():
        for rank in Random(seed).sample(range(n * (n - 1)), q):
            i, j = divmod(rank, n - 1)
            yield nodes[i], nodes[j + (j >= i)]
        return
    # Row i starts after (n-1) + (n-2) + ... + (n-i) pairs.
    starts = [i * (2 * n - i - 1) // 2 for i in range(n)]
    for rank in Random(seed).sample(range(n * (n - 1) // 2), q):
        i = bisect_right(starts, rank) - 1
        yield nodes[i], nodes[i + 1 + rank - starts[i]]


def alternative_betweenness(graph, node=None, k=None, normalized=True, q=None, seed=None, edge=None, n_jobs=1, edge_fields=None):
    """Score a vertex, an edge or all vertices using up to k shortest simple paths.

    Each pair (ordered on digraphs) divides one unit equally among its selected paths.
    Internal vertices and all traversed edges receive credit. Unreachable
    pairs contribute zero. Neighbors are visited in node order to break ties at the route cutoff.

    :param graph: simple graph, using hops or the mapped distance
    :param node: optional vertex to score
    :param k: positive integer route limit per pair. You must supply k because None raises ValueError
    :param normalized: divide by eligible pair count for the vertex or edge
    :param q: positive pair budget. None or a budget at least as large as the pair count uses all pairs
    :param seed: local sampling seed, ignored when all pairs are used
    :param edge: optional endpoint pair to score instead of a vertex
    :param n_jobs: CPU workers over pairs, 1 for serial or -1 for all available CPUs
    :return: float, None for a missing asset, or a dictionary keyed by vertex when neither node nor
        edge is supplied
    """

    graph, fields = validated_graph(graph, edge_fields)
    check_bool(normalized, 'normalized')
    jobs = workers(n_jobs)
    k = _count(k)
    if q is not None:
        q = _count(q)
    if graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('alternative betweenness requires a simple graph')
    if node is not None and edge is not None:
        raise ValueError('choose one node or edge')
    if node is not None and node not in graph:
        return None
    if edge is not None:
        a, b = _items(edge, 'edge')
        if not graph.has_edge(a, b):
            return None

    n = len(graph)
    graph, distance = routing_graph(graph), route_weight(graph, fields)
    divisor = 1 if graph.is_directed() else 2
    total = n * (n - 1) // divisor
    sampled = q is not None and q < total
    all_pairs = permutations if graph.is_directed() else combinations
    pairs = _sample_pairs(graph, q, seed) if sampled else all_pairs(graph, 2)
    scores = dict.fromkeys(graph, 0.) if node is None and edge is None else None

    # Send positions back to the parent so keys retain their original identities.
    nodes = list(graph) if scores is not None and jobs > 1 else None
    index = {x: i for i, x in enumerate(nodes)} if nodes else None

    def credit(pair):
        u, v = pair
        if node is not None and node in pair:
            return None
        try:
            paths = list(islice(nx.shortest_simple_paths(graph, u, v, weight=distance), k))
        except nx.NetworkXNoPath:
            return None
        if edge is not None:
            return sum(any((x == a and y == b) or (not graph.is_directed() and x == b and y == a)
                           for x, y in zip(path, path[1:])) for path in paths) / len(paths)
        if node is not None:
            return sum(node in path for path in paths) / len(paths)
        vertices = [x for path in paths for x in path[1:-1]]
        if index is not None:
            vertices = [index[x] for x in vertices]
        return 1 / len(paths), vertices

    score = 0.
    # Amortize graph transfer on short routes. Bound long-route buffers
    # to about one million vertex positions per worker or one pair.
    batch = 256 if scores is None else max(1, min(256, 1000000 // max(1, n * k)))
    for _, value in ordered(credit, pairs, jobs, batch=batch):
        if value is None:
            continue
        if scores is None:
            score += value
        else:
            share, vertices = value
            for x in vertices:
                scores[nodes[x] if nodes is not None else x] += share

    # Sampling uses all pairs, even those incident to the scored vertex.
    scale = total / q if sampled else 1.
    eligible = total if edge is not None else (n - 1) * (n - 2) // divisor
    divisor = eligible if normalized and eligible else 1
    if scores is not None:
        return {v: value * scale / divisor for v, value in scores.items()}
    return score * scale / divisor


def _degree_score(graph, kind, fields, node=None, edge=None, direction='total', **options):
    """Scale by the maximum possible degree in the current graph and direction."""

    scaled = _normalized(graph, dict(options, edge_fields=fields), 'strength', directed=True)
    degree = degree_view(graph, direction)
    limit = (len(graph) - 1) * (2 if graph.is_directed() and direction == 'total' else 1)
    key = fields.get('strength')
    bound = _bound(options)

    def incident(v, exclude=None):
        if not key or (not scaled and exclude is None):
            return degree(v, weight=key)
        # Exclude the scored link before summing to preserve small neighboring weights.
        views = [graph.edges]
        if graph.is_directed():
            views = {'total': [graph.in_edges, graph.out_edges], 'in': [graph.in_edges],
                     'out': [graph.out_edges]}[direction]
        values = (w for edges in views for a, b, w in edges(v, data=key)
                  if (a, b) != exclude and (graph.is_directed() or (b, a) != exclude))
        return fsum(w / bound for w in values) if scaled else sum(values)

    if kind == 'node':
        def score(v):
            if scaled and not limit:
                return None
            return incident(v) / limit if scaled else incident(v)

        if node is None:
            return {v: score(v) for v in graph}
        return score(node) if node in graph else None

    shared = 2 if direction == 'total' else 1
    maximum = 2 * limit - shared
    values = {v: incident(v) for v in graph} if edge is None else None

    def other(node, u, v):
        if values is None:
            return incident(node, (u, v))
        total = values[node]
        if (direction == 'in' and node == u) or (direction == 'out' and node == v):
            return total
        weight = graph[u][v][key]
        if scaled:
            weight /= bound
        # At most one edge can dominate a finite sum. Only rescan for that edge.
        if weight > total - weight or total == np.inf:
            return incident(node, (u, v))
        return total - weight

    def endpoint(u, v):
        if kind == 'degree':
            if scaled and not maximum:
                return None
            value = other(u, u, v) + other(v, u, v) if key else degree(u) + degree(v) - shared
            return value / maximum if scaled else value
        a, b = (values[u], values[v]) if values is not None else (incident(u), incident(v))
        if scaled:
            a, b = a / limit, b / limit
        if kind == 'sum':
            return (a + b) / 2 if scaled else a + b
        if kind == 'product':
            return a * b
        return min(a, b) if kind == 'min' else max(a, b)

    if edge is None:
        return {(u, v): endpoint(u, v) for u, v in graph.edges}
    return endpoint(*edge) if graph.has_edge(*edge) else None


def vertex_score(graph, node, kind, edge_fields=None, **options):
    """Select one vertex entry from a NetworkX centrality vector.

    You can also pass the measure name directly to ``run_measure``, as in
    ``run_measure(graph, "pagerank", node=0)``. Use ``degree`` for a count
    and ``weighted_degree`` for the sum of incident strengths.

    :param node: vertex to score
    :param kind: degree, strength, eigenvector, katz, pagerank, harmonic, betweenness or core
    :param direction: in, out or total for degree and strength. Incoming by default for directional centralities.
    :param options: keywords for the selected NetworkX algorithm, such as normalized and k for
        betweenness. Map weights with edge_fields.
    :return: numeric score, or None for an absent vertex
    """

    from graph_tiger._metrics import validate

    graph, fields = validated_graph(graph, edge_fields)
    supplied = dict(options, node=node, kind=kind)
    if kind == 'betweenness':
        supplied.pop('seed', None)
    _, settings = validate(graph, 'vertex_score', supplied, fields, 'cpu')
    options.update((key, settings[key]) for key in options if key in settings)
    if node not in graph:
        return None
    if kind == 'strength':
        return _degree_score(graph, 'node', fields, node=node, **options)
    if kind == 'degree':
        # Preserve the historical degree centrality, including its singleton convention.
        if len(graph) == 1:
            return 1
        direction = options.get('direction', 'total')
        degree = degree_view(graph, direction)
        limit = (len(graph) - 1) * (2 if graph.is_directed() and direction == 'total' else 1)
        return degree(node, weight=fields.get('strength')) / limit
    return _vertex_scores(graph, fields, kind, **options)[node]


def _vertex_scores(graph, fields, kind, direction=None, sum_one=False, **options):
    """Calculate each centrality vector once, for individual targets and whole graphs."""
    if not graph:
        return {}
    methods = {'eigenvector': nx.eigenvector_centrality, 'katz': nx.katz_centrality,
               'harmonic': nx.harmonic_centrality, 'core': nx.core_number}
    graph = oriented(graph, direction)
    for key in ('nstart', 'beta', 'personalization', 'dangling'):
        if isinstance(options.get(key), Mapping):
            options[key] = {v: native_number(value) for v, value in options[key].items()}
    if kind == 'betweenness':
        return _betweenness(graph, fields, True, **options)
    if kind == 'pagerank':
        from graph_tiger.attacks import _pagerank
        # Preserve the original NetworkX defaults. Rankings use a tighter tie tolerance.
        options.setdefault('tol', 1e-6)
        options.setdefault('max_iter', 100)
        return _pagerank(graph, 'cpu', None, fields, **options)
    if kind == 'eigenvector':
        check_policy(graph, 'eig_node', fields)
    if kind == 'harmonic' and options.get('sources') is not None:
        _items(options['sources'], 'sources')
    if kind == 'harmonic' and 'normalized' in options:
        scaled = _normalized(graph, options, directed=True)
        ideal = options.pop('ideal_efficiency', None)
        options.pop('normalized')
        if scaled:
            if len(graph) < 2:
                return dict.fromkeys(graph)
            ref = 1 if ideal is None else _positive_reference(ideal, 'ideal_efficiency')
            values = nx.harmonic_centrality(graph, distance=fields.get('distance'), **options)
            return {v: value / (len(graph) - 1) / ref for v, value in values.items()}
        if ideal is not None:
            raise ValueError('ideal_efficiency requires normalized harmonic scores')
    if kind == 'katz' and sum_one:
        options['normalized'] = False
    if kind == 'eigenvector' and not options:
        from graph_tiger.attacks import _eigenvector_centrality
        values = _eigenvector_centrality(graph, 'cpu', None, fields)
    else:
        if kind == 'eigenvector':
            graph = normalized_strength(graph, fields.get('strength'))
        if kind in ['eigenvector', 'katz']:
            options['weight'] = fields.get('strength')
        elif kind == 'harmonic':
            options['distance'] = fields.get('distance')
        values = methods[kind](graph, **options)
    if sum_one:
        total = fsum(values.values())
        if not total or not isfinite(total):
            return dict.fromkeys(graph)
        return {v: value / total for v, value in values.items()}
    return values


def edge_score(graph, edge, kind, edge_fields=None, **options):
    """Select one edge's degree score or shortest-path betweenness.

    With ``run_measure``, choose ``edge_degree``, ``weighted_edge_degree``
    or ``edge_betweenness`` directly. For an endpoint combination, use
    a name such as ``edge_degree_product``.

    :param edge: pair of adjacent vertices
    :param kind: degree, product, sum, min, max or betweenness
    :param options: normalized, k and seed for betweenness, or direction for degree scores
    :return: numeric score, or None for an absent edge
    """

    from graph_tiger._metrics import validate

    graph, fields = validated_graph(graph, edge_fields)
    supplied = dict(options, edge=edge, kind=kind)
    if kind == 'betweenness':
        supplied.pop('seed', None)
    validate(graph, 'edge_score', supplied, fields, 'cpu')
    if kind != 'betweenness':
        return _degree_score(graph, kind, fields, edge=edge, **options)
    u, v = edge
    if not graph.has_edge(u, v):
        return None
    scores = _betweenness(graph, fields, False, **options)
    return scores[u, v] if (u, v) in scores else scores[v, u]


def modularity(graph, communities, edge_fields=None):
    """Evaluate a fixed partition restricted to the surviving vertices.

    :param graph: Graph or DiGraph. Directed modularity uses incoming and outgoing strengths.
    :param communities: groups of vertices that partition the surviving graph after restriction
    :return: modularity in [−1, 1] for nonnegative strengths, or None for zero total strength
    """

    groups = [set(_items(c, 'community')).intersection(graph) for c in _items(communities, 'communities')]
    if not nx.community.is_partition(graph, groups):
        raise ValueError('communities must partition the surviving vertices')
    graph, fields = validated_graph(graph, edge_fields)
    key = fields.get('strength')
    graph = normalized_strength(graph, key)
    return nx.community.modularity(graph, groups, weight=key) if graph.size(weight=key) else None


def conductance(graph, group=None, limit=16, edge_fields=None, direction='total'):
    """Compute a named cut's conductance, or the exact minimum over positive volumes.

    :param group: vertices on one side. Omit to search all cuts.
    :param direction: total counts both directions. In or out uses the corresponding volume of the named side.
    :param limit: largest graph order allowed for an exhaustive cut search
    :return: crossing strength divided by the selected volume in [0, 1], or None if either
        side is empty or the denominator is zero
    """

    return _cut_ratio(graph, group, limit, edge_fields, direction, False)


def _cut_ratio(graph, group, limit, edge_fields, direction, expansion):
    graph, fields = validated_graph(graph, edge_fields)
    strength = fields.get('strength')
    if not expansion:
        graph = normalized_strength(graph, strength)
    degree = dict(degree_view(graph, direction)(weight=strength))

    def ratio(group):
        side = set(group).intersection(graph)
        if not side or len(side) == len(graph):
            return None
        if expansion:
            denominator = min(len(side), len(graph) - len(side))
        else:
            denominator = sum(degree[v] for v in side)
            if direction == 'total':
                denominator = min(denominator, sum(degree[v] for v in graph if v not in side))
        cut = _boundary_size(graph, side, fields, direction)
        return cut / denominator if denominator > 0 else None

    if group is not None:
        return ratio(_items(group, 'group'))
    if len(graph) > limit:
        raise ValueError('exact graph cut exceeds size limit')
    # Only symmetric cuts can omit the complementary side.
    stop = len(graph) // 2 + 1 if direction == 'total' or expansion else len(graph)
    cuts = (ratio(side) for k in range(1, stop) for side in combinations(graph, k))
    return min((x for x in cuts if x is not None), default=None)


def fault_tolerant_routes(graph, hops, failures, limit=16):
    """Check the diameter bound after every set of up to failures vertex losses.

    :param hops: maximum number of links on a shortest path
    :param failures: maximum number of vertices removed together
    :param limit: largest graph order allowed for exhaustive removal
    :return: integer 1 if all tested graphs meet the bound, otherwise 0
    """

    hops = _count(hops)
    failures = _count(failures, 0)
    if len(graph) > limit:
        raise ValueError('exact route check exceeds size limit')
    if len(graph) <= failures:
        return 0
    for k in range(failures + 1):
        for removed in combinations(graph, k):
            current = graph.subgraph(set(graph).difference(removed))
            if not fully_connected(current) or nx.diameter(current) > hops:
                return 0
    return 1


def _vertex_region_size(graph, k):
    """Find the largest induced subgraph that tolerates k - 1 vertex failures."""
    # Every k-connected region has minimum degree at least k. A smaller
    # separator can only leave it on one side, together with the separator.
    pending = list(nx.connected_components(nx.k_core(graph, k)))
    best = 0
    while pending:
        nodes = pending.pop()
        if len(nodes) <= max(k, best):
            continue
        cut = nx.minimum_node_cut(graph.subgraph(nodes))
        if len(cut) >= k:
            best = len(nodes)
        else:
            for side in nx.connected_components(graph.subgraph(nodes - cut)):
                pending.append(side | cut)
    return best


def subgraph_size(graph, kind, k):
    """Count vertices in a core, shell, truss or largest k-connected region.

    :param kind: core, shell, truss, vertex or edge
    :param k: degree or connectivity threshold, or truss order for the triangle support test
    :return: integer vertex count in [0, n], zero when no region qualifies
    """

    if kind not in ('core', 'shell'):
        require_undirected(graph, 'subgraph_size')
    k = _count(k, 0)
    if kind in ('core', 'shell'):
        return len((nx.k_core if kind == 'core' else nx.k_shell)(graph, k=k)) if graph else 0
    if kind == 'truss':
        _count(k, 2)
        return len(nx.k_truss(graph, k))
    _count(k)
    if kind == 'edge':
        regions = nx.k_edge_subgraphs(graph, k)
    elif kind == 'vertex':
        if k > 2:
            return _vertex_region_size(graph, k)
        regions = nx.connected_components(graph) if k == 1 else nx.biconnected_components(graph)
    else:
        raise ValueError('unknown subgraph kind')
    return max((len(c) for c in regions if len(c) > k), default=0)


def _boundary_size(graph, group, edge_fields=None, direction='total'):
    side = set(_items(group, 'group')).intersection(graph)
    key = (edge_fields or {}).get('strength')
    if direction == 'total':
        return nx.cut_size(graph, side, set(graph) - side, weight=key)
    graph = oriented(graph, direction, 'out')
    return sum(data[key] if key else 1 for _, _, data in nx.edge_boundary(graph, side, data=True))


def _eccentricity(graph, node, edge_fields=None, direction=None):
    if node not in graph:
        return None
    graph = oriented(graph, direction, 'out')
    row = nx.single_source_dijkstra_path_length(graph, node, weight=(edge_fields or {}).get('distance'))
    return max(row.values()) if len(row) == len(graph) else None


def _radius(graph, edge_fields=None, direction=None):
    graph = oriented(graph, direction, 'out')
    paths = nx.all_pairs_dijkstra_path_length(graph, weight=(edge_fields or {}).get('distance'))
    return min((max(row.values()) for _, row in paths if len(row) == len(graph)), default=None)


def _binary_connectivity(graph, connectivity_kind='weak'):
    return int(bool(graph) and len(next(components(graph, connectivity_kind))) == len(graph))


def _triangle_support(graph, edge, normalized=False):
    u, v = edge
    if not graph.has_edge(u, v):
        return None
    value = len(set(graph[u]).intersection(graph[v]))
    if _normalized(graph, dict(normalized=normalized)):
        return value / (len(graph) - 2) if len(graph) > 2 else None
    return value


def _weighted_transitivity(graph, edge_fields=None):
    # Opsahl and Panzarasa. A wedge carries the mean of its two strengths.
    key = (edge_fields or {}).get('strength')
    if not key:
        return nx.transitivity(graph)
    graph = normalized_strength(graph, key)
    total = closed = 0.
    for i in graph:
        neighbors = [u for u in graph[i] if graph[i][u][key] > 0]
        for u, v in combinations(neighbors, 2):
            mass = graph[i][u][key] / 2 + graph[i][v][key] / 2
            total += mass
            if graph.has_edge(u, v) and graph[u][v][key] > 0:
                closed += mass
    return closed / total if total else 0.


def _laplacian_connectivity(graph, edge_fields=None):
    if len(graph) < 2:
        return None
    key = (edge_fields or {}).get('conductance')
    return nx.algebraic_connectivity(graph, weight=key, normalized=True, seed=0)


structural_scores = {
    'triangle_support': _triangle_support,
    'weighted_transitivity': _weighted_transitivity,
    'binary_connectivity': _binary_connectivity,
    'specified_pair_reachability': specified_pair_reachability,
    'disjoint_paths': disjoint_paths,
    'eccentricity': _eccentricity,
    'radius': _radius,
    'vertex_score': vertex_score,
    'edge_score': edge_score,
    'alternative_betweenness': alternative_betweenness,
    'transitivity': nx.transitivity,
    'modularity': modularity,
    'boundary_size': _boundary_size,
    'conductance': conductance,
    'subgraph_size': subgraph_size,
    'fault_tolerant_routes': fault_tolerant_routes,
}
