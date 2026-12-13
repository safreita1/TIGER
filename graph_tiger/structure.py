"""Structural scores for evaluate and optimize on simple unit graphs."""

from bisect import bisect_right
from itertools import combinations, islice
from math import isfinite
from numbers import Integral, Real
from random import Random

import networkx as nx

from graph_tiger._parallel import ordered, workers
from graph_tiger.measures import _betweenness_samples


def _count(value, minimum=1):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError('expected an integer >= {}'.format(minimum))
    return value


def specified_pair_reachability(graph, pairs):
    """Count missing endpoints as unreachable. Entries are (u, v[, demand])."""

    groups = {v: i for i, c in enumerate(nx.connected_components(graph)) for v in c}
    reached = total = 0.
    for pair in pairs:
        if len(pair) not in (2, 3):
            raise ValueError('expected (source, target[, demand])')
        u, v = pair[:2]
        demand = pair[2] if len(pair) == 3 else 1
        if u == v or not isinstance(demand, Real) or not isfinite(demand) or demand < 0:
            raise ValueError('expected distinct endpoints and nonnegative finite demand')
        total += demand
        if u in groups and groups[u] == groups.get(v):
            reached += demand
    return reached / total if total else None


def disjoint_paths(graph, source, target, kind='vertex'):
    """Count internally vertex-disjoint or edge-disjoint routes."""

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
    # Row i starts after (n-1) + (n-2) + ... + (n-i) pairs.
    starts = [i * (2 * n - i - 1) // 2 for i in range(n)]
    for rank in Random(seed).sample(range(n * (n - 1) // 2), q):
        i = bisect_right(starts, rank) - 1
        yield nodes[i], nodes[i + 1 + rank - starts[i]]


def alternative_betweenness(graph, node=None, k=None, normalized=True, q=None, seed=None, edge=None, n_jobs=1):
    """Score a vertex, an edge or all vertices using up to k shortest simple paths.

    Each unordered pair divides one unit equally among its selected paths.
    Internal vertices and all traversed edges receive credit. Unreachable
    pairs contribute zero. Graph order can break ties at the route cutoff.

    :param graph: simple undirected graph, using hop distance
    :param node: optional vertex to score
    :param k: required positive integer route limit per pair
    :param normalized: divide by eligible pair count for the vertex or edge
    :param q: positive pair budget, or None for all unordered pairs
    :param seed: local sampling seed, ignored when all pairs are used
    :param edge: optional endpoint pair to score instead of a vertex
    :param n_jobs: CPU workers over pairs, 1 for serial or -1 for all available CPUs
    :return: scalar, None for a missing asset, or a vertex dictionary
        when neither node nor edge is specified
    """

    jobs = workers(n_jobs)
    _count(k)
    if q is not None:
        _count(q)
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('alternative betweenness requires a simple undirected graph')
    if node is not None and edge is not None:
        raise ValueError('choose one node or edge')
    if node is not None and node not in graph:
        return None
    if edge is not None:
        a, b = edge
        if not graph.has_edge(a, b):
            return None

    n = len(graph)
    total = n * (n - 1) // 2
    sampled = q is not None and q < total
    pairs = _sample_pairs(graph, q, seed) if sampled else combinations(graph, 2)
    scores = dict.fromkeys(graph, 0.) if node is None and edge is None else None

    # Send positions back to the parent so keys retain their original identities.
    nodes = list(graph) if scores is not None and jobs > 1 else None
    index = {x: i for i, x in enumerate(nodes)} if nodes else None

    def credit(pair):
        u, v = pair
        if node is not None and node in pair:
            return None
        try:
            paths = list(islice(nx.shortest_simple_paths(graph, u, v), k))
        except nx.NetworkXNoPath:
            return None
        if edge is not None:
            return sum(any((x == a and y == b) or (x == b and y == a)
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
    batch = 256 if scores is None else max(1, min(256, 1000000 // max(1, n * int(k))))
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
    eligible = total if edge is not None else (n - 1) * (n - 2) // 2
    divisor = eligible if normalized and eligible else 1
    if scores is not None:
        return {v: value * scale / divisor for v, value in scores.items()}
    return score * scale / divisor


def vertex_score(graph, node, kind, **options):
    """Select one vertex entry from a NetworkX centrality vector."""

    methods = {'degree': nx.degree_centrality, 'eigenvector': nx.eigenvector_centrality,
               'katz': nx.katz_centrality, 'pagerank': nx.pagerank,
               'harmonic': nx.harmonic_centrality, 'betweenness': nx.betweenness_centrality,
               'core': nx.core_number}
    if kind not in methods:
        raise ValueError('unknown vertex score')
    if node not in graph:
        return None
    if kind == 'betweenness' and options.get('k') is not None:
        options['k'] = _betweenness_samples(graph, options['k'], vertex=True)
    if kind == 'pagerank':
        options.setdefault('weight', None)
    return methods[kind](graph, **options)[node]


def edge_score(graph, edge, kind, **options):
    """Select one edge's degree score or shortest-path betweenness."""

    u, v = edge
    if not graph.has_edge(u, v):
        return None
    if kind == 'betweenness':
        if options.get('k') is not None:
            options['k'] = _betweenness_samples(graph, options['k'])
        scores = nx.edge_betweenness_centrality(graph, **options)
        return scores[u, v] if (u, v) in scores else scores[v, u]
    a, b = graph.degree(u), graph.degree(v)
    scores = {'degree': a + b - 2, 'product': a * b, 'sum': a + b,
              'min': min(a, b), 'max': max(a, b)}
    if kind not in scores or options:
        raise ValueError('unknown degree score or options')
    return scores[kind]


def modularity(graph, communities):
    """Evaluate a fixed partition restricted to the surviving vertices."""

    groups = [set(c).intersection(graph) for c in communities]
    if not nx.community.is_partition(graph, groups):
        raise ValueError('communities must partition the surviving vertices')
    return nx.community.modularity(graph, groups, weight=None) if graph.size() else None


def conductance(graph, group=None, limit=16):
    """Compute a named cut's conductance, or the exact minimum over positive volumes."""

    if group is not None:
        side = set(group).intersection(graph)
        volume = sum(d for _, d in graph.degree(side))
        denominator = min(volume, 2 * graph.size() - volume)
        return nx.cut_size(graph, side) / denominator if denominator else None
    if len(graph) > limit:
        raise ValueError('exact graph conductance exceeds size limit')
    cuts = (conductance(graph, side) for k in range(1, len(graph) // 2 + 1)
            for side in combinations(graph, k))
    return min((x for x in cuts if x is not None), default=None)


def fault_tolerant_routes(graph, hops, failures, limit=16):
    """Check the diameter bound after every set of up to failures vertex losses."""

    _count(hops)
    _count(failures, 0)
    if len(graph) > limit:
        raise ValueError('exact route check exceeds size limit')
    if len(graph) <= failures:
        return 0
    for k in range(failures + 1):
        for removed in combinations(graph, k):
            current = graph.subgraph(set(graph).difference(removed))
            if not nx.is_connected(current) or nx.diameter(current) > hops:
                return 0
    return 1


def subgraph_size(graph, kind, k):
    """Count vertices in a core, shell, truss or largest k-connected region."""

    _count(k, 0)
    if kind in ('core', 'shell'):
        return len((nx.k_core if kind == 'core' else nx.k_shell)(graph, k=k)) if graph else 0
    if kind == 'truss':
        _count(k, 2)
        return len(nx.k_truss(graph, k))
    _count(k)
    if kind == 'edge':
        regions = nx.k_edge_subgraphs(graph, k)
    elif kind == 'vertex':
        regions = (region for c in nx.connected_components(graph) if len(c) > k
                   for region in nx.k_components(graph.subgraph(c)).get(k, []))
    else:
        raise ValueError('unknown subgraph kind')
    return max((len(c) for c in regions if len(c) > k), default=0)


structural_scores = {
    'binary_connectivity': lambda g: int(bool(g) and nx.is_connected(g)),
    'largest_component_fraction': lambda g: max(map(len, nx.connected_components(g))) / len(g) if g else 0.,
    'specified_pair_reachability': specified_pair_reachability,
    'disjoint_paths': disjoint_paths,
    'eccentricity': lambda g, node: nx.eccentricity(g, v=node) if node in g and nx.is_connected(g) else None,
    'vertex_score': vertex_score,
    'edge_score': edge_score,
    'alternative_betweenness': alternative_betweenness,
    'transitivity': nx.transitivity,
    'modularity': modularity,
    'boundary_size': lambda g, group: nx.cut_size(g, set(group).intersection(g)),
    'conductance': conductance,
    'subgraph_size': subgraph_size,
    'fault_tolerant_routes': fault_tolerant_routes,
}
