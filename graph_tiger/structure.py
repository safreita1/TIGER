"""Structural scores for evaluate and optimize on simple unit graphs."""

from itertools import combinations, islice
from math import isfinite
from numbers import Integral, Real

import networkx as nx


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


def alternative_betweenness(graph, node, k, normalized=True):
    """Average over up to k shortest simple paths per pair, ignoring endpoints.

    Unreachable pairs contribute zero. The graph's iteration order can
    break ties at the cutoff. Use on small graphs.
    """

    _count(k)
    if node not in graph:
        return None
    score = 0.
    for u, v in combinations((v for v in graph if v != node), 2):
        try:
            paths = list(islice(nx.shortest_simple_paths(graph, u, v), k))
        except nx.NetworkXNoPath:
            continue
        score += sum(node in p for p in paths) / len(paths)
    pairs = (len(graph) - 1) * (len(graph) - 2) // 2
    return score / pairs if normalized and pairs else score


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
    if kind == 'pagerank':
        options.setdefault('weight', None)
    return methods[kind](graph, **options)[node]


def edge_score(graph, edge, kind, **options):
    """Select one edge's degree score or shortest-path betweenness."""

    u, v = edge
    if not graph.has_edge(u, v):
        return None
    if kind == 'betweenness':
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
