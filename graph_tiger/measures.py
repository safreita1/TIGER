from math import exp, fsum, log

import numpy as np
import networkx as nx
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

from graph_tiger._edge_fields import field_names, require_undirected, validated_graph
from graph_tiger.utils import (
    _sparse_matrix,
    _natural_connectivity,
    get_adjacency_spectrum,
    get_largest_component_size,
    get_laplacian_spectrum,
    get_shortest_path_statistics,
    networkx_backend_kwargs
)


_GPU_CAPABLE_MEASURES = {
    'diameter', 'average_distance', 'average_inverse_distance',
    'average_vertex_betweenness', 'average_edge_betweenness',
    'average_clustering_coefficient', 'largest_connected_component',
    'spectral_radius', 'spectral_gap', 'natural_connectivity',
    'spectral_scaling', 'generalized_robustness_index',
    'algebraic_connectivity', 'number_spanning_trees',
    'effective_resistance'
}


_DIRECTED_MEASURES = {'spectral_radius', 'average_distance', 'diameter', 'average_inverse_distance'}


def _measure_input(graph, name, options):
    """Apply the same graph and weight checks to named and direct calls."""
    if name not in _DIRECTED_MEASURES:
        require_undirected(graph, name)
    elif graph.is_directed() and options.get('backend') == 'gpu':
        raise ValueError('directed scores require the CPU')
    if 'weight' in options or 'weight_kind' in options:
        raise ValueError('use edge_fields for edge attributes')
    _validate_references(name, options)
    graph, options['edge_fields'] = validated_graph(graph, options.get('edge_fields'))
    return graph


def run_measure(graph, measure, k=np.inf, backend='cpu', use_gpu=None,
                min_gpu_nodes=None, timeout=None, seed=None,
                distance_block_size=1024, raw=False, edge_fields=None, normalized=False,
                weight_bound=None, ideal_efficiency=None):
    """
    Evaluate one registered robustness measure.

    :param graph: undirected graph, or a simple digraph for the CPU measures listed below
    :param measure: measure name. Directed CPU options are spectral_radius, average_distance,
        diameter and average_inverse_distance.
    :param k: source sample size or retained spectral rank for measures supporting approximation.
        Infinity requests the full calculation.
    :param backend: cpu, gpu or auto for supported operations
    :param use_gpu: backward-compatible Boolean alias for backend
    :param min_gpu_nodes: optional override for the measured auto threshold
    :param timeout: optional number of seconds to wait for the measure.
    :param seed: random seed for approximate betweenness measures
    :param distance_block_size: GPU source block size for shortest-path measures
    :param edge_fields: edge attribute names by role (distance, strength, conductance)
    :param normalized: request a supported comparison before rounding
    :param weight_bound: fixed positive ceiling for lengths, strengths or conductances
    :param ideal_efficiency: positive mean inverse ideal distance for the same pairs
    :param raw: preserve numerical precision and propagate timeout and NetworkX errors. This flag
        does not normalize scores.
    :return: number in the selected measure’s units, or None for an undefined score. With raw=False
        a timeout or NetworkX error also returns None.
    """

    if measure not in measures:
        raise ValueError("measure '{}' is not implemented".format(measure))
    if measure not in _DIRECTED_MEASURES:
        require_undirected(graph, measure)
    if backend not in {'auto', 'cpu', 'gpu'}:
        raise ValueError("backend must be one of 'auto', 'cpu', or 'gpu'")
    if timeout is not None and timeout < 0:
        raise ValueError('timeout must be nonnegative')

    if use_gpu is not None:
        if backend != 'cpu':
            raise ValueError('specify backend or use_gpu, not both')
        backend = 'gpu' if use_gpu else 'cpu'

    if graph.is_directed() and backend == 'gpu':
        raise ValueError('directed scores require the CPU')
    if backend == 'gpu' and measure not in _GPU_CAPABLE_MEASURES:
        raise ValueError("measure '{}' has no GPU implementation".format(measure))

    fields = field_names(edge_fields)
    if (('distance' in fields and measure in ['average_vertex_betweenness', 'average_edge_betweenness'])
            or ('strength' in fields and measure == 'average_clustering_coefficient')):
        if backend == 'gpu':
            raise ValueError('weighted centrality and clustering require the CPU')
        backend = 'cpu'

    options = dict(k=k, backend=backend, min_gpu_nodes=min_gpu_nodes, seed=seed,
                   distance_block_size=distance_block_size, raw=raw, edge_fields=fields, normalized=normalized,
                   weight_bound=weight_bound, ideal_efficiency=ideal_efficiency)
    executor = None

    try:
        if timeout is None:
            return measures[measure](graph, **options)

        executor = ThreadPoolExecutor(max_workers=1)
        result = executor.submit(measures[measure], graph, **options)
        return result.result(timeout=timeout)

    except FutureTimeoutError:
        if raw:
            raise
        print('timed out', measure)
        return None

    except nx.NetworkXException as e:
        if raw:
            raise
        print('error', e, measure)
        return None

    finally:
        if executor is not None:
            executor.shutdown(wait=False)


def _positive_reference(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not 0 < value <= np.finfo(float).max):
        raise ValueError(f'{name} must be finite and positive for normalized scores')
    return float(value)


def _bound(options):
    return 1. if options.get('weight_bound') is None else float(options['weight_bound'])


def _validate_references(name, options):
    """Check references before disconnected, empty or screened cases can skip scoring."""
    normalized = options.get('normalized', False)
    if not isinstance(normalized, (bool, np.bool_)):
        raise ValueError('normalized must be a boolean')
    kind = options.get('kind') if name == 'vertex_score' else None
    if 'sum_one' in options and kind not in ('eigenvector', 'katz'):
        raise ValueError('sum_one requires Katz or eigenvector centrality')
    if 'weight_unit' in options and name != 'log_spanning_trees':
        raise ValueError('weight_unit requires log_spanning_trees')
    if options.get('ideal_efficiency') is not None:
        if not normalized or (name != 'average_inverse_distance' and kind != 'harmonic'):
            raise ValueError('ideal_efficiency requires normalized inverse distance or harmonic centrality')
        _positive_reference(options['ideal_efficiency'], 'ideal_efficiency')
    if options.get('weight_bound') is not None:
        role = {'average_distance': 'distance', 'diameter': 'distance', 'spectral_radius': 'strength',
                'natural_connectivity': 'strength', 'average_clustering_coefficient': 'strength',
                'algebraic_connectivity': 'conductance', 'relative_conductance': 'conductance'}.get(name)
        if kind == 'strength':
            role = 'strength'
        if not role or (not normalized and name != 'relative_conductance'):
            raise ValueError('weight_bound requires a supported normalized measure')
        _positive_reference(options['weight_bound'], 'weight_bound')
        return role


def _in_bound_units(graph, options, role, bound=None):
    """Scale homogeneous inputs before path sums or matrix operations can overflow."""
    if bound is None:
        bound = _bound(options)
    if bound == 1:
        return graph, options.get('edge_fields')
    key = options['edge_fields'][role]
    graph = graph.copy()
    for _, _, data in graph.edges(data=True):
        value = data[key] / bound
        if not value and data[key]:
            raise ValueError('edge weight underflows relative to the reference scale')
        data[key] = value
    # Other roles can use the same input attribute, e.g. an integral cost.
    return graph, {role: key}


def _normalized(graph, options, role=None, directed=False):
    """Only the edge role used in this calculation can invalidate an unweighted bound."""
    flag = options.get('normalized', False)
    if not isinstance(flag, (bool, np.bool_)):
        raise ValueError('normalized must be a boolean')
    if options.get('weight_bound') is not None and not flag:
        raise ValueError('weight_bound requires a normalized score')
    if directed and graph.is_directed():
        if graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError('directed measures require a simple graph without loops')
        if flag and len(graph) < 2:
            raise ValueError('normalized directed scores require at least two vertices')
    if flag:
        if (graph.is_directed() and not directed) or graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError('normalized scores require a simple undirected graph without loops')
        key = (options.get('edge_fields') or {}).get(role)
        bound = options.get('weight_bound')
        if key and bound is None:
            raise ValueError(f'normalized scores require unweighted {role} or a shared weight_bound')
        if bound is not None:
            bound = _positive_reference(bound, 'weight_bound')
            if not role or not key:
                raise ValueError('weight_bound requires the corresponding edge_fields mapping')
            if any(data[key] > bound for _, _, data in graph.edges(data=True)):
                raise ValueError(f'{role} exceeds weight_bound')
    return flag


def _require_unnormalized(options):
    flag = options.get('normalized', False)
    if not isinstance(flag, (bool, np.bool_)) or flag:
        raise ValueError('normalized=True is not supported for this measure')


def _value(value, options):
    """Preserve legacy two-decimal displays outside raw evaluation."""

    return value if options.get('raw') else round(value, 2)


def _retained(k, size):
    """Dense solvers return all modes even when a smaller rank was requested."""

    if k == np.inf:
        return size
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError('spectral rank must be a positive integer or infinity')
    return min(int(k), size)


def _betweenness_samples(graph, k, vertex=False):
    """Avoid truncated counts and undefined one-pivot vertex rescaling."""

    if k == np.inf:
        return None
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError('betweenness requires a positive integer sample count or infinity')
    if k >= len(graph):
        return None
    if vertex and k == 1:
        raise ValueError('sample at least two sources for vertex betweenness')
    return int(k)


def get_measures():
    """
    List the registered keys accepted by run_measure.

    :return: list of strings
    """

    return list(measures.keys())


'''
Graph Connectivity Measures
'''


# def binary_connectivity(graph):
#     connected = 1
#
#     pairs = nx.algorithms.all_pairs_node_connectivity(graph)
#     for vertex, connections in pairs.items():
#         if list(connections.values()).count(0) > 0:
#             connected = 0
#             break
#
#     return connected


def node_connectivity(graph, **kwargs):
    """
    Find the fewest vertices whose removal disconnects the graph or leaves one vertex :cite:`esfahanian2013connectivity`.

    :param graph: undirected NetworkX graph
    :param normalized: divide by n - 1
    :return: by default, integer number of vertices
    """

    graph = _measure_input(graph, 'node_connectivity', kwargs)
    if _normalized(graph, kwargs):
        return _value(nx.node_connectivity(graph) / (len(graph) - 1), kwargs) if len(graph) > 1 else 0
    return nx.algorithms.node_connectivity(graph)


def edge_connectivity(graph, **kwargs):
    """
    Find the fewest links whose removal disconnects the graph :cite:`esfahanian2013connectivity`.

    :param graph: undirected NetworkX graph
    :param normalized: divide by n - 1
    :return: by default, integer number of links
    """

    graph = _measure_input(graph, 'edge_connectivity', kwargs)
    if _normalized(graph, kwargs):
        return _value(nx.edge_connectivity(graph) / (len(graph) - 1), kwargs) if len(graph) > 1 else 0
    return nx.algorithms.edge_connectivity(graph)


def avg_distance(graph, **kwargs):
    """
    Average shortest-path lengths over distinct pairs :cite:`ellens2013graph`.

    :param graph: undirected graph or simple directed graph on the CPU
    :param normalized: divide by the path mean (directed cycle mean for digraphs) at the length bound
    :param weight_bound: common upper bound on mapped distances for normalization
    :return: by default, mean in hops or distance units, or None for an empty graph
    """

    graph = _measure_input(graph, 'average_distance', kwargs)
    normalized = _normalized(graph, kwargs, 'distance', directed=True)
    if len(graph) == 0:
        return None

    graph, fields = _in_bound_units(graph, kwargs, 'distance')
    statistics = get_shortest_path_statistics(
        graph, edge_fields=fields, backend=kwargs.get('backend', 'cpu'),
        min_gpu_nodes=kwargs.get('min_gpu_nodes'),
        block_size=kwargs.get('distance_block_size', 1024),
        operation='average_distance'
    )
    pairs = len(graph) * (len(graph) - 1)
    if statistics['reachable_pairs'] != pairs:
        raise nx.NetworkXError('Graph is not connected.')
    mean = statistics['distance_sum'] / max(1, pairs)
    if normalized and graph.is_directed():
        # The directed cycle attains the largest finite mean, n/2 in bound units.
        return _value(2 * mean / len(graph), kwargs)
    return _value(3 * mean / (len(graph) + 1) if normalized else mean, kwargs)


def avg_inverse_distance(graph, **kwargs):
    """
    Average reciprocal shortest-path lengths, counting unreachable pairs as zero :cite:`ellens2013graph`.

    :param graph: undirected graph or simple directed graph on the CPU
    :param normalized: divide by the mean efficiency of an ideal network
    :param ideal_efficiency: positive mean inverse ideal distance for the same pairs, required for normalization
    :return: mean in reciprocal hops or reciprocal distance units, or a dimensionless ratio when normalized
    """

    graph = _measure_input(graph, 'average_inverse_distance', kwargs)
    normalized = _normalized(graph, kwargs, directed=True)
    ideal = _positive_reference(kwargs.get('ideal_efficiency'), 'ideal_efficiency') if normalized else 1.
    if len(graph) <= 1:
        return 0

    fields = kwargs.get('edge_fields') or {}
    if normalized and 'distance' in fields:
        # Change length units in both the paths and the inverse-distance reference.
        key = fields['distance']
        scale = max((data[key] for _, _, data in graph.edges(data=True)), default=1.)
        graph, fields = _in_bound_units(graph, kwargs, 'distance', scale)
        ideal *= scale
        if not 0 < ideal < np.inf:
            raise ValueError('rescale distances and ideal_efficiency to avoid overflow or underflow')
    statistics = get_shortest_path_statistics(
        graph, edge_fields=fields, backend=kwargs.get('backend', 'cpu'),
        min_gpu_nodes=kwargs.get('min_gpu_nodes'),
        block_size=kwargs.get('distance_block_size', 1024),
        operation='average_inverse_distance'
    )
    pairs = len(graph) * (len(graph) - 1)
    return _value(statistics['inverse_distance_sum'] / pairs / ideal, kwargs)


def diameter(graph, **kwargs):
    """
    Find the longest finite shortest path in a connected graph :cite:`ellens2013graph`.

    :param graph: undirected graph or simple directed graph on the CPU
    :param normalized: divide by the path diameter at the maximum link length
    :param weight_bound: common upper bound on mapped distances for normalization
    :return: by default, maximum in hops or distance units, or None for an empty graph
    """

    graph = _measure_input(graph, 'diameter', kwargs)
    normalized = _normalized(graph, kwargs, 'distance', directed=True)
    if len(graph) == 0:
        return None

    graph, fields = _in_bound_units(graph, kwargs, 'distance')
    statistics = get_shortest_path_statistics(
        graph, edge_fields=fields, backend=kwargs.get('backend', 'cpu'),
        min_gpu_nodes=kwargs.get('min_gpu_nodes'),
        block_size=kwargs.get('distance_block_size', 1024),
        operation='diameter'
    )
    pairs = len(graph) * (len(graph) - 1)
    if statistics['reachable_pairs'] != pairs:
        raise nx.NetworkXError('Graph is not connected.')
    if normalized:
        return _value(statistics['diameter'] / max(1, len(graph) - 1), kwargs)
    return statistics['diameter']


def avg_vertex_betweenness(graph, k=np.inf, **kwargs):
    """
    Average shortest-path credit over vertices, excluding path endpoints :cite:`ellens2013graph`.

    :param graph: undirected NetworkX graph
    :param k: number of sampled source vertices. Infinity or at least n uses all vertices. Sample at
        least two sources.
    :param normalized: divide by (n - 1)(n - 2) / 2
    :return: by default, mean unnormalized vertex betweenness in pair units
    """

    graph = _measure_input(graph, 'average_vertex_betweenness', kwargs)
    normalized = _normalized(graph, kwargs)
    samples = _betweenness_samples(graph, k, vertex=True)
    if len(graph) == 0:
        return 0

    dispatch = networkx_backend_kwargs(
        graph, kwargs.get('backend', 'cpu'), kwargs.get('min_gpu_nodes'),
        operation='average_vertex_betweenness', exact=samples is None
    )
    if graph.is_multigraph() and 'distance' not in (kwargs.get('edge_fields') or {}):
        # Parallel links do not change unweighted vertex paths.
        graph = nx.DiGraph(graph) if graph.is_directed() else nx.Graph(graph)
    node_centralities = nx.betweenness_centrality(
        graph, k=samples, normalized=False, endpoints=False,
        seed=kwargs.get('seed'), weight=(kwargs.get('edge_fields') or {}).get('distance'), **dispatch
    )
    avg_betw = sum(list(node_centralities.values())) / len(node_centralities)
    if normalized and len(graph) > 2:
        avg_betw /= (len(graph) - 1) * (len(graph) - 2) / 2

    return _value(avg_betw, kwargs)


def _edge_betweenness(graph, k=None, seed=None, normalized=True, **options):
    """Scale sampled sources to the whole population exactly once."""
    if k is None or options.get('backend') == 'cugraph':
        scores = nx.edge_betweenness_centrality(graph, k=k, seed=seed, normalized=normalized, **options)
    else:
        # Older NetworkX releases omit the sampling factor. Subset scores
        # have the same normalization across versions.
        sources = nx.utils.create_py_random_state(seed).sample(list(graph), k)
        scores = nx.edge_betweenness_centrality_subset(
            graph, sources, list(graph), normalized=normalized, **options
        )
    if k is None:
        return scores
    return {edge: value * (len(graph) / k) for edge, value in scores.items()}


def avg_edge_betweenness(graph, k=np.inf, **kwargs):
    """
    Average shortest-path credit over edges, splitting ties among shortest routes :cite:`ellens2013graph`.

    :param graph: undirected NetworkX graph
    :param k: number of sampled source vertices. Infinity or at least n uses all vertices.
    :param normalized: divide by n(n - 1) / 2
    :return: by default, mean unnormalized edge betweenness in pair units
    """

    graph = _measure_input(graph, 'average_edge_betweenness', kwargs)
    normalized = _normalized(graph, kwargs)
    samples = _betweenness_samples(graph, k)
    dispatch = networkx_backend_kwargs(
        graph, kwargs.get('backend', 'cpu'), kwargs.get('min_gpu_nodes'),
        operation='average_edge_betweenness'
    )
    edge_centralities = _edge_betweenness(
        graph, k=samples, normalized=False, seed=kwargs.get('seed'),
        weight=(kwargs.get('edge_fields') or {}).get('distance'), **dispatch
    )
    if not edge_centralities:
        return 0

    # Older NetworkX versions group parallel edges under one key.
    count = graph.number_of_edges() if graph.is_multigraph() else len(edge_centralities)
    mean = sum(edge_centralities.values()) / count
    if normalized:
        mean /= len(graph) * (len(graph) - 1) / 2
    return _value(mean, kwargs)


def average_clustering_coefficient(graph, **kwargs):
    """
    Average local clustering across vertices, including isolates :cite:`ellens2013graph`.

    :param graph: undirected NetworkX graph
    :param normalized: use a fixed strength ceiling across graphs
    :param weight_bound: positive upper bound on mapped strengths, required for normalization
    :return: dimensionless mean of local coefficients
    """
    graph = _measure_input(graph, 'average_clustering_coefficient', kwargs)
    normalized = _normalized(graph, kwargs, 'strength')
    if normalized and kwargs.get('weight_bound') is None:
        raise ValueError('normalized clustering requires a fixed weight_bound')
    if len(graph) == 0:
        return 0
    dispatch = networkx_backend_kwargs(
        graph, kwargs.get('backend', 'cpu'), kwargs.get('min_gpu_nodes'),
        operation='average_clustering_coefficient'
    )
    key = (kwargs.get('edge_fields') or {}).get('strength')
    if key and not graph.size(weight=key):
        return 0
    score = nx.average_clustering(graph, weight=key, **dispatch)
    if normalized:
        # Onnela intensities scale linearly with the common maximum.
        score *= max(data[key] for _, _, data in graph.edges(data=True)) / _bound(kwargs)
    return _value(score, kwargs)


def largest_connected_component(graph, **kwargs):
    """
    Count vertices in the largest connected component.

    :param graph: undirected NetworkX graph
    :param normalized: divide by the observed node count
    :param min_gpu_nodes: ignored for this measure. Automatic selection always uses the CPU.
    :return: by default, integer number of vertices
    """
    graph = _measure_input(graph, 'largest_connected_component', kwargs)
    normalized = _normalized(graph, kwargs)
    size = get_largest_component_size(
        graph, backend=kwargs.get('backend', 'cpu'),
        min_gpu_nodes=kwargs.get('min_gpu_nodes', 1000)
    )
    return _value(size / len(graph), kwargs) if normalized and graph else size


"""
Adjacency Matrix Spectral Measures
"""


def _directed_radius(graph, fields):
    """Perron root of a nonnegative matrix, block by strongly connected block.

    The diagonal blocks contain the entire spectrum. Ignore zero-strength
    arcs when forming them. See Restrepo, Ott and Hunt, Phys. Rev. Lett.
    97, 094102 (2006), for the directed adjacency convention.
    """
    from scipy.sparse.linalg import eigs

    key = fields.get('strength')
    if key:
        graph_data = graph.adj
        graph = nx.subgraph_view(graph, filter_edge=lambda i, j: graph_data[i][j][key] > 0)
    radius = 0.
    for nodes in nx.strongly_connected_components(graph):
        if len(nodes) == 1:
            continue
        component = graph.subgraph(nodes)
        if component.number_of_edges() == len(nodes):
            # A strongly connected block with one arc per vertex is a cycle.
            # After one lap A**n is the product of all arc weights times I.
            # Logs avoid overflow and ill-conditioned eigenvalue estimates.
            value = 1.0 if not key else exp(
                fsum(log(data[key]) for _, _, data in component.edges(data=True)) / len(nodes)
            )
        elif len(nodes) < 100:
            a = nx.to_numpy_array(component, weight=key)
            value = np.max(np.abs(np.linalg.eigvals(a)))
        else:
            a = _sparse_matrix(component, key)
            value = eigs(a, k=1, which='LR', return_eigenvectors=False,
                         v0=np.ones(len(nodes)), tol=1e-12)[0].real
        if not np.isfinite(value) or value <= 0:
            raise ArithmeticError('could not resolve the directed spectral radius')
        radius = max(radius, float(value))
    return radius


def spectral_radius(graph, backend='cpu', use_gpu=None, min_gpu_nodes=None, **kwargs):
    """Find the spectral radius of the nonnegative adjacency matrix :cite:`chen2015node,tong2010vulnerability`.

    :param graph: undirected graph or simple directed graph on the CPU
    :param use_gpu: legacy Boolean alias for backend
    :param normalized: divide by the complete graph radius at the maximum link strength
    :param weight_bound: common upper bound on mapped strengths for normalization
    :return: largest eigenvalue modulus in strength units before normalization
    """
    graph = _measure_input(graph, 'spectral_radius', kwargs)
    normalized = _normalized(graph, kwargs, 'strength', directed=True)
    if len(graph) == 0:
        return 0

    graph, fields = _in_bound_units(graph, kwargs, 'strength')
    if graph.is_directed():
        if backend == 'gpu' or use_gpu:
            raise ValueError('directed spectral radius requires the CPU')
        value = _directed_radius(graph, fields)
        return _value(value / (len(graph) - 1) if normalized else value, kwargs)
    lam = get_adjacency_spectrum(
        graph, edge_fields=fields, k=1, which='LA', eigvals_only=True, backend=backend,
        min_gpu_nodes=min_gpu_nodes, use_gpu=use_gpu,
        operation='spectral_radius'
    )

    idx = lam.argsort()[::-1]  # sort descending algebraic
    lam = lam[idx]

    return _value(lam[0] / max(1, len(graph) - 1) if normalized else lam[0], kwargs)


def spectral_gap(graph, backend='cpu', use_gpu=None, min_gpu_nodes=None, **kwargs):
    """Subtract the second-largest algebraic adjacency eigenvalue from the largest :cite:`chan2016optimizing,malliaros2012fast`.

    :param graph: undirected NetworkX graph
    :param use_gpu: legacy Boolean alias for backend
    :return: eigenvalue difference in strength units
    """
    graph = _measure_input(graph, 'spectral_gap', kwargs)
    _require_unnormalized(kwargs)
    if len(graph) < 2:
        return 0

    lam = get_adjacency_spectrum(
        graph, edge_fields=kwargs.get('edge_fields'), k=2, which='LA', eigvals_only=True, backend=backend,
        min_gpu_nodes=min_gpu_nodes, use_gpu=use_gpu,
        operation='spectral_gap'
    )

    idx = lam.argsort()[::-1]  # sort descending algebraic
    lam = lam[idx]

    return _value(lam[0] - lam[1], kwargs)


def natural_connectivity(
        graph, k=np.inf, backend='cpu', use_gpu=None, min_gpu_nodes=None, **kwargs):
    """
    Take the natural logarithm of the mean of the exponentiated adjacency eigenvalues :cite:`chan2014make`.

    :param graph: undirected NetworkX graph
    :param use_gpu: legacy Boolean alias for backend
    :param k: number of retained adjacency modes. Infinity keeps all modes.
    :param normalized: divide by the complete graph value at the shared strength bound
    :param weight_bound: common upper bound on mapped strengths for normalization
    :return: by default, logarithmic score using n as the divisor even for a partial spectrum
    """
    graph = _measure_input(graph, 'natural_connectivity', kwargs)
    normalized = _normalized(graph, kwargs, 'strength')
    if len(graph) == 0:
        return 0

    lam = get_adjacency_spectrum(
        graph, edge_fields=kwargs.get('edge_fields'), k=k, which='LA', eigvals_only=True, backend=backend,
        min_gpu_nodes=min_gpu_nodes, use_gpu=use_gpu,
        operation='natural_connectivity'
    )

    if len(lam) > _retained(k, len(lam)):
        lam = np.sort(lam)[-int(k):]
    n = len(graph)
    value = _natural_connectivity(lam.real, n, not nx.number_of_selfloops(graph))
    if normalized and n > 1:
        # Wu et al., Spectral Measure of Robustness in Complex Networks, Eq. (4).
        # The complete graph at strength b has spectrum ((n-1)b, -b, ..., -b).
        # Reuse the small-spectrum expansion when log-sum-exp would cancel.
        bound = _bound(kwargs)
        leading = (n - 1) * bound
        if not np.isfinite(leading):
            raise ValueError('rescale strengths and weight_bound to avoid overflow')
        if leading < .001:
            reference = _natural_connectivity(np.r_[leading, np.full(n - 1, -bound)], n)
        else:
            reference = np.logaddexp(leading, np.log(n - 1) - bound) - np.log(n)
        if reference <= 0:
            raise ValueError('rescale strengths and weight_bound to avoid underflow')
        value /= reference
    return _value(value, kwargs)


def odd_subgraph_centrality(i, lam, u):
    """
    Sum the squared eigenvector entries at vertex i weighted by the hyperbolic sine of each eigenvalue :cite:`estrada2005spectral`.

    :param i: zero-based row in the eigenvector matrix
    :param lam: vector of adjacency eigenvalues
    :param u: matrix with matching eigenvectors in columns
    :return: odd closed-walk contribution at vertex i
    """

    sc = 0
    for j in range(len(lam)):
        sc += np.power(u[i, j], 2) * np.sinh(lam[j])

    return sc


def spectral_scaling(
        graph, k=np.inf, backend='cpu', use_gpu=None, min_gpu_nodes=None, **kwargs):
    """
    Compare the leading eigenvector with odd closed-walk centrality :cite:`estrada2006network`.

    :param graph: undirected NetworkX graph
    :param use_gpu: legacy Boolean alias for backend
    :param k: number of retained adjacency modes. Infinity keeps all modes.
    :return: root-mean-square base-10 log residual, or None when the logarithms are undefined
    """
    graph = _measure_input(graph, 'spectral_scaling', kwargs)
    _require_unnormalized(kwargs)
    # Odd closed walks vanish on bipartite graphs. Round-off in the
    # eigenvector expansion can otherwise produce a spurious finite log.
    key = (kwargs.get('edge_fields') or {}).get('strength')
    if key and any(data[key] == 0 for _, _, data in graph.edges(data=True)):
        graph = graph.copy()
        graph.remove_edges_from([(u, v) for u, v, data in graph.edges(data=True) if not data[key]])
    if not graph or not nx.is_connected(graph) or nx.is_bipartite(graph):
        return None

    lam, u = get_adjacency_spectrum(
        graph, edge_fields=kwargs.get('edge_fields'), k=k, which='LM', eigvals_only=False, backend=backend,
        min_gpu_nodes=min_gpu_nodes, use_gpu=use_gpu,
        operation=kwargs.get('operation', 'spectral_scaling')
    )

    idx = np.abs(lam).argsort()[::-1]  # sort descending magnitude
    idx = idx[:_retained(k, len(idx))]
    lam = lam[idx]
    u = u[:, idx]

    # Scale both sinh terms by 2 exp(-lambda_1) before taking their ratio.
    # This also works when the unscaled odd-walk counts overflow.
    scaled = np.exp(lam - lam[0]) - np.exp(-lam - lam[0])
    odd = (u ** 2) @ scaled
    if key and len(lam) == len(graph) and lam[0] < 0.1:
        # Small weights make the linear terms cancel on the diagonal.
        # Sum odd walks directly until every node has a stable count.
        matrix = nx.to_numpy_array(graph, dtype=float, weight=key)
        square = matrix @ matrix
        odd = matrix.diagonal().copy()
        term = matrix
        for degree in range(3, len(graph) * 2 + 16, 2):
            term = (term @ square) / (degree * (degree - 1))
            odd += term.diagonal()
            if not term.any() or (np.all(odd > 0) and np.all(term.diagonal() <= 1e-15 * odd)):
                break
        scaled = np.sinh(lam)
    leading = np.abs(u[:, 0])
    if scaled[0] <= 0 or np.any(leading <= 0) or np.any(odd <= 0):
        return None
    error = np.log10(leading) - 0.5 * (np.log10(odd) - np.log10(scaled[0]))
    return np.sqrt(np.mean(error ** 2))


def generalized_robustness_index(
        graph, k=30, backend='cpu', use_gpu=None, min_gpu_nodes=None, **kwargs):
    """
    Estimate spectral scaling from the adjacency modes of largest magnitude :cite:`malliaros2012fast`.

    :param graph: undirected NetworkX graph
    :param use_gpu: legacy Boolean alias for backend
    :param k: number of retained adjacency modes. Infinity keeps all modes.
    :return: root-mean-square base-10 log residual, or None when the logarithms are undefined
    """
    graph = _measure_input(graph, 'generalized_robustness_index', kwargs)
    return spectral_scaling(
        graph, k=k, backend=backend, use_gpu=use_gpu,
        min_gpu_nodes=min_gpu_nodes,
        operation='generalized_robustness_index', **kwargs
    )


'''
Laplacian Spectral Measures
'''


def algebraic_connectivity(graph, **kwargs):
    """Find the second-smallest eigenvalue of the combinatorial Laplacian :cite:`fiedler1973algebraic,ellens2013graph`.

    :param graph: undirected NetworkX graph
    :param normalized: divide by the complete graph value at the maximum conductance
    :param weight_bound: common upper bound on mapped conductances for normalization
    :return: eigenvalue in conductance units, or a dimensionless ratio when normalized
    """
    graph = _measure_input(graph, 'algebraic_connectivity', kwargs)
    normalized = _normalized(graph, kwargs, 'conductance')
    if len(graph) < 2 or not nx.is_connected(graph):
        return 0

    graph, fields = _in_bound_units(graph, kwargs, 'conductance')
    lam = get_laplacian_spectrum(
        graph, edge_fields=fields, k=2, backend=kwargs.get('backend', 'cpu'),
        min_gpu_nodes=kwargs.get('min_gpu_nodes'),
        use_gpu=kwargs.get('use_gpu'),
        operation='algebraic_connectivity'
    )

    return _value(lam[1] / len(graph) if normalized else lam[1], kwargs)


def num_spanning_trees(graph, k=np.inf, **kwargs):
    """
    Multiply the nonzero Laplacian eigenvalues and divide by the number of vertices on a connected graph :cite:`baras2009efficient,ellens2013graph`.

    :param graph: undirected NetworkX graph
    :param k: number of retained eigenvalues, including the zero mode. Infinity keeps all modes.
    :return: floating-point tree count or sum of products of tree conductances
    """
    graph = _measure_input(graph, 'number_spanning_trees', kwargs)
    _require_unnormalized(kwargs)
    if len(graph) == 0:
        return 0
    if len(graph) == 1:
        return 1
    if not nx.is_connected(graph):
        return 0

    lam = get_laplacian_spectrum(
        graph, edge_fields=kwargs.get('edge_fields'), k=max(8, k), tol=1e-12,
        backend=kwargs.get('backend', 'cpu'), min_gpu_nodes=kwargs.get('min_gpu_nodes'),
        use_gpu=kwargs.get('use_gpu'), operation='number_spanning_trees'
    )
    num_trees = np.prod(lam[1:_retained(k, len(lam))]) / len(graph)

    return _value(float(num_trees), kwargs)


def effective_resistance(graph, k=np.inf, **kwargs):
    """
    Sum effective resistance over all unordered pairs of vertices :cite:`ellens2013graph,ellens2011effective,ghosh2008minimizing`.

    :param graph: undirected NetworkX graph
    :param k: number of retained eigenvalues, including the zero mode. Infinity keeps all modes.
    :param normalized: divide by the number of unordered pairs (None without pairs)
    :return: by default, Kirchhoff index in reciprocal conductance units, infinite for disconnected graphs
    """
    graph = _measure_input(graph, 'effective_resistance', kwargs)
    normalized = _normalized(graph, kwargs)
    if len(graph) <= 1:
        return None if normalized else 0
    if not nx.is_connected(graph):
        return np.inf

    # A narrow Krylov space can skip a repeated low mode. Solve for a
    # few extra modes at small ranks and sum only the requested prefix.
    lam = get_laplacian_spectrum(
        graph, edge_fields=kwargs.get('edge_fields'), k=max(8, k), tol=1e-12, backend=kwargs.get('backend', 'cpu'),
        min_gpu_nodes=kwargs.get('min_gpu_nodes'),
        use_gpu=kwargs.get('use_gpu'),
        operation='effective_resistance'
    )
    trace = np.sum(1.0 / lam[1:_retained(k, len(lam))])
    resistance = (2 / (len(graph) - 1) if normalized else len(graph)) * trace

    return _value(float(resistance), kwargs)


measures = {
    # graph connectivity
    'node_connectivity': node_connectivity,
    'edge_connectivity': edge_connectivity,
    'diameter': diameter,
    'average_distance': avg_distance,
    'average_inverse_distance': avg_inverse_distance,
    'average_vertex_betweenness': avg_vertex_betweenness,
    'average_edge_betweenness': avg_edge_betweenness,
    'average_clustering_coefficient': average_clustering_coefficient,
    'largest_connected_component': largest_connected_component,

    # adjacency matrix spectrum
    'spectral_radius': spectral_radius,
    'spectral_gap': spectral_gap,
    'natural_connectivity': natural_connectivity,
    'spectral_scaling': spectral_scaling,
    'generalized_robustness_index': generalized_robustness_index,

    # laplacian matrix spectrum
    'algebraic_connectivity': algebraic_connectivity,
    'number_spanning_trees': num_spanning_trees,
    'effective_resistance': effective_resistance
}
