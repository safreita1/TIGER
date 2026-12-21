import networkx as nx
import scipy
import heapq
from itertools import combinations
import numpy as np
from scipy.sparse.linalg import eigsh

from graph_tiger._direction import (BETWEENNESS_POLICIES, RECALCULATED, _largest_group, check_policy, components,
                                    degree_view, oriented, policy_keys, policy_method)
from graph_tiger._edge_fields import require_undirected, degree_factors, normalized_strength, validated_graph
from graph_tiger.simulations import Simulation, _attack_budget, _budget_report, _simulation_options
from graph_tiger._validation import _PolicyUnavailable, check_backend, check_k, check_seed
from graph_tiger.measures import _betweenness, _betweenness_samples
from graph_tiger.graphs import graph_loader
from graph_tiger.utils import (
    get_adjacency_spectrum,
    get_sparse_graph,
    networkx_backend_kwargs
)
from graph_tiger.edge_manipulation import get_edge_netmelt, _apply_defense_step


def _asset_history(original, current, connectivity_kind, failed_edges, attempts):
    """Distinguish removed assets from surviving nodes outside the largest component."""
    groups = sorted(components(current, connectivity_kind), key=len, reverse=True)
    largest = _largest_group(current, groups)
    if groups and groups[0] is not largest:
        groups.remove(largest)
        groups.insert(0, largest)
    colors = np.linspace(0.15, 1., len(groups), endpoint=False)
    status = {node: color for group, color in zip(groups, colors) for node in group}
    failed_nodes = [v for v in original if v not in current]
    failed = len(failed_nodes) + len(failed_edges)
    return dict(status=[status.get(node, 1.) for node in original], failed=failed, failed_nodes=failed_nodes,
                failed_edges=failed_edges, disconnected_nodes=[v for v in current if v not in largest],
                blocked=attempts - failed)


def _check_attack_samples(graph, method, approx):
    if approx is not None:
        if method not in BETWEENNESS_POLICIES:
            raise ValueError('approx requires a betweenness attack')
        _betweenness_samples(graph, approx, vertex=method.endswith('_node'))


def run_attack_method(graph, method, k=3, approx=None, seed=None, backend='cpu',
                      min_gpu_nodes=None, edge_fields=None, direction=None, recalculate=False):
    """
    Rank targets for removal without changing the input graph.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph. NetShield requires undirected edges.
    :param method: key from get_attack_methods()
    :param recalculate: recompute degree or betweenness after each selected removal
    :param k: nonnegative number of targets, at most the available count
    :param approx: number of sampled sources for betweenness. Use the default for all sources.
        Vertex samples require at least two sources.
    :param seed: sets the seed in order to obtain reproducible attacks
    :param backend: cpu, gpu, or auto for supported centrality methods
    :param min_gpu_nodes: auto-selection threshold
    :return: a list of nodes or edges selected for attack
    """

    return _attack_targets(graph, method, k, approx, seed, backend, min_gpu_nodes, edge_fields, direction, recalculate)


def _attack_targets(graph, method, k, approx=None, seed=None, backend='cpu', min_gpu_nodes=None,
                    edge_fields=None, direction=None, recalculate=False, protected=(), skip=()):
    unweighted = method in ('degree', 'edge_degree_product')
    method = policy_method(method, recalculate)
    if method not in methods:
        raise ValueError("attack method '{}' is not implemented".format(method))
    check_backend(backend, min_gpu_nodes)
    seed = check_seed(seed)
    k = check_k(k)
    k = int(k)
    graph, fields = validated_graph(graph, edge_fields)
    _check_attack_samples(graph, method, approx)
    if unweighted:
        fields = {}
    check_policy(graph, method, fields, direction)
    options = {} if direction is None else {'direction': direction}
    if k == 0 and method == 'netmelt_edge':
        return methods[method](graph, k, edge_fields=fields)
    if k == 0:
        return []

    category = get_attack_category(method)
    feasible = len(graph) if category == 'node' else len(graph.edges)
    if skip:
        skip = skip.intersection(graph)
        feasible -= len(skip)
    if k > feasible:
        raise _PolicyUnavailable(f'k={k} exceeds the {feasible} available {category}s. '
                                 f'Set k or the simulation attack_budget to at most {feasible}')

    rng = np.random.RandomState(seed)

    if method in ['rnd_node', 'rnd_edge']:
        if skip:
            graph = nx.subgraph_view(graph, filter_node=lambda v: v not in skip)
        return methods[method](graph, k, rng=rng)
    if '_line_edge' in method:
        if method == 'deg_line_edge':
            return methods[method](graph, k, **options)
        return methods[method](graph, k, backend=backend, min_gpu_nodes=min_gpu_nodes, **options)

    if ((method.startswith(('ib_', 'rb_')) and 'distance' in fields)
            or (method in ['pr_node', 'eig_node'] and 'strength' in fields)):
        if backend == 'gpu':
            raise ValueError('weighted centrality ranking requires the CPU')
        backend = 'cpu'
    if method in BETWEENNESS_POLICIES:
        options.update(approx=np.inf if approx is None else approx, seed=seed)
    if method in BETWEENNESS_POLICIES or method in ['ns_node', 'pr_node', 'eig_node']:
        options.update(backend=backend, min_gpu_nodes=min_gpu_nodes)

    if method in _INITIAL:
        return _recalculated(graph, k, methods[_INITIAL[method]], category == 'edge', protected,
                             skip=skip, edge_fields=fields, **options)
    if method == 'ns_node' and skip:
        return _netshield(graph, k, edge_fields=fields, selected=skip, **options)
    ranked = methods[method](graph, k + len(skip), edge_fields=fields, **options)
    return [v for v in ranked if v not in skip][:k] if skip else ranked


_INITIAL = {updated: initial for initial, updated in RECALCULATED.items()}


def _recalculated(graph, k, rank, edges=False, protected=(), skip=(), **options):
    """Count a blocked attempt once and keep the asset in subsequent rankings."""
    current = graph.copy()
    protected = set(protected)
    blocked = set(skip)
    targets = []
    for _ in range(min(k, current.size() if edges else len(current))):
        ranked = rank(current, k=len(blocked) + 1, **options)
        target = next(item for item in ranked if item not in blocked)
        targets.append(target)
        key = frozenset(target) if edges and not current.is_directed() else target
        if key in protected:
            blocked.add(target)
        elif edges:
            current.remove_edge(*target)
        else:
            current.remove_node(target)
    return targets


def _top_nodes(graph, centrality, k):
    """Rank centrality with stable graph-order handling for numerical ties."""

    k = check_k(k)
    order = {node: index for index, node in enumerate(graph.nodes)}
    return sorted(
        centrality,
        key=lambda node: (-round(float(centrality[node]), 7), order[node])
    )[:k]


def _top_edges(graph, centrality, k):
    """Rank edge centrality while preserving the graph's edge orientation."""

    k = check_k(k)
    scored = []
    for index, edge in enumerate(graph.edges):
        key = edge if graph.is_directed() or edge in centrality else (edge[1], edge[0])
        scored.append((edge, centrality[key], index))
    scored.sort(key=lambda item: (-round(float(item[1]), 7), item[2]))
    return [edge for edge, _, _ in scored[:k]]

def get_attack_methods(directed=False, graph=None, edge_fields=None, target=None):
    """
    List the method keys accepted by run_attack_method.

    :param directed: list methods defined on digraphs, including those requiring strong connectivity
    :param target: node, edge or all for descriptive names. Omit for the original keys.
    :param graph: optional graph to check direction and connectivity at its current state
    :param edge_fields: use the mapped strength to check positive-weight connectivity
    :return: registered keys, or a filtered list. Budget and edit feasibility are checked at selection.
    """

    return policy_keys(methods, directed, graph, edge_fields, target)


def get_attack_category(method):
    """
    Check whether a policy removes vertices or links.

    :param method: a string representing the attack method

    :return: 'node' or 'edge', or None for an unknown key
    """

    return categories.get(policy_method(method))


def get_node_ns(graph, k=3, backend='cpu', min_gpu_nodes=None, edge_fields=None):
    """
    Select up to k nodes for removal using NetShield :cite:`tong2010vulnerability`.

    :param graph: undirected NetworkX graph
    :param k: number of nodes to attack
    :return: a list of node labels to attack
    """

    return _netshield(graph, k, backend, min_gpu_nodes, edge_fields)


def _netshield(graph, k, backend, min_gpu_nodes, edge_fields, selected=()):
    """Extend the protected set when the policy is called again on a timeline."""
    k = check_k(k)
    if scipy.sparse.issparse(graph):
        sparse_graph = graph.tocsr()
        data = sparse_graph.data
        if edge_fields or not np.isrealobj(data) or not np.isfinite(data).all() or (data < 0).any():
            raise ValueError('use finite nonnegative adjacency entries without edge_fields')
        if len(graph.shape) != 2 or graph.shape[0] != graph.shape[1] or (graph != graph.T).nnz:
            raise ValueError('NetShield requires a symmetric adjacency matrix')
        nodes_graph = list(range(graph.shape[0]))
    else:
        require_undirected(graph, 'NetShield')
        graph, edge_fields = validated_graph(graph, edge_fields)
        key = edge_fields.get('strength')
        if key:
            graph = normalized_strength(graph, key)
            edge_fields = {'strength': key}
        sparse_graph = get_sparse_graph(graph, edge_fields)
        nodes_graph = list(graph.nodes)

    if k == 0:
        return []
    if k < 0 or k > len(nodes_graph):
        raise ValueError('k must satisfy 0 <= k <= number of nodes')
    if len(nodes_graph) == 1:
        return nodes_graph.copy()

    if scipy.sparse.issparse(graph):
        if backend != 'cpu':
            raise ValueError('GPU NetShield requires a NetworkX graph')
        if not sparse_graph.count_nonzero():
            return nodes_graph[:k]
        lam, u = eigsh(sparse_graph.astype(float), k=1, which='LA',
                       v0=np.random.default_rng(29).normal(size=len(nodes_graph)))
    else:
        lam, u = get_adjacency_spectrum(
            graph, k=1, which='LA', backend=backend,
            min_gpu_nodes=min_gpu_nodes, operation='netshield', edge_fields=edge_fields
        )
        if len(lam) > 1:
            largest = int(np.argmax(lam))
            lam = np.asarray([lam[largest]])
            u = u[:, [largest]]
    lam = lam[0]

    u = np.abs(np.real(u).flatten())
    v = (2 * lam * np.ones(len(u))) * np.power(u, 2)

    nodes = [i for i, node in enumerate(nodes_graph) if node in selected] if selected else []
    for _ in range(k):
        score = v.copy()
        if len(nodes) > 0:
            B = sparse_graph[:, nodes]
            b = np.asarray(B.dot(u[nodes])).flatten()
            score = score - 2 * b * u

        score[nodes] = -np.inf
        # Resolve numerical ties in graph order, including on symmetric graphs.
        nodes.append(int(np.argmax(np.isclose(score, score.max(), rtol=1e-12, atol=0.))))

    return [nodes_graph[idx] for idx in nodes[len(selected):]]

def _pagerank(graph, backend, min_gpu_nodes, edge_fields=None, **options):
    """Resolve close scores before the seven-decimal policy tie break."""
    dispatch = networkx_backend_kwargs(graph, backend, min_gpu_nodes, operation='pagerank')
    key = (edge_fields or {}).get('strength')
    graph = normalized_strength(graph, key)
    if dispatch.get('backend') == 'cugraph' and key is None:
        # cuGraph's unweighted float32 path can stall at this tolerance.
        key = 'weight'
        if any(key in data for _, _, data in graph.edges(data=True)):
            graph = graph.copy()
            nx.set_edge_attributes(graph, 1., key)
    options.setdefault('tol', 1e-10)
    options.setdefault('max_iter', 500)
    return nx.pagerank(graph, weight=key, **options, **dispatch)


def get_node_pr(graph, k=3, backend='cpu', min_gpu_nodes=None, edge_fields=None, direction=None):
    """
    Select up to k nodes for removal using PageRank :cite:`page1999pagerank`.

    :param direction: incoming (in, default) or outgoing (out) on a directed graph
    :param graph: simple Graph or DiGraph
    :param k: number of nodes to attack

    :return: a list of nodes to attack
    """

    graph, edge_fields = validated_graph(graph, edge_fields)
    graph = oriented(graph, direction)
    centrality = _pagerank(graph, backend, min_gpu_nodes, edge_fields)
    nodes = _top_nodes(graph, centrality, k)

    return nodes


def _principal_centrality(graph, backend, min_gpu_nodes, edge_fields=None):
    """Project the uniform start of power iteration onto the leading eigenspace."""
    key = (edge_fields or {}).get('strength')
    support = nx.subgraph_view(graph, filter_edge=lambda u, v: graph[u][v][key] > 0) if key else graph
    pairs = []
    for nodes in nx.connected_components(support):
        component = graph.subgraph(nodes)
        values, vectors = get_adjacency_spectrum(
            component, k=1, edge_fields={'strength': key} if key else None,
            backend=backend, min_gpu_nodes=min_gpu_nodes
        )
        pairs.append((values[-1], abs(vectors[:, -1]), list(component)))

    largest = max(value for value, _, _ in pairs)
    scores = dict.fromkeys(graph, 0.)
    for value, vector, nodes in pairs:
        if np.isclose(value, largest, rtol=1e-10, atol=1e-12):
            scores.update(zip(nodes, vector * vector.sum()))
    norm = np.linalg.norm(list(scores.values()))
    return {node: score / norm for node, score in scores.items()}


def _eigenvector_centrality(graph, backend, min_gpu_nodes, edge_fields=None):
    """Use the same convergence rule for node, line-graph and edge-addition scores."""
    graph = normalized_strength(graph, (edge_fields or {}).get('strength'))
    dispatch = networkx_backend_kwargs(graph, backend, min_gpu_nodes, operation='eigenvector')
    try:
        return nx.eigenvector_centrality(graph, tol=1e-8, max_iter=500,
                                         weight=(edge_fields or {}).get('strength'), **dispatch)
    except nx.PowerIterationFailedConvergence:
        # A small spectral gap can make power iteration slow even on a path.
        if graph.is_directed():
            raise
        return _principal_centrality(graph, backend, min_gpu_nodes, edge_fields)


def get_node_eig(graph, k=3, backend='cpu', min_gpu_nodes=None, edge_fields=None, direction=None):
    """
    Select up to k nodes for removal using eigenvector centrality.

    :param direction: incoming (in, default) or outgoing (out) on a directed graph
    :param graph: simple Graph or DiGraph
    :param k: number of nodes to attack
    :return: a list of nodes to attack
    """

    graph, edge_fields = validated_graph(graph, edge_fields)
    check_policy(graph, 'eig_node', edge_fields)
    graph = oriented(graph, direction)
    centrality = _eigenvector_centrality(graph, backend, min_gpu_nodes, edge_fields)
    nodes = _top_nodes(graph, centrality, k)

    return nodes


def get_node_id(graph,  k=3, edge_fields=None, direction=None):
    """
    Select up to k nodes for removal using initial degree :cite:`beygelzimer2005improving`.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of nodes to attack

    :return: a list of nodes to attack
    """

    k = check_k(k)
    graph, edge_fields = validated_graph(graph, edge_fields)
    centrality = dict(degree_view(graph, direction)(weight=(edge_fields or {}).get('strength')))
    nodes = heapq.nlargest(k, centrality, key=centrality.get)

    return nodes


def get_node_rd(graph, k=3, edge_fields=None, direction=None):
    """
    Select up to k nodes for removal using recalculated degree :cite:`beygelzimer2005improving`.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of nodes to attack

    :return: a list of nodes to attack
    """
    k = check_k(k)
    graph, edge_fields = validated_graph(graph, edge_fields)
    return _recalculated(graph, k, get_node_id, edge_fields=edge_fields, direction=direction)


def get_node_ib(graph, k=3, approx=np.inf, seed=None, backend='cpu',
                min_gpu_nodes=None, edge_fields=None):
    """
    Select up to k nodes for removal using initial betweenness :cite:`beygelzimer2005improving`.

    :param graph: simple Graph or DiGraph
    :param k: number of nodes to attack
    :param approx: number of sampled sources for betweenness. Use the default for all sources.
        Vertex samples require at least two sources.

    :return: a list of nodes to attack
    """

    graph, edge_fields = validated_graph(graph, edge_fields)
    centrality = _betweenness(graph, edge_fields, True, approx, backend, min_gpu_nodes, seed=seed)
    nodes = _top_nodes(graph, centrality, k)

    return nodes


def get_node_rb(graph, k=3, approx=np.inf, seed=None, backend='cpu',
                min_gpu_nodes=None, edge_fields=None):
    """
    Select up to k nodes for removal using recalculated betweenness :cite:`beygelzimer2005improving`.

    :param graph: simple Graph or DiGraph
    :param k: number of nodes to attack
    :param approx: number of sampled sources for betweenness. Use the default for all sources.
        Vertex samples require at least two sources.

    :return: a list of nodes to attack
    """
    k = check_k(k)
    graph, edge_fields = validated_graph(graph, edge_fields)
    _betweenness_samples(graph, approx, vertex=True)
    return _recalculated(graph, k, get_node_ib, edge_fields=edge_fields, approx=approx,
                         seed=seed, backend=backend, min_gpu_nodes=min_gpu_nodes)


def get_node_rnd(graph, k=3, rng=None):
    """
    Randomly select k distinct nodes to attack.

    :param graph: simple Graph or DiGraph
    :param k: number of nodes to attack

    :return: a list of nodes to attack
    """
    k = check_k(k)
    rng = np.random if rng is None else rng
    nodes = list(graph)
    return [nodes[i] for i in rng.choice(len(nodes), k, replace=False)]


def _line_graph(graph):
    """Keep the input edge order when line-graph centralities tie."""
    if graph.is_directed() or graph.is_multigraph():
        return nx.line_graph(graph)

    # NetworkX builds an undirected line graph from a set of edge pairs.
    line = nx.Graph()
    incident = {node: [] for node in graph}
    for edge in graph.edges:
        line.add_node(edge)
        u, v = edge
        incident[u].append(edge)
        if u != v:
            incident[v].append(edge)
    for edges in incident.values():
        line.add_edges_from(combinations(edges, 2))
    return line


def get_edge_line_ns(graph, k=3, backend='cpu', min_gpu_nodes=None):
    """
    Treat each edge as a node in the line graph, then select edges using NetShield :cite:`tong2010vulnerability,tong2012gelling`.

    :param graph: undirected NetworkX graph
    :param k: number of edges to attack

    :return: a list of edge tuples to attack
    """
    require_undirected(graph, 'get_edge_line_ns')
    line_graph = _line_graph(graph)

    return get_node_ns(
        line_graph, k=k, backend=backend, min_gpu_nodes=min_gpu_nodes
    )


def get_edge_line_pr(graph, k=3, backend='cpu', min_gpu_nodes=None, direction=None):
    """
    Treat each edge as a node in the line graph, then select edges using PageRank :cite:`tong2012gelling`.

    :param direction: incoming (in, default) or outgoing (out) on a directed graph
    :param graph: simple Graph or DiGraph
    :param k: number of edges to attack

    :return: a list of edge tuples to attack
    """
    line_graph = _line_graph(graph)

    return get_node_pr(
        line_graph, k=k, direction=direction, backend=backend, min_gpu_nodes=min_gpu_nodes
    )


def get_edge_line_eig(graph, k=3, backend='cpu', min_gpu_nodes=None, direction=None):
    """
    Treat each edge as a node in the line graph, then select edges using eigenvector centrality :cite:`tong2012gelling`.

    :param direction: incoming (in, default) or outgoing (out) on a directed graph
    :param graph: simple Graph or DiGraph
    :param k: number of edges to attack

    :return: a list of edge tuples to attack
    """
    line_graph = _line_graph(graph)

    return get_node_eig(
        line_graph, k=k, direction=direction, backend=backend, min_gpu_nodes=min_gpu_nodes
    )


def get_edge_line_deg(graph, k=3, direction=None):
    """
    Treat each edge as a node in the line graph, then select edges using degree :cite:`tong2012gelling`.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of edges to attack

    :return: a list of edge tuples to attack
    """
    line_graph = _line_graph(graph)

    return get_node_id(line_graph, k=k, direction=direction)


def get_edge_id(graph, k=3, edge_fields=None, direction=None):
    """
    Rank edges for removal by initial endpoint degree products :cite:`holme2002attack`.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of edges to attack

    :return: a list of edge tuples to attack
    """

    k = check_k(k)
    graph, edge_fields = validated_graph(graph, edge_fields)
    key = (edge_fields or {}).get('strength')
    degree = degree_factors(graph, key, direction)
    centrality = {(u, v): degree[u] * degree[v] for u, v in graph.edges}
    edges = heapq.nlargest(k, centrality, key=centrality.get)

    return edges


def get_edge_rd(graph, k=3, edge_fields=None, direction=None):
    """
    Rank edges for removal by recalculated endpoint degree products :cite:`holme2002attack`.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of edges to attack

    :return: a list of edge tuples to attack
    """
    k = check_k(k)
    graph, edge_fields = validated_graph(graph, edge_fields)
    return _recalculated(graph, k, get_edge_id, edges=True, edge_fields=edge_fields, direction=direction)


def get_edge_ib(graph, k=3, approx=np.inf, seed=None, backend='cpu',
                min_gpu_nodes=None, edge_fields=None):
    """
    Rank edges for removal by initial edge betweenness :cite:`holme2002attack`.

    :param graph: simple Graph or DiGraph
    :param k: number of edges to attack
    :param approx: number of sampled sources for betweenness. Use the default for all sources.
        For edge betweenness, a single sampled source is allowed.

    :return: a list of edge tuples to attack
    """

    graph, edge_fields = validated_graph(graph, edge_fields)
    centrality = _betweenness(graph, edge_fields, False, approx, backend, min_gpu_nodes, seed=seed)
    edges = _top_edges(graph, centrality, k)

    return edges


def get_edge_rb(graph, k=3, approx=np.inf, seed=None, backend='cpu',
                min_gpu_nodes=None, edge_fields=None):
    """
    Rank edges for removal by recalculated edge betweenness :cite:`holme2002attack`.

    :param graph: simple Graph or DiGraph
    :param k: number of edges to attack
    :param approx: number of sampled sources for betweenness. Use the default for all sources.
        For edge betweenness, a single sampled source is allowed.

    :return: a list of edge tuples to attack
    """

    k = check_k(k)
    graph, edge_fields = validated_graph(graph, edge_fields)
    _betweenness_samples(graph, approx)
    return _recalculated(graph, k, get_edge_ib, edges=True, edge_fields=edge_fields, approx=approx,
                         seed=seed, backend=backend, min_gpu_nodes=min_gpu_nodes)


def get_edge_rnd(graph, k=3, rng=None):
    """
    Randomly select k edges to attack

    :param graph: simple Graph or DiGraph
    :param k: number of edges to attack

    :return: a list of edge tuples to attack
    """
    k = check_k(k)
    edges = list(graph.edges)
    rng = np.random if rng is None else rng
    idx = rng.choice(len(edges), k, replace=False)
    rnd_edges = [edges[i] for i in idx]

    return rnd_edges


categories = {
    'ns_node': 'node',
    'pr_node': 'node',
    'eig_node': 'node',
    'id_node': 'node',
    'rd_node': 'node',
    'ib_node': 'node',
    'rb_node': 'node',
    'rnd_node': 'node',
    None: None,

    'netmelt_edge': 'edge',
    'ns_line_edge': 'edge',
    'pr_line_edge': 'edge',
    'eig_line_edge': 'edge',
    'deg_line_edge': 'edge',
    'id_edge': 'edge',
    'rd_edge': 'edge',
    'ib_edge': 'edge',
    'rb_edge': 'edge',
    'rnd_edge': 'edge'
}

methods = {
    'ns_node': get_node_ns,
    'pr_node': get_node_pr,
    'eig_node': get_node_eig,
    'id_node': get_node_id,
    'rd_node': get_node_rd,
    'ib_node': get_node_ib,
    'rb_node': get_node_rb,
    'rnd_node': get_node_rnd,

    'netmelt_edge': get_edge_netmelt,
    'ns_line_edge': get_edge_line_ns,
    'pr_line_edge': get_edge_line_pr,
    'eig_line_edge': get_edge_line_eig,
    'deg_line_edge': get_edge_line_deg,
    'id_edge': get_edge_id,
    'rd_edge': get_edge_rd,
    'ib_edge': get_edge_ib,
    'rb_edge': get_edge_rb,
    'rnd_edge': get_edge_rnd
}


class Attack(Simulation):
    """
    Apply the advance defense, then rank attacks on the defended graph.
    Each step counts one attempt. A protected node survives a blocked attempt.

    :param graph: simple Graph or DiGraph
    :param runs: positive number of independent realizations to average
    :param steps: nonnegative transition count. Time zero adds one observation.
    :param attack: policy key for selecting removal targets
    :param defense: optional protection or edge intervention policy
    :param k_d: nonnegative number of nodes to protect or edge changes to apply before the attack
    :param backend: cpu, gpu, or auto for supported calculations
    :param kwargs: see parent class Simulation for additional options
    """

    _aliases = dict(Simulation._policy_aliases, attack_budget='steps')
    _allows_directed = True
    _batch_history = 'last'

    @_simulation_options
    def __init__(self, graph, runs=10, steps=..., attack='id_node', defense=None, k_d=0, **kwargs):
        if steps is ...:
            steps = _attack_budget(graph, 'attack', attack)
        super().__init__(graph, runs, steps, k_d=k_d, **kwargs)
        self.graph = self.graph_og.copy()

        self.prm.update({
            'attack': attack,
            'attack_approx': None,

            'k_d': k_d,
            'defense': defense,

            'robust_measure': 'largest_connected_component',
            'backend': 'cpu',
            'min_gpu_nodes': None,
        })

        self._set_options(kwargs, 'attack')

        self._configure_measure()
        self._prepare_plots()

        self.attacked = []
        self.protected = []
        self.connectivity = []

        self.reset_simulation()

    def reset_simulation(self):
        """
        Resets the simulation between each run

        :return: None. Restores initial conditions and advances the local random stream.
        """

        self.begin_reset()

        self.graph_ = self.graph.copy()
        self.attacked = []
        self.protected = []
        self.connectivity = []

        # Reserve the original child stream for attacks even when defense runs first.
        attack_seed = None
        if self.prm['attack'] is not None and self.prm['steps'] > 0:
            attack_seed = self.get_random_seed()

        self.edge_changes = {}
        if self.prm['defense'] is not None and self.prm['k_d'] > 0:
            from graph_tiger.defenses import get_defense_category, run_defense_method

            defense = run_defense_method(
                self.graph_, self.prm['defense'], self.prm['k_d'], direction=self._policy_direction('defense'),
                seed=self.get_random_seed(), backend=self.prm['backend'],
                edge_fields=self.edge_fields, edge_attributes=self.prm.get('edge_attributes'),
                min_gpu_nodes=self.prm['min_gpu_nodes']
            )
            if get_defense_category(self.prm['defense']) == 'node':
                self.protected = defense
            else:
                self.edge_changes = defense
                for step in range(len(defense['added'])):
                    _apply_defense_step(self.graph_, defense, step)

        if attack_seed is not None:
            self.attacked = _attack_targets(
                self.graph_, self.prm['attack'], self.prm['steps'], direction=self._policy_direction('attack'),
                recalculate=self.prm['recalculate'],
                protected=self.protected if get_attack_category(self.prm['attack']) == 'node' else (),
                approx=self.prm['attack_approx'], seed=attack_seed,
                backend=self.prm['backend'],
                edge_fields=self.edge_fields,
                min_gpu_nodes=self.prm['min_gpu_nodes']
            )

        self.track_simulation(step=0)

    def track_simulation(self, step):
        """
        Record the current state and outcome for one step.

        :param step: zero-based step, including the initial state at zero
        :return: None. Updates sim_info at this step.
        """

        measure = self._measure(self.graph_)

        if not self._record_history:
            self.sim_info[step] = {'measure': measure}
            return

        attempted = self.attacked[:step]
        edges = attempted if get_attack_category(self.prm['attack']) == 'edge' else []
        self.sim_info[step] = {
            **_asset_history(self.graph, self.graph_, self.connectivity_kind, edges, len(attempted)),
            'edges_added': self.edge_changes.get('added', []),
            'edges_removed': self.edge_changes.get('removed', []),
            'measure': measure,
            'protected': self.protected
        }

    def _budget(self):
        nodes = get_attack_category(self.prm['attack']) == 'node'
        blocked = len(set(self.attacked).intersection(self.protected)) if nodes else 0
        return _budget_report(self.prm['steps'] if self.prm['attack'] else 0, len(self.attacked), blocked)

    def run_single_sim(self):
        """
        Run the attack simulation

        :return: list of steps + 1 values including time zero, with robustness after each attempted
            removal
        """

        for step in range(self.prm['steps']):
            if step < len(self.attacked) and len(self.attacked) > 0:
                v = self.attacked[step]

                if get_attack_category(self.prm['attack']) == 'edge':
                    self.graph_.remove_edge(v[0], v[1])

                elif get_attack_category(self.prm['attack']) == 'node' and v not in self.protected:
                    self.graph_.remove_node(v)

            else:
                self._logger.info('No more targets for %s', self.prm['attack'])

            self.track_simulation(step + 1)

        results = [self.sim_info[step]['measure'] for step in range(self.prm['steps'] + 1)]
        return results


def main():
    graph = graph_loader(graph_type='ky2')

    params = {
        'runs': 1,
        'steps': 30,
        'seed': 1,

        'attack': 'rb_node',
        'attack_approx': int(0.1*len(graph)),

        'k_d': 0,
        'defense': None,

        'robust_measure': 'largest_connected_component',

        'plot_transition': True,
        'gif_animation': True,

        'edge_style': None,
        'node_style': 'spectral',
        'fa_iter': 2000,
    }

    cf = Attack(graph, **params)
    results = cf.run_simulation()
    cf.plot_results(results)


if __name__ == '__main__':
    main()
