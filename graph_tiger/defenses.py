import warnings

import numpy as np
import networkx as nx
from collections import defaultdict
from itertools import combinations, permutations

from graph_tiger._direction import check_policy, degree_function, oriented, policy_keys, policy_method
from graph_tiger._edge_fields import attribute_source, degree_factors, validated_graph
from graph_tiger.graphs import graph_loader
from graph_tiger.utils import _items
from graph_tiger.simulations import Simulation, _budget_report, _simulation_options
from graph_tiger._validation import _PolicyUnavailable, check_backend, check_k, check_seed
from graph_tiger.edge_manipulation import get_edge_netgel, _apply_defense_step
from graph_tiger.attacks import get_node_ns as get_node_ns_attack
from graph_tiger.attacks import get_node_pr as get_node_pr_attack
from graph_tiger.attacks import get_node_eig as get_node_eig_attack
from graph_tiger.attacks import get_node_rnd as get_node_rnd_attack
from graph_tiger.attacks import get_node_ib as get_node_ib_attack
from graph_tiger.attacks import get_node_rb as get_node_rb_attack
from graph_tiger.attacks import get_node_id as get_node_id_attack
from graph_tiger.attacks import get_node_rd as get_node_rd_attack
from graph_tiger.attacks import get_attack_category, _attack_targets, _asset_history
from graph_tiger.attacks import _eigenvector_centrality, _pagerank


def run_defense_method(graph, method, k=3, seed=None, backend='cpu',
                       min_gpu_nodes=None, excluded=None, edge_fields=None, edge_attributes=None, direction=None,
                       recalculate=False, protected=()):
    """
    Select sites to protect or propose link edits without changing the input graph.
    Missing links follow graph node order for seeded draws and centrality ties.
    Apply a sequence of rewires in order on a working copy.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph. NetShield requires undirected edges.
    :param method: key from get_defense_methods()
    :param recalculate: rank the remaining nodes after each selection for degree or betweenness protection
    :param k: nonnegative budget, bounded by available targets or missing links
    :param seed: sets the seed in order to obtain reproducible defense runs
    :param backend: cpu, gpu, or auto for supported centrality methods
    :param min_gpu_nodes: auto-selection threshold
    :param protected: previously protected nodes for node policies or links to keep when rewiring
    :param excluded: unavailable links that cannot be rebuilt. Arc order matters on a directed graph.
    :return: list of protected nodes or a dictionary of added pairs, removed pairs for rewires
        and attributes for new edges when requested
    """

    name = method
    method = policy_method(method, recalculate)
    if method not in methods:
        raise ValueError("defense method '{}' is not implemented".format(method))
    if get_defense_category(method) == 'node':
        skip = set(_items(protected, 'protected'))
        return _attack_targets(graph, name, k, seed=seed, backend=backend, direction=direction, skip=skip,
                               min_gpu_nodes=min_gpu_nodes, edge_fields=edge_fields, recalculate=recalculate)
    check_backend(backend, min_gpu_nodes)
    seed = check_seed(seed)
    k = check_k(k)

    graph, fields = validated_graph(graph, edge_fields)
    check_policy(graph, method, fields, direction)
    if k == 0:
        if method == 'add_edge_netgel':
            # Check positive-strength connectivity even for an empty proposal.
            get_edge_netgel(graph, k, fields, excluded=excluded)
        return defaultdict(list)

    options = {} if direction is None else {'direction': direction}
    if excluded:
        edge_key = tuple if graph.is_directed() else frozenset
        options['excluded'] = {edge_key(edge) for edge in excluded}
    if method.startswith('add_edge'):
        n = len(graph)
        possible = n * (n - 1) if graph.is_directed() else n * (n - 1) // 2
        if k > possible - graph.number_of_edges():
            raise _PolicyUnavailable('k exceeds the number of available nonedges')

    if method.startswith('rewire_edge'):
        if k > len(graph.edges):
            raise _PolicyUnavailable('k exceeds the number of available edges')
        options['protected'] = protected

    if method in ['add_edge_random', 'rewire_edge_random', 'rewire_edge_random_neighbor',
                  'rewire_edge_preferential', 'rewire_edge_preferential_random']:
        options['rng'] = np.random.RandomState(seed)
    if method in ['add_edge_pr', 'add_edge_eig']:
        if 'strength' in fields:
            if backend == 'gpu':
                raise ValueError('weighted centrality ranking requires the CPU')
            backend = 'cpu'
        options.update(backend=backend, min_gpu_nodes=min_gpu_nodes)
    if method in ['add_edge_netgel', 'add_edge_preferential', 'rewire_edge_preferential',
                  'rewire_edge_preferential_random']:
        options['edge_attributes'] = edge_attributes
    if method not in ['add_edge_random', 'rewire_edge_random', 'rewire_edge_random_neighbor']:
        options['edge_fields'] = fields

    changes = methods[method](graph, k, **options)
    if (fields or edge_attributes is not None) and 'attributes' not in changes:
        resolve = attribute_source(edge_attributes, fields, graph.is_directed())
        changes['attributes'] = [resolve(u, v) for u, v in changes['added']]
    return changes


def get_defense_methods(directed=False, graph=None, edge_fields=None, target=None):
    """
    List the method keys accepted by run_defense_method.

    :param directed: list methods defined on digraphs, including those requiring strong connectivity
    :param target: node, edge or all for descriptive names. Omit for the original keys.
    :param graph: optional graph to check direction and connectivity at its current state
    :param edge_fields: use the mapped strength to check positive-weight connectivity
    :return: registered keys, or a filtered list. Budget and edit feasibility are checked at selection.
    """

    return policy_keys(methods, directed, graph, edge_fields, target)


def get_defense_category(method):
    """
    Check whether a policy protects vertices or changes links.

    :param method: a string representing the defense method
    :return: 'node' or 'edge', or None for an unknown key
    """

    return categories.get(policy_method(method))


def get_node_ns(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None, edge_fields=None):
    """
    Select up to k nodes for protection using NetShield :cite:`tong2010vulnerability`.

    :param graph: undirected NetworkX graph
    :param k: number of nodes to defend

    :param seed: accepted for compatibility with other policies. This ranking is deterministic.
    :return: a list of nodes to defend
    """

    return get_node_ns_attack(
        graph, k, backend=backend, min_gpu_nodes=min_gpu_nodes, edge_fields=edge_fields
    )


def get_node_pr(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None, edge_fields=None, direction=None):
    """
    Select up to k nodes for protection using PageRank :cite:`page1999pagerank`.

    :param direction: incoming (in, default) or outgoing (out) on a directed graph
    :param graph: simple Graph or DiGraph
    :param k: number of nodes to defend

    :param seed: accepted for compatibility with other policies. This ranking is deterministic.
    :return: a list of nodes to defend
    """

    return get_node_pr_attack(
        graph, k, backend=backend, min_gpu_nodes=min_gpu_nodes, edge_fields=edge_fields, direction=direction
    )


def get_node_eig(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None, edge_fields=None, direction=None):
    """
    Select up to k nodes for protection using eigenvector centrality.

    :param direction: incoming (in, default) or outgoing (out) on a directed graph
    :param graph: simple Graph or DiGraph
    :param k: number of nodes to defend
    :param seed: accepted for compatibility with other policies. This ranking is deterministic.
    :return: a list of nodes to defend
    """

    return get_node_eig_attack(
        graph, k, backend=backend, min_gpu_nodes=min_gpu_nodes, edge_fields=edge_fields, direction=direction
    )


def get_node_ib(graph, k=3, approx=np.inf, seed=None, backend='cpu',
                min_gpu_nodes=None, edge_fields=None):
    """
    Select up to k nodes for protection using initial betweenness :cite:`holme2002attack`.

    :param graph: simple Graph or DiGraph
    :param k: number of nodes to defend
    :param approx: number of sampled sources for betweenness. Use the default for all sources.
        Vertex samples require at least two sources.

    :return: a list of nodes to defend
    """

    return get_node_ib_attack(
        graph, k, approx, seed=seed, backend=backend,
        min_gpu_nodes=min_gpu_nodes, edge_fields=edge_fields
    )


def get_node_rb(graph, k=3, approx=np.inf, seed=None, backend='cpu',
                min_gpu_nodes=None, edge_fields=None):
    """
    Select up to k nodes for protection using recalculated betweenness :cite:`holme2002attack`.

    :param graph: simple Graph or DiGraph
    :param k: number of nodes to defend
    :param approx: number of sampled sources for betweenness. Use the default for all sources.
        Vertex samples require at least two sources.

    :return: a list of nodes to defend
    """

    return get_node_rb_attack(
        graph, k, approx, seed=seed, backend=backend,
        min_gpu_nodes=min_gpu_nodes, edge_fields=edge_fields
    )


def get_node_id(graph, k=3, edge_fields=None, direction=None):
    """
    Select up to k nodes for protection using initial degree :cite:`holme2002attack`.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of nodes to defend

    :return: a list of nodes to defend
    """

    return get_node_id_attack(graph, k, edge_fields=edge_fields, direction=direction)


def get_node_rd(graph, k=3, edge_fields=None, direction=None):
    """
    Select up to k nodes for protection using recalculated degree :cite:`holme2002attack`.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of nodes to defend

    :return: a list of nodes to defend
    """

    return get_node_rd_attack(graph, k, edge_fields=edge_fields, direction=direction)


def get_node_rnd(graph, k=3, rng=None):
    """
    Randomly select k distinct nodes to defend.

    :param graph: simple Graph or DiGraph
    :param k: number of nodes to defend

    :return: a list of nodes to defend
    """
    rng = np.random if rng is None else rng
    return get_node_rnd_attack(graph, k, rng=rng)


def _nonedges(graph, excluded):
    # Seeded draws and centrality ties must not depend on process-local label hashes.
    edge_key = tuple if graph.is_directed() else frozenset
    pairs = permutations if graph.is_directed() else combinations
    return [(u, v) for u, v in pairs(graph, 2) if not graph.has_edge(u, v)
            and (not excluded or edge_key((u, v)) not in excluded)]


def get_central_edges(graph, k, method='eig', backend='cpu',
                      min_gpu_nodes=None, excluded=None, edge_fields=None, direction=None):
    """
    Rank missing links by the product of their endpoint scores.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of edges to add
    :param method: eig for eigenvector centrality, pr for PageRank or deg for degree
    :return: list of edges to add
    """

    k = check_k(k)
    graph, edge_fields = validated_graph(graph, edge_fields)
    if method == 'pr':
        centrality = _pagerank(oriented(graph, direction), backend, min_gpu_nodes, edge_fields)
    elif method == 'eig':
        check_policy(graph, 'add_edge_eig', edge_fields)
        centrality = _eigenvector_centrality(oriented(graph, direction), backend, min_gpu_nodes, edge_fields)
    elif method == 'deg':
        key = (edge_fields or {}).get('strength')
        centrality = degree_factors(graph, key, direction)
    else:
        raise ValueError("central edge method '{}' is not implemented".format(method))

    candidates = _nonedges(graph, excluded)
    if k > len(candidates):
        raise _PolicyUnavailable('k exceeds the number of available nonedges')
    score = {edge: centrality[edge[0]] * centrality[edge[1]]
             for edge in candidates}
    if method == 'deg':
        return sorted(candidates, key=score.get, reverse=True)[:k]
    return sorted(candidates, key=lambda edge: -round(float(score[edge]), 7))[:k]


def add_edge_pr(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None, excluded=None, edge_fields=None, direction=None):
    """
    Rank missing links by the product of endpoint PageRank scores :cite:`tong2012gelling`.

    :param direction: incoming (in, default) or outgoing (out) on a directed graph
    :param graph: simple Graph or DiGraph
    :param k: number of edges to add
    :param seed: accepted for compatibility with other policies. This ranking is deterministic.
    :return: a dictionary of the edges to be 'added'
    """

    info = defaultdict(list)
    info['added'] = get_central_edges(
        graph, k, method='pr', backend=backend, excluded=excluded, edge_fields=edge_fields, direction=direction,
        min_gpu_nodes=min_gpu_nodes
    )

    return info


def add_edge_eig(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None, excluded=None, edge_fields=None, direction=None):
    """
    Rank missing links by the product of endpoint eigenvector scores :cite:`tong2012gelling`.

    :param direction: incoming (in, default) or outgoing (out) on a directed graph
    :param graph: simple Graph or DiGraph
    :param k: number of edges to add
    :param seed: accepted for compatibility with other policies. This ranking is deterministic.
    :return: a dictionary of the edges to be 'added'
    """

    info = defaultdict(list)
    info['added'] = get_central_edges(
        graph, k, method='eig', backend=backend, excluded=excluded, edge_fields=edge_fields, direction=direction,
        min_gpu_nodes=min_gpu_nodes
    )

    return info


def add_edge_netgel(graph, k=3, excluded=None, edge_fields=None, edge_attributes=None):
    """Select k nonedges using Tong et al.'s K-EDGEADDITION (NetGel).

    :param graph: connected simple graph or strongly connected simple digraph
    :param k: number of edges to add
    :param excluded: unavailable nonedges between operating sites
    :return: a dictionary containing the selected edges under ``'added'``
    """

    info = defaultdict(list)
    graph, fields = validated_graph(graph, edge_fields)
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    info['added'] = get_edge_netgel(graph, k, fields, resolve, excluded=excluded)
    if resolve is not None:
        info['attributes'] = [resolve(*edge) for edge in info['added']]
    return info


def add_edge_degree(graph, k=3, excluded=None, edge_fields=None, direction=None):
    """
    Rank missing links by the product of endpoint degrees :cite:`tong2012gelling`.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of edges to add
    :return: a dictionary of the edges to be 'added'
    """

    info = defaultdict(list)
    info['added'] = get_central_edges(graph, k, method='deg', excluded=excluded, edge_fields=edge_fields, direction=direction)

    return info


def add_edge_rnd(graph, k=3, rng=None, excluded=None):
    """
    Sample k distinct missing links for addition.

    :param graph: simple Graph or DiGraph
    :param k: number of edges to add
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'added'
    """

    k = check_k(k)
    rng = np.random if rng is None else rng
    info = defaultdict(list)
    available = _nonedges(graph, excluded)

    if k > len(available):
        raise _PolicyUnavailable('k exceeds the number of available nonedges')

    idx = rng.choice(len(available), k, replace=False)
    info['added'] = [available[i] for i in np.atleast_1d(idx)]

    return info


def _add_link(graph, edge, info, resolve):
    # Subsequent preferential choices need the updated endpoint strengths.
    graph.add_edge(*edge)
    if resolve is not None:
        data = resolve(*edge)
        graph.edges[edge].update(data)
        info['attributes'].append(data)


def add_edge_pref(graph, k=3, excluded=None, edge_fields=None, edge_attributes=None, direction=None):
    """
    Join the lowest-degree available pairs :cite:`beygelzimer2005improving`.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of edges to add
    :return: a dictionary of the edges to be 'added'
    """

    k = check_k(k)
    graph, fields = validated_graph(graph, edge_fields)
    graph_ = graph.copy()
    strength = fields.get('strength')
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    info = defaultdict(list)
    order = {n: idx for idx, n in enumerate(graph_.nodes)}

    for _ in range(k):
        available = _nonedges(graph_, excluded)
        if len(available) == 0:
            raise _PolicyUnavailable('k exceeds the number of available nonedges')

        score = degree_function(graph_, direction, strength)
        degree = {v: score(v) for v in graph_}
        edge = min(available, key=lambda e: (degree[e[0]] + degree[e[1]],
                                             max(degree[e[0]], degree[e[1]]),
                                             order[e[0]], order[e[1]]))
        _add_link(graph_, edge, info, resolve)
        info['added'].append(edge)

    return info


def get_random_nonedges(graph, k, rng, excluded=None):
    """
    Return k random nonedges, excluding specified unordered node pairs.

    :param graph: simple Graph or DiGraph
    :param k: number of missing links to draw
    :param rng: NumPy random stream providing choice without replacement
    :return: list of k distinct endpoint pairs. Raises ValueError if fewer pairs are available.
    """

    k = check_k(k)
    available = _nonedges(graph, excluded)

    if k > len(available):
        raise _PolicyUnavailable('not enough nonedges are available for rewiring')

    idx = rng.choice(len(available), k, replace=False)
    return [available[i] for i in np.atleast_1d(idx)]


def _removable(graph, protected):
    """Filter removals while retaining all edges for ranking and replacement."""
    key = tuple if graph.is_directed() else frozenset
    keep = {key(edge) for edge in _items(protected, 'protected', edges=True)}
    if not keep:
        return graph
    return nx.subgraph_view(graph, filter_edge=lambda u, v: key((u, v)) not in keep)


def rewire_edge_rnd(graph, k=3, rng=None, excluded=None, protected=()):
    """
    Replace k random links with k distinct missing links :cite:`beygelzimer2005improving`.

    :param graph: simple Graph or DiGraph
    :param k: number of edges to rewire
    :param protected: links that must remain in place
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'removed' and edges to be 'added'
    """

    k = check_k(k)
    rng = np.random if rng is None else rng
    graph_ = graph.copy()
    info = defaultdict(list)
    edges = list(_removable(graph_, protected).edges)

    if k > len(edges):
        raise _PolicyUnavailable('k exceeds the number of available edges')

    idx = rng.choice(len(edges), k, replace=False)
    info['removed'] = [edges[i] for i in np.atleast_1d(idx)]
    graph_.remove_edges_from(info['removed'])

    edge_key = tuple if graph.is_directed() else frozenset
    excluded = set(excluded or ()) | {edge_key(edge) for edge in info['removed']}
    info['added'] = get_random_nonedges(graph_, k, rng, excluded=excluded)

    return info


def rewire_edge_rnd_neighbor(graph, k=3, rng=None, excluded=None, protected=()):
    """
    Randomly removes a neighbor edge and adds a different random edge :cite:`beygelzimer2005improving`.

    :param graph: simple Graph or DiGraph
    :param k: number of edges to rewire
    :param protected: links that must remain in place
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'removed' and edges to be 'added'
    """

    k = check_k(k)
    rng = np.random if rng is None else rng
    graph_ = graph.copy()
    info = defaultdict(list)
    edge_key = tuple if graph.is_directed() else frozenset
    removed_seen = set(excluded or ())
    available = _removable(graph_, protected)

    for _ in range(k):
        nodes = [u for u in available if available[u]]
        if not nodes:
            raise _PolicyUnavailable('not enough distinct neighbor edges are available')

        u = nodes[int(rng.choice(len(nodes)))]
        neighbors = list(available[u])
        removed = (u, neighbors[int(rng.choice(len(neighbors)))])
        graph_.remove_edge(*removed)
        removed_seen.add(edge_key(removed))

        added = get_random_nonedges(graph_, 1, rng, excluded=removed_seen)[0]
        graph_.add_edge(*added)

        info['removed'].append(removed)
        info['added'].append(added)

    return info

def _replacements(graph, anchor, excluded, incoming=False):
    """Find legal nonedges before removing the old link, preserving the anchor's role."""
    key = tuple if graph.is_directed() else frozenset
    pairs = ((v, anchor) if incoming else (anchor, v) for v in graph if v != anchor)
    return [edge for edge in pairs if not graph.has_edge(*edge) and (not excluded or key(edge) not in excluded)]


def _can_reconnect(graph, anchor, excluded, incoming=False):
    neighbors = graph.pred[anchor] if incoming else graph[anchor]
    missing = len(graph) - 1 - len(neighbors)
    if not excluded or missing > len(excluded):
        return missing > 0
    return missing > 0 and bool(_replacements(graph, anchor, excluded, incoming))


def rewire_edge_pref(graph, k=3, rng=None, excluded=None, edge_fields=None, edge_attributes=None,
                     direction=None, protected=()):
    """
    Rewires an eligible neighbor of a highest-degree node that allows a replacement.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of edges to rewire
    :param protected: links that must remain in place
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'removed' and edges to be 'added'
    """

    k = check_k(k)
    rng = np.random if rng is None else rng
    graph, fields = validated_graph(graph, edge_fields)
    graph_ = graph.copy()
    strength = fields.get('strength')
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    info = defaultdict(list)

    available = _removable(graph_, protected)
    for _ in range(k):
        incoming = graph_.is_directed()
        anchors = {v for v in graph_ if _can_reconnect(graph_, v, excluded, incoming)}
        nodes = [n for n in available if any(v in anchors for v in available[n])]
        if not nodes:
            if available.size():
                raise _PolicyUnavailable('not enough nonedges are available for rewiring')
            raise _PolicyUnavailable('not enough edges are available for rewiring')

        u = max(nodes, key=degree_function(graph_, direction, strength))
        nbrs = [v for v in available[u] if v in anchors]
        nbr = nbrs[int(rng.choice(len(nbrs)))]
        removed = (u, nbr)

        candidates = _replacements(graph_, nbr, excluded, incoming)
        graph_.remove_edge(*removed)

        added = candidates[int(rng.choice(len(candidates)))]
        _add_link(graph_, added, info, resolve)

        info['removed'].append(removed)
        info['added'].append(added)

    return info


def rewire_edge_pref_rnd(graph, k=3, rng=None, excluded=None, edge_fields=None, edge_attributes=None,
                         direction=None, protected=()):
    """
    Rewires a random eligible link, keeping the lower-degree endpoint when possible.

    :param direction: in or out on a digraph. Degree rankings also accept total (default).
    :param graph: simple Graph or DiGraph
    :param k: number of edges to rewire
    :param protected: links that must remain in place
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'removed' and edges to be 'added'
    """

    k = check_k(k)
    rng = np.random if rng is None else rng
    graph, fields = validated_graph(graph, edge_fields)
    graph_ = graph.copy()
    strength = fields.get('strength')
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    info = defaultdict(list)
    edges = list(_removable(graph_, protected).edges)

    if k > len(edges):
        raise _PolicyUnavailable('k exceeds the number of available edges')

    # Sample original links without replacement. Each edit can change which endpoints are viable.
    order = list(reversed(rng.choice(len(edges), len(edges), replace=False)))
    degree = degree_function(graph_, direction, strength)
    for _ in range(k):
        for i in reversed(range(len(order))):
            u, v = edges[order[i]]
            source = _can_reconnect(graph_, u, excluded)
            target = _can_reconnect(graph_, v, excluded, graph_.is_directed())
            if source or target:
                order.pop(i)
                break
        else:
            raise _PolicyUnavailable('not enough nonedges are available for rewiring')

        du, dv = degree(u), degree(v)
        if source and target and du == dv:
            anchor = (u, v)[int(rng.choice(2))]
        else:
            anchor = v if not source or (target and du > dv) else u
        removed = (u, v)
        candidates = _replacements(graph_, anchor, excluded, graph_.is_directed() and anchor == v)
        graph_.remove_edge(*removed)

        added = candidates[int(rng.choice(len(candidates)))]
        _add_link(graph_, added, info, resolve)

        info['removed'].append(removed)
        info['added'].append(added)

    return info

categories = {
    'ns_node': 'node',
    'pr_node': 'node',
    'eig_node': 'node',
    'id_node': 'node',
    'rd_node': 'node',
    'ib_node': 'node',
    'rb_node': 'node',
    'rnd_node': 'node',

    'add_edge_netgel': 'edge',
    'add_edge_pr': 'edge',
    'add_edge_eig': 'edge',
    'add_edge_deg': 'edge',
    'add_edge_random': 'edge',
    'add_edge_preferential': 'edge',
    'rewire_edge_random': 'edge',
    'rewire_edge_random_neighbor': 'edge',
    'rewire_edge_preferential': 'edge',
    'rewire_edge_preferential_random': 'edge'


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

    'add_edge_netgel': add_edge_netgel,
    'add_edge_pr': add_edge_pr,
    'add_edge_eig': add_edge_eig,
    'add_edge_deg': add_edge_degree,
    'add_edge_random': add_edge_rnd,
    'add_edge_preferential': add_edge_pref,
    'rewire_edge_random': rewire_edge_rnd,
    'rewire_edge_random_neighbor': rewire_edge_rnd_neighbor,
    'rewire_edge_preferential': rewire_edge_pref,
    'rewire_edge_preferential_random': rewire_edge_pref_rnd
}


class Defense(Simulation):
    """
    Choose edge responses on the surviving graph after the initial disruption.
    Node protection applies before node removal. Failed links remain unavailable.

    :param graph: simple Graph or DiGraph
    :param runs: positive number of independent realizations to average
    :param steps: nonnegative transition count. Time zero adds one observation.
    :param attack: initial disruption policy key
    :param defense: protection or edge intervention policy key
    :param k_d: nonnegative budget for node protection or an edge response
    :param backend: cpu, gpu, or auto for supported calculations
    :param kwargs: see parent class Simulation for additional options
    """

    _aliases = Simulation._policy_aliases
    _allows_directed = True
    _batch_history = 'last'

    @_simulation_options
    def __init__(self, graph, runs=10, steps=50, attack='id_node', defense=None, k_d=0, **kwargs):
        super().__init__(graph, runs, steps, k_d=k_d, **kwargs)
        self.graph = self.graph_og.copy()

        self.prm.update({
            'attack': attack,
            'attack_approx': None,
            'k_a': 0,

            'k_d': k_d,
            'defense': defense,

            'robust_measure': 'largest_connected_component',
            'backend': 'cpu',
            'min_gpu_nodes': None,
        })

        self._set_options(kwargs, 'defense')

        self._configure_measure()
        self._prepare_plots()

        self.attacked = []
        self.protected = defaultdict(list)
        self.connectivity = []

        self.reset_simulation()
        self.applied_budget = min(k_d, steps) if isinstance(self.protected, dict) else k_d
        if self.applied_budget < k_d:
            warnings.warn(f'steps={steps} applies only {steps} of defense_budget={k_d} edge edits', stacklevel=3)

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

        node_protection = get_defense_category(self.prm['defense']) == 'node'
        failed_edges = []
        protected_attack = node_protection and get_attack_category(self.prm['attack']) == 'node'
        attack_seed = None
        if self.prm['attack'] is not None and self.prm['k_a'] > 0:
            attack_seed = self.get_random_seed()

        def targets():
            return _attack_targets(
                self.graph_, self.prm['attack'], self.prm['k_a'], direction=self._policy_direction('attack'),
                approx=self.prm['attack_approx'], seed=attack_seed, protected=self.protected,
                backend=self.prm['backend'],
                edge_fields=self.edge_fields,
                min_gpu_nodes=self.prm['min_gpu_nodes']
            )

        # Only node protection can block a node attack. Edge responses follow the disruption.
        if attack_seed is not None and not protected_attack:
            self.attacked = targets()
            if get_attack_category(self.prm['attack']) == 'edge':
                failed_edges = self.attacked
                self.graph_.remove_edges_from(failed_edges)
            else:
                self.graph_.remove_nodes_from(self.attacked)

        elif attack_seed is None and self.prm['attack'] is not None:
            self._logger.info('Skipping attack %s', self.prm['attack'])

        # defended nodes or edges
        if self.prm['defense'] is not None and self.prm['k_d'] > 0:
            self.protected = run_defense_method(
                self.graph_, self.prm['defense'], self.prm['k_d'], direction=self._policy_direction('defense'),
                recalculate=self.prm['recalculate'],
                seed=self.get_random_seed(), backend=self.prm['backend'],
                edge_fields=self.edge_fields, edge_attributes=self.prm.get('edge_attributes'),
                min_gpu_nodes=self.prm['min_gpu_nodes'], excluded=failed_edges
            )

        elif self.prm['defense'] is not None:
            self._logger.info('Skipping defense %s', self.prm['defense'])

        if attack_seed is not None and protected_attack:
            self.attacked = targets()
            self.graph_.remove_nodes_from(set(self.attacked) - set(self.protected))

        self.failed_edges = failed_edges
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

        self.sim_info[step] = {
            **_asset_history(self.graph, self.graph_, self.connectivity_kind, self.failed_edges, len(self.attacked)),
            'measure': measure,
            'protected': self.protected,
            'edges_added': self.protected['added'][0:step] if isinstance(self.protected, dict) else [],
            'edges_removed': self.protected['removed'][0:step] if isinstance(self.protected, dict) and 'removed' in self.protected else []
        }

    def _budget(self):
        return _budget_report(self.prm['k_d'], int(self.applied_budget))

    def run_single_sim(self):
        """
        Run the defense simulation

        :return: list of steps + 1 values including time zero, with robustness after each response
        """

        for step in range(self.prm['steps']):
            if isinstance(self.protected, dict) and step < len(self.protected['added']):
                _apply_defense_step(self.graph_, self.protected, step)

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
        'k_a': 30,
        'attack_approx': int(0.1*len(graph)),

        'defense': 'add_edge_random',
        'k_d': 30,
        'robust_measure': 'largest_connected_component',

        'plot_transition': True,
        'gif_animation': True,

        'edge_style': None,
        'node_style': 'spectral',
        'fa_iter': 2000,
    }

    cf = Defense(graph, **params)
    results = cf.run_simulation()
    cf.plot_results(results)


if __name__ == '__main__':
    main()
