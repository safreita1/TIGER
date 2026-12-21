"""Spectral edge-manipulation primitives from Tong et al. (CIKM 2012)."""

from heapq import heappop, heappush

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs, eigsh, LinearOperator, splu

from graph_tiger._validation import _PolicyUnavailable, check_k, integer
from graph_tiger._edge_fields import attribute_source, route_weight, routing_graph, validated_graph


def _validate_graph(graph, support=False):
    """Validate the assumptions required by the NetMelt/NetGel analysis."""

    if not isinstance(graph, (nx.Graph, nx.DiGraph)) or graph.is_multigraph():
        raise ValueError('NetMelt and NetGel require a simple NetworkX graph')
    if len(graph) == 0:
        raise _PolicyUnavailable('NetMelt and NetGel require a nonempty graph')
    if nx.number_of_selfloops(graph):
        raise ValueError('NetMelt and NetGel do not support self-loops')

    connected = (nx.is_strongly_connected(graph) if graph.is_directed()
                 else nx.is_connected(graph))
    if not connected:
        kind = 'strongly connected' if graph.is_directed() else 'connected'
        if support:
            raise _PolicyUnavailable(f'positive-strength edges must form a {kind} graph')
        raise _PolicyUnavailable('NetMelt and NetGel require a {} graph'.format(kind))


def _adjacency_matrix(graph, nodes, weight=None):
    """Return an adjacency matrix in the supplied node order."""

    if hasattr(nx, 'to_scipy_sparse_array'):
        return nx.to_scipy_sparse_array(
            graph, nodelist=nodes, weight=weight, dtype=float, format='csr'
        )
    return nx.to_scipy_sparse_matrix(
        graph, nodelist=nodes, weight=weight, dtype=float, format='csr'
    )


def _perron_vector(vector):
    """Orient a numerically real Perron vector and remove round-off noise."""

    vector = np.real_if_close(vector, tol=1000)
    if np.iscomplexobj(vector):
        raise RuntimeError('the leading eigenvector was not numerically real')
    vector = np.asarray(vector, dtype=float).reshape(-1)
    if not np.isfinite(vector).all():
        raise RuntimeError('the leading eigenvector was not finite')
    if vector.sum() < 0:
        vector = -vector
    tolerance = 1e-10 * max(1.0, float(np.max(np.abs(vector))))
    if np.min(vector) < -tolerance:
        raise RuntimeError('a nonnegative leading eigenvector was not found')
    return np.maximum(vector, 0.0)


def _perron_input(graph, edge_fields):
    """A zero-strength edge cannot make the adjacency matrix irreducible."""
    _validate_graph(graph)
    graph, fields = validated_graph(graph, edge_fields)
    key = fields.get('strength')
    if key and any(data[key] == 0 for _, _, data in graph.edges(data=True)):
        support = nx.subgraph_view(graph, filter_edge=lambda u, v: graph[u][v][key] > 0)
        _validate_graph(support, support=True)
    return graph, key


def leading_eigenpair(graph, edge_fields=None):
    """Return the Perron eigenvalue, left/right eigenvectors, and node order.

    The vectors are normalized so that ``left @ right == 1``.
    Each edge contributes its strength, or one by default.

    :param graph: connected simple graph or strongly connected simple digraph
    :return: tuple (eigenvalue, left, right, nodes). Both eigenvectors use the returned node order.
    """

    graph, key = _perron_input(graph, edge_fields)
    nodes = list(graph.nodes)
    matrix = _adjacency_matrix(graph, nodes, key)
    n = len(nodes)

    if n <= 3:
        dense = matrix.toarray()
        values, vectors = np.linalg.eig(dense)
        leading = int(np.argmax(values.real))
        value = float(np.real(values[leading]))
        right = _perron_vector(vectors[:, leading])
        if graph.is_directed():
            left_values, left_vectors = np.linalg.eig(dense.T)
            left_leading = int(np.argmin(np.abs(left_values - values[leading])))
            left = _perron_vector(left_vectors[:, left_leading])
        else:
            left = right.copy()
    elif graph.is_directed():
        start = np.ones(n, dtype=float)
        values, vectors = eigs(
            matrix, k=1, which='LR', v0=start, tol=1e-10
        )
        left_values, left_vectors = eigs(
            matrix.T, k=1, which='LR', v0=start, tol=1e-10
        )
        value = float(np.real(values[0]))
        if not np.isclose(value, float(np.real(left_values[0])), rtol=1e-8):
            raise RuntimeError('left and right leading eigenvalues did not agree')
        right = _perron_vector(vectors[:, 0])
        left = _perron_vector(left_vectors[:, 0])
    else:
        values, vectors = eigsh(
            matrix, k=1, which='LA', v0=np.ones(n), tol=1e-10
        )
        value = float(values[0])
        right = _perron_vector(vectors[:, 0])
        left = right.copy()

    inner_product = float(left @ right)
    if not np.isfinite(value):
        raise RuntimeError('the leading eigenvalue was not finite')
    if inner_product <= 0:
        raise RuntimeError('leading eigenvectors have a nonpositive inner product')
    left = left / inner_product
    return value, left, right, nodes


def get_edge_spectral_scores(graph, candidates=None, edge_fields=None, edge_attributes=None):
    """Return first-order leading-eigenvalue changes for candidate edges.

    For a directed edge ``(i, j)`` with strength w, the score is
    ``w * u[i] * v[j] / (u.T @ v)``, where u and v are the leading left
    and right eigenvectors. Unit links use w = 1. An undirected link
    changes both adjacency entries, so sum the two directed scores.

    :param graph: connected simple graph or strongly connected simple digraph
    :param candidates: iterable of edge tuples; defaults to existing edges
    :return: dictionary mapping each candidate tuple to its spectral score
    """

    _, left, right, nodes = leading_eigenpair(graph, edge_fields)
    candidates = list(graph.edges if candidates is None else candidates)
    index = {node: position for position, node in enumerate(nodes)}
    fields = edge_fields or {}
    key = fields.get('strength')
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    scores = {}
    for edge in candidates:
        if len(edge) < 2:
            raise ValueError('each candidate must contain two node labels')
        source, target = edge[:2]
        if source not in index or target not in index:
            raise ValueError('candidate endpoints must belong to the graph')
        score = left[index[source]] * right[index[target]]
        if not graph.is_directed():
            score += left[index[target]] * right[index[source]]
        if key:
            data = graph[source][target] if graph.has_edge(source, target) else resolve(source, target)
            score *= data[key]
        scores[(source, target)] = float(score)
    return scores


def get_edge_netmelt(graph, k=3, edge_fields=None):
    """Select existing edges using K-EDGEDELETION (NetMelt).

    :param graph: connected simple graph or strongly connected simple digraph
    :param k: number of edges to select for deletion
    :return: list of edge tuples in descending first-order spectral impact
    """

    k = check_k(k)
    _validate_graph(graph)
    if k > graph.number_of_edges():
        raise _PolicyUnavailable('k exceeds the number of available edges')
    if k == 0:
        _perron_input(graph, edge_fields)
        return []

    scores = get_edge_spectral_scores(graph, edge_fields=edge_fields)
    return sorted(scores, key=scores.get, reverse=True)[:k]


def get_edge_netgel(graph, k=3, edge_fields=None, edge_attributes=None, excluded=None):
    """Select nonedges using K-EDGEADDITION (NetGel).

    Adapt Algorithm 2 of Tong et al. to loop-free graphs. For a fixed
    endpoint, the other endpoint can exclude its neighbors and itself.
    Allow space for neighbors and excluded pairs on each side. Undirected
    scores include both adjacency entries changed by adding an edge.

    :param graph: connected simple graph or strongly connected simple digraph
    :param k: number of nonedges to select for addition
    :param excluded: failed links that cannot be added. Arc order matters on a directed graph.
    :return: list of edge tuples in descending first-order spectral impact
    """

    k = check_k(k)
    _validate_graph(graph)
    n = len(graph)
    possible = n * (n - 1) if graph.is_directed() else n * (n - 1) // 2
    edge_key = tuple if graph.is_directed() else frozenset
    unavailable = {edge_key((u, v)) for u, v in (excluded or ())
                   if u in graph and v in graph and u != v and not graph.has_edge(u, v)}
    available = possible - graph.number_of_edges() - len(unavailable)
    if k > available:
        raise _PolicyUnavailable('k exceeds the number of available nonedges')
    if k == 0:
        _perron_input(graph, edge_fields)
        return []

    _, left, right, nodes = leading_eigenpair(graph, edge_fields)
    order = {node: position for position, node in enumerate(nodes)}
    left_ranked = sorted(
        nodes, key=lambda node: (-left[order[node]], order[node])
    )
    right_ranked = sorted(
        nodes, key=lambda node: (-right[order[node]], order[node])
    )

    if graph.is_directed():
        max_in = max(dict(graph.in_degree()).values())
        max_out = max(dict(graph.out_degree()).values())
    else:
        max_in = max_out = max(dict(graph.degree()).values())
    # Exclusions can occupy positions in either endpoint ranking.
    keep = k + len(unavailable)
    sources = set(left_ranked[:keep + max_in + 1])
    targets = set(right_ranked[:keep + max_out + 1])

    fields = edge_fields or {}
    key = fields.get('strength')
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    if key:
        # Candidate-specific strengths invalidate the unit-increment pruning bound.
        sources = targets = set(nodes)

    # Generate only the pruned cross-product.  Iterating all NetworkX nonedges
    # here would restore the quadratic cost that Algorithm 2 avoids.
    from heapq import nsmallest

    # Stream the pruned pairs in node order. A high-degree hub can still
    # leave millions of candidates, but only k must be kept in memory.
    target_ids = [i for i, node in enumerate(nodes) if node in targets]
    directed = graph.is_directed()

    def ranked():
        for i, u in enumerate(nodes):
            if u not in sources:
                continue
            for j in target_ids:
                if i == j or (not directed and i > j) or graph.has_edge(u, nodes[j]):
                    continue
                if unavailable and edge_key((u, nodes[j])) in unavailable:
                    continue
                impact = left[i] * right[j]
                if not directed:
                    impact += left[j] * right[i]
                if key:
                    impact *= resolve(u, nodes[j])[key]
                yield -impact, i, j

    selected = nsmallest(k, ranked())
    if len(selected) < k:
        raise RuntimeError('NetGel candidate pruning produced too few nonedges')
    return [(nodes[i], nodes[j]) for _, i, j in selected]


def _apply_edge_edit(graph, removed, added):
    """Validate a complete edit before changing the simulation-owned graph."""

    edge_key = tuple if graph.is_directed() else frozenset
    for edges in (removed, added):
        if len({edge_key(edge) for edge in edges}) != len(edges):
            raise ValueError('an edit cannot repeat an edge')
    for u, v in removed:
        if not graph.has_edge(u, v):
            raise ValueError('retired edge is unavailable')
    for u, v in added:
        if u not in graph or v not in graph:
            raise ValueError('both endpoints must be operating nodes')
        if u == v or graph.has_edge(u, v):
            raise ValueError('added edges must be distinct nonedges')

    graph.remove_edges_from(removed)
    graph.add_edges_from(added)


def _apply_defense_step(graph, changes, step):
    """Replay paired changes in order, including edges introduced by earlier steps."""

    removed = changes.get('removed', [])
    u, v = changes['added'][step]
    _apply_edge_edit(graph, removed[step:step + 1], [(u, v)])
    if 'attributes' in changes:
        graph[u][v].update(changes['attributes'][step])


def spectral_candidates(graph, modes=5, per_end=10, minimum_degree=2, retirement_cap=8,
                        edge_fields=None, edge_attributes=None):
    """Propose missing links and path replacements using low Laplacian modes.

    Pair opposite extremes of each nonconstant mode on eligible vertices.
    For each new link, return retirements on one shortest path. Each complete
    swap keeps the graph connected. Estimates are first-order changes, with
    positive values indicating an increase in the indicated metric.

    :param graph: connected simple undirected graph, using its node order for ties
    :param modes: number of nonconstant modes
    :param per_end: extreme sites at each end of each mode
    :param minimum_degree: smallest eligible endpoint degree
    :param retirement_cap: maximum evenly spaced edges per path
    :return: dictionary with additions, replacements and estimates aligned with the candidate order
    """

    from graph_tiger.utils import get_laplacian

    if (graph.is_directed() or graph.is_multigraph() or not graph or not nx.is_connected(graph)
            or nx.number_of_selfloops(graph)):
        raise ValueError('spectral candidates require a connected simple graph')
    n = len(graph)
    if (not all(integer(v) and v > 0 for v in [modes, per_end, retirement_cap])
            or modes >= n or minimum_degree < 0):
        raise ValueError('invalid spectral candidate bounds')
    graph, fields = validated_graph(graph, edge_fields)
    key = fields.get('conductance')
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    matrix = get_laplacian(graph, fields)
    scale = float(matrix.diagonal().max()) if key else 1.
    matrix.data /= scale
    if n < 20 or modes + 1 == n:
        values, vectors = np.linalg.eigh(matrix.toarray())
    else:
        factor = splu((matrix + .001 * sparse.eye(n)).tocsc(), permc_spec='MMD_AT_PLUS_A')
        inverse = LinearOperator(matrix.shape, dtype=float, matvec=factor.solve)
        values, vectors = eigsh(matrix, k=modes + 1, sigma=-.001, which='LM', OPinv=inverse,
                                tol=1e-9, v0=np.random.default_rng(234).normal(size=n))
    values, vectors = values[1:modes + 1], vectors[:, 1:modes + 1]
    if not np.all(np.linalg.norm(matrix @ vectors - vectors * values, axis=0) <= 1e-6):
        raise ArithmeticError('low Laplacian modes failed residual check')
    values *= scale
    nodes = list(graph)
    index = {v: i for i, v in enumerate(nodes)}
    eligible = [i for i, v in enumerate(nodes) if graph.degree(v) >= minimum_degree]
    links = set()
    for mode in vectors.T:
        ordered = sorted(eligible, key=np.round(mode, 12).__getitem__)
        for u in ordered[:per_end]:
            for v in ordered[-per_end:]:
                if u != v and not graph.has_edge(nodes[u], nodes[v]):
                    links.add((min(u, v), max(u, v)))
    network, distance = routing_graph(graph), route_weight(graph, fields)
    additions, moves, estimates = [], [], []
    for u, v in sorted(links):
        edge = (nodes[u], nodes[v])
        additions.append(edge)
        data = resolve(*edge) if fields or edge_attributes is not None else {}
        gain = data[key] if key else 1
        route = nx.shortest_path(network, *edge, weight=distance)
        length = len(route) - 1
        for k in np.linspace(0, length - 1, min(length, retirement_cap), dtype=int):
            a, b = route[k:k + 2]
            loss = graph[a][b][key] if key else 1
            change = gain * (vectors[u] - vectors[v]) ** 2 - loss * (vectors[index[a]] - vectors[index[b]]) ** 2
            moves.append(dict(removed=[(a, b)], added=[edge]))
            if data:
                moves[-1]['attributes'] = [data.copy()]
            estimates.append(dict(algebraic_connectivity=float(change[0]),
                                  effective_resistance=float(-n * np.sum(change / values / values))))
    return dict(additions=additions, replacements=moves, estimates=estimates)


def _fiedler(matrix, start=0, require_simple=True):
    """Solve for the two lowest nonconstant modes and check separation."""

    n = matrix.shape[0]
    # Solve in units of the largest weighted degree, including the shift
    # and residual checks. Return the score in the original units.
    unit = float(matrix.diagonal().max()) or 1.
    matrix = matrix / unit
    start /= unit
    if n < 100:
        values, vectors = np.linalg.eigh(matrix.toarray())
    else:
        initial = np.random.RandomState(29).normal(size=n)
        degree = matrix.diagonal()
        # Avoid fill-in on large graphs. The second largest eigenvalue
        # of the scaled adjacency crosses one at the Fiedler value.
        if n > 4000 and matrix.nnz >= 7 * n:
            adjacency = sparse.diags(degree) - matrix
            for _ in range(10):
                if not 0 <= start < degree.min():
                    break
                scale = 1 / np.sqrt(degree - start)
                op = LinearOperator(matrix.shape, dtype=float,
                                    matvec=lambda x, scale=scale: scale * (adjacency @ (scale * x)))
                vals, vecs = eigsh(op, k=3, which='LA', tol=1e-11, v0=initial)
                q = scale * vecs[:, 1]
                value = start + (1 - vals[1]) / (vals[1] * (q @ q))
                q /= np.linalg.norm(q)
                if (abs(vals[1] - 1) < 1e-11 and vals[1] - vals[0] > 1e-9
                        and np.linalg.norm(matrix @ q - value * q) < 1e-8):
                    return float(value * unit), q
                start = value
        factor = splu((matrix + 0.001 * sparse.eye(n)).tocsc(), permc_spec='MMD_AT_PLUS_A')
        inverse = LinearOperator(matrix.shape, dtype=float, matvec=factor.solve)
        values, vectors = eigsh(matrix, k=3, sigma=-0.001, OPinv=inverse,
                                which='LM', tol=1e-12, v0=initial)
    q = vectors[:, 1]
    if not np.linalg.norm(matrix @ q - values[1] * q) <= 1e-8:
        raise ArithmeticError('unreliable Fiedler vector')
    if values[2] - values[1] <= 1e-11:
        if require_simple:
            raise ValueError('repeated Fiedler eigenvalue, use direct greedy search')
        # The score is still valid, but there is no unique next ranking.
        return float(values[1] * unit), None
    return float(values[1] * unit), q


def _swap_filter(matrix, index, value):
    """Use the inertia of a rank-two update to screen repeated failed proposals.

    The swap changes L by x y.T + y x.T for two incidence columns x,y.
    At a shift just above lambda_2, L - shift I has at least two negative
    modes. The bordered matrix inertia formula requires the 2 by 2 Schur
    test below to be negative definite for an improvement above that shift.
    Treat near-singular tests as inconclusive and verify survivors directly.
    """

    from functools import lru_cache

    shift = value + 8e-11
    shifted = matrix - shift * sparse.eye(matrix.shape[0])
    factor = splu(shifted.tocsc(), permc_spec='MMD_AT_PLUS_A')

    @lru_cache(maxsize=256)
    def column(u, v):
        b = np.zeros(matrix.shape[0])
        b[u], b[v] = 1, -1
        return factor.solve(b)

    def possible(move):
        (i, j), (p, r) = move['removed']
        if frozenset((i, r)) in map(frozenset, move['added']):
            p, r = r, p
        i, j, p, r = map(index.get, (i, j, p, r))
        u = column(i, r)
        a = u[i] - u[r]
        if a > 1e-4:
            return False
        v = column(j, p)
        b = v[j] - v[p]
        cross = 1 + (u[j] - u[p] + v[i] - v[r]) / 2
        return b <= 1e-4 and (a - 1e-4) * (b - 1e-4) >= cross ** 2

    return possible


def _trial_swap(matrix, index, move, q, value):
    """Reject only when a centered vector witnesses insufficient gain."""

    # For a trial to improve, L' - value I must be positive on
    # span(q, (L' - L)q). Check its two-dimensional determinant first.
    (i, j), (p, r) = move['removed']
    if frozenset((i, r)) in map(frozenset, move['added']):
        p, r = r, p
    i, j, p, r = map(index.get, (i, j, p, r))
    a, b = q[i] - q[r], q[j] - q[p]
    degree = np.diff(matrix.indptr) - 1
    h = b * b * (degree[i] + degree[r] - 2 * matrix[i, r] - 2 * value)
    h += a * a * (degree[j] + degree[p] - 2 * matrix[j, p] - 2 * value) + 4 * a * b
    if 2 * a * b * h < 4 * (a * a + b * b) ** 2 * (1 - 1e-8):
        return None
    rows, cols, data = [], [], []
    for key, sign in [('removed', 1.), ('added', -1.)]:
        for u, v in move[key]:
            rows.extend([index[u], index[v]])
            cols.extend([index[v], index[u]])
            data.extend([sign, sign])
    trial = matrix + sparse.csr_matrix((data, (rows, cols)), shape=matrix.shape)
    # A few diagonally preconditioned conjugate gradient steps find
    # witnesses cheaply. Always test the Rayleigh quotient directly.
    degree = matrix.diagonal()
    x = q - q.mean()
    residual = value * x - trial @ x
    last = None
    for _ in range(16):
        z = residual / degree
        z -= z.mean()
        inner = residual @ z
        if inner < 1e-24:
            break
        p = z if last is None else z + (inner / last) * p
        product = trial @ p - value * p
        curvature = p @ product
        if curvature <= 0:
            x = p
            break
        x += (inner / curvature) * p
        residual -= (inner / curvature) * product
        if x @ residual >= 0:
            break
        last = inner
    x -= x.mean()
    if x @ (trial @ x) <= value * (x @ x):
        return None
    if sparse.csgraph.connected_components(trial, directed=False, return_labels=False) > 1:
        return None
    return trial


def _first_links(q, neighbors):
    """Merge sorted rows of squared differences using linear working space."""

    # A swap joining two leaves disconnects them. Sibling leaves are
    # interchangeable under a relabeling, so retain their first index.
    seen, sites = set(), []
    for u, links in enumerate(neighbors):
        if len(links) == 1:
            parent = next(iter(links))
            if parent in seen:
                continue
            seen.add(parent)
        sites.append(u)
    order = sorted(sites, key=q.__getitem__)
    queue = []

    def push(i, j):
        if i < j:
            heappush(queue, (-float((q[order[i]] - q[order[j]]) ** 2), i, j))

    for i in range(len(order) - 1):
        push(i, len(order) - 1)
    while queue:
        score, i, j = heappop(queue)
        push(i, j - 1)
        u, v = order[i], order[j]
        if v not in neighbors[u] and not (len(neighbors[u]) == len(neighbors[v]) == 1):
            yield -score, u, v


def _verified_swaps(graph, q):
    """Yield coupled proposals by first-link group, Chan and Akoglu (2016), Algorithm 1."""

    nodes = list(graph)
    index = {node: i for i, node in enumerate(nodes)}
    neighbors = [set(index[v] for v in graph[u]) for u in nodes]

    def gain(u, v):
        return (q[u] - q[v]) ** 2

    def pair(i, j):
        return (min(i, j), max(i, j))

    tol = 1e-12
    stream = _first_links(q, neighbors)
    candidate = next(stream, None)
    while candidate:
        high = candidate[0]
        proposals = {}
        while candidate and high - candidate[0] < tol:
            score, u, v = candidate
            candidate = next(stream, None)
            losses = [(gain(a, b), a, b, p) for a, p in [(u, v), (v, u)] for b in neighbors[a]]
            minimum = min(losses)[0]
            for loss, a, b, p in losses:
                if loss > minimum + tol:
                    continue
                choices = [(gain(b, r) - gain(p, r), r) for r in neighbors[p]
                           if r != b and r not in neighbors[b]]
                if not choices:
                    continue
                best = max(choices)[0]
                for change, r in choices:
                    estimate = score - loss + change
                    if change >= best - tol and estimate > tol:
                        retired = sorted([pair(a, b), pair(p, r)])
                        added = sorted([pair(a, p), pair(b, r)])
                        proposals[tuple(retired + added)] = float(estimate)
        for edges in sorted(proposals):
            links = [(nodes[i], nodes[j]) for i, j in edges]
            yield {'removed': links[:2], 'added': links[2:]}, proposals[edges]
