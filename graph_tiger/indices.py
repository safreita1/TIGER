"""Small-graph references and explicitly bounded spectral approximations."""

from itertools import combinations
import math
from numbers import Real

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh, splu
from scipy.special import logsumexp

from graph_tiger._validation import check_seed, integer, native_number
from graph_tiger._edge_fields import attribute_source, edge_changes, require_graph, validated_graph
from graph_tiger.utils import _natural_connectivity, get_adjacency_spectrum, get_laplacian, get_laplacian_spectrum


def cut_indices(graph, limit=16, edge_fields=None):
    """Enumerate vertex removals and edge boundaries in O(2^n (n+m)) time.

    Only separating cuts enter toughness, scattering and tenacity. With
    no separating cut their values are infinity, negative infinity and
    n-1 respectively. Increase limit explicitly for larger references.

    :param limit: maximum number of vertices for exponential enumeration
    :return: dictionary with edge_expansion, toughness, scattering_number, vertex_integrity and
        vertex_tenacity
    """

    require_graph(graph)
    n = len(graph)
    if graph.is_multigraph() or graph.is_directed() or not integer(limit) or not 1 <= n <= limit:
        raise ValueError('cut indices require a nonempty simple undirected graph within the size limit')
    graph, fields = validated_graph(graph, edge_fields)
    strength = fields.get('strength')
    expansion = tough = tenacity = math.inf
    integrity, scattering = n, -math.inf
    for k in range(n + 1):
        for removed in combinations(graph, k):
            if 0 < k <= n // 2:
                expansion = min(expansion, nx.cut_size(graph, removed, weight=strength) / k)
            remaining = graph.subgraph(set(graph).difference(removed))
            sizes = [len(c) for c in nx.connected_components(remaining)]
            cost = k + max(sizes, default=0)
            integrity = min(integrity, cost)
            if len(sizes) > 1:
                tough = min(tough, k / len(sizes))
                scattering = max(scattering, len(sizes) - k)
                tenacity = min(tenacity, cost / len(sizes))
    return dict(edge_expansion=expansion, toughness=tough, scattering_number=scattering,
                vertex_integrity=integrity, vertex_tenacity=tenacity if math.isfinite(tenacity) else n - 1)


def natural_bounds(graph, k, edge_fields=None):
    """Bound log(mean(exp(eigenvalues))) by bounding every omitted exponential.

    :param k: number of leading adjacency eigenvalues to retain
    :return: pair of lower and upper natural connectivity bounds, equal for the full spectrum
    """

    require_graph(graph)
    if graph.is_directed() or not integer(k) or not 1 <= k <= len(graph):
        raise ValueError('choose one to n modes of an undirected graph')
    values = np.sort(get_adjacency_spectrum(graph, k=k, edge_fields=edge_fields, which='LA', eigvals_only=True))[-k:]
    if k == len(graph):
        exact = float(_natural_connectivity(values, k, not nx.number_of_selfloops(graph)))
        return exact, exact
    total = logsumexp(values)
    upper = np.logaddexp(total, math.log(len(graph) - k) + values[0])
    return float(total - math.log(len(graph))), float(upper - math.log(len(graph)))


def _check_resistance_graph(graph):
    require_graph(graph)
    if (graph.is_directed() or graph.is_multigraph() or len(graph) < 2 or not nx.is_connected(graph)
            or nx.number_of_selfloops(graph)):
        raise ValueError('resistance calculations require a connected simple graph with at least two nodes')


def _weak_cut(graph, weight):
    """Check whether connectivity depends on links near the Laplacian roundoff scale."""
    if not weight or len(graph) < 2:
        return False
    weights = [float(data[weight]) for _, _, data in graph.edges(data=True)]
    limit = math.sqrt(np.finfo(float).eps) * max(weights)
    if min(weights) > limit:
        return False
    strong = nx.Graph()
    strong.add_nodes_from(graph)
    strong.add_edges_from((u, v) for u, v, data in graph.edges(data=True) if data[weight] > limit)
    return not nx.is_connected(strong)


def _electrical_factors(graph, weight, ground=None):
    """Eliminate one node at a time using positive conductances (star-mesh reduction).

    The pivots multiply to the grounded determinant. For a balanced current b
    the dissipated power is the squared norm of factors @ b. Updating links
    directly avoids losing a weak bridge in a subtraction of nearly equal degrees.
    """
    nodes = list(graph)
    if ground is not None:
        nodes.remove(ground)
        nodes.append(ground)
    n = len(nodes)
    links = nx.to_numpy_array(graph, nodelist=nodes, weight=weight)
    factors = np.eye(n)
    pivots = np.empty(n - 1)
    for i in range(n - 1):
        row = links[i, i + 1:]
        degree = row.sum()
        if not 0 < degree < math.inf:
            raise ArithmeticError('unreliable conductance scale in electrical reduction')
        pivots[i] = degree
        share = row / degree
        links[i + 1:, i + 1:] += np.outer(share, row)
        factors[i + 1:] += np.outer(share, factors[i])
        factors[i] /= math.sqrt(degree)
    return pivots, factors[:-1]


def _pair_voltage(graph, weight, source, target):
    """Ground the target so a small voltage is never obtained by subtracting two huge potentials."""
    if graph.size() == len(graph) - 1:
        # Branches off the unique current path have constant voltage.
        path = set(nx.shortest_path(graph, target, source))
        voltage = {target: 0.}
        for u, v in nx.bfs_edges(graph, target):
            voltage[v] = voltage[u] + (1 / graph[u][v][weight] if v in path else 0.)
        return voltage[source], np.array(list(voltage.values()))
    _, factors = _electrical_factors(graph, weight, target)
    column = [v for v in graph if v != target].index(source)
    voltage = factors.T @ factors[:, column]
    return voltage[column], voltage


def _link_gain(graph, weight, source, target, gain):
    """Evaluate one resistance reduction without subtracting two large network scores."""
    value, voltage = _pair_voltage(graph, weight, source, target)
    voltage /= value
    change = len(graph) * np.sum((voltage - voltage.mean()) ** 2) * value / (1 + (1 / value) / gain)
    return value, change, np.logaddexp(0., math.log(gain) + math.log(value))


def _stable_electrical(graph, weight, name, normalized=False, log=False, unit=1.):
    """Compute a full score when tiny Laplacian eigenvalues cannot be inverted safely."""
    n = len(graph)
    if graph.size() == n - 1 and name != 'algebraic_connectivity':
        if name == 'number_spanning_trees':
            return _tree_product((data[weight] for _, _, data in graph.edges(data=True)), 1, log, unit)
        # Removing a tree edge separates s(n-s) pairs. No dense factors are needed.
        sizes = dict.fromkeys(graph, 1)
        terms = []
        divisor = n * (n - 1) / 2 if normalized else 1
        for u, v in reversed(list(nx.dfs_edges(graph))):
            sizes[u] += sizes[v]
            terms.append((sizes[v] * (n - sizes[v]) / divisor) / graph[u][v][weight])
        return sum(terms)
    pivots, factors = _electrical_factors(graph, weight)
    if name == 'number_spanning_trees':
        return _tree_product(pivots, 1, log, unit)
    if name == 'algebraic_connectivity' and normalized:
        # Project away the degree-weighted constant mode of the normalized Laplacian.
        degrees = np.array([degree for _, degree in graph.degree(weight=weight)])
        factors -= np.average(factors, axis=1, weights=degrees)[:, None]
        factors *= np.sqrt(degrees)
    else:
        factors -= factors.mean(axis=1, keepdims=True)
    if name == 'algebraic_connectivity':
        return (1 / np.linalg.norm(factors, 2)) ** 2
    if normalized:
        factors *= math.sqrt(2 / (n - 1))
    return np.sum(factors ** 2) * (1 if normalized else n)


def _tree_product(values, divisor, log, unit):
    """Keep the exponent separate until after division, including for partial products."""
    if log:
        return math.fsum(math.log(x) - math.log(unit) for x in values) - math.log(divisor)
    product, exponent = 1., 0
    for x in values:
        mantissa, power = math.frexp(x)
        product, shift = math.frexp(product * mantissa)
        exponent += power + shift
    try:
        return math.ldexp(product / divisor, exponent)
    except OverflowError:
        return math.inf


def _check_modes(values):
    """A connected Laplacian has one zero mode and a resolvable positive second mode."""
    if len(values) > 1:
        tolerance = 64 * np.finfo(float).eps * abs(values[-1])
        if not np.isfinite(values).all() or values[1] <= max(tolerance, 8 * abs(values[0])):
            raise ArithmeticError('unresolved positive Laplacian mode')


def _rank_window(count, size):
    # A sparse Lanczos solve can miss multiplicity right at its boundary.
    # Inspect a small block beyond the cutoff before deciding which modes to keep.
    return min(size, count + 4)


def _complete_rank(values, count, n, scale):
    """Leave an entire tied eigenspace out when the requested prefix splits it."""
    tolerance = 64 * np.finfo(float).eps * n * scale
    while 0 < count < len(values) and abs(values[count] - values[count - 1]) <= tolerance:
        count -= 1
    return count


def resistance_bounds(graph, k, rtol=None, edge_fields=None):
    """Bound effective resistance on a connected simple graph.

    The first k Laplacian eigenvalues include zero. For the missing
    positive modes, Cauchy-Schwarz bounds the reciprocal sum below
    using their sum, and the largest retained mode bounds it above.
    The bounds assume accurate ordered eigenvalues.

    :param k: initial number of modes, between two and the node count
    :param rtol: optionally double k until the interval width is at most
        this fraction of its lower end. This can require a full dense solve.
    :return: lower and upper bounds on the sum of resistances over all unordered node pairs
    """

    graph, fields = validated_graph(graph, edge_fields)
    conductance = fields.get('conductance')
    _check_resistance_graph(graph)
    n = len(graph)
    if not integer(k) or not 2 <= k <= n:
        raise ValueError('choose two to n Laplacian modes')
    k = int(k)
    rtol = native_number(rtol)
    if rtol is not None and (not isinstance(rtol, Real) or not math.isfinite(rtol) or rtol < 0):
        raise ValueError('rtol must be finite and nonnegative')
    if _weak_cut(graph, conductance):
        value = _stable_electrical(graph, conductance, 'effective_resistance')
        return value, value
    while True:
        values = get_laplacian_spectrum(graph, k=k, tol=0, edge_fields=edge_fields)
        _check_modes(values)
        values = values[1:k]
        known = float(n * np.sum(1 / values))
        missing = n - k
        if not missing:
            return known, known
        tail = 2 * graph.size(weight=conductance) - values.sum()
        lower = known + n * missing ** 2 / tail
        upper = max(lower, known + n * missing / values[-1])
        if rtol is None or upper - lower <= rtol * lower:
            return float(lower), float(upper)
        k = min(n, 2 * k)


def _grounded_solver(lap):
    """Apply the Laplacian pseudoinverse to one or more columns."""
    factor = splu(lap[:-1, :-1].tocsc(), permc_spec='MMD_AT_PLUS_A')

    def solve(rhs):
        rhs = rhs - rhs.mean(axis=0)
        values = np.zeros_like(rhs, dtype=float)
        values[:-1] = factor.solve(rhs[:-1])
        values -= values.mean(axis=0)
        tolerance = 1e-8 * np.maximum(1, np.linalg.norm(rhs, axis=0))
        if not np.all(np.linalg.norm(lap @ values - rhs, axis=0) <= tolerance):
            raise ArithmeticError('unreliable grounded solve')
        return values

    return solve


def _low_modes(lap, modes, seed):
    n = lap.shape[0]
    if modes == n - 1 or n <= 64:
        values, vectors = np.linalg.eigh(lap.toarray())
    else:
        values, vectors = eigsh(lap, k=modes + 1, sigma=-.001 * lap.diagonal().max(), which='LM',
                                v0=np.random.default_rng(seed).normal(size=n))
    _check_modes(values)
    return values[1:modes + 1], vectors[:, 1:modes + 1]


def resistance_estimates(graph, edges, probes=30, seed=None, modes=0, edge_fields=None, edge_attributes=None):
    """Estimate effective resistance and single-addition gains using shared random signs.

    The grounded solves implement the Hutchinson trace estimator. Edge-space
    probes estimate pair resistance. Vertex-space probes estimate squared
    inverse norms for the signed rank-one addition formula. The ratio of
    estimates is a screening score. Verify the selected edges directly.

    :param graph: connected simple undirected graph
    :param edges: candidate endpoint pairs, in desired score order
    :param probes: number of paired probes
    :param seed: local NumPy random stream seed
    :param modes: compute this many lowest nonconstant modes explicitly
        and probe only the orthogonal residual for the total
    :return: dictionary with scalar total and arrays resistance, decrease and log_tree_gain in input
        edge order
    """

    graph, fields = validated_graph(graph, edge_fields)
    conductance = fields.get('conductance')
    _check_resistance_graph(graph)
    seed = check_seed(seed)
    if not integer(probes) or probes < 1:
        raise ValueError('probes must be a positive integer')
    n = len(graph)
    if not integer(modes) or not 0 <= modes < n:
        raise ValueError('modes must be between zero and n-1')
    probes, modes = int(probes), int(modes)
    index = {u: i for i, u in enumerate(graph)}
    edges = list(edges)
    u = np.array([index[a] for a, b in edges], dtype=int)
    v = np.array([index[b] for a, b in edges], dtype=int)
    if _weak_cut(graph, conductance):
        resolve = attribute_source(edge_attributes, edge_fields)
        total = _stable_electrical(graph, conductance, 'effective_resistance')
        resistance, decrease, log_gain = np.zeros((3, len(edges)))
        for i, (a, b) in enumerate(edges):
            if a == b:
                continue
            gain = resolve(a, b)[conductance]
            resistance[i], decrease[i], log_gain[i] = _link_gain(graph, conductance, a, b, gain)
        return dict(total=total, resistance=resistance, decrease=decrease, log_tree_gain=log_gain)
    rows = [index[a] for e in graph.edges for a in e]
    incidence = csr_matrix((np.tile([1., -1.], graph.size()), (rows, np.arange(len(rows)) // 2)),
                           shape=(n, graph.size()))
    # Work in common conductance units before squaring inverse responses.
    unit = gain = 1.
    if conductance:
        weights = np.array([graph[a][b][conductance] for a, b in graph.edges], dtype=float)
        unit = weights.max()
        incidence = incidence.multiply(np.sqrt(weights / unit)).tocsr()
        resolve = attribute_source(edge_attributes, edge_fields)
        gain = np.array([resolve(a, b)[conductance] for a, b in edges], dtype=float) / unit
    lap = (incidence @ incidence.T).tocsc()
    solve = _grounded_solver(lap)
    rng = np.random.default_rng(seed)

    # Deflate only the trace estimator. The pair and edit estimates still
    # need the full solution, including the slow modes.
    known = 0.
    if modes:
        values, low = _low_modes(lap, _rank_window(modes, n - 1), seed)
        modes = _complete_rank(values, modes, n, 2 * lap.diagonal().max())
        values, low = values[:modes], low[:, :modes]
        known = n * np.sum(1 / values)
    total = 0.
    squared, resistance = np.zeros((2, len(edges)))
    for _ in range(probes):
        z = rng.choice([-1., 1.], n)
        z -= z.mean()
        x = solve(z)
        y = solve(incidence @ rng.choice([-1., 1.], graph.size()))
        residual = z - low @ (low.T @ z) if modes else z
        total += known + n * (residual @ x)
        squared += (x[u] - x[v]) ** 2
        resistance += (y[u] - y[v]) ** 2
    resistance /= probes
    return dict(total=total / probes / unit, resistance=resistance / unit,
                decrease=n * squared / probes * gain / (1 + gain * resistance) / unit,
                log_tree_gain=np.log1p(gain * resistance))


def _electrical(graph, name, weight, source=None, target=None, normalized=False, weight_unit=None, root=None):
    if weight_unit is not None:
        if (name != 'number_spanning_trees' or not normalized or not weight or isinstance(weight_unit, bool)
                or not isinstance(weight_unit, Real) or not math.isfinite(weight_unit) or weight_unit <= 0):
            raise ValueError('weight_unit requires positive units and normalized weighted tree counts with log=True')
    if not isinstance(normalized, (bool, np.bool_)) or (normalized and name != 'number_spanning_trees'):
        raise ValueError('only tree counts with log=True accept normalized=True here')
    if not graph:
        return None
    if name == 'effective_resistance':
        if source not in graph or target not in graph or not nx.has_path(graph, source, target):
            return math.inf
        if source == target:
            return 0.
        graph = graph.subgraph(nx.node_connected_component(graph, source))
    elif graph.is_directed():
        if root not in graph or len(nx.descendants(graph, root)) != len(graph) - 1:
            return -math.inf
    elif not nx.is_connected(graph):
        return -math.inf
    if len(graph) == 1:
        return 0.
    if name == 'number_spanning_trees' and graph.number_of_edges() == len(graph) - 1:
        # A connected tree has exactly one spanning tree, regardless of its shape.
        if not weight:
            return 0.
        unit = float(weight_unit) if weight_unit is not None else 1.

        def log_ratio(value):
            ratio = value / unit
            return math.log(ratio) if 0 < ratio < math.inf else math.log(value) - math.log(unit)

        value = math.fsum(log_ratio(data[weight]) for _, _, data in graph.edges(data=True))
        return value / len(graph) if normalized else value
    if not graph.is_directed() and _weak_cut(graph, weight):
        if name == 'effective_resistance':
            return float(_pair_voltage(graph, weight, source, target)[0])
        value = _stable_electrical(graph, weight, name, log=True, unit=weight_unit or 1.)
        return value / len(graph) if normalized else value
    fields = {'conductance': weight} if weight else None
    if graph.is_directed():
        # Directed matrix-tree theorem. Delete the root from the in-degree Laplacian.
        from scipy.sparse.csgraph import laplacian
        from graph_tiger.utils import _sparse_matrix

        keep = np.array([v != root for v in graph])
        # Older SciPy Laplacians expect a sparse matrix even when NetworkX returns an array.
        matrix = laplacian(csr_matrix(_sparse_matrix(graph, weight))).tocsr()[keep][:, keep].tocsc()
    else:
        matrix = get_laplacian(graph, fields)[:-1, :-1].tocsc()
    factor = splu(matrix, permc_spec='MMD_AT_PLUS_A')
    if name == 'number_spanning_trees':
        value = float(np.log(np.abs(factor.U.diagonal())).sum())
        if weight_unit is not None:
            value -= (len(graph) - 1) * math.log(weight_unit)
        return value / len(graph) if normalized else value
    order = {v: i for i, v in enumerate(graph)}
    b = np.zeros(len(graph))
    b[order[source]], b[order[target]] = 1, -1
    return float(b[:-1] @ factor.solve(b[:-1]))


def _low_rank_scores(graph, pool, objective, baseline, edge_fields=None, normalized=False, log=False):
    """Score signed edits by grounded Woodbury solves and the determinant lemma.

    If H is the inverse grounded Laplacian, the Kirchhoff index is
    n trace(H) - sum(H). Solve for the edit columns only. A singular update
    or an unreliable solve requests a direct check of the entire pool.
    """

    n = len(graph)
    if n < 2 or not nx.is_connected(graph):
        return None
    key = (edge_fields or {}).get('conductance')
    if _weak_cut(graph, key):
        return None
    matrix = get_laplacian(graph, edge_fields)[:-1, :-1].tocsc()
    # Scale the graph and edits together so the singularity check is independent of units.
    unit = matrix.diagonal().max() if key else 1.
    matrix.data /= unit
    factor = splu(matrix, permc_spec='MMD_AT_PLUS_A')
    order = {node: i for i, node in enumerate(graph)}
    results = []
    for move in pool:
        changes = list(edge_changes(graph, move, key))
        signs = np.array([value for _, _, value in changes], dtype=float) / unit
        columns = np.zeros((n, len(signs)))
        for i, (u, v, _) in enumerate(changes):
            columns[order[u], i] = 1
            columns[order[v], i] = -1
        columns = columns[:-1]
        solved = factor.solve(columns)
        middle = np.diag(1 / signs) + columns.T @ solved
        if (not np.linalg.norm(matrix @ solved - columns) <= 1e-9
                or np.linalg.svd(middle, compute_uv=False)[-1] < 1e-9):
            return None
        if objective in ['effective_resistance', 'resistance_decrease']:
            sums = solved.sum(axis=0)
            change = n * (solved.T @ solved) - np.outer(sums, sums)
            gain = np.trace(np.linalg.solve(middle, change)) / unit
            if normalized:
                gain /= n * (n - 1) / 2
            value = gain if objective == 'resistance_decrease' else baseline - gain
        else:
            ratio = np.prod(signs) * np.linalg.det(middle)
            if ratio <= 0:
                return None
            if log:
                value = baseline + math.log(ratio) / (n if normalized else 1)
            else:
                value = baseline * ratio
        if not np.isfinite(value) or (not log and objective != 'resistance_decrease' and value <= 0):
            return None
        results.append((move, value))
    return results


def _resistance_decrease(reference, graph, edge_fields=None):
    """Return the exact reduction in the Kirchhoff index on a fixed set of sites."""

    if (not graph or set(graph) != set(reference) or not nx.is_connected(graph)
            or not nx.is_connected(reference)):
        return None
    key = (edge_fields or {}).get('conductance')

    def changed(a, b):
        return [(u, v) for u, v in a.edges if not b.has_edge(u, v)
                or (key and a[u][v][key] != b[u][v][key])]

    edit = dict(removed=changed(reference, graph), added=changed(graph, reference))
    edit['attributes'] = [graph[u][v] for u, v in edit['added']]
    count = len(edit['removed']) + len(edit['added'])
    if not count:
        return 0.
    # The signed solve stores a dense column per edit and a square update matrix.
    if count > 128:
        raise ValueError('resistance_decrease supports up to 128 changed links')
    if count == 1:
        base, updated, sign = (reference, graph, 1) if edit['added'] else (graph, reference, -1)
        if _weak_cut(base, key):
            u, v = (edit['added'] or edit['removed'])[0]
            return sign * _link_gain(base, key, u, v, updated[u][v][key])[1]
    result = _low_rank_scores(reference, [edit], 'resistance_decrease', 0., edge_fields)
    if result is None:
        raise ArithmeticError('unreliable signed resistance change')
    return float(result[0][1])
