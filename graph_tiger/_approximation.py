"""Spectral tails and matrix-free trace estimators for undirected graphs."""

import math
from numbers import Real

import networkx as nx
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import logsumexp

from graph_tiger._validation import check_seed, native_number
from graph_tiger.indices import (_check_modes, _complete_rank, _electrical, _grounded_solver, _low_modes,
                                 _rank_window, _stable_electrical, _tree_product, _weak_cut)
from graph_tiger.utils import (_natural_connectivity, _sparse_matrix, get_adjacency_spectrum,
                               get_laplacian, get_laplacian_spectrum)


_SPECTRAL = ('spectral',)
_TRACE = _SPECTRAL + ('hutchinson', 'deflation', 'hutch++')


def _support(methods, bound=False, lanczos=False):
    defaults = dict(approximation=None, diagnostics=False)
    if methods == _TRACE:
        defaults.update(probes=None)
        if bound:
            defaults.update(rtol=None, confidence=None)
        if lanczos:
            defaults.update(lanczos_steps=None)
    return dict(methods=methods, defaults=defaults, default_k=math.inf, relative_error_bound=bound,
                sampling_error=methods == _TRACE)


APPROXIMATIONS = {
    'natural_connectivity': _support(_TRACE, bound=True, lanczos=True),
    'effective_resistance': _support(_TRACE, bound=True),
    'number_spanning_trees': _support(_TRACE, lanczos=True),
    'spectral_scaling': _support(_SPECTRAL),
    'generalized_robustness_index': dict(_support(_SPECTRAL), legacy_k=30),
}
TRACE_OPTIONS = set().union(*(entry['defaults'] for entry in APPROXIMATIONS.values()))


def clean_options(name, options):
    """Treat explicit optional defaults like omitted keywords before inferring a method."""
    if name not in APPROXIMATIONS:
        return options
    defaults = APPROXIMATIONS[name]['defaults']
    if name == 'number_spanning_trees':
        defaults = dict(defaults, root=None, direction=None)
    return {key: value for key, value in options.items()
            if key not in defaults or native_number(value) is not defaults[key]}


def estimated(name, options, graph=None):
    """Check the requested approximation, or actual sample coverage on an observed graph."""
    if name in APPROXIMATIONS and {'probes', 'approximation', 'rtol'}.intersection(options):
        return True
    if (name in APPROXIMATIONS or name in ('average_vertex_betweenness', 'average_edge_betweenness')
            or options.get('kind') == 'betweenness'):
        k = options.get('k', math.inf)
        return k != math.inf if graph is None else k < len(graph)
    if name == 'alternative_betweenness' and options.get('q') is not None:
        return graph is None or options['q'] < len(graph) * (len(graph) - 1) // (1 if graph.is_directed() else 2)
    return False


def _method(k, options):
    if 'approximation' in options:
        return options['approximation']
    if 'probes' in options:
        return 'deflation' if k != math.inf else 'hutchinson'
    return 'spectral' if k != math.inf or 'rtol' in options else 'exact'


def validate_approximation(name, options, directed, backend):
    """Reject ambiguous settings before an experiment changes the graph."""
    k = options.get('k', math.inf)
    selected = _method(k, options)
    trees = name == 'number_spanning_trees'
    if directed or 'source' in options or 'target' in options:
        raise ValueError('trace approximation requires an undirected graph score')
    methods = APPROXIMATIONS[name]['methods']
    if 'approximation' in options and (not isinstance(selected, str) or selected not in methods):
        raise ValueError(f'choose one of {", ".join(methods)}')
    for key in ('rtol', 'confidence'):
        if key in options:
            value = options[key]
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < 1:
                raise ValueError(f'{key} must be between zero and one')
    if selected in ('spectral', 'exact'):
        if 'confidence' in options:
            raise ValueError('confidence requires random probes')
        if 'probes' in options or 'lanczos_steps' in options:
            raise ValueError('spectral truncation does not use probes or Lanczos steps')
        if selected == 'spectral' and k == math.inf and 'rtol' not in options:
            raise ValueError('spectral truncation requires k or rtol')
        return
    if backend == 'gpu':
        raise ValueError('random probes require the CPU')
    if trees and not options.get('log'):
        raise ValueError('probe estimates of spanning trees require log=True')
    if selected == 'deflation':
        if k == math.inf or (k == 1 and name != 'natural_connectivity'):
            raise ValueError('deflation requires k including at least one nonconstant Laplacian mode')
    elif k != math.inf:
        raise ValueError('use deflation to combine k and probes')
    if 'probes' in options and 'rtol' in options:
        raise ValueError('choose a probe budget or rtol')
    if selected == 'hutch++' and options.get('probes', 30) < 3:
        raise ValueError('Hutch++ needs at least three probes')


def _lanczos(matrix, vector, function, result, shift=0.):
    """Apply a matrix function in a small Krylov space (Ubaru, Chen and Saad, 2017)."""
    steps = result['lanczos_steps']
    if function is np.log:
        # The constant eigenvector does not enter the matrix-tree product.
        vector = vector - vector.mean()
    length = np.linalg.norm(vector)
    if length <= 32 * np.finfo(float).eps * math.sqrt(len(vector)):
        # A fully deflated probe can leave only roundoff in the constant direction.
        return np.zeros_like(vector)
    basis = np.empty((len(vector), steps))
    diagonal, off = [], []
    q = vector / length
    for j in range(steps):
        basis[:, j] = q
        v = matrix @ q
        diagonal.append(q @ v)
        # Reorthogonalize, including against the zero mode.
        block = basis[:, :j + 1]
        for _ in range(2):
            if function is np.log:
                v -= v.mean()
            v -= block @ (block.T @ v)
        beta = np.linalg.norm(v)
        if beta <= 1e-14 or j + 1 == steps:
            break
        off.append(beta)
        q = v / beta
    result['max_steps_used'] = max(result['max_steps_used'], len(diagonal))
    if len(diagonal) == steps and beta > 1e-14:
        result['step_limit_reached'] = True
    values, vectors = eigh_tridiagonal(diagonal, off)
    if function is np.log and np.any(values <= 0):
        raise ArithmeticError('nonpositive Lanczos value in log tree estimate')
    return length * (block @ (vectors @ (function(values - shift) * vectors[0])))


def _trace(apply, n, rng, probes, sketch=0, basis=None, known=0., padding=0):
    """Capture one subspace, then sample its orthogonal complement with independent signs."""
    if sketch:
        sample = apply(rng.choice([-1., 1.], (n, sketch)))
        basis = np.linalg.qr(sample, mode='reduced')[0]
        known = np.sum(basis * apply(basis))

    # Bound temporary storage even for a large accuracy-driven budget.
    batch = max(1, min(64, 200000 // (n + padding)))
    mean = squares = 0.
    for start in range(0, probes, batch):
        count = min(batch, probes - start)
        # Only older saved resistance plans interleaved vertex and edge signs.
        z = rng.choice([-1., 1.], (count, n + padding))[:, :n].T
        if basis is not None:
            z = z - basis @ (basis.T @ z)
        values = np.sum(z * apply(z), axis=0)
        delta = values.mean() - mean
        mean += delta * count / (start + count)
        squares += np.sum((values - values.mean()) ** 2) + delta ** 2 * start * count / (start + count)
    return known + mean, math.sqrt(squares / (probes - 1)) if probes > 1 else None


def _spectrum(graph, name, k, options, vectors=False):
    """Return a prefix in contribution order, including the Laplacian zero mode."""
    args = dict(k=k, edge_fields=options['edge_fields'], eigvals_only=not vectors,
                backend=options['backend'], min_gpu_nodes=options.get('min_gpu_nodes'), operation=name)
    adjacency = name == 'natural_connectivity'
    if adjacency:
        result = get_adjacency_spectrum(graph, which='LA', **args)
    else:
        result = get_laplacian_spectrum(graph, tol=1e-12, **dict(args, k=max(k, 8)))
    values, basis = result if vectors else (result, None)
    if not adjacency:
        _check_modes(values)
    order = np.argsort(values)
    indices = order[::-1][:k] if adjacency else order[:k]
    return values[indices], basis[:, indices] if vectors else None


def _spectral(graph, name, k, options, result):
    """Bound the omitted sum with its first omitted term, doubling the prefix if needed."""
    n = len(graph)
    tol = options.get('rtol')
    if k == math.inf:
        k = (1 if name == 'natural_connectivity' else 2) if tol else n
    k = min(n, int(k))
    while True:
        bound_needed = tol is not None or options.get('diagnostics')
        values, _ = _spectrum(graph, name, min(n, k + 1) if bound_needed else k, options)
        remaining = n - k if bound_needed else 0
        bound = 0.
        if name == 'natural_connectivity':
            value = _natural_connectivity(values[:k], n, not nx.number_of_selfloops(graph))
            if remaining:
                tail = math.log(remaining) + values[k]
                bound = math.exp(tail - np.logaddexp(tail, logsumexp(values[:k])))
            result['error_target'] = 'exponential_sum'
        elif name == 'effective_resistance':
            # Form ratios first. The sum can overflow even when its mean is representable.
            scale = values[1] if len(values) > 1 else 1.
            known = np.sum(scale / values[1:k])
            value = known * _resistance_factor(n, options) / scale
            if remaining:
                tail = remaining * (scale / values[k])
                bound = tail / (known + tail)
        else:
            value = _tree_product(values[1:k], n, options.get('log'), options.get('weight_unit', 1.))
            bound = None if remaining else 0.
        if tol is None or bound <= tol:
            result.update(k=k, relative_error_bound=bound)
            return value
        k = min(n, 2 * k)


def _budget(selected, options, n):
    """Roosta-Khorasani & Ascher's sufficient sample size for a PSD trace."""
    total = int(options.get('probes', 30))
    sketch = min(n, total // 3) if selected == 'hutch++' else 0
    samples = total - 2 * sketch
    if 'rtol' in options:
        confidence = float(options.get('confidence', .95))
        tolerance = float(options['rtol'])
        if tolerance < math.sqrt(6 * math.log(2 / (1 - confidence)) / np.iinfo(np.intp).max):
            raise ValueError('rtol requires more probes than can be indexed')
        samples = math.ceil(6 * math.log(2 / (1 - confidence)) / tolerance ** 2)
        if selected == 'hutch++':
            sketch = min(n, math.ceil(math.sqrt(samples)))
    return samples, sketch


def _resistance_factor(n, options):
    return 2 / (n - 1) if options.get('normalized') else n


def _deflate(graph, name, rank, options, seed, lap, result):
    # A prefix that splits a repeated eigenvalue depends on the solver's
    # arbitrary choice of basis. Leave that entire eigenspace to the probes.
    adjacency = lap is None
    count = rank if adjacency else rank - 1
    if adjacency:
        values, basis = _spectrum(graph, name, _rank_window(count, len(graph)), options, vectors=True)
        scale = abs(values[0])
    else:
        values, basis = _low_modes(lap, _rank_window(count, len(graph) - 1), seed)
        scale = 2.  # Laplacian scaled by maximum degree
    count = _complete_rank(values, count, len(graph), scale)
    result['k'] = count + int(not adjacency)
    return values[:count], basis[:, :count]


def _probes(graph, name, k, options, result):
    n, selected = len(graph), result['approximation']
    samples, sketch = _budget(selected, options, n)
    result.update(probes=samples + 2 * sketch, samples=samples, sketch_rank=sketch)
    trees = name == 'number_spanning_trees'
    adjacency = name == 'natural_connectivity'
    if APPROXIMATIONS[name]['relative_error_bound']:
        confidence = float(options.get('confidence', .95))
        bound = math.sqrt(6 * math.log(2 / (1 - confidence)) / samples)
        if bound < 1:
            result.update(sampling_confidence=confidence, sampling_error_bound=bound)

    # Scale before applying matrix functions. Reverse the scale in the reported units.
    offset = known = 0.
    factor = 1.
    padding = 0
    basis = None
    seed = check_seed(options.get('seed'))
    if adjacency:
        if selected == 'deflation':
            values, basis = _deflate(graph, name, int(k), options, seed, None, result)
        result['error_target'] = 'exponential_sum'
        matrix = _sparse_matrix(graph, options['edge_fields'].get('strength'))
        if np.max(matrix.sum(axis=1)) > 300:
            offset = values[0] if result['k'] else _spectrum(graph, name, 1, options)[0][0]
        if basis is not None:
            known = np.exp(values - offset).sum()
    else:
        lap = get_laplacian(graph, options['edge_fields'])
        scale = float(lap.diagonal().max())
        lap.data /= scale
        if selected == 'deflation':
            values, basis = _deflate(graph, name, int(k), options, seed, lap, result)
        if trees:
            offset = (n - 1) * (math.log(scale) - math.log(options.get('weight_unit', 1.))) - math.log(n)
            if basis is not None:
                known = np.log(values).sum()
        else:
            factor = _resistance_factor(n, options)
            apply = _grounded_solver(lap)
            if options.get('_paired_probes') and not sketch:
                padding = graph.size()
            if basis is not None:
                known = np.sum(1 / values)

    if adjacency or trees:
        steps = min(n - int(trees), int(options.get('lanczos_steps', 30)))
        result.update(lanczos_steps=steps, max_steps_used=0, step_limit_reached=False)

        def apply(x):
            if trees:
                return np.column_stack([_lanczos(lap, v, np.log, result) for v in x.T])
            return np.column_stack([_lanczos(matrix, v, np.exp, result, offset) for v in x.T])

    rng = np.random.default_rng(seed)
    trace, sd = _trace(apply, n, rng, samples, sketch, basis, known, padding)
    if adjacency:
        if not np.isfinite(trace) or trace <= 0:
            raise ArithmeticError('nonpositive exponential trace estimate, increase probes')
        # Delta method for the logarithm. The probability bound applies before the log.
        value = math.log(trace) - math.log(n) + offset
        factor = 1 / trace
    else:
        value = factor * trace + offset
        if not trees:
            value /= scale
            factor /= scale
    if not result.get('step_limit_reached'):
        result.update(relative_error_bound=result['sampling_error_bound'],
                      confidence=result['sampling_confidence'])
    if sd is not None:
        result.update(standard_deviation=sd * factor, standard_error=sd * factor / math.sqrt(samples))
    return value


def estimate(graph, name, k, options, divisor=1.):
    """Apply the measure's units to both the score and its sampling uncertainty."""
    n = len(graph)
    options = clean_options(name, options)
    selected = _method(k, options)
    result = dict(approximation=selected, k=0, probes=0, samples=0, sketch_rank=0,
                  standard_deviation=None, standard_error=None, confidence=None,
                  relative_error_bound=None, sampling_error_bound=None, sampling_confidence=None,
                  error_target='value')
    # A full subspace leaves no residual to sample. Use the stable exact
    # calculation, including its treatment of small weights and log counts.
    if n and ((selected == 'deflation' and k >= n) or
              (selected == 'hutch++' and _budget(selected, options, n)[1] == n)):
        selected = 'exact'
        k = n
        result.update(k=n, standard_deviation=0., standard_error=0., relative_error_bound=0.)
    if name == 'effective_resistance' and n <= 1:
        value = None if options.get('normalized') else 0.
    elif name == 'number_spanning_trees' and n <= 1:
        value = (0. if n else None) if options.get('log') else float(n)
    elif name != 'natural_connectivity' and not nx.is_connected(graph):
        value = math.inf if name == 'effective_resistance' else (-math.inf if options.get('log') else 0.)
    elif name != 'natural_connectivity' and _weak_cut(graph, options['edge_fields'].get('conductance')):
        value = _stable_electrical(graph, options['edge_fields']['conductance'], name,
                                   options.get('normalized'), options.get('log'), options.get('weight_unit', 1.))
        result.update(k=n, relative_error_bound=0., fallback='electrical')
    elif selected == 'exact' and options.get('log'):
        value = _electrical(graph, name, options['edge_fields'].get('conductance'),
                            weight_unit=options.get('weight_unit'), normalized=options.get('normalized', False))
        divisor = 1.
    elif not n:
        value = 0.
    elif selected in ('spectral', 'exact'):
        value = _spectral(graph, name, k, options, result)
    else:
        value = _probes(graph, name, k, options, result)
    if value is not None:
        value = float(value) / divisor
        if not options.get('raw'):
            value = round(value, 2)
    if not options.get('diagnostics'):
        return value
    if value is None or not math.isfinite(value):
        result.update(relative_error_bound=None, confidence=None)
    result['exact'] = result['probes'] == 0 and result['k'] in (0, n)
    result['value'] = value
    for key in ('standard_deviation', 'standard_error'):
        if result[key] is not None:
            result[key] = float(result[key]) / divisor
    return result
