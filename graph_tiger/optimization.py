"""Bounded searches over graph interventions scored by the public evaluator."""

from collections.abc import Mapping
from fractions import Fraction
from itertools import combinations, islice, permutations
import math
import warnings
from random import Random

import networkx as nx
import numpy as np

from graph_tiger._approximation import APPROXIMATIONS, TRACE_OPTIONS, clean_options
from graph_tiger._direction import COMPONENT_SCORES
from graph_tiger._edge_fields import attribute_source, edge_changes, validate_data
from graph_tiger._parallel import ordered, workers
from graph_tiger.evaluation import (_evaluate, _apply, _check_action, _fingerprint, _Infeasible, _metric_name, _input_fields,
                                    _duplicates, _run, _scenarios, _snapshot, _timeline, _trials, _validate_graph)
from graph_tiger.edge_manipulation import _verified_swaps, _trial_swap, _fiedler, _swap_filter
from graph_tiger.service import _target_fraction
from graph_tiger.simulations import _process_metric
from graph_tiger.utils import _items, _natural_connectivity, get_laplacian
from graph_tiger.indices import resistance_estimates, _low_rank_scores
from graph_tiger.measures import _validate_references, _normalized
from graph_tiger._metrics import EDGE_MONOTONICITY, labeled_measure, resolve as resolve_measure, selections
from graph_tiger._validation import check_seed, exact_number, finite, integer, native_number, reported_number


class OptimizationWarning(UserWarning):
    """An optional budget cannot improve the requested objective."""


def _estimated(name, options):
    if name in APPROXIMATIONS:
        return (options.get('k', math.inf) != math.inf or
                bool({'probes', 'approximation', 'rtol'}.intersection(options)))
    if name in ('average_vertex_betweenness', 'average_edge_betweenness') or options.get('kind') == 'betweenness':
        return options.get('k', math.inf) != math.inf
    return name == 'alternative_betweenness' and options.get('q') is not None


def _monotonicity(action, name, direction, options):
    """Return an explanation only when the exact score has a known direction."""
    if action not in ('add_edge', 'remove_edge') or not isinstance(name, str):
        return
    if options.get('laplacian') == 'normalized' or _estimated(name, options):
        return
    delta = EDGE_MONOTONICITY.get(name, 0) * (1 if action == 'add_edge' else -1)
    if delta == (1 if direction == 'minimize' else -1):
        edit = 'Adding' if action == 'add_edge' else 'Removing'
        change = 'decrease' if delta == 1 else 'increase'
        return (f"{edit} edges cannot {change} {name.replace('_', ' ')}. "
                "Keeping the original graph is optimal with spend='up_to'. "
                "Use spend='exact' to require the full budget.")


def _connectivity_plan(graph, action, budget, exact, connected, kind, name, options):
    """Prove impossibility or construct an optimum for unrestricted unit-cost edits."""
    if action not in ('add_edge', 'remove_edge', 'protect_node', 'protect_edge'):
        return
    n, m = len(graph), graph.number_of_edges()
    if not n or (not connected and action != 'add_edge'):
        return 'infeasible', []
    if exact:
        # A connected graph needs a spanning tree, even for weak connectivity.
        minimum = n if kind == 'strong' and n > 1 else n - 1
        limits = dict(protect_node=n, protect_edge=m, remove_edge=m - minimum,
                      add_edge=(n * (n - 1) if graph.is_directed() else n * (n - 1) // 2) - m)
        if budget > limits[action]:
            return 'infeasible', []
    added = []
    if not connected:
        if kind == 'strong':
            # Each source component needs an incoming arc and each sink an outgoing arc.
            dag = nx.condensation(graph)
            if budget < max(sum(d == 0 for _, d in degrees) for degrees in (dag.in_degree, dag.out_degree)):
                return 'infeasible', []
            return
        # Join one representative per component in input order. Each link
        # can reduce the number of components by at most one.
        undirected = graph.to_undirected(as_view=True) if graph.is_directed() else graph
        seen = set()
        first = next(iter(graph))
        for node in graph:
            if node not in seen:
                if seen:
                    if len(added) == budget:
                        return 'infeasible', []
                    added.append((first, node))
                seen.update(nx.node_connected_component(undirected, node))

    # For a fixed population these scores are constant on connected graphs.
    # Weak connectivity alone does not guarantee directed reachability.
    if name == 'reachable_pairs':
        if graph.is_directed() and kind != 'strong':
            return
    elif name not in COMPONENT_SCORES or options.get('connectivity_kind', kind) != kind:
        return
    if connected and (not exact or not budget):
        return 'no_improvement', []
    if action == 'add_edge':
        if exact and len(added) < budget:
            bridges = set(added)
            remaining = (move['added'][0] for move in _pool(graph, action, None, None)
                         if move['added'][0] not in bridges)
            added.extend(islice(remaining, budget - len(added)))
        return 'budget' if len(added) == budget else 'no_improvement', [{'added': added}]
    if action == 'remove_edge' and not graph.is_directed():
        tree = {frozenset(edge) for edge in nx.dfs_edges(graph)}
        extra = (edge for edge in graph.edges if frozenset(edge) not in tree)
        return 'budget', [{'removed': list(islice(extra, budget))}]


def _pool(graph, action, mode, candidates, known=None):
    """Generate actions in graph order without comparing unlike node labels."""

    edge_key = tuple if graph.is_directed() else frozenset
    if action == 'portfolio':
        if candidates is None:
            raise ValueError('supply a finite portfolio of candidate actions')
        for move in candidates:
            _check_action(move, edge_key)
            yield dict(move, cost=int(move.get('cost', 1)))
        return

    nodes = graph if known is None else known
    if action in ['remove_node', 'protect_node']:
        key = 'removed_nodes' if action == 'remove_node' else 'protected_nodes'
        for node in graph if candidates is None else candidates:
            if node not in nodes:
                raise ValueError('unknown candidate node')
            yield {key: [node]}
        return

    edges = graph.edges
    pairs = permutations if graph.is_directed() else combinations
    if action in ['add_edge', 'remove_edge', 'protect_edge']:
        key = {'add_edge': 'added', 'remove_edge': 'removed', 'protect_edge': 'protected_edges'}[action]
        if candidates is None:
            candidates = ((u, v) for u, v in pairs(graph, 2)
                          if not graph.has_edge(u, v)) if action == 'add_edge' else edges
        for edge in candidates:
            if isinstance(edge, (str, bytes, Mapping)) or len(edge) != 2:
                raise ValueError('candidates requires pairs of endpoints')
            u, v = edge
            if u == v or u not in nodes or v not in nodes:
                raise ValueError('invalid candidate endpoints')
            if known is None and graph.has_edge(u, v) == (action == 'add_edge'):
                raise ValueError('candidate edge has the wrong availability')
            yield {key: [(u, v)]}
        return

    if candidates is not None:
        for candidate in candidates:
            if not isinstance(candidate, Mapping) or not {'removed', 'added'} <= candidate.keys():
                raise ValueError('a replacement requires removed and added edges')
            if candidate.keys() - {'removed', 'added', 'attributes'}:
                raise ValueError('rewire candidates accept only removed, added and attributes. '
                                 'Use a portfolio for other actions or costs')
            _check_action(candidate, edge_key)
            old, new = candidate['removed'], candidate['added']
            size = 2 if mode == 'degree_preserving' else 1
            if len(old) != size or len(new) != size:
                raise ValueError('incorrect number of replacement edges')
            if mode == 'fixed_endpoint':
                shared = set(old[0]) & set(new[0])
                if len(shared) != 1 or (graph.is_directed() and not any(a == b for a, b in zip(old[0], new[0]))):
                    raise ValueError('a fixed endpoint is required in its original role')
            if mode == 'degree_preserving':
                before = {v for edge in old for v in edge}
                after = {v for edge in new for v in edge}
                if before != after or len(before) != 4:
                    raise ValueError('a swap requires four distinct endpoints')
                if graph.is_directed() and any({edge[i] for edge in old} != {edge[i] for edge in new} for i in (0, 1)):
                    raise ValueError('a directed swap must preserve in-degree and out-degree')
            yield dict(candidate, removed=list(old), added=list(new))
    elif mode == 'degree_preserving':
        for (u, v), (x, y) in combinations(edges, 2):
            if len({u, v, x, y}) < 4:
                continue
            if graph.is_directed():
                if len({u, v, x, y}) == 4 and not graph.has_edge(u, y) and not graph.has_edge(x, v):
                    yield {'removed': [(u, v), (x, y)], 'added': [(u, y), (x, v)]}
                continue
            for a, b in [(x, y), (y, x)]:
                if not graph.has_edge(u, a) and not graph.has_edge(v, b):
                    yield {'removed': [(u, v), (x, y)], 'added': [(u, a), (v, b)]}
    elif mode == 'fixed_endpoint':
        for u, v in edges:
            if graph.is_directed():
                for w in graph:
                    if w != u and not graph.has_edge(u, w):
                        yield {'removed': [(u, v)], 'added': [(u, w)]}
                    if w != v and not graph.has_edge(w, v):
                        yield {'removed': [(u, v)], 'added': [(w, v)]}
                continue
            for anchor, other in [(u, v), (v, u)]:
                for w in graph:
                    if w != anchor and not graph.has_edge(anchor, w):
                        yield {'removed': [(anchor, other)], 'added': [(anchor, w)]}
    else:
        for u, v in pairs(graph, 2):
            if not graph.has_edge(u, v):
                for edge in edges:
                    yield {'removed': [edge], 'added': [(u, v)]}


def _combine(actions, edge_key=frozenset):
    """Merge simultaneous actions, rejecting duplicate removals and additions."""

    group = {}
    for action in actions:
        for key, values in action.items():
            if key != 'cost':
                group.setdefault(key, []).extend(values)
    if _duplicates(group, edge_key):
        return None
    if 'attributes' in group:
        group['attributes'] = [data for move in actions for data in
                               move.get('attributes', [{} for _ in move.get('added', [])])]
    return group


def _sets(pool, budget, cost, scores, sign, exact, width, limit, edge_key):
    """Enumerate unordered sets by original index, optionally pruning each layer."""

    frontier = [((), 0)]
    visited = 0

    def layer():
        nonlocal visited
        for indices, spent in frontier:
            for i in range(indices[-1] + 1 if indices else 0, len(pool)):
                visited += 1
                if visited > limit:
                    raise ValueError('set search exceeds max_evaluations, restrict candidates or budget')
                total = spent + pool[i].get('cost', cost)
                if total > budget:
                    continue
                subset = indices + (i,)
                group = _combine([pool[j] for j in subset], edge_key)
                if group is None:
                    continue
                actions = [group] if width or not exact or total == budget else None
                yield (subset, total, group), actions

    while frontier:
        pending = []
        for (subset, total, group), value in scores(layer()):
            if value is not None and (not exact or total == budget):
                yield group, total, value
            if total < budget and subset[-1] + 1 < len(pool):
                pending.append(((subset, total), value))
        if width:
            pending.sort(key=lambda entry: -sign * math.inf if entry[1] is None else entry[1], reverse=sign > 0)
            pending = pending[:width]
        frontier = [item for item, value in pending]


def _tied(left, right, abs_tol):
    """Preserve exact count differences even beyond floating-point precision."""
    if (integer(left) or isinstance(left, Fraction)) and (integer(right) or isinstance(right, Fraction)):
        return left == right
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=abs_tol)


def _rank(scores, sign, abs_tol=0.):
    """Retain proposal order for numerical ties without rounding reported gains."""

    ordered = sorted(range(len(scores)), key=lambda i: scores[i][1], reverse=sign > 0)
    start = 0
    while start < len(ordered):
        stop = start + 1
        top = scores[ordered[start]][1]
        while stop < len(ordered) and _tied(scores[ordered[stop]][1], top, abs_tol):
            stop += 1
        for i in sorted(ordered[start:stop]):
            yield scores[i]
        start = stop


def _miobi(graph, pool, direction, keep, fields):
    """Rank single-edge eigenvalue shifts and verify finalists on the full graph.

    This variant refreshes the spectrum every step and uses log-sum-exp over
    all modes. The historical retained-mode study lives in ``tests/reproduction/miobi``.
    """

    key = fields.get('strength')
    values, vectors = np.linalg.eigh(nx.to_numpy_array(graph, weight=key))
    order = {node: i for i, node in enumerate(graph)}
    estimates = []
    for move in pool:
        u, v, sign = next(edge_changes(graph, move, key))
        shifts = 2 * sign * vectors[order[u]] * vectors[order[v]]
        estimates.append((move, _natural_connectivity(values + shifts, len(graph))))
    sign = 1 if direction == 'maximize' else -1
    return [move for move, _ in islice(_rank(estimates, sign), keep)]


def _screen(graph, pool, objective, direction, keep, fields, normalized=False):
    """Shortlist signed edits by first-order shifts of a simple eigenvalue."""

    laplacian = objective == 'algebraic_connectivity'
    key = fields.get('conductance' if laplacian else 'strength')
    matrix = nx.to_numpy_array(graph, weight=key)
    if normalized and objective == 'spectral_gap' and key and matrix.size:
        # A common change of units preserves both the eigenvectors and the ratio.
        scale = matrix.max()
        if scale > 0:
            matrix /= scale
    if laplacian:
        matrix = np.diag(matrix.sum(axis=1)) - matrix
    values, vectors = np.linalg.eigh(matrix)
    if objective == 'natural_connectivity':
        weights = np.exp(values - values[-1])
        kernel = (vectors * (weights / weights.sum())) @ vectors.T
    else:
        if laplacian:
            values, vectors = values[::-1], vectors[:, ::-1]
        rank = 2 if objective in ['algebraic_connectivity', 'spectral_gap'] else 1
        tolerance = 1e-10 * max(abs(values[0]), abs(values[-1]))
        if len(values) < rank or any(abs(values[i] - values[i - 1]) <= tolerance
                                     for i in range(len(values) - 1, max(0, len(values) - rank - 1), -1)):
            return pool
        q = vectors[:, -rank]
        kernel = np.outer(q, q)
        if objective == 'spectral_gap':
            # For 1 - lambda2/lambda1 the first-order ranking uses
            # (lambda2/lambda1) d(lambda1) - d(lambda2), up to a positive factor.
            factor = values[-2] / values[-1] if normalized else 1.
            kernel = factor * np.outer(vectors[:, -1], vectors[:, -1]) - kernel

    order = {node: i for i, node in enumerate(graph)}

    def edge_score(edge):
        i, j = map(order.get, edge)
        if laplacian:
            return kernel[i, i] + kernel[j, j] - 2 * kernel[i, j]
        return 2 * kernel[i, j]

    def estimate(action):
        gain = sum(delta * edge_score((u, v)) for u, v, delta in edge_changes(graph, action, key))
        return -gain if direction == 'maximize' else gain

    scores = [(action, estimate(action)) for action in pool]
    return [action for action, _ in islice(_rank(scores, -1), keep)]


def optimize(graph, action, budget, objective=None, direction=None, method='greedy', mode=None,
             candidates=None, spend='up_to', budget_unit='replacements', solver=None,
             connectivity='allow', disconnected='by_measure', measure_options=None,
             scenarios=None, aggregate=None, at=None, seed=None, backend='cpu',
             max_evaluations=100000, numerics=None, trials=1, beam_width=...,
             reducers=None, edge_fields=None, edge_attributes=None, floors=None, n_jobs=1, connectivity_kind='weak',
             *, maximize=None, minimize=None, timeline=None):
    """Select a replayable plan on a bounded simple graph.

    :param graph: simple Graph or DiGraph to preserve throughout the search.
    :param action: remove_node, remove_edge, add_edge, rewire_edge, protect_node, protect_edge or portfolio
    :param budget: nonnegative integer cost limit
    :param objective: registered scalar, one measure mapped to its options, process output or graph callback
    :param direction: maximize or minimize
    :param maximize: objective to maximize, supplied in place of objective and direction
    :param timeline: ordered events with one decision slot, in place of scenarios
    :param minimize: objective to minimize, supplied in place of objective and direction
    :param method: ranked, greedy, joint, edgerewire or miobi
    :param mode: replacement, fixed_endpoint or degree_preserving for rewire_edge
    :param candidates: fixed pool of nodes, edges or rewiring dictionaries
    :param spend: up_to for improvement or exact for a required spend
    :param budget_unit: replacements for edits, swaps for degree-preserving moves or cost for priced
        actions
    :param solver: enumerate or beam for joint search
    :param beam_width: maximum partial sets retained at each beam depth
    :param reducers: named trajectory reducers passed to evaluate
    :param edge_fields: mapping from edge roles to graph attribute names
    :param edge_attributes: attribute mapping or function of two endpoints for new links
    :param floors: per-case minimum scores for selected plans
    :param connectivity_kind: weak (default) or strong for directed components and constraints
    :param connectivity: allow, preserve or require
    :param disconnected: by_measure, raise or largest_component
    :param measure_options: keyword arguments per measure
    :param scenarios: fixed cases or timelines sharing one advance decision
    :param aggregate: weighted mean (default), min or max across cases
    :param at: name of the decision slot
    :param seed: shared seed for evaluating every plan and the baseline
    :param backend: cpu, auto or gpu
    :param max_evaluations: cap on search evaluations and on candidate pool size
    :param numerics: optional screen or low_rank update. For spectral or probe objectives, verify='exact'
        recomputes the best keep candidates in each batch with the full measure (default five).
    :param trials: matched trials per scenario
    :param n_jobs: CPU workers for independent candidate scores, 1 for serial or -1 for all available CPUs
    :return: plan dictionary with actions, spent, remaining, before, after, feasible, stop_reason and
        metadata. For streamed scenarios, pass the saved plan['scenarios'] to evaluate.
    """

    if maximize is not None or minimize is not None:
        if objective is not None or direction is not None or (maximize is not None and minimize is not None):
            raise ValueError('supply maximize, minimize or objective with direction, only once')
        objective, direction = (maximize, 'maximize') if maximize is not None else (minimize, 'minimize')
    scenarios = _scenarios(scenarios, timeline)
    if aggregate is None and scenarios is not None:
        aggregate = 'mean'
    jobs = workers(n_jobs, backend)
    streams = {}
    objective, measure_options = selections(objective, measure_options, single=True)
    graph, fields, scenarios, measure_options = _validate_graph(
        graph, edge_fields, scenarios, connectivity_kind, measure_options, streams)
    # Validate the decision even when the search never proposes an edit.
    cases = [scenarios] if isinstance(scenarios, dict) else scenarios or []
    prefixes = []
    static = True
    for case in cases:
        events = _timeline(case, at, True)
        if len(events) > 1:
            static = False
        slot = next(i for i, event in enumerate(events) if 'decision' in event)
        prefixes.append({'timeline': events[:slot + 1]})
    delayed = any(len(case['timeline']) > 1 for case in prefixes)
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    edge_key = tuple if graph.is_directed() else frozenset
    if numerics is not None and not isinstance(numerics, Mapping):
        raise TypeError('numerics must be a dictionary')
    if graph.is_directed() and (method in ('miobi', 'edgerewire') or
                                (numerics and (numerics.get('screen') or numerics.get('update') == 'low_rank'))):
        raise ValueError('spectral shortcuts require an undirected graph')
    if action not in ['remove_node', 'remove_edge', 'add_edge', 'rewire_edge',
                      'protect_node', 'protect_edge', 'portfolio']:
        raise ValueError('unknown action')
    if mode not in (['replacement', 'fixed_endpoint', 'degree_preserving']
                    if action == 'rewire_edge' else [None]):
        raise ValueError('provide a valid mode only for rewire_edge')
    if direction not in ['maximize', 'minimize'] or spend not in ['up_to', 'exact']:
        raise ValueError('invalid direction or spend')
    if method not in ['ranked', 'greedy', 'joint', 'edgerewire', 'miobi'] or solver not in (
            [None, 'enumerate', 'beam'] if method == 'joint' else [None]):
        raise ValueError('unsupported method or solver')
    priced = budget_unit == 'cost'
    if priced and ('cost' not in fields or action not in ['add_edge', 'remove_edge', 'protect_edge', 'rewire_edge']):
        raise ValueError('a cost budget requires a cost field and an edge action')
    if budget_unit not in ['replacements', 'cost'] and not (budget_unit == 'swaps' and mode == 'degree_preserving'):
        raise ValueError('swaps require degree_preserving mode')
    if not integer(budget) or budget < 0:
        raise ValueError('budget must be a nonnegative integer')
    if not integer(max_evaluations) or max_evaluations < 1:
        raise ValueError('max_evaluations must be a positive integer')
    budget = int(budget)
    max_evaluations = int(max_evaluations)
    trials = native_number(trials)
    cost = 2 if mode == 'degree_preserving' and budget_unit == 'replacements' else 1
    if spend == 'exact' and budget % cost:
        raise ValueError('exact budget cannot be spent on complete swaps')

    if beam_width is ...:
        beam_width = 10
    elif solver != 'beam':
        raise ValueError('beam_width requires the joint beam solver')
    if solver == 'beam' and (not integer(beam_width) or beam_width < 1):
        raise ValueError('beam_width must be a positive integer')
    if solver == 'beam':
        beam_width = int(beam_width)
    if action == 'portfolio' and candidates is None:
        raise ValueError('supply candidates for portfolio search')
    if floors is not None and not isinstance(floors, Mapping):
        raise TypeError('floors must map measure names to finite numbers')
    if floors and (not all(finite(v) for v in floors.values()) or method != 'joint'):
        raise ValueError('finite scenario floors require joint search')
    numerics = _snapshot(numerics or {})
    screen = numerics.get('screen')
    if screen is not None and not isinstance(screen, dict):
        raise TypeError('screen must be a dictionary')
    if screen and 'probes' in screen and (not integer(screen['probes']) or screen['probes'] < 1):
        raise ValueError('probes must be a positive integer')
    if screen:
        for key in ('keep', 'probes'):
            if key in screen:
                screen[key] = native_number(screen[key])
    low_rank = numerics.get('update') == 'low_rank'
    if measure_options is not None and not isinstance(measure_options, dict):
        raise ValueError('measure_options must map names to option dictionaries')
    requested_process = objective == 'process'
    objective = _process_metric(objective, cases, measure_options, reducers)
    objective_options = (measure_options or {}).get(objective, {}) if isinstance(objective, str) else {}
    if not isinstance(objective_options, dict):
        raise ValueError('each measure requires a dictionary of options')
    kernel = objective
    if isinstance(objective, str):
        metric, objective_options = labeled_measure(objective, objective_options, reducers)
        kernel, objective_options = resolve_measure(metric, objective_options)
        objective_options = clean_options(kernel, objective_options)
    estimated = isinstance(kernel, str) and _estimated(kernel, objective_options)
    log_trees = kernel == 'number_spanning_trees' and objective_options.get('log', False)
    custom_options = (len(measure_options or {}) > 1 or
                      set(objective_options) - {'normalized', 'weight_bound', 'weight_unit', 'log'})
    if low_rank and (method != 'greedy' or scenarios is not None or custom_options
                     or backend != 'cpu' or disconnected != 'by_measure'
                     or action not in ['add_edge', 'remove_edge', 'rewire_edge']
                     or kernel not in ['effective_resistance', 'number_spanning_trees']):
        raise ValueError('low_rank requires direct CPU tree or resistance edge search')
    if method == 'miobi':
        if (kernel != 'natural_connectivity' or action not in ['add_edge', 'remove_edge']
                or scenarios is not None or screen is not None or custom_options or len(graph) > 2000):
            raise ValueError('miobi requires natural connectivity edge edits on at most 2000 nodes')
        screen = {'method': 'miobi', 'keep': 5}
    verify = numerics.get('verify', 'direct')
    keep = numerics.get('keep', 5)
    if verify == 'exact':
        if (not estimated or kernel not in APPROXIMATIONS or screen is not None or low_rank
                or not integer(keep) or keep < 1 or objective in (floors or {})):
            raise ValueError('exact verification requires a spectral or probe objective without an objective floor '
                             'or a second screen, and a positive keep count')
    elif verify != 'direct' or 'keep' in numerics:
        raise ValueError('unsupported verification option')
    if (set(numerics) - {'screen', 'verify', 'keep', 'update'}
            or numerics.get('update', 'auto') not in ['auto', 'rebuild', 'low_rank']):
        raise ValueError('unsupported update or verification option')
    if screen is not None and screen.get('method') == 'probes':
        if (method != 'greedy' or scenarios is not None or action != 'add_edge'
                or kernel not in ['effective_resistance', 'number_spanning_trees']
                or set(screen) - {'method', 'keep', 'probes'} or not integer(screen.get('keep'))
                or screen['keep'] < 1 or custom_options or backend != 'cpu'):
            raise ValueError('probe screening requires a direct CPU resistance or tree addition search')
    elif screen is not None and method != 'miobi':
        if (set(screen) != {'method', 'keep'} or screen.get('method') != 'first_order'
                or not integer(screen.get('keep')) or screen['keep'] < 1
                or method != 'greedy' or scenarios is not None or action not in ['add_edge', 'remove_edge', 'rewire_edge']
                or objective_options.get('laplacian') == 'normalized'
                or kernel not in ['algebraic_connectivity', 'spectral_radius', 'spectral_gap', 'natural_connectivity']):
            raise ValueError('unsupported first-order screen')
        if len(graph) > 2000:
            raise ValueError('dense screening is limited to 2000 nodes')

    if candidates is not None:
        candidates = (_snapshot(item, streams) for item in _items(candidates, 'candidates'))
    if floors:
        limits = {_process_metric(key, cases, measure_options, reducers): native_number(value)
                  for key, value in floors.items()}
        if len(limits) != len(floors):
            raise ValueError('supply only one floor per metric')
        floors = limits
    if not isinstance(objective, str) and not callable(objective):
        raise ValueError('objective must be a metric name or graph callback')
    name = _metric_name(objective)
    seed = check_seed(seed)
    if seed is None:
        seed = Random().randrange(2**31)
    options = dict(metrics=[objective] + [key for key in (floors or {}) if key != name],
                   scenarios=scenarios, aggregate=aggregate, at=at, reducers=reducers,
                   edge_fields=fields, edge_attributes=edge_attributes,
                   connectivity=connectivity, disconnected=disconnected, connectivity_kind=connectivity_kind,
                   measure_options=measure_options, seed=seed, backend=backend, trials=trials)
    sign = 1 if direction == 'maximize' else -1
    size = budget // cost
    node_fields, extra_edges = _input_fields(cases, measure_options)
    metadata = dict(method=method, objective=name, direction=direction, at=at, seed=seed,
                    restricted=candidates is not None, evaluations=0, candidates=0,
                    optimal=False, skipped=0, updates=0, fallbacks=0, numerics=numerics, budget_unit=budget_unit,
                    reference=_fingerprint(graph, fields, node_fields=node_fields, extra_edges=extra_edges),
                    node_fields=node_fields, extra_edge_fields=extra_edges,
                    trials=trials, aggregate=aggregate,
                    solver=(solver or 'enumerate') if method == 'joint' else None,
                    beam_width=beam_width if solver == 'beam' else None, floors=floors or {},
                    edge_fields=fields,
                    measure_options=measure_options or {}, backend=backend,
                    connectivity=connectivity, disconnected=disconnected, connectivity_kind=connectivity_kind)
    if any(isinstance(settings, dict) and settings.get('measure', label) == 'effective_resistance'
           for label, settings in (measure_options or {}).items()):
        metadata['probe_stream'] = 'vertex'
    estimated_floor = False
    for label in floors or {}:
        if isinstance(label, str):
            settings = (measure_options or {}).get(label, {})
            if not isinstance(settings, dict):
                raise ValueError('each measure requires a dictionary of options')
            metric, settings = labeled_measure(label, settings, reducers)
            metric, settings = resolve_measure(metric, settings)
            if _estimated(metric, clean_options(metric, settings)):
                estimated_floor = True
    if verify == 'exact':
        if estimated_floor:
            raise ValueError('exact verification requires exact floors')
        # Replay the winning plan with the same full measure and units.
        exact = {key: value for key, value in measure_options[name].items()
                 if key not in TRACE_OPTIONS and key != 'k'}
        exact_options = dict(options, measure_options={**measure_options, name: exact})
        metadata.update(verified=0, screened_out=0, estimate_options=measure_options[name],
                        measure_options=exact_options['measure_options'])
    if requested_process and objective != 'process':
        metadata['process_output'] = name
    if callable(objective):
        metadata['objective_fn'] = objective
    if reducers:
        metadata['reducers'] = dict(reducers)
    # A timeline can add links independently of the chosen actions.
    if scenarios is not None and edge_attributes is not None:
        metadata['edge_attributes'] = _snapshot(edge_attributes, streams)

    def assess(item, settings=options):
        _, actions = item
        if actions is None:
            return None, False, False
        try:
            report = _evaluate(graph, {'actions': actions}, **settings)
        except _Infeasible:
            return None, False, False
        feasible = True
        if not actions and connectivity == 'require':
            feasible = all(run['decision_feasible'] for case in report['cases'] for run in case.get('trials', [case]))
        value = report['scores'][name]
        for key, floor in (floors or {}).items():
            values = [case['scores'][key] for case in report['cases']]
            if None in values:
                return (value if not actions else None), False, True
            minimum = min(values)
            # Compare exact service shares and means with the same target as service_over_time.
            if isinstance(minimum, Fraction):
                floor = _target_fraction(floor)
            if minimum < floor:
                feasible = False
        if actions and not feasible:
            return None, False, False
        skipped = value is None or not math.isfinite(value)
        return None if skipped else value, feasible, skipped and feasible

    def counted(items):
        for key, actions in items:
            if actions:
                if metadata['evaluations'] >= max_evaluations:
                    raise ValueError('search exceeds max_evaluations, restrict candidates or budget')
                metadata['evaluations'] += 1
            yield key, actions

    def finalists(results, count):
        # Keep the original proposal order, including partial sets needed by beam search.
        batch = list(results)
        ranked = [(i, value) for i, ((_, actions), (value, _, _)) in enumerate(batch)
                  if actions and value is not None]
        chosen = {i for i, _ in islice(_rank(ranked, sign), int(keep))}
        metadata['screened_out'] += len(ranked) - len(chosen)
        selected = ((i, actions) for i, ((_, actions), _) in enumerate(batch) if i in chosen or actions == [])

        def full(item):
            return assess(item, exact_options)

        for (i, actions), result in ordered(full, counted(selected), count):
            if actions:
                metadata['verified'] += 1
            batch[i] = batch[i][0], result
        for i, (item, result) in enumerate(batch):
            if i not in chosen and item[1] and result[0] is not None:
                result = None, False, False
            yield item, result

    def scores(items, count=jobs):
        # Only the parent owns the search counters and breaks ties.
        results = ordered(assess, counted(items), count)
        if verify == 'exact':
            results = finalists(results, count)
        for (key, actions), (value, feasible, skipped) in results:
            if actions == []:
                metadata['baseline_feasible'] = feasible
            if skipped:
                metadata['skipped'] += 1
            yield key, value

    def score(actions):
        return next(scores([(None, actions)], 1))[1]

    bounds = {}
    for metric in options['metrics']:
        if isinstance(metric, str):
            settings = (measure_options or {}).get(metric, {})
            if isinstance(settings, dict) and settings.get('weight_bound') is not None:
                key, settings = labeled_measure(metric, settings, reducers)
                role = _validate_references(key, settings)
                _normalized(graph, dict(settings, normalized=True, edge_fields=fields), role, directed=True)
                key = fields[role]
                bounds[key] = min(bounds.get(key, math.inf), exact_number(settings['weight_bound']))

    def check_bounds(data):
        for key, bound in bounds.items():
            if exact_number(data[key]) > bound:
                raise ValueError(f'{key} exceeds weight_bound')

    # A single decision must work in every trial. Removals need a common edge,
    # while additions need an available nonedge in every operating network.
    initial, known, unavailable, prices = graph, None, set(), {}
    protected_nodes, protected_edges = set(), set()
    if delayed and action != 'portfolio' and (size or candidates is not None):
        if not integer(trials) or trials < 1:
            raise ValueError('trials must be a positive integer')
        known = set(graph)
        for i, (case, child) in enumerate(_trials(prefixes, trials, seed)):
            network, labels, failed, protected = _run(
                graph, {}, case, at, child, connectivity, backend, False, fields,
                edge_attributes, connectivity_kind, decision_only=True)
            known.update(labels)
            protected_nodes.update(protected[0])
            protected_edges.update(protected[1])
            if i == 0:
                initial = network
            else:
                initial.remove_nodes_from(set(initial) - set(network))
                initial.remove_edges_from([e for e in initial.edges if not network.has_edge(*e)])
            if action in ('add_edge', 'rewire_edge'):
                unavailable.update(failed)
                unavailable.update(map(edge_key, network.edges))
            if priced and action in ('protect_edge', 'remove_edge'):
                for u, v in initial.edges:
                    prices.setdefault(edge_key((u, v)), set()).add(network[u][v][fields['cost']])

        # Common edges follow the working graph, including removals in later greedy steps.
        if unavailable:
            unavailable.difference_update(map(edge_key, initial.edges))

    def available(current, move):
        nodes = move.get('removed_nodes', move.get('protected_nodes', []))
        edges = move.get('removed', move.get('protected_edges', []))
        return (all(v in current and v not in protected_nodes for v in nodes)
                and all(current.has_edge(*e) and edge_key(e) not in protected_edges for e in edges)
                and all(u in current and v in current and not current.has_edge(u, v)
                        and edge_key((u, v)) not in unavailable for u, v in move.get('added', [])))

    def prepare_links(move):
        added = move.get('added', [])
        if len(added) and resolve is not None and 'attributes' not in move:
            move['attributes'] = [resolve(u, v) for u, v in added]
        if 'attributes' in move:
            move['attributes'] = [validate_data(data, fields) for data in move['attributes']]
            for data in move['attributes']:
                check_bounds(data)

    fixed = None

    def pool_for(current):
        nonlocal fixed
        if fixed is not None:
            return fixed
        pool = []
        for move in _pool(current, action, mode, candidates, known):
            if known is not None and not available(current, move):
                continue
            if len(pool) == max_evaluations:
                raise ValueError('candidate pool exceeds max_evaluations, restrict candidates')
            pool.append(move)
        for move in pool:
            prepare_links(move)
            if priced:
                key = fields['cost']
                if len(move.get('added', [])):
                    move['cost'] = sum(data[key] for data in move['attributes'])
                elif size:
                    u, v = (move.get('removed') or move['protected_edges'])[0]
                    if len(prices.get(edge_key((u, v)), ())) > 1:
                        raise ValueError('decision costs vary across trials. Supply a fixed cost in a portfolio')
                    move['cost'] = current[u][v][key]
        if candidates is not None:
            fixed = pool
        metadata['candidates'] += len(pool)
        return pool

    # Check an explicit list even when no edit will be scored. Never generate a default pool for zero budget.
    if not size and candidates is not None:
        pool_for(initial)

    if method == 'edgerewire':
        if (mode != 'degree_preserving' or kernel != 'algebraic_connectivity'
                or direction != 'maximize' or scenarios is not None or candidates is not None
                or objective_options or set(measure_options or {}) - {name}
                or backend != 'cpu' or reducers or at is not None
                or disconnected not in ['by_measure', 'raise'] or not graph or not nx.is_connected(graph)):
            raise ValueError('edgerewire requires connected degree-preserving algebraic connectivity maximization')
        if connectivity not in ['require', 'preserve', 'allow'] or not integer(trials) or trials < 1:
            raise ValueError('invalid connectivity or trial count')
    if method == 'edgerewire' and size and len(graph) >= 4:
        # The verified initial eigenpair also supplies the first ranking.
        matrix = get_laplacian(graph, fields)
        before, q = _fiedler(matrix)
        metadata['baseline_feasible'] = True
    else:
        before = score([])
    if before is None and metadata['baseline_feasible']:
        raise ValueError('baseline objective must be finite and defined')

    # A log determinant near zero can lose a few ulps per term to cancellation.
    abs_tol = 0.
    if log_trees:
        abs_tol = 8 * np.finfo(float).eps * (1 if objective_options.get('normalized') else len(graph))

    def improves(value):
        better = value > best if sign > 0 else value < best
        return better and not _tied(value, best, abs_tol)

    best, selected, spent = before, [], 0
    reason = 'budget'
    if not metadata['baseline_feasible']:
        best = -sign * math.inf

    # Only a fixed graph and a feasible baseline admit this proof. A timeline
    # can change the population, the failure process or the edge attributes.
    direct = (static and not floors and not reducers and not priced and disconnected == 'by_measure'
              and screen is None and not low_rank and method not in ('miobi', 'edgerewire'))
    explanation = shortcut = None
    if direct and budget and spend == 'up_to' and metadata['baseline_feasible']:
        explanation = _monotonicity(action, kernel, direction, objective_options)
    if explanation:
        # A fixed set of attributes can be validated on a single proposed edge.
        moves = _pool(graph, action, mode, None) if candidates is None else iter(pool_for(graph))
        first = next(moves, None)
        if first is None:
            explanation = None
        elif candidates is None and action == 'add_edge' and resolve is not None:
            check_bounds(resolve(*first['added'][0]))
    if direct and not explanation and connectivity == 'require' and candidates is None and isinstance(kernel, str):
        shortcut = _connectivity_plan(graph, action, budget, spend == 'exact', metadata['baseline_feasible'],
                                      connectivity_kind, kernel, objective_options)
    if explanation:
        metadata.update(optimal=True, explanation=explanation)
        reason = 'no_improvement'
        warnings.warn(explanation, OptimizationWarning, stacklevel=2)
    elif shortcut:
        reason, selected = shortcut
        if selected:
            move = selected[0]
            prepare_links(move)
            spent = len(move.get('added', move.get('removed')))
            move['cost'] = spent
            best = score(selected)
        metadata['optimal'] = reason != 'infeasible'
    elif method == 'edgerewire':
        current = graph.copy()
        metadata['gains'] = []
        metadata['connectivity'] = 'require'
        options['connectivity'] = 'require'
        index = {u: i for i, u in enumerate(current)}

        def swap_unit():
            # Uniform conductance scales every eigenvalue by the same factor.
            if priced:
                return None
            key = fields.get('conductance')
            if not key:
                return 1
            unit = next(iter(current.edges(data=True)))[2][key]
            if any(data[key] != unit for _, _, data in current.edges(data=True)):
                return None
            if callable(edge_attributes):
                # A callback can assign different conductances to different replacements.
                for move in _pool(current, action, mode, None):
                    if any(resolve(u, v)[key] != unit for u, v in move['added']):
                        return None
            elif not isinstance(edge_attributes, Mapping) or edge_attributes.get(key) != unit:
                return None
            return unit

        def weighted_swaps():
            # The unit-edge pruning bounds do not apply to heterogeneous swaps.
            def gain(move):
                return sum(delta * (q[index[u]] - q[index[v]]) ** 2
                           for u, v, delta in edge_changes(current, move, fields.get('conductance')))

            moves = [(move, gain(move)) for move in pool_for(current)]
            return _rank([(move, value) for move, value in moves if value > 0], 1)

        for _ in range(size):
            if spent == budget:
                break
            if len(current) >= 4 and q is None:
                reason = 'repeated_fiedler'
                break
            if len(current) < 4:
                reason = 'shortlist_exhausted'
                break
            unit = swap_unit()
            proposals = weighted_swaps() if unit is None else _verified_swaps(current, q)
            unweighted = matrix if unit in (None, 1) else matrix / unit
            check = None
            rejected = 0
            for move, estimate in proposals:
                if unit is None:
                    if move.get('cost', cost) > budget - spent:
                        continue
                    candidate = current.copy()
                    _apply(candidate, [move], 'allow', (set(), set()), {}, fields)
                    if not nx.is_connected(candidate):
                        continue
                    trial = get_laplacian(candidate, fields)
                else:
                    metadata['candidates'] += 1
                    # Pairing two leaves isolates them. The other possible
                    # reconnection only exchanges their labels and has zero gain.
                    leaves = sum(current.degree(v) == 1 for e in move['removed'] for v in e)
                    if leaves >= 2:
                        continue
                    if rejected == 20 and len(current) > 100 and current.size() < 3 * len(current):
                        check = _swap_filter(unweighted, index, best / unit)
                    rejected += 1
                    if check is not None and not check(move):
                        continue
                    trial = _trial_swap(unweighted, index, move, q, best / unit)
                    if trial is not None and unit != 1:
                        trial = trial * unit
                        estimate *= unit
                if trial is None:
                    continue
                if metadata['evaluations'] >= max_evaluations:
                    raise ValueError('search exceeds max_evaluations')
                metadata['evaluations'] += 1
                value, vector = _fiedler(trial, best, require_simple=False)
                if improves(value):
                    matrix, q = trial, vector
                    if unit is not None:
                        prepare_links(move)
                    _apply(current, [move], 'require', (set(), set()), {}, fields)
                    metadata['gains'].append({'estimated': estimate, 'verified': value - best})
                    selected.append(move)
                    spent += move.get('cost', cost)
                    best = value
                    break
            else:
                reason = 'shortlist_exhausted'
                break
    elif method == 'joint' and (priced or action == 'portfolio' or solver == 'beam'):
        pool = pool_for(initial) if size else []
        width = beam_width if solver == 'beam' else None
        for group, total, value in _sets(pool, budget, cost, scores, sign, spend == 'exact', width,
                                         max_evaluations, edge_key):
            if (spend == 'exact' and not selected) or improves(value):
                selected, best, spent = [group], value, total
        metadata['optimal'] = (width is None and not metadata['skipped'] and math.isfinite(best)
                               and (spend != 'exact' or spent == budget))
        if spent < budget:
            reason = 'incomplete' if width or metadata['skipped'] else (
                'infeasible' if spend == 'exact' else 'no_improvement')
    elif method == 'joint':
        pool = pool_for(initial) if size else []
        sizes = [size] if spend == 'exact' else range(1, min(size, len(pool)) + 1)
        required = 0
        for k in sizes:
            required += math.comb(len(pool), k)
            if required > max_evaluations:
                raise ValueError('joint search exceeds max_evaluations, restrict candidates or budget')
        for k in sizes:
            if k == 0 or k > len(pool):
                continue
            groups = (_combine(items, edge_key) for items in combinations(pool, k))
            for group, value in scores((group, [group]) for group in groups if group is not None):
                if value is None:
                    continue
                if (spend == 'exact' and not selected) or improves(value):
                    selected, best, spent = [group], value, cost * k
        metadata['optimal'] = not metadata['skipped'] and (spend != 'exact' or spent == budget)
        if spent < budget:
            reason = 'incomplete' if metadata['skipped'] else (
                'infeasible' if spend == 'exact' else 'no_improvement')
    else:
        current = initial.copy()
        ranking = None
        for step in range(size):
            if method != 'ranked' or ranking is None:
                pool = pool_for(current) if candidates is None else pool_for(initial)
                if step and (candidates is not None or action.startswith('protect_')):
                    pool = [move for move in pool if _combine(selected + [move], edge_key) is not None]
                if priced or action == 'portfolio':
                    # Distinct offers can have identical contents or contain NumPy arrays.
                    used = {id(move) for move in selected}
                    pool = [move for move in pool if id(move) not in used and move['cost'] <= budget - spent]
                if method == 'miobi' and pool:
                    pool = _miobi(current, pool, direction, screen['keep'], fields)
                elif screen and screen['method'] == 'probes' and pool:
                    estimates = resistance_estimates(current, [move['added'][0] for move in pool],
                                                     probes=screen.get('probes', 30), seed=seed,
                                                     edge_fields=fields, edge_attributes=resolve)
                    gains = -estimates['decrease'] if kernel == 'effective_resistance' else estimates['log_tree_gain']
                    pool = [move for move, gain in islice(_rank(list(zip(pool, gains)), sign), screen['keep'])]
                elif screen is not None and pool:
                    pool = _screen(current, pool, kernel, direction, screen['keep'], fields,
                                   normalized=objective_options.get('normalized') or objective_options.get('relative'))

                ranking = None
                if low_rank and pool:
                    try:
                        updated = _low_rank_scores(current, pool, kernel, best, fields,
                                                   normalized=objective_options.get('normalized', False), log=log_trees)
                    except (np.linalg.LinAlgError, RuntimeError):
                        # LAPACK and SuperLU may reject a numerically singular update.
                        updated = None
                    if updated is not None:
                        metadata['updates'] += len(updated)
                        move, predicted = next(_rank(updated, sign, abs_tol))
                        verified = score(selected + [move])
                        if verified is not None and math.isclose(verified, predicted, rel_tol=1e-9, abs_tol=abs_tol):
                            ranking = [(move, verified)]
                    if ranking is None:
                        metadata['fallbacks'] += 1
                if ranking is None:
                    ranking = []
                    for move, value in scores((move, selected + [move]) for move in pool):
                        if value is not None:
                            ranking.append((move, value))
                    ranking = list(_rank(ranking, sign, abs_tol))

            chosen = None
            for index, (move, value) in enumerate(ranking):
                if move.get('cost', cost) > budget - spent:
                    continue
                if method == 'ranked' and step:
                    if _combine(selected + [move], edge_key) is None:
                        continue
                    value = score(selected + [move])
                    if value is None:
                        continue
                if spend == 'exact' or improves(value):
                    chosen = move
                    best = value
                    ranking = ranking[index + 1:]
                    break
            if chosen is None:
                if spend == 'exact':
                    reason = 'incomplete'
                elif screen is not None:
                    reason = 'shortlist_exhausted'
                else:
                    reason = 'no_improvement' if ranking else 'no_feasible_move'
                break

            selected.append(chosen)
            spent += chosen.get('cost', cost)
            if spent == budget:
                break
            if action != 'portfolio' and not (delayed and candidates is not None):
                # Scenario constraints were already checked at the decision time.
                _apply(current, [chosen], 'allow', (set(), set()), {}, fields)

    best, feasible, reason = _feasibility(best, spent, budget, spend, reason, metadata)
    if verify == 'exact' and metadata['screened_out']:
        metadata['optimal'] = False
        if feasible is False:
            feasible, reason = None, 'incomplete'
    elif verify != 'exact' and (estimated or estimated_floor):
        metadata['estimated_optimal'] = metadata['optimal']
        metadata['optimal'] = False
        if estimated_floor and feasible is False:
            feasible, reason = None, 'incomplete'
    for move in selected:
        move['cost'] = spent if method == 'joint' else move.get('cost', cost)
    plan = {'actions': _snapshot(selected, streams), 'before': reported_number(before), 'after': reported_number(best),
            'feasible': feasible, 'spent': spent, 'remaining': budget - spent, 'stop_reason': reason,
            'metadata': metadata}
    if scenarios is not None:
        plan['scenarios'] = scenarios
    return plan


def _feasibility(best, spent, budget, spend, reason, metadata):
    """Distinguish a feasible result from a proof or an unfinished search."""
    method, solver = metadata['method'], metadata['solver']
    if reason == 'infeasible' or best is None or not math.isfinite(best) or (spend == 'exact' and spent < budget):
        metadata['optimal'] = False
        exhaustive = not budget or (method == 'joint' and solver != 'beam')
        proven = reason == 'infeasible' or (exhaustive and not metadata['skipped'])
        if proven:
            return None, False, 'infeasible'
        return None, None, 'incomplete'
    if reason == 'budget' and spent < budget:
        reason = 'no_feasible_move'
    return best, True, reason
