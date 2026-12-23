"""Resolve scalar graph measures before a simulation or an experiment starts."""

from collections.abc import Hashable, Mapping, Sequence
from difflib import get_close_matches
import math
from numbers import Integral, Real

import networkx as nx
import numpy as np

from graph_tiger._approximation import TRACE_MEASURES, TRACE_OPTIONS, validate_approximation
from graph_tiger._direction import check_direction, components
from graph_tiger._validation import _Ratio, check_bool, exact_number, native_number
from graph_tiger._edge_fields import distance_scale, require_undirected
from graph_tiger.indices import cut_indices, _resistance_decrease
from graph_tiger.measures import (measures, _DIRECTED_MEASURES, _GPU_CAPABLE_MEASURES, _in_bound_units,
                                  _betweenness, _normalized, _reference_role, _validate_references)
from graph_tiger.service import _delivery, _pair_service
from graph_tiger.structure import _degree_score, _specified_pair_reachability, _vertex_scores, structural_scores


# Sign of the change under edge addition for the standard, exact score.
# For fixed nodes, adding a link preserves every existing path and spanning tree.
# The Laplacian gains a positive semidefinite rank-one term. For nonnegative
# adjacency matrices, the spectral radius and counts of closed walks cannot fall.
EDGE_MONOTONICITY = dict.fromkeys((
    'algebraic_connectivity', 'spectral_radius', 'natural_connectivity', 'number_spanning_trees',
    'average_inverse_distance', 'largest_connected_component', 'reachable_pairs', 'binary_connectivity',
    'node_connectivity', 'edge_connectivity'), 1)
EDGE_MONOTONICITY.update(effective_resistance=-1, component_count=-1)


# Each name keeps its own result key, including on plan replay.
ALIASES = {
    'core_number': ('vertex_score', {'kind': 'core'}),
    'edge_betweenness': ('edge_score', {'kind': 'betweenness'})
}
ALIASES.update({key: ('vertex_score', {'kind': key})
                for key in ('eigenvector', 'katz', 'pagerank', 'harmonic', 'betweenness')})
ALIASES.update({'k_' + key + '_size': ('subgraph_size', {'kind': kind})
                for key, kind in [('core', 'core'), ('shell', 'shell'), ('truss', 'truss'),
                                  ('vertex_connected', 'vertex'), ('edge_connected', 'edge')]})
ALIASES.update({'node_disjoint_paths': ('disjoint_paths', {'kind': 'vertex'}),
                'edge_disjoint_paths': ('disjoint_paths', {'kind': 'edge'})})

# Count and weight the same connections side by side, even with shared edge fields.
_DEGREES = {'degree': 'node', 'edge_degree': 'degree'}
_DEGREES.update({'edge_degree_' + key: key for key in ('product', 'sum', 'min', 'max')})
_DEGREES.update({'weighted_' + key: kind for key, kind in _DEGREES.items()})

SELECTORS = {'vertex_score': 'node', 'edge_score': 'edge', 'subgraph_size': 'graph', 'disjoint_paths': 'graph'}
TARGETS = {'eccentricity': 'node', 'triangle_support': 'edge', 'alternative_betweenness': 'node'}
SCALAR_TARGETS = {'alternative_betweenness': ('node', 'edge')}
TARGETS.update({key: 'node' if kind == 'node' else 'edge' for key, kind in _DEGREES.items()})
TARGETS.update({key: 'node' if name == 'vertex_score' else 'edge' for key, (name, _) in ALIASES.items()
                if name in ('vertex_score', 'edge_score')})

CUTS = {'edge_expansion', 'toughness', 'scattering_number', 'vertex_integrity', 'vertex_tenacity'}
DEMAND = {'delivered', 'lost_demand', 'reachable_demand', 'delivery_fraction', 'requested'}
ROUTES = {'retained_efficiency', 'detour_fraction'}
COMPARISONS = ROUTES | {'resistance_decrease', 'reachable_pair_retention', 'reference_pair_fraction',
                        'reference_efficiency_ratio', 'operating_fraction', 'operating_edge_fraction',
                        'available_capacity_fraction'}

DIRECTED = _DIRECTED_MEASURES | DEMAND | set(_DEGREES) | (COMPARISONS - {'resistance_decrease'}) | {
    'specified_pair_reachability', 'modularity', 'disjoint_paths', 'vertex_score', 'edge_score',
    'binary_connectivity', 'reachable_pairs', 'component_count', 'radius', 'eccentricity', 'boundary_size',
    'fault_tolerant_routes', 'alternative_betweenness', 'subgraph_size', 'number_spanning_trees',
    'conductance', 'edge_expansion'
}
DIRECTED.update(key for key, (name, defaults) in ALIASES.items()
                if name in DIRECTED and (name != 'subgraph_size' or defaults['kind'] in ('core', 'shell')))


# Options specific to each score. An asterisk marks a required argument.
_OPTIONS = {
    'number_spanning_trees': 'k log weight_unit root direction', 'effective_resistance': 'k source target',
    'algebraic_connectivity': 'laplacian', 'spectral_gap': 'relative',
    'average_vertex_betweenness': 'k', 'average_edge_betweenness': 'k',
    'natural_connectivity': 'k', 'spectral_scaling': 'k', 'generalized_robustness_index': 'k',
    'diameter': 'distance_block_size', 'average_distance': 'distance_block_size',
    'average_inverse_distance': 'distance_block_size',
    'triangle_support': '*edge normalized', 'specified_pair_reachability': '*pairs',
    'disjoint_paths': '*source *target kind', 'eccentricity': '*node direction',
    'alternative_betweenness': 'node edge *k q normalized n_jobs',
    'vertex_score': '*node *kind', 'edge_score': '*edge *kind',
    'modularity': '*communities', 'boundary_size': '*group direction', 'conductance': 'group limit direction',
    'subgraph_size': '*kind *k', 'fault_tolerant_routes': '*hops *failures limit',
    'radius': 'direction', 'largest_connected_component': 'connectivity_kind', 'binary_connectivity': 'connectivity_kind',
    'relative_conductance': 'weight_bound',
    'component_count': 'normalized connectivity_kind', 'reachable_pairs': 'normalized',
    'bridges': 'normalized', 'articulation_points': 'normalized',
    'retained_efficiency': 'block_size', 'detour_fraction': 'stretch block_size'
}
_OPTIONS.update(dict.fromkeys(CUTS, 'limit'))
for _name, _kind in _DEGREES.items():
    _OPTIONS[_name] = ('*node' if _kind == 'node' else '*edge') + ' direction normalized'
    if _name.startswith('weighted_'):
        _OPTIONS[_name] += ' weight_bound'
_OPTIONS['edge_expansion'] += ' direction'
_OPTIONS['vertex_integrity'] += ' normalized'
_OPTIONS.update(dict.fromkeys(DEMAND, '*trips routes blocked_nodes blocked_edges node_capacity shared_capacity'))
_CENTRALITY = {
    'degree': 'direction', 'core': '', 'strength': 'normalized weight_bound direction',
    'harmonic': 'normalized ideal_efficiency sources direction',
    'eigenvector': 'max_iter tol nstart sum_one direction',
    'katz': 'alpha beta max_iter tol nstart normalized sum_one direction',
    'pagerank': 'alpha personalization max_iter tol nstart dangling direction',
    'betweenness': 'k normalized endpoints'
}
_CORE = {'normalized', 'weight_bound', 'ideal_efficiency', 'min_gpu_nodes'}
_COUNTS = ('k', 'q', 'limit', 'block_size', 'distance_block_size', 'min_gpu_nodes', 'max_iter',
           'hops', 'failures', 'n_jobs', 'probes', 'lanczos_steps')
_NUMERIC = _COUNTS + ('rtol', 'confidence', 'alpha', 'beta', 'tol', 'stretch', 'weight_bound',
                      'ideal_efficiency', 'weight_unit')
_KNOWN = {key.lstrip('*') for spec in [*_OPTIONS.values(), *_CENTRALITY.values()] for key in spec.split()}
_KNOWN.update(_CORE | TRACE_OPTIONS | {'weight', 'weight_kind', 'distance', 'reference', 'raw', 'backend',
                                       'seed', 'use_gpu', 'edge_fields', 'timeout', 'miss'})


def names():
    return set(measures) | set(structural_scores) | set(_OPTIONS) | COMPARISONS | set(ALIASES)


_EDGE_ROLES = dict.fromkeys({
    'average_distance', 'average_inverse_distance', 'diameter', 'eccentricity', 'radius',
    'average_vertex_betweenness', 'average_edge_betweenness', 'alternative_betweenness',
    'betweenness', 'edge_betweenness', 'harmonic', 'reference_efficiency_ratio'
} | ROUTES, ('distance',))
_EDGE_ROLES.update(dict.fromkeys({
    'average_clustering_coefficient', 'weighted_transitivity', 'modularity', 'boundary_size',
    'conductance', 'edge_expansion', 'spectral_radius', 'spectral_gap', 'natural_connectivity',
    'spectral_scaling', 'generalized_robustness_index', 'pagerank', 'eigenvector', 'katz'
} | {name for name in _DEGREES if name.startswith('weighted_')}, ('strength',)))
_EDGE_ROLES.update(dict.fromkeys({
    'algebraic_connectivity', 'effective_resistance', 'number_spanning_trees',
    'relative_conductance', 'resistance_decrease'
}, ('conductance',)))
_EDGE_ROLES.update(dict.fromkeys(DEMAND, ('distance', 'capacity')))
_EDGE_ROLES.update(available_capacity_fraction=('capacity',), core_number=(), vertex_score=('distance', 'strength'),
                   edge_score=('distance', 'strength'))


def measure_targets(label):
    return SCALAR_TARGETS.get(label, (TARGETS.get(label, SELECTORS.get(label, 'graph')),))


def _parameters(name, kind=None):
    """Resolve measure-specific options for both discovery and validation."""
    allowed = {key.lstrip('*') for key in _OPTIONS.get(name, '').split()}
    if name in measures:
        allowed.update(_CORE)
    if name in TRACE_MEASURES:
        allowed.update(TRACE_OPTIONS)
        if name == 'effective_resistance':
            allowed.discard('lanczos_steps')
        if name == 'number_spanning_trees':
            allowed.difference_update(('rtol', 'confidence'))
    if name in ('spectral_scaling', 'generalized_robustness_index'):
        allowed.add('approximation')
    if name == 'edge_score':
        if kind not in (None, 'degree', 'product', 'sum', 'min', 'max', 'betweenness'):
            raise ValueError('unknown edge score')
        if kind in (None, 'betweenness'):
            allowed.update(('normalized', 'k'))
        if kind != 'betweenness':
            allowed.add('direction')
    if name == 'vertex_score':
        if kind is not None and kind not in _CENTRALITY:
            raise ValueError('unknown vertex score')
        options = ' '.join(_CENTRALITY.values()) if kind is None else _CENTRALITY[kind]
        allowed.update(options.split())
    return allowed


def measure_details(label, directed=False, fields=None, selected=None):
    """Describe the inputs to measure(), including vector defaults and named variants."""
    name, defaults = ALIASES.get(label, (label, {}))
    target = TARGETS.get(label)
    required = [key[1:] for key in _OPTIONS.get(name, '').split()
                if key.startswith('*') and key[1:] != target and key[1:] not in defaults]
    if name in COMPARISONS:
        required.append('reference')
    if directed and name == 'number_spanning_trees':
        required.append('root')
    if name == 'relative_conductance' and fields and 'conductance' in fields:
        required.append('weight_bound')
    if name == 'available_capacity_fraction' and not fields:
        required.append('edge_fields')
    roles = _EDGE_ROLES.get(label, _EDGE_ROLES.get(name, ()))
    # Evaluation supplies the intact graph and needs one scalar per trial.
    scalar = [key for key in required if key != 'reference']
    targets = measure_targets(label)
    info = dict(target=selected if selected in targets else targets[0], targets=targets, required=tuple(required),
                directed=label in DIRECTED, edge_roles=roles)
    if len(targets) > 1:
        info['scalar_one_of'] = targets
    elif target:
        scalar.append(target)
    info['scalar_required'] = tuple(scalar)
    parameters = _parameters(name, defaults.get('kind')) - defaults.keys()
    parameters.update(required)
    role = _reference_role(name, defaults.get('kind'))
    if name == 'vertex_score' and not defaults:
        role = 'strength'
    if role not in (fields or {}):
        parameters.discard('weight_bound')
        if name == 'average_clustering_coefficient':
            parameters.discard('normalized')
    if name in measures:
        parameters.discard('min_gpu_nodes')
        if name != 'average_inverse_distance':
            parameters.discard('ideal_efficiency')
        if name in ('spectral_scaling', 'generalized_robustness_index'):
            parameters.discard('normalized')
    if not directed:
        parameters.difference_update(('direction', 'root', 'connectivity_kind'))
    if name == 'number_spanning_trees':
        if directed:
            parameters.discard('k')
            parameters.difference_update(TRACE_OPTIONS)
        if not fields or 'conductance' not in fields:
            parameters.discard('weight_unit')
    info['parameters'] = tuple(sorted(parameters))
    return info


def saved_options(metadata):
    """Keep pre-consolidation plans replayable under their original result labels."""
    settings = metadata.get('measure_options')
    if 'reference' not in metadata or 'node_fields' in metadata:
        return settings
    settings = dict(settings or {})
    variants = {
        'log_spanning_trees': dict(measure='number_spanning_trees', log=True),
        'normalized_laplacian_connectivity': dict(measure='algebraic_connectivity', laplacian='normalized'),
        'relative_spectral_gap': dict(measure='spectral_gap', relative=True),
        'largest_component_fraction': dict(measure='largest_connected_component', normalized=True),
        'reachable_pair_fraction': dict(measure='reachable_pairs', normalized=True),
        'pair_resistance': dict(measure='effective_resistance')
    }
    for label in set(settings) | {metadata.get('objective')} | set(metadata.get('floors', {})):
        if label in variants:
            settings[label] = {**variants[label], **settings.get(label, {})}
        elif settings.get(label, {}).get('measure') in variants:
            options = settings[label]
            settings[label] = {**options, **variants[options['measure']]}
    return settings


def selections(metrics, options, single=False, inherited=None):
    """Expand inline settings before snapshotting shared iterators or replaying a plan."""
    if not isinstance(metrics, Mapping):
        return metrics, options
    if single and len(metrics) != 1:
        raise ValueError('select exactly one measure')
    if options is not None and not isinstance(options, Mapping):
        raise ValueError('measure_options must map names to option dictionaries')
    settings = dict((inherited or {}) if options is None else options)
    for name, values in metrics.items():
        if not isinstance(name, str) or not isinstance(values, Mapping):
            raise ValueError('inline measures must map names to option dictionaries')
        if options is not None and name in options:
            raise ValueError(f'supply options for {name} only once')
        settings[name] = dict(values)
    return (next(iter(metrics)) if single else list(metrics)), settings


def labeled_measure(name, options, reducers=None):
    """Separate the result key from its measure before resolving aliases or options."""
    if 'measure' not in options:
        return name, options
    from graph_tiger.simulations import _PROCESS_OUTPUTS

    registered = names()
    if (name in registered or name == 'detection_delay' or name in _PROCESS_OUTPUTS
            or name in (reducers or {}) or name.startswith('solver_')):
        raise ValueError(f'a result label cannot replace {name}')
    settings = options.copy()
    metric = settings.pop('measure')
    if not isinstance(metric, str) or metric not in registered:
        raise ValueError('a result label requires a registered graph measure')
    return metric, settings


def resolve(name, options):
    if name not in ALIASES:
        return name, options
    canonical, defaults = ALIASES[name]
    if 'kind' in defaults and 'kind' in options:
        raise ValueError(f"{name} does not support 'kind'")
    for key, value in defaults.items():
        if key in options and options[key] != value:
            raise ValueError(f'{name} requires {key}={value!r}')
    return canonical, {**defaults, **options}


def _arguments(name, options, label, target):
    spec = _OPTIONS.get(name, '').split()
    if '*node' in spec and 'node' in options:
        if options['node'] is None or not isinstance(options['node'], Hashable):
            raise TypeError(f'{label} requires a node identifier')
    for key in spec:
        if key.startswith('*') and key[1:] != target and key[1:] not in options:
            raise TypeError(f"{label} requires you to supply {key[1:]}")
    if '*edge' in spec and 'edge' in options:
        edge = options['edge']
        if isinstance(edge, (str, bytes)) or not isinstance(edge, (Sequence, np.ndarray)) or len(edge) != 2:
            raise TypeError(f'{label} requires an edge with two endpoints')
    if 'kind' in options and not isinstance(options['kind'], str):
        raise TypeError('kind must be a string')
    allowed = _parameters(name, options.get('kind'))
    for key in options:
        if key in ('weight', 'weight_kind', 'distance'):
            raise ValueError('use edge_fields for edge attributes')
        if key not in allowed:
            if key in _KNOWN:
                raise ValueError(f"{label} does not support '{key}' with these options")
            match = get_close_matches(str(key), sorted(allowed or _KNOWN), n=1)
            hint = f" Did you mean '{match[0]}'?" if match else ''
            raise TypeError(f"Unknown parameter '{key}' for {label}.{hint}")


def validate(graph, label, options, fields, backend, target=None):
    """Resolve and validate the requested measure without computing its score."""
    name, options = resolve(label, options)
    # Node identifiers can be numbers too. Only convert calculation settings.
    if any(key in _NUMERIC for key in options):
        options = {k: native_number(v) if k in _NUMERIC else v for k, v in options.items()}
    if name not in DIRECTED or (name == 'subgraph_size' and options.get('kind') in ('truss', 'edge', 'vertex')):
        require_undirected(graph, name)
    if name not in measures and (graph.is_multigraph() or nx.number_of_selfloops(graph)):
        raise ValueError(f'{name} requires a simple graph without loops')
    if not isinstance(backend, str):
        raise TypeError('backend must be a string')
    if backend not in ('auto', 'cpu', 'gpu'):
        raise ValueError("backend must be one of 'auto', 'cpu', or 'gpu'")
    _arguments(name, options, label, target)
    if 'connectivity_kind' in options:
        components(graph, options['connectivity_kind'])
    if 'direction' in options:
        total = (name in _DEGREES or name in ('edge_score', 'conductance', 'boundary_size', 'edge_expansion')
                 or options.get('kind') in ('degree', 'strength'))
        check_direction(graph, options['direction'], total)
    if name == 'number_spanning_trees':
        if graph.is_directed():
            if options.get('root') is None:
                raise ValueError('directed spanning trees require a root')
            if options.get('k', math.inf) != math.inf:
                raise ValueError('directed spanning trees require an exact calculation without k')
        elif 'root' in options:
            raise ValueError('root requires a directed graph')
    for key in ('log', 'diagnostics', 'normalized', 'relative', 'sum_one', 'endpoints', 'shared_capacity'):
        if key in options:
            check_bool(options[key], key)
    for key in _COUNTS:
        if key not in options:
            continue
        value = options[key]
        if value is None and key in ('q', 'min_gpu_nodes'):
            continue
        if key == 'k' and isinstance(value, Real) and value == math.inf and (
                name in measures or options.get('kind') == 'betweenness'):
            continue
        if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)):
            raise TypeError(f'{key} must be an integer')
        if key == 'n_jobs' and value == -1:
            continue
        if key == 'k' and name == 'subgraph_size' and options['kind'] in ('core', 'shell') and value == 0:
            continue
        if value < (0 if key in ('failures', 'min_gpu_nodes') else 1):
            raise ValueError(f'invalid {key} for {name}')
    for key in ('alpha', 'tol', 'stretch'):
        if key not in options:
            continue
        value = options[key]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f'{key} must be a number')
        if not math.isfinite(value) or (key == 'tol' and value <= 0) or (key == 'stretch' and value < 1):
            raise ValueError(f'invalid {key} for {name}')
        if key == 'alpha' and options.get('kind') == 'pagerank' and not 0 <= value < 1:
            raise ValueError('PageRank requires alpha in [0, 1)')
    if name == 'subgraph_size' and options['kind'] not in ('core', 'shell', 'truss', 'vertex', 'edge'):
        raise ValueError('unknown subgraph kind')
    if options.get('kind') == 'truss' and options['k'] < 2:
        raise ValueError('truss requires k >= 2')
    if name == 'disjoint_paths' and options.get('kind', 'vertex') not in ('vertex', 'edge'):
        raise ValueError('unknown path kind')
    if options.get('k') == 1 and len(graph) > 1 and (name == 'average_vertex_betweenness' or
            (name == 'vertex_score' and options['kind'] == 'betweenness')):
        raise ValueError('sample at least two sources for vertex betweenness')
    normalized = options.get('normalized', False)
    pair = name == 'effective_resistance' and ('source' in options or 'target' in options)
    if pair and (options.get('source') is None or options.get('target') is None):
        raise ValueError('pair resistance requires both source and target')
    logged = options.get('log', False)
    if name in TRACE_MEASURES and TRACE_OPTIONS.intersection(options):
        validate_approximation(name, options, graph.is_directed(), backend)
    if name in ('spectral_scaling', 'generalized_robustness_index') and 'approximation' in options:
        if options['approximation'] != 'spectral' or options.get('k', math.inf) == math.inf:
            raise ValueError('spectral scaling and robustness index support spectral truncation with k')
    if pair and options.get('k', math.inf) != math.inf:
        raise ValueError('pair resistance requires an exact calculation without k')
    if logged and options.get('k', math.inf) != math.inf and not {'approximation', 'probes'}.intersection(options):
        raise ValueError('specify approximation explicitly for a log tree count with k')
    if 'weight_unit' in options:
        if not logged or not normalized or 'conductance' not in fields:
            raise ValueError('weight_unit requires normalized weighted log tree counts')
        unit = options['weight_unit']
        if isinstance(unit, bool) or not isinstance(unit, Real) or not math.isfinite(unit) or unit <= 0:
            raise ValueError('weight_unit must be finite and positive')
    laplacian = options.get('laplacian', 'combinatorial')
    if not isinstance(laplacian, str):
        raise TypeError('laplacian must be a string')
    if laplacian not in ('combinatorial', 'normalized'):
        raise ValueError('laplacian must be combinatorial or normalized')
    if normalized and (pair or options.get('relative') or laplacian == 'normalized' or
                       name in ('spectral_scaling', 'generalized_robustness_index') or
                       (name == 'number_spanning_trees' and not logged)):
        raise ValueError(f'normalized=True is not supported for this form of {name}')
    if name == 'available_capacity_fraction' and 'capacity' not in fields:
        raise ValueError('available_capacity_fraction requires a capacity field')
    if name == 'alternative_betweenness' and not target and (options.get('node') is None) == (options.get('edge') is None):
        raise ValueError('alternative_betweenness requires a node or edge for scalar evaluation')
    if backend == 'gpu':
        if graph.is_directed():
            raise ValueError('directed scores require the CPU')
        if name not in _GPU_CAPABLE_MEASURES | {'relative_conductance'} or logged or pair or laplacian == 'normalized':
            raise ValueError(f"measure '{name}' has no GPU implementation and requires the CPU")
        if (('distance' in fields and name in ('average_vertex_betweenness', 'average_edge_betweenness',
                                               'diameter', 'average_distance', 'average_inverse_distance'))
                or ('strength' in fields and name == 'average_clustering_coefficient')):
            raise ValueError('weighted distances, centrality and clustering require the CPU')
    role = _validate_references(name, options)
    if normalized or name == 'relative_conductance':
        if name == 'average_inverse_distance' and options.get('ideal_efficiency') is None:
            raise ValueError('normalized inverse distance requires ideal_efficiency')
        if name == 'average_clustering_coefficient' and options.get('weight_bound') is None:
            raise ValueError('normalized clustering requires weight_bound')
        _normalized(graph, dict(options, normalized=True, edge_fields=fields), role, directed=name in DIRECTED)
    return name, options


def prepare(graph, name, options, fields, backend, reference=None, timeout=None, vectors=False):
    if timeout is not None:
        if isinstance(timeout, bool) or not isinstance(timeout, Real):
            raise TypeError('timeout must be a number of seconds')
        if not 0 <= timeout < math.inf:
            raise ValueError('timeout must be finite and nonnegative')
    if not isinstance(name, str):
        raise TypeError('measure must be a name')
    if name not in measures and name not in names():
        raise ValueError("measure '{}' is not implemented".format(name))
    if name in COMPARISONS and reference is None:
        raise TypeError(f'{name} requires a reference graph')
    target = TARGETS.get(name) if vectors and not {'node', 'edge'}.intersection(options) else None
    name, options = validate(graph, name, options, fields, backend, target)
    if not vectors and options.get('diagnostics'):
        raise ValueError('diagnostics require a direct measure call, experiments need scalar scores')
    return name, options


def _pairs(graph):
    if graph.is_directed():
        return sum(len(nx.descendants(graph, u)) for u in graph)
    return sum(len(c) * (len(c) - 1) // 2 for c in nx.connected_components(graph))


def _comparison(graph, reference, name, fields):
    if name == 'resistance_decrease':
        return _resistance_decrease(reference, graph, fields)
    elif graph.is_directed() and name in ('reachable_pair_retention', 'reference_pair_fraction'):
        # Paths may cross new sites. Only endpoints in the original population count.
        retained = name == 'reachable_pair_retention'
        count = total = 0
        for u in reference:
            targets = nx.descendants(reference, u) if retained else reference
            total += len(targets) if retained else len(reference) - 1
            if u in graph:
                count += len(nx.descendants(graph, u).intersection(targets))
        return _Ratio(count, total) if total else (None if retained else 0.)
    elif name == 'reachable_pair_retention':
        total = _pairs(reference)
        base = {v: i for i, component in enumerate(nx.connected_components(reference)) for v in component}
        connected = 0
        for component in nx.connected_components(graph):
            counts = {}
            for v in component:
                if v in base:
                    connected += counts.get(base[v], 0)
                    counts[base[v]] = counts.get(base[v], 0) + 1
        value = _Ratio(connected, total) if total else None
    elif name == 'reference_pair_fraction':
        total = len(reference) * (len(reference) - 1) // 2
        reached = 0
        for component in nx.connected_components(graph):
            count = sum(v in reference for v in component)
            reached += count * (count - 1) // 2
        value = _Ratio(reached, total) if total else 0.
    elif name == 'reference_efficiency_ratio':
        scale = distance_scale(fields.get('distance'), reference, graph)

        def efficiency_sum(network):
            network, _ = _in_bound_units(network, {'edge_fields': fields}, 'distance', scale)
            return sum(1 / d for u in reference if u in network
                       for v, d in nx.single_source_dijkstra_path_length(network, u, weight=fields.get('distance')).items()
                       if d and v in reference)

        original = efficiency_sum(reference)
        value = efficiency_sum(graph) / original if original else None
    elif name == 'operating_edge_fraction':
        count = sum(graph.has_edge(u, v) for u, v in reference.edges())
        value = _Ratio(count, reference.number_of_edges()) if reference.number_of_edges() else None
    elif name == 'available_capacity_fraction':
        key = fields['capacity']
        installed = available = 0
        for u, v, data in reference.edges(data=True):
            capacity = exact_number(data[key])
            installed += capacity
            if graph.has_edge(u, v):
                available += min(capacity, exact_number(graph[u][v][key]))
        value = _Ratio(available, installed) if installed else None
    elif name == 'operating_fraction':
        value = _Ratio(len(set(graph) & set(reference)), len(reference)) if reference else None
    return value


def calculate(graph, name, options, fields, backend, seed, raw, reference, cache):
    """Share grouped results only within one observation of one graph."""
    if name in measures:
        if name == 'generalized_robustness_index' and 'k' not in options:
            options = dict(options, k=math.inf)
        # Keep normalized counts exact through search, without changing the direct measure API.
        divisor = None
        if raw and options.get('normalized') and len(graph) > 1 and name in (
                'largest_connected_component', 'node_connectivity', 'edge_connectivity'):
            divisor = len(graph) if name == 'largest_connected_component' else len(graph) - 1
            options = dict(options, normalized=False)
        value = measures[name](graph, raw=raw, backend=backend, seed=seed, edge_fields=fields, **options)
        return _Ratio(value, divisor) if divisor else value
    if name in _DEGREES:
        weights = fields if name.startswith('weighted_') else {}
        return _degree_score(graph, _DEGREES[name], weights, **options)
    if name in DEMAND:
        key = ('delivery', id(options))
        if key not in cache:
            cache[key] = _delivery(graph, edge_fields=fields, **options)
        return cache[key][name]
    if name in ROUTES:
        key = ('routes', options.get('block_size', 256), options.get('stretch', 1.5))
        if key not in cache:
            cache[key] = _pair_service(reference, graph, fields, **options)
        return cache[key][name]
    if name in COMPARISONS:
        return _comparison(graph, reference, name, fields)
    if name == 'edge_expansion' and graph.is_directed():
        from graph_tiger.structure import _cut_ratio
        if not graph:
            return None
        return _cut_ratio(graph, None, options.get('limit', 16), fields, options.get('direction', 'total'), True)
    if name in CUTS:
        limit = options.get('limit', 16)
        if not graph:
            return None
        if limit not in cache:
            cache[limit] = cut_indices(graph, limit=limit, edge_fields=fields)
        value = cache[limit][name]
        return _Ratio(value, len(graph)) if options.get('normalized') else value
    if name in structural_scores:
        if name == 'specified_pair_reachability':
            return _specified_pair_reachability(graph, **options)
        if name == 'vertex_score' and 'node' not in options:
            if options['kind'] == 'betweenness':
                options = dict(options, seed=seed)
            return _vertex_scores(graph, fields, **options)
        if name == 'edge_score' and 'edge' not in options:
            return _betweenness(graph, fields, False, seed=seed,
                                **{key: value for key, value in options.items() if key != 'kind'})
        if name == 'eccentricity' and 'node' not in options:
            return {v: structural_scores[name](graph, v, edge_fields=fields, **options) for v in graph}
        if name == 'triangle_support' and 'edge' not in options:
            return {e: structural_scores[name](graph, e, **options) for e in graph.edges}
        if name in ('vertex_score', 'edge_score', 'alternative_betweenness', 'eccentricity',
                    'modularity', 'boundary_size', 'conductance', 'weighted_transitivity', 'radius'):
            options = dict(options, edge_fields=fields)
        if name == 'alternative_betweenness' or options.get('kind') == 'betweenness':
            options = dict(options, seed=seed)
        return structural_scores[name](graph, **options)
    if name == 'relative_conductance':
        options = dict(options, normalized=True, edge_fields=fields)
        _normalized(graph, options, 'conductance')
        scaled, roles = _in_bound_units(graph, options, 'conductance')
        total = measures['effective_resistance'](scaled, raw=True, edge_fields=roles, backend=backend)
        return (len(graph) - 1) / total if len(graph) > 1 and math.isfinite(total) else None
    n = len(graph)
    if name == 'reachable_pairs':
        count = _pairs(graph)
        pairs = n * (n - 1) if graph.is_directed() else n * (n - 1) // 2
        return _Ratio(count, pairs) if options.get('normalized') and n > 1 else count
    if name == 'component_count':
        count = sum(1 for _ in components(graph, options.get('connectivity_kind', 'weak')))
        if options.get('normalized'):
            return _Ratio(count - 1, n - 1) if n > 1 else None
        return count
    if name in ('bridges', 'articulation_points'):
        count = sum(1 for _ in (nx.bridges(graph) if name == 'bridges' else nx.articulation_points(graph)))
        if options.get('normalized'):
            population = graph.number_of_edges() if name == 'bridges' else n
            return _Ratio(count, population) if population else None
        return count
    raise ValueError(f'unknown graph measure {name}')
