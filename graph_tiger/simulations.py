import logging
import os
import random
import warnings
from copy import copy, deepcopy
from functools import cached_property, wraps
from inspect import signature
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.spatial import cKDTree
from matplotlib.lines import Line2D
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap

from graph_tiger._direction import (COMPONENT_SCORES, DEGREE_POLICIES, RANK_POLICIES,
                                    check_direction, policy_method)
from graph_tiger._edge_fields import check_edge_attributes, require_graph, require_undirected, validated_graph
from graph_tiger._parallel import restore_labels, simulation_batches, simulation_workers, trace_labels
from graph_tiger._validation import check_backend, check_bool, check_seed, integer, native_number, reported_number
from graph_tiger.measures import _run_score, _positive_reference, _validate_references
from graph_tiger.utils import get_sparse_graph


def _model(output, roles=(), outcomes=(), required=(), parameters=(), timeline=True, **options):
    return dict(default_output=output, edge_roles=roles, outcomes=outcomes, required=required, parameters=parameters,
                standalone=output is not None, timeline=timeline, directed=True, **options)


_EPIDEMIC = ('infected_count', 'infected_fraction', 'recovered_count', 'recovered_fraction',
             'prevalence', 'peak_infected')
_INFLUENCE = ('active_count', 'active_fraction')
_DISEASE_NAMES = dict(transmission='b', recovery='d', initial_fraction='c')
_DISEASE_INPUTS = ('infected',) + tuple(_DISEASE_NAMES.values())
_COUPLING = ('dependencies', 'solver')
_POLICY_NAMES = dict(attack_budget='k_a', defense_budget='k_d', metric='robust_measure', attack_samples='attack_approx')
_INTERVENTION = ('recalculate', 'direction', 'edge_attributes')
_ROUTING_INPUTS = ('r', 'trips', 'c', 'load_seed')
_MODELS = {
    'attack': _model('largest_connected_component', timeline=False, attack_budget=50),
    'defense': _model('largest_connected_component', timeline=False, attack_budget=0),
    'SIS': _model('infected_count', ('probability',), _EPIDEMIC, parameters=_DISEASE_INPUTS),
    'SIR': _model('recovered_count', ('probability',), _EPIDEMIC, parameters=_DISEASE_INPUTS),
    'independent_cascade': _model('active_count', ('probability',), _INFLUENCE, parameters=('seeds', 'probability')),
    'competitive_cascade': _model('active_count', ('probability',), _INFLUENCE, ('message_seeds',),
                                  parameters=('message_seeds', 'probability', 'tracked_state', 'tie_break', 'priority')),
    'linear_threshold': _model('active_count', ('strength',), _INFLUENCE, parameters=('seeds', 'threshold')),
    'voter': _model('active_count', ('strength',), _INFLUENCE, ('initial_state',),
                    parameters=('initial_state', 'tracked_state')),
    'motter_lai': _model('largest_connected_component', ('distance',), parameters=_ROUTING_INPUTS, attack_budget=10),
    'legacy_redistribution': _model('largest_connected_component', ('distance',), parameters=('l', 'r', 'c', 'load_seed'),
                                    timeline=False, attack_budget=10),
    'local_load_sharing': _model('largest_connected_component', ('strength', 'capacity'),
                                 ('lost_load', 'served_load', 'pending_load'), attack_budget=10,
                                 parameters=('r', 'beta', 'allocation', 'initial_load', 'capacities',
                                             'initial_failures', 'overload_tolerance', 'direction')),
    'crucitti': _model('network_efficiency', ('efficiency',),
                       ('network_efficiency', 'original_pair_efficiency'), parameters=_ROUTING_INPUTS, attack_budget=10),
    'lateral_movement': _model('reached', outcomes=('reached', 'compromised_count', 'caught'),
                               parameters=('method', 'hygiene', 'credentials', 'source', 'targets', 'steal', 'detection')),
    'coupled': _model(None, parameters=_COUPLING, one_of=_COUPLING)
}
_PROCESS_OUTPUTS = {'detected_at'}.union(*(info['outcomes'] for info in _MODELS.values()))


def _models(timeline=False):
    """Resolve model classes lazily because each class imports Simulation."""
    from graph_tiger.attacks import Attack
    from graph_tiger.cascading import Cascading
    from graph_tiger.defenses import Defense
    from graph_tiger.diffusion import Diffusion
    from graph_tiger.influence import Influence
    from graph_tiger.lateral import LateralMovement

    models = dict(attack=Attack, defense=Defense, lateral_movement=LateralMovement)
    for cls in (Diffusion, Influence, Cascading):
        models.update(dict.fromkeys(cls.models, cls))
    if timeline:
        from graph_tiger.evaluation import _Coupling
        models = {key: cls for key, cls in models.items() if _MODELS[key]['timeline']}
        models['coupled'] = _Coupling
    return models


def _budget_report(requested, attempts, blocked=0):
    """Count attempts separately from interventions that took effect."""
    return dict(requested_budget=int(requested), attempts=attempts, applied_budget=attempts - blocked,
                blocked_count=blocked)


def _attack_budget(graph, model, method='degree'):
    from graph_tiger.attacks import get_attack_category

    limit = _MODELS[model]['attack_budget']
    if graph is None or method is None:
        return limit
    if isinstance(graph, _PreparedGraph):
        graph = graph.graph
    available = graph.size() if get_attack_category(method) == 'edge' else len(graph)
    return min(limit, available)


def _simulation_details(model, cls, graph, timeline=False):
    info = _MODELS[model].copy()
    if model == 'linear_threshold' and graph is not None and any('threshold' not in graph.nodes[v] for v in graph):
        info['required'] = ('threshold',)
    if model == 'lateral_movement' and graph is not None and len(graph) == 1:
        info['required'] = ('source',)
    if timeline:
        if model != 'coupled':
            info['parameters'] += _COUPLING
        if 'attack_budget' in info:
            info.pop('attack_budget')
            info['parameters'] = tuple(k for k in info['parameters'] if k not in ('initial_failures', 'c', 'load_seed'))
    elif 'attack_budget' in info:
        info['attack_budget'] = _attack_budget(graph, model)
        info['parameters'] += ('attack', 'defense', 'measure_options')
        info['parameters'] += tuple(key for key in _INTERVENTION if key not in info['parameters'])
    elif model in ('SIS', 'SIR'):
        info['parameters'] += ('diffusion', 'method', 'k') + _INTERVENTION
    if model != 'coupled':
        # Derive model-specific names from the same aliases used by the constructor.
        aliases = cls._aliases
        names = {alias: key for key, alias in aliases.items()
                 if key not in Simulation._aliases and (not timeline or alias in info['parameters'])}
        if names:
            info['parameters'] = tuple(names.values()) + info['parameters']
            info['aliases'] = names
    return info


def _fraction(count, population):
    return count / population if population else None


def _default_output(model, normalized=False):
    name = _MODELS[model]['default_output']
    if normalized and name and name.endswith('_count'):
        return name[:-6] + '_fraction'
    return name


def _timeline_output(events):
    """Return the registered score of a single process."""
    models = [event['start'] for event in events if 'start' in event]
    if len(models) != 1 or models[0] not in _MODELS or not _MODELS[models[0]]['timeline']:
        raise ValueError('process requires one timeline model in each scenario')
    output = _default_output(models[0])
    if output is None:
        raise ValueError('choose an explicit metric when the process has no default output')
    return output


def _process_metric(name, cases, settings, reducers):
    """Expand the process shorthand without replacing an existing result label."""
    if not isinstance(name, str) or name != 'process' or name in (reducers or {}):
        return name
    if settings is not None and name in settings:
        if settings[name] != {}:
            return name
        # Inline selections use an empty options dictionary on the private snapshot.
        settings.pop(name)
    outputs = {_timeline_output(case.get('timeline', [])) for case in cases}
    if len(outputs) != 1:
        raise ValueError('choose an explicit metric when scenarios have no common process output')
    return outputs.pop()


def _parameters(options, aliases):
    """Translate before binding defaults so an explicit duplicate is always an error."""
    for key, name in aliases.items():
        if key in options:
            if name in options:
                raise TypeError(f'supply only one of {key} and {name}')
            options[name] = options.pop(key)
    return options


def _check_parameters(model, supplied, allowed):
    for key in supplied:
        if key not in allowed:
            raise ValueError(f'{key} is not a parameter of {model}')


def _simulation_options(init):
    params = signature(init)

    @wraps(init)
    def initialize(self, *args, **kwargs):
        self._default_raw = kwargs.pop('_default_raw', False)
        self._trial_seed = kwargs.pop('_trial_seed', None)
        explicit_budget = 'attack_budget' in kwargs
        _parameters(kwargs, self._aliases)
        # Bind without defaults so explicit positional and keyword inputs follow the same rules.
        supplied = params.bind(self, *args, **kwargs).arguments
        if 'model' in params.parameters:
            model = supplied.get('model', params.parameters['model'].default)
            if model in self.models:
                keys = supplied.keys() - {'self', 'graph', 'model', 'runs', 'steps', 'kwargs'}
                if 'c' in kwargs:
                    keys.add('c')
                _check_parameters(model, sorted(keys), _MODELS[model]['parameters'])
                if supplied.get('capacities') is not None and 'r' in keys:
                    raise ValueError('supply capacities or r, not both')
                if supplied.get('initial_failures') is not None:
                    if kwargs.get('attack') is not None or kwargs.get('k_a'):
                        raise ValueError('initial_failures replaces the attack and attack_budget')
                    kwargs['attack'] = None
                    kwargs.setdefault('k_a', 0)
                if 'beta' in keys and supplied.get('allocation', 'degree') != 'degree':
                    raise ValueError("beta requires allocation='degree'")
                if supplied.get('priority') is not None and supplied.get('tie_break') != 'priority':
                    raise ValueError("priority requires tie_break='priority'")
        if 'attack_budget' in self._aliases:
            supplied.update(kwargs)
            for key, default in [('attack', 'id_node'), ('defense', None)]:
                budget = key + '_budget'
                name = self._aliases[budget]
                # Attack.steps can also request an undisturbed observation window.
                if name == 'steps' and not explicit_budget:
                    continue
                count = supplied.get(name, 0)
                if supplied.get(key, default) is None and integer(count) and count > 0:
                    raise ValueError(f'specify {key} when {budget} is positive')
        init(self, *args, **kwargs)
        for key in ('attack', 'defense'):
            budget = key + '_budget'
            if kwargs.get(key) is not None and self.prm[self._aliases[budget]] == 0:
                warnings.warn(f'{key} {kwargs[key]!r} is disabled because {budget}=0', stacklevel=2)
    return initialize


class _PreparedGraph:
    """An explicit snapshot shared by simulations in a parameter sweep."""

    def __init__(self, graph):
        require_graph(graph)
        self.graph = nx.freeze(graph.copy())
        self.contacts = None
        self.cascade_load = None


def _positions(graph):
    positions = nx.get_node_attributes(graph, 'pos')
    if len(positions) == len(graph) and all(len(p) == 2 for p in positions.values()):
        return positions
    return None


def _layout(graph, strength=None):
    """Use supplied coordinates first, then a well-separated automatic layout."""

    positions = _positions(graph)
    if positions is not None:
        return positions
    n = len(graph)
    if n < 3:
        return nx.circular_layout(graph)

    # Avoid sparse eigensolver failures on large or edgeless graphs. A
    # collapsed spectral layout can hide an entire component behind a point.
    if n < 500 and graph.size():
        for layout in (nx.spectral_layout, nx.spring_layout):
            options = {'seed': 17} if layout is nx.spring_layout else {}
            positions = layout(graph, weight=strength, **options)
            points = np.asarray(list(positions.values()))
            span = np.ptp(points, axis=0).max()
            separation = .04 if layout is nx.spectral_layout else .012
            if span and not cKDTree(points).query_pairs(separation * span):
                return positions

    # Place sites along a spiral in breadth-first order. This keeps adjacent
    # layers near one another without putting whole rows on the same edge.
    network = graph.to_undirected(as_view=True) if graph.is_directed() else graph
    order = {}
    for v in network:
        if v not in order:
            order[v] = None
            order.update((u, None) for _, u in nx.bfs_edges(network, v))
    radius = np.sqrt(np.arange(n))
    angle = 2 * np.sqrt(np.pi) * radius
    points = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    return dict(zip(order, points))


def _frame_limits(ax, positions):
    """Use identical physical limits even when a boundary link disappears."""

    if positions:
        points = np.asarray(list(positions.values()), dtype=float)
        low, high = points.min(axis=0), points.max(axis=0)
        margin = .06 * (max(high - low) or 1.)
        ax.set_xlim(low[0] - margin, high[0] + margin)
        ax.set_ylim(low[1] - margin, high[1] + margin)
    ax.set_aspect('equal', adjustable='box')
    ax.set_axis_off()


def _model_name(name):
    return name if name in ['SIS', 'SIR'] else name.replace('_', ' ').title()


def _bundle(graph, positions):
    if not graph.size():
        return None
    try:
        from datashader.bundling import hammer_bundle
    except ImportError as exc:
        raise ImportError("edge bundling requires the 'visualization' extra") from exc

    # Datashader joins endpoints to the position table by row index.
    index = {node: i for i, node in enumerate(graph)}
    points = pd.DataFrame([positions[node] for node in graph], columns=['x', 'y'])
    if (points.max() == points.min()).any():
        return None
    edges = [(index[u], index[v]) for u, v in graph.edges()]
    return hammer_bundle(points, pd.DataFrame(edges, columns=['source', 'target']))


def _draw_arrows(ax, points, color, opacity):
    # Bundles are NaN-separated polylines. Offset arrowheads so reverse arcs remain visible.
    arrows = []
    start = 0
    for end in np.r_[np.flatnonzero(np.isnan(points[:, 0])), len(points)]:
        line = points[start:end]
        start = end + 1
        if len(line) < 2:
            continue
        segments = np.diff(line, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        distance = np.cumsum(lengths)
        if distance[-1] > 0:
            offset = .7 * distance[-1]
            i = np.searchsorted(distance, offset)
            tangent = segments[i] / lengths[i]
            x, y = line[i + 1] - (distance[i] - offset) * tangent
            arrows.append((x, y, *tangent))
    if arrows:
        ax.quiver(*zip(*arrows), angles='xy', units='inches', scale=8, width=.02, pivot='mid',
                  color=color, alpha=opacity, zorder=1.5)


def plot_timeline(report, path, case=0, trial=0, steps=None):
    """Save selected event snapshots from evaluate(..., trace='graph').

    :param report: evaluation result, including a replayed optimization plan
    :param path: output file, for example a PDF or PNG
    :param case: scenario index
    :param trial: realization index within that scenario
    :param steps: event indices, default first, middle and last
    :return: None. Saves a figure to path.
    """

    record = report['cases'][case]
    history = record.get('trials', [record])[trial]['trace']
    if not history or 'graph' not in history[0]:
        raise ValueError("use trace='graph' or 'both' to plot event snapshots")
    indices = sorted({0, len(history) // 2, len(history) - 1}) if steps is None else list(steps)
    if not indices:
        raise ValueError('choose at least one event')
    union = nx.Graph()
    for event in history:
        union.update(event['graph'])
    pos = _layout(union, report['edge_fields'].get('strength'))
    cols = min(len(indices), 3)
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.8 * rows + .5), squeeze=False)
    try:
        for ax in axes.flat[len(indices):]:
            ax.set_visible(False)
        for ax, i in zip(axes.flat, indices):
            event = history[i]
            graph = event['graph']
            nx.draw_networkx_edges(graph, pos, ax=ax, edge_color='#80939e')
            nx.draw_networkx_nodes(union, pos, ax=ax, node_size=65,
                                   node_color=['#16776e' if v in graph else '#d7dce0' for v in union])
            ax.set_title('Event {} · time {}\n{} nodes · {} links'.format(
                i, event['time'], len(graph), graph.size()))
            _frame_limits(ax, pos)
        fig.suptitle('Operating sites in teal · unavailable sites in gray', fontsize=10)
        # Reserve space for the key above the two-line panel titles.
        fig.tight_layout(rect=(0, 0, 1, 1 - .4 / fig.get_figheight()))
        fig.savefig(path)
    finally:
        plt.close(fig)


class Simulation:
    """
    Share repeated runs, seeding and plotting across simulation classes.

    :param graph: NetworkX graph with directions supported by the selected model
    :param runs: positive number of independent realizations to average
    :param steps: nonnegative transition count. Time zero adds one observation.
    :param n_jobs: CPU workers for repetitions (1 for serial, -1 for all CPUs or 'auto' for a model-based estimate)
    :param normalized: use the selected measure's normalization or return population fractions for counts
    :param measure_options: options keyed by robust_measure, as in evaluate
    :param kwargs: optional parameters to change visualization settings
    """
    _aliases = dict(trials='runs')
    _logger = logging.getLogger(__name__)
    _policy_aliases = dict(_aliases, **_POLICY_NAMES)
    _allows_directed = False

    def __init__(self, graph, runs, steps, **kwargs):
        self._prepared = graph if isinstance(graph, _PreparedGraph) else None
        source = self._prepared.graph if self._prepared else graph
        require_graph(source)
        if not self._allows_directed:
            require_undirected(source, type(self).__name__)
        self.graph_og = source if self._prepared else source.copy()
        self.graph = self.graph_og if self._prepared else graph
        self._record_history = True
        self._budgets = None

        self.prm = {
            'runs': runs,
            'steps': steps,

            'seed': 1,
            'n_jobs': 1,
            'max_val': 1,

            'gif_animation': False,
            'gif_snaps': False,
            'plot_transition': False,

            'edge_style': None,
            'node_style': None,
            'fa_iter': 200
        }

        if 'weight' in kwargs or 'weight_kind' in kwargs:
            raise ValueError('use edge_fields for edge attributes')
        self.graph_og, self.edge_fields = validated_graph(self.graph_og, kwargs.get('edge_fields'))
        self.prm.update({key: value for key, value in kwargs.items() if key in self.prm})

        self.prm['seed'] = check_seed(self.prm['seed'])
        for key in ('gif_animation', 'gif_snaps', 'plot_transition'):
            check_bool(self.prm[key], key)
        if not integer(runs) or runs <= 0:
            raise ValueError('runs must be a positive integer')
        if not integer(steps) or steps < 0:
            raise ValueError('steps must be a nonnegative integer')

        for key in ('k_a', 'k_d'):
            count = kwargs.get(key, 0)
            if not integer(count) or count < 0:
                raise ValueError(key + ' must be a nonnegative integer')
        simulation_workers(self.prm['n_jobs'], kwargs.get('backend', 'cpu'), self.graph, runs, steps)
        self.sim_info = defaultdict()

        self._reset_rng = np.random.RandomState(self.prm['seed'])
        self._run_seed = self.prm['seed']
        self.random = random.Random(self.prm['seed'])
        self.rng = np.random.RandomState(self.prm['seed'])

    def _set_options(self, options, policy=None):
        """Check model-specific keywords once the subclass has supplied its defaults."""
        shared = {'edge_fields', 'edge_attributes', '_prepare_plots', 'measure_options', 'normalized',
                  'raw', 'weight_bound', 'ideal_efficiency', 'direction', 'connectivity_kind'}
        if policy is not None:
            self.prm['recalculate'] = False
        for key in options:
            if key not in self.prm and key not in shared:
                raise TypeError(f"Unknown parameter '{key}' for {type(self).__name__}")
        self.prm.update(options)
        # Widen scalar settings before computing counts or comparing random draws.
        for key in ('runs', 'steps', 'k_a', 'k_d', 'b', 'c', 'd', 'l', 'r', 'beta', 'overload_tolerance',
                    'probability', 'steal', 'detection', 'k', 'attack_approx', 'min_gpu_nodes', 'n_jobs'):
            if key in self.prm:
                self.prm[key] = native_number(self.prm[key])
        if 'backend' in self.prm:
            check_backend(self.prm['backend'], self.prm.get('min_gpu_nodes'))
        if options.get('edge_attributes') is not None:
            from graph_tiger.defenses import get_defense_category
            edits = self.prm.get('k_d') and get_defense_category(self.prm['defense']) == 'edge'
            added = self.prm.get('diffusion') == 'max' and self.prm.get('k')
            check_edge_attributes(options['edge_attributes'], edits or added, strict=True)
        if 'recalculate' in options:
            policy_method(self.prm[policy], options['recalculate'])
        if 'robust_measure' in self.prm:
            from graph_tiger._metrics import selections
            from graph_tiger.attacks import get_attack_category, _check_attack_samples
            from graph_tiger.defenses import get_defense_category

            for key, category in [('attack', get_attack_category), ('defense', get_defense_category)]:
                method = self.prm[key]
                if method is not None and category(method) is None:
                    raise ValueError(f"unknown {key} method {method!r}")
            _check_attack_samples(self.graph_og, policy_method(self.prm['attack']), self.prm.get('attack_approx'))
            self.prm['robust_measure'], self.prm['measure_options'] = selections(
                self.prm['robust_measure'], self.prm.get('measure_options'), single=True)
        if self.prm.get('measure_options') is not None:
            from graph_tiger.evaluation import _snapshot

            # Read shared iterators once, before the model or a score consumes them.
            self.prm = _snapshot(self.prm)
        if options.get('direction') is not None:
            methods = set()
            if self.prm.get('k_a', 1) and self.prm.get('initial_failures') is None:
                methods.add(self.prm.get('attack'))
            if self.prm.get('k_d'):
                methods.add(self.prm.get('defense'))
            if self.prm.get('diffusion') and self.prm.get('k'):
                methods.add(self.prm.get('method'))
            methods = {policy_method(method) for method in methods}
            local = self.prm.get('model') == 'local_load_sharing'
            if not local and not methods.intersection(DEGREE_POLICIES | RANK_POLICIES):
                raise ValueError('direction requires a directional policy or local load sharing')
            check_direction(self.graph_og, options['direction'], not methods.intersection(RANK_POLICIES))

    def _policy_direction(self, key):
        if policy_method(self.prm[key]) in DEGREE_POLICIES | RANK_POLICIES:
            return self.prm.get('direction')

    def _configure_measure(self, counts=False):
        """Validate fixed references on the intact graph, before any policy edits."""
        name = None if counts else self.prm['robust_measure']
        settings = self.prm.get('measure_options')
        if settings is None:
            settings = {}
        if (not isinstance(settings, dict) or (counts and settings) or set(settings) - {name}
                or not isinstance(settings.get(name, {}), dict)):
            raise ValueError('supply measure_options keyed by the selected robust_measure')
        options = settings.get(name, {}).copy()
        if 'measure' in options:
            from graph_tiger._metrics import labeled_measure

            self._result_label = name
            name, options = labeled_measure(name, options)
            self.prm['robust_measure'] = name
        if 'connectivity_kind' in self.prm:
            if name not in COMPONENT_SCORES:
                raise ValueError('connectivity_kind requires a component measure')
            if 'connectivity_kind' in options:
                raise ValueError('supply connectivity_kind only once')
            options['connectivity_kind'] = self.prm['connectivity_kind']
        self.connectivity_kind = options.get('connectivity_kind', 'weak')
        for key in ('normalized', 'weight_bound', 'ideal_efficiency', 'raw'):
            if key in self.prm:
                if key in options:
                    raise ValueError(f'supply {key} only once')
                options[key] = self.prm[key]
        self.measure_options = options
        self.normalized = options.get('normalized', False)
        check_bool(self.normalized, 'normalized')
        if counts:
            if set(options) - {'normalized'}:
                raise ValueError('population counts accept only normalized')
        elif name == 'network_efficiency' and self.prm.get('model') == 'crucitti':
            if set(options) - {'normalized', 'ideal_efficiency'}:
                raise ValueError('Crucitti efficiency accepts only normalized and ideal_efficiency')
            _validate_references('average_inverse_distance', options)
            if self.normalized:
                self.ideal_efficiency = _positive_reference(options.get('ideal_efficiency'), 'ideal_efficiency')
        else:
            from graph_tiger._metrics import prepare
            from graph_tiger.measures import measures

            check_bool(options.get('raw', False), 'raw')
            if 'n_jobs' in options:
                raise ValueError('supply n_jobs at the top level')
            settings = {key: value for key, value in options.items() if key not in ('raw', 'timeout')}
            self._score, self._options = prepare(self.graph_og, name, settings, self.edge_fields,
                                                 self.prm['backend'], self.graph_og, options.get('timeout'))
            if self._score in measures and self.prm['min_gpu_nodes'] is not None:
                self._options.setdefault('min_gpu_nodes', self.prm['min_gpu_nodes'])

    def _measure(self, graph):
        """Use the intact network as the reference for each observation."""
        value = _run_score(graph, self._score, self._options, self.edge_fields, self.prm['backend'],
                           self._run_seed, self.measure_options.get('raw', self._default_raw), self.graph_og, {},
                           self.measure_options.get('timeout'))
        return reported_number(value)

    def _count_series(self, counts):
        if self.normalized:
            return [_fraction(value, len(self.graph_og)) for value in counts]
        return counts

    def _prepare_plots(self):
        if self.prm['plot_transition'] or self.prm['gif_animation']:
            self.node_pos, self.edge_pos = self.get_graph_coordinates()

        # Reused timeline workers may outlive their original working directory.
        self.save_dir = os.path.join('plots', self.get_plot_title(self.prm['steps']))
        if self.prm.get('_prepare_plots', True):
            self.save_dir = os.path.abspath(self.save_dir)

    def _plot_path(self, *parts):
        """Create a directory only when a figure is about to be written."""
        path = os.path.join(self.save_dir, *parts)
        if self.prm.get('_prepare_plots', True):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    @staticmethod
    def prepare_graph(graph):
        """Snapshot a NetworkX graph for repeated simulations on one topology.

        Pass the returned object as the graph argument to a simulation class.
        Diffusion reuses contacts and CPU cascades reuse matching intact loads.
        Prepare a new snapshot after changing the input graph or its attributes.

        :param graph: NetworkX graph to snapshot before repeating an experiment
        :return: prepared topology accepted in place of graph by simulation constructors
        """
        return _PreparedGraph(graph)

    @cached_property
    def sparse_graph(self):
        """Return the original adjacency matrix, building it only on first access.

        :return: cached SciPy CSR adjacency matrix of shape (n, n)
        """
        return get_sparse_graph(self.graph_og, self.edge_fields)

    def begin_reset(self):
        """
        Start the next reproducible simulation run.

        :return: None. Advances the seed and resets local generators.
        """

        seed = int(self._reset_rng.randint(0, np.iinfo(np.int32).max))
        if self._trial_seed is not None:
            seed, self._trial_seed = self._trial_seed, None
        self._run_seed = seed
        self._random_offset = 0
        self.random = random.Random(seed)
        self.rng = np.random.RandomState(seed)

    def _reserve_draws(self, count):
        """Reserve distinct random counters until the next reset."""

        offset = self._random_offset
        self._random_offset += count
        return offset

    def get_random_seed(self):
        """
        Return the next reproducible seed for a child operation.

        :return: nonnegative integer seed
        """

        return int(self.rng.randint(0, np.iinfo(np.int32).max))

    def child_class(self):
        """
        Identify the simulation class used for plotting.
        :return: string
        """
        return self.__class__.__name__

    def get_graph_coordinates(self):
        """
        Reuse complete node positions from pos, or compute a layout for all frames.

        :return: tuple of node positions and bundled edge coordinates. The second item
            is None for straight edges.
        """
        edge_pos = None

        node_pos = _positions(self.graph)

        # node positions
        if self.prm['node_style'] == 'force_atlas' and node_pos is None and self.graph.size():
            try:
                from fa2 import ForceAtlas2
            except ImportError as exc:
                raise ImportError("ForceAtlas2 layout requires the 'visualization' extra") from exc

            force = ForceAtlas2(outboundAttractionDistribution=True, edgeWeightInfluence=0, scalingRatio=6.0, verbose=False)
            node_pos = force.forceatlas2_networkx_layout(self.graph, pos=None, iterations=self.prm['fa_iter'])

        elif node_pos is None:
            node_pos = _layout(self.graph, self.edge_fields.get('strength'))

        if self.prm['edge_style'] == 'bundled':
            edge_pos = _bundle(self.graph, node_pos)

        return node_pos, edge_pos

    def plot_results(self, results):
        """
        Save a plot of the supplied trajectory.

        :param results: ordered simulation values including the initial observation
        :return: None. Writes a trajectory figure.
        """
        if self.child_class() == 'Diffusion':
            label = 'Infected fraction' if self.prm['model'] == 'SIS' else 'Recovered fraction'
            self._plot_series(results, label, True)
        else:
            measure = self.prm['robust_measure']
            fraction = measure == 'largest_connected_component'
            self._plot_series(results, 'Largest component fraction' if fraction else measure, fraction)

    def _plot_series(self, results, label, fraction):
        values = list(results)
        if fraction and self.graph_og and not self.normalized:
            values = [v / len(self.graph_og) if v is not None else None for v in values]
        fig = plt.figure(figsize=(6.4, 4.8))
        try:
            line, = plt.plot(values)
            if len(values) == 1 or None in values:
                line.set_marker('o')
            if self.child_class() == 'Diffusion' and self.prm['diffusion'] is None:
                line.set_label('Effective strength: {}'.format(self.get_effective_strength()))
                plt.legend()
            if fraction:
                plt.ylim(0, 1)
            plt.xlabel('Steps')
            plt.ylabel(label)
            plt.title(_model_name(self.prm.get('model', self.child_class())))
            fig.tight_layout()
            plt.savefig(self._plot_path(self.get_plot_title(self.prm['steps']) + '_results.pdf'))
        finally:
            plt.close(fig)

    def get_plot_title(self, step):
        """
        Build a filename stem from the model settings and step.

        :param step: the current simulation iteration
        :return: title string
        """
        if self.child_class() == 'Diffusion':
            title = '{}_epidemic--step={},diffusion={},method={},k={}'.format(self.prm['model'], step, self.prm['diffusion'], self.prm['method'], self.prm['k'])

        elif self.child_class() == 'Cascading':
            title = 'Cascading--step={},l={},r={},k_a={},attack={},k_d={},defense={}'.format(step, self.prm['l'], self.prm['r'], self.prm['k_a'],
                                                                                            self.prm['attack'], self.prm['k_d'], self.prm['defense'])
        elif self.child_class() == 'Attack':
            title = 'Attack--step={},attack={},k_d={},defense={}'.format(step, self.prm['attack'], self.prm['k_d'], self.prm['defense'])

        elif self.child_class() == 'Defense':
            title = 'Defense--step={},attack={},k_a={},defense={}'.format(step, self.prm['attack'], self.prm['k_a'], self.prm['defense'])

        else:
            title = ''

        return title

    def plot_graph_transition(self, sim_info):
        """
        Choose early, midpoint and final snapshots from the failure history.

        :param sim_info: step-indexed state history from a single realization
        :return: None. Saves snapshots from the supplied history.
        """
        history = [info['failed'] for step, info in sim_info.items()]

        start = history[0]
        end = history[-1]
        middle = start - int((start - end) / 2)
        mid_step, _ = min(enumerate(history), key=lambda x: abs(x[1] - middle))

        steps_to_plot = [0, 1, 2, mid_step, self.prm['steps']]

        for step in sorted(set([step for step in steps_to_plot if step in sim_info])):
            self.plot_network(step=step)

    def get_visual_settings(self, step):
        """
        Sets the visual settings for the network visualization

        :param step: current iteration of the simulation
        :return: tuple of node colors, node sizes, edge colors, edge widths and color map
        """
        if self.child_class() == 'Cascading':
            nc, ns = [], []
            ew = 1
            ec = 'gray'

            for node, load in zip(self.graph_og.nodes, self.sim_info[step]['status']):
                capacity = self.capacity[node]
                maximum = self.prm['max_val']
                ns.append(20 + 580 * (capacity / maximum) if maximum else 20)
                nc.append(1. if load > capacity else .8 * load / capacity if capacity else 0.)

            cmap = plt.get_cmap('viridis')

        elif self.child_class() == 'Diffusion':
            nc, ns = [], []
            ew = .65
            ec = '#1F76B4'

            for node, s in zip(self.graph_og.nodes, self.sim_info[step]['status']):
                if node in self.sim_info[step]['protected']:
                    nc.append(0.5)
                    ns.append(200)
                elif s == 1:
                    nc.append(s)
                    ns.append(40)
                else:
                    nc.append(s)
                    ns.append(20)
            cmap = LinearSegmentedColormap.from_list('mycmap', ['#3797b2', '#17255A', '#d54233'])

        elif self.child_class() == 'Attack' or self.child_class() == 'Defense':
            ew = 5
            ec = 'gray'
            nc = [.15 if status == .15 else .75 for status in self.sim_info[step]['status']]
            ns = [120 if status == 1 else 40 for status in self.sim_info[step]['status']]
            cmap = plt.get_cmap('viridis')

        nc = np.array(nc)
        ns = np.array(ns)

        return nc, ns, ec, ew, cmap

    def _frame_graph(self, step):
        """Reconstruct the operating topology without storing a graph per frame."""

        info = self.sim_info[step]
        if self.child_class() in ['Attack', 'Defense']:
            graph = self.graph.copy()
            if self.child_class() == 'Defense':
                graph.remove_edges_from(info['failed_edges'])
            for i, edge in enumerate(info['edges_added']):
                graph.remove_edges_from(info['edges_removed'][i:i + 1])
                graph.add_edge(*edge)
            if self.child_class() == 'Attack':
                graph.remove_edges_from(info['failed_edges'])
            graph.remove_nodes_from([n for n, status in zip(self.graph, info['status']) if status == 1])
            return graph
        if self.child_class() == 'Cascading':
            frame = self.graph.subgraph(set(self.graph) - info['failed_nodes'])
            if self.prm['model'] == 'crucitti':
                frame = frame.copy()
                frame.remove_edges_from(e for e, value in info['edge_efficiency'].items() if value <= 0)
            return frame
        return self.graph

    def draw_graph(self, step):
        """Draw the current links and states at fixed positions, marking failed sites.

        :return: Matplotlib artist for the nodes, or None for an empty drawing
        """

        if not hasattr(self, 'node_pos'):
            self.node_pos, self.edge_pos = self.get_graph_coordinates()
        ax = plt.gca()
        fig = ax.figure
        width, height = fig.get_size_inches()
        nc, ns, ec, ew, cmap = self.get_visual_settings(step)
        frame = self._frame_graph(step)
        bundled = self.edge_pos
        if self.prm['edge_style'] == 'bundled' and frame.edges != self.graph_og.edges:
            bundled = _bundle(frame, self.node_pos)
        # Scale from the original graph so that a deletion does not change
        # the apparent size of every remaining site or link.
        n, m = len(self.graph_og), self.graph_og.size()
        ns = ns * min(1., 640 / max(n, 1))
        ew = min(ew, max(.35, 9 / np.sqrt(max(m, 1))))
        opacity = max(.16, min(.85, 12 / np.sqrt(max(m, 1)), 3. * n / max(1, 2 * m)))
        if bundled is None:
            nx.draw_networkx_edges(frame, pos=self.node_pos, width=ew, edge_color=ec, alpha=opacity)
        else:
            plt.plot(bundled.x, bundled.y, zorder=1, linewidth=ew, color=ec, alpha=opacity)
            if frame.is_directed():
                _draw_arrows(ax, bundled[['x', 'y']].to_numpy(), ec, opacity)

        maximum = 1
        if self.child_class() == 'Cascading':
            labels = [(0, 'Idle'), (.8, 'At capacity'), (1, 'Overloaded')]
        elif self.child_class() == 'Diffusion':
            labels = [(0, 'Susceptible'), (.5, 'Immune'), (1, 'Infected')]
        elif self.child_class() == 'LateralMovement':
            labels = [(0, 'Not compromised'), (.5, 'Target'), (1, 'Compromised')]
        elif self.child_class() == 'Influence':
            maximum = self.prm['max_val']
            labels = list(enumerate(self.state_values))
            # Large categorical keys cannot be read on a small canvas. Use
            # the same tracked-state comparison as the result curve.
            longest = max(len(str(label)) for _, label in labels)
            if len(labels) > 12 or longest > 22 or len(labels) * (longest + 4) > 5 * width * height:
                tracked = self.prm['tracked_state']
                nc = np.asarray([int(state == tracked) for state in self.sim_info[step]['status']])
                maximum = 1
                cmap = plt.get_cmap('coolwarm')
                text = str(tracked)
                limit = max(15, int(4 * width))
                if len(text) > limit:
                    text = text[:limit - 8] + '…' + text[-7:]
                labels = [(0, 'Other states'), (1, 'Tracked · ' + text)]
        else:
            labels = [(.15, 'Largest component'), (.75, 'Other components')]

        failed = [v for v in self.graph_og if v not in frame]
        handles = [Line2D([], [], marker='o', linestyle='', color=cmap(float(value) / maximum),
                          label=str(label)) for value, label in labels]
        if self.child_class() in ['Attack', 'Defense', 'Cascading']:
            handles.append(Line2D([], [], marker='x', linestyle='', color='#d63e30', label='Failed'))

        name = _model_name(self.prm.get('model', self.child_class()))
        ax.set_title('{} · step {}\n{} nodes · {} links'.format(name, step, len(frame), frame.size()),
                     fontsize=min(12, 2.6 * width))
        font = min(10, 2.2 * width)
        longest = max((len(h.get_label()) for h in handles), default=1)
        columns = max(1, min(len(handles), int(width * 64 / (font * (3 + .58 * longest)))))
        rows = (len(handles) + columns - 1) // columns
        if len(fig.axes) == 1:
            fig.subplots_adjust(left=.05, right=.95, top=1 - .55 / height,
                                bottom=min(.45, (.2 + rows * font / 44) / height))
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.015), ncol=columns,
                  fontsize=font, frameon=False, handlelength=1, columnspacing=1, borderaxespad=.1)
        _frame_limits(ax, self.node_pos)

        # Only the space left after the title and legend is available for
        # markers. Measure it in points, including the stroke of failed sites.
        diameter = 25.
        if n > 1:
            ax.apply_aspect()
            points = ax.transData.transform(list(self.node_pos.values()))
            spacing = cKDTree(points).query(points, k=2)[0][:, 1].min() * 72 / fig.dpi
            diameter = max(5., spacing - .5)
        if self.child_class() == 'Cascading':
            # Preserve capacity ordering and keep even idle sites visible.
            ns = 4 + (ns - 4) * min(1., (diameter ** 2 - 4) / (600 - 4))
        else:
            ns = np.minimum(ns, diameter ** 2)
        if failed:
            ns = np.where([v in frame for v in self.graph_og], ns, 0)
        nodes = nx.draw_networkx_nodes(self.graph_og, pos=self.node_pos, cmap=cmap, vmin=0, vmax=maximum,
                                       node_size=ns, node_color=nc, linewidths=.3, edgecolors='white')
        if failed:
            stroke = min(2., diameter / 5)
            nx.draw_networkx_nodes(self.graph_og, self.node_pos, nodelist=failed, node_shape='x',
                                   node_color='#d63e30', node_size=min(110, (diameter - stroke) ** 2),
                                   linewidths=stroke)
        return nodes

    def plot_network(self, step):
        """
        Save one network snapshot.

        :param step: current iteration of the simulation
        :return: None. Writes the figure to disk.
        """
        fig = plt.figure(figsize=(9, 9))

        try:
            self.draw_graph(step)
            title = self.get_plot_title(step)
            plt.savefig(self._plot_path(title + '.pdf'))
        finally:
            plt.close(fig)

    def create_simulation_gif(self):
        """
        Save MP4 on supported platforms and optional PDF frames on all platforms.

        :return: None. Writes an MP4 or individual frames according to the visualization settings.
        """
        fig = plt.figure(figsize=(9, 9))

        def update(step):
            fig.clear()
            self.draw_graph(step)
            if self.prm['gif_snaps']:
                fig.savefig(self._plot_path('gif_snaps', 'step_{}.pdf'.format(step)))

        if self.child_class() == 'Diffusion':
            frames = list(range(0, self.prm['steps'] + 1, 10))
            if self.prm['steps'] not in frames:
                frames.append(self.prm['steps'])
            fps = 5
        elif self.child_class() == 'Cascading':
            frames = range(self.prm['steps'] + 1)
            fps = 3
        else:
            frames = range(self.prm['steps'] + 1)
            fps = 1

        try:
            binary = None
            if not animation.writers.is_available('ffmpeg'):
                try:
                    from imageio_ffmpeg import get_ffmpeg_exe
                    binary = get_ffmpeg_exe()
                except (ImportError, RuntimeError):
                    if self.prm['gif_snaps']:
                        for step in frames:
                            update(step)
                    self._logger.warning('MP4 export requires FFmpeg. Use gif_snaps=True for PDF snapshots.')
                    return
            with plt.rc_context({'animation.ffmpeg_path': binary} if binary else {}):
                writer = animation.FFMpegWriter(fps=fps, codec='libx264')
                title = self.get_plot_title(self.prm['steps'])
                with writer.saving(fig, self._plot_path(title + '.mp4'), fig.dpi):
                    for step in frames:
                        update(step)
                        writer.grab_frame()
        finally:
            plt.close(fig)

    def _history_mode(self):
        # Subclasses and instance-level hooks can consume intermediate states.
        if {'run_single_sim', 'reset_simulation', 'track_simulation'}.intersection(vars(self)):
            return 'all'
        return vars(type(self)).get('_batch_history', 'all')

    def _trial_curve(self):
        curve = self.run_single_sim()
        if self._budgets is not None:
            self._budgets.append(self._budget())
        return curve

    def _run_batch(self, start, stop, count):
        """Run consecutive realizations, keeping any history visible after reset."""

        history = self._history_mode()
        results = []
        try:
            for i in range(start, stop):
                self._record_history = history == 'all' or (history == 'last' and i == count - 1)
                if i:
                    self.reset_simulation()
                results.append(self._trial_curve())
        finally:
            self._record_history = True
        return results

    def _batch_template(self, first=False):
        """Drop state that the next reset replaces. Keep custom simulations intact."""

        history = self._history_mode()
        if history == 'all' or self.child_class() == 'Diffusion':
            return self

        model = copy(self)
        model._prepared = None
        model.__dict__.pop('sparse_graph', None)
        if history == 'last':
            # Attack and Defense copy graph on reset, then edit graph_.
            model.graph_og = self.graph
            if not first:
                model.graph_ = None
        elif not first:
            model.graph = self.graph_og
            model.sim_info = {}
        return model

    def _parallel_runs(self, count, jobs):
        """Keep the caller's first state and send a smaller reset template to later batches."""

        try:
            from joblib.externals import cloudpickle
        except ImportError:
            import cloudpickle

        initial = cloudpickle.dumps(self._batch_template(first=True))
        template = self._batch_template()
        model = initial if template is self else cloudpickle.dumps(template)
        rng = deepcopy(self._reset_rng)
        jobs = min(count, jobs)
        batches = []
        for i in range(jobs):
            start, stop = i * count // jobs, (i + 1) * count // jobs
            batches.append((initial if i == 0 else model, start, stop, rng.get_state()))
            rng.randint(0, np.iinfo(np.int32).max, size=stop - max(start, 1))

        def run(batch):
            payload, start, stop, state = batch
            simulation = cloudpickle.loads(payload)
            simulation._reset_rng.set_state(state)
            if simulation._budgets is not None:
                simulation._budgets = []
            results = simulation._run_batch(start, stop, count)
            if stop == count and simulation._history_mode() != 'none':
                return results, simulation.sim_info, trace_labels(simulation.graph_og), simulation._budgets
            return results, None, None, simulation._budgets

        results = []
        for curves, history, labels, budgets in simulation_batches(run, batches):
            results.extend(curves)
            if budgets is not None:
                self._budgets.extend(budgets)
            if history is not None:
                self.sim_info = restore_labels(history, labels, trace_labels(self.graph_og))
        self._reset_rng.set_state(rng.get_state())
        return results

    def _trial_seeds(self, count):
        """Preview the reset stream without advancing it."""
        rng = deepcopy(self._reset_rng)
        seeds = [self._run_seed] + rng.randint(0, np.iinfo(np.int32).max, size=count - 1).tolist()
        return seeds, rng.get_state()

    def _run_repetitions(self, count, jobs):
        if jobs == 1 or count == 1:
            return self._run_batch(0, count, count)
        return self._parallel_runs(count, jobs)

    def run_simulation(self, n_jobs=None):
        """
        Run independent realizations and average each observation.

        :param n_jobs: override the worker count for this call. None keeps the configured value.
        :return: list of steps + 1 means including time zero. A step with any undefined observation
            gives None.
        """
        return self._mean_curve(self._run_curves(n_jobs))

    def _run_curves(self, n_jobs=None):
        self._logger.info('Running %s trials of %s', self.prm['runs'], self.child_class())

        runs = int(self.prm['runs'])
        jobs = simulation_workers(
            self.prm['n_jobs'] if n_jobs is None else n_jobs, self.prm.get('backend', 'cpu'),
            self.graph_og, runs, self.prm['steps'],
            self.prm.get('model', self.child_class()), self.prm.get('c')
        )
        # Only the first realization writes figures, always in the caller.
        local = int(bool(self.prm['plot_transition'] or self.prm['gif_animation']))
        sim_results = []
        if local:
            sim_results.append(self._trial_curve())

            if self.prm['plot_transition']:
                self.plot_graph_transition(self.sim_info)

            if self.prm['gif_animation']:
                self.create_simulation_gif()

            self.reset_simulation()

        if local < runs:
            sim_results.extend(self._run_repetitions(runs - local, jobs))
            self.reset_simulation()

        return sim_results

    @staticmethod
    def _mean_curve(sim_results):
        result_length = len(sim_results[0])
        if any(len(result) != result_length for result in sim_results):
            raise ValueError('simulation runs returned different timeline lengths')

        from graph_tiger.evaluation import _mean

        return [_mean(values) for values in zip(*sim_results)]

    def reset_simulation(self):
        """
        Restore state for a new run.

        :return: None in the base class. See the corresponding model method for its implementation.
        """
        pass

    def run_single_sim(self):
        """
        Compute one trajectory.

        :return: None in the base class. See the corresponding model method for its implementation.
        """
        pass

    def get_effective_strength(self):
        """
        Calculate the transmission-to-recovery ratio for a diffusion model.

        :return: None in the base class. See the corresponding model method for its implementation.
        """
        pass
