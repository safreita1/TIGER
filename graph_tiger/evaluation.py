"""Replay graph decisions and compare outcomes on matched scenarios."""

from array import array
from collections.abc import Iterator, Mapping, MappingView, MutableSequence, Set
from concurrent.futures import TimeoutError as FutureTimeoutError
from copy import deepcopy
from fractions import Fraction
from functools import partial
from hashlib import sha256
from itertools import chain
import math
from numbers import Real
from random import Random

import networkx as nx
import numpy as np

from graph_tiger._approximation import APPROXIMATIONS, estimated
from graph_tiger._direction import COMPONENT_SCORES, components, largest_component
from graph_tiger._edge_fields import attribute_source, check_edge_attributes, require_graph, validate_data, validated_graph
from graph_tiger._parallel import ordered, restore_labels, trace_labels, workers
from graph_tiger.attacks import get_attack_category, _attack_targets
from graph_tiger.defenses import get_defense_category, run_defense_method
from graph_tiger.edge_manipulation import _apply_edge_edit
from graph_tiger.measures import _run_score
from graph_tiger._metrics import DEMAND, ROUTES, labeled_measure, names, prepare, saved_options, selections
from graph_tiger.service import _routes, _trips
from graph_tiger.simulations import (_budget_report, _check_parameters, _default_output, _models, _process_metric,
                                     _PROCESS_OUTPUTS, _simulation_details)
from graph_tiger.structure import _binary_connectivity
from graph_tiger.utils import _items
from graph_tiger._validation import (_PolicyUnavailable, _Ratio, canonical_number, check_seed, check_trace, check_trial_seed,
                                     exact_number, integer, native_number, positive, probability, reported_number)


class _Infeasible(ValueError):
    """An otherwise valid action is unavailable in the current state."""


def _snapshot(value, iterators=None):
    """Keep a reusable copy of input containers without copying node identities."""

    if iterators is None:
        iterators = {}
    if isinstance(value, Iterator):
        # More than one metric or scenario can refer to the same input stream.
        if id(value) not in iterators:
            iterators[id(value)] = (value, [_snapshot(item, iterators) for item in value])
        return iterators[id(value)][1]
    if isinstance(value, Mapping) and not isinstance(value, Set):
        return {key: _snapshot(item, iterators) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        result = value.copy()
        if value.dtype == object:
            for index in np.ndindex(value.shape):
                result[index] = _snapshot(value[index], iterators)
        return result
    if isinstance(value, (set, frozenset)):
        return value.copy()
    # array was registered as a MutableSequence in Python 3.10.
    if isinstance(value, (MutableSequence, array, MappingView, Set)):
        return [_snapshot(item, iterators) for item in value]
    if type(value) is tuple:
        return tuple(_snapshot(item, iterators) for item in value)
    return value


def _metric_name(metric):
    if isinstance(metric, str):
        return metric
    if isinstance(metric, partial):
        return _metric_name(metric.func)
    return getattr(metric, '__name__', type(metric).__name__)


def _demand_inputs(value):
    """Compare equivalent trip tables and route collections without array truth tests."""
    if isinstance(value, Mapping):
        return {key: _demand_inputs(_routes(item) if key == 'routes' and item is not None else item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(_demand_inputs(item) for item in value)
    return value


def _callback_copy(value, graph):
    """Isolate mutable graph, node and edge attributes, retaining node labels."""

    return deepcopy(value, {id(node): node for node in graph})


def _input_fields(cases, measure_options):
    """Collect attributes read outside the shared edge_fields mapping."""
    nodes = {options['node_capacity'] for options in (measure_options or {}).values()
             if isinstance(options, dict) and options.get('node_capacity') is not None}
    edges = set()
    for case in cases:
        for event in case.get('timeline', []):
            if event.get('start') == 'linear_threshold':
                key = event.get('threshold', 'threshold')
                if isinstance(key, str):
                    nodes.add(key)
            elif event.get('start') == 'competitive_cascade':
                rates = event.get('probability')
                if isinstance(rates, Mapping):
                    edges.update(key for key in rates.values() if isinstance(key, str))
    return tuple(sorted(nodes, key=repr)), tuple(sorted(edges))


def _fingerprint(graph, edge_fields=None, version=4, node_fields=(), extra_edges=()):
    """Include the traversal order used by seeded edge draws and tie breaks."""

    def attribute(data, key):
        value = data.get(key)
        if version >= 4 and isinstance(value, Real) and -math.inf < value < math.inf:
            return exact_number(value)
        return canonical_number(value) if version >= 3 else value

    order = {v: i for i, v in enumerate(graph)}
    edges = [(order[u], order[v]) for u, v in graph.edges]
    if version == 1:
        edges.sort()
    fields = edge_fields or {}
    keys = sorted(set(fields.values()) | set(extra_edges) | {fields.get('capacity', 'capacity')})
    nodes = list(graph)
    edges = [(i, j, tuple(attribute(graph[nodes[i]][nodes[j]], key) for key in keys)) for i, j in edges]
    topology = (tuple(graph), edges)
    if node_fields:
        topology += ([(key, [attribute(graph.nodes[v], key) for v in nodes]) for key in node_fields],)
    if graph.is_directed():
        topology = ('directed', topology)
    return ('' if version == 1 else f'v{version}:') + sha256(repr(topology).encode('utf8')).hexdigest()


def _validate_graph(graph, edge_fields, scenarios, connectivity_kind, measure_options, streams):
    require_graph(graph)
    if graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('plans require a simple graph without loops')
    components(graph, connectivity_kind)
    if scenarios is not None and not isinstance(scenarios, (Mapping, Iterator)):
        scenarios = list(scenarios)
    # A process and its measures can share a single stream of trips.
    scenarios, measure_options = _snapshot((scenarios, measure_options), streams)
    graph, fields = validated_graph(graph, edge_fields)
    return graph, fields, scenarios, measure_options


def _plan_actions(plan):
    """Apply the same feasibility rule to saved plans and policy responses."""
    if not isinstance(plan, Mapping) or 'actions' not in plan:
        raise ValueError('plan must contain actions')
    if plan.get('feasible', True) is not True:
        raise ValueError("replay requires a feasible plan. To inspect partial edits, pass {'actions': plan['actions']}")
    return plan['actions']


def _duplicates(action, edge_key):
    """Compare nodes by identity and links by the graph's direction convention."""
    for key, values in action.items():
        if key in ('attributes', 'capacity', 'cost'):
            continue
        edges = key in ('added', 'removed', 'repaired') or key.endswith('_edges')
        unique = {edge_key(e) for e in values} if edges else set(values)
        if len(unique) != len(values):
            return True
    return False


def _check_action(action, edge_key):
    """Check the action itself before testing availability at the decision."""
    allowed = {'removed_nodes', 'removed', 'added', 'cost', 'protected_nodes', 'protected_edges', 'capacity',
               'attributes', 'relays', 'repaired', 'repaired_nodes', 'blocked_nodes', 'blocked_edges', 'monitors'}
    if not isinstance(action, Mapping) or set(action) - allowed or not any(
            len(action.get(k, ())) for k in allowed - {'cost', 'attributes'}):
        raise ValueError('unknown or empty plan action')
    for key in action.keys() - {'cost'}:
        _items(action[key], key, key in ('added', 'removed', 'repaired', 'protected_edges', 'blocked_edges'))
    if _duplicates(action, edge_key):
        raise ValueError('each action requires distinct nodes and edges within each field')
    if 'attributes' in action:
        data = action['attributes']
        if len(data) != len(action.get('added', [])) or any(not isinstance(d, Mapping) for d in data):
            raise ValueError('supply one attribute dictionary per addition')
    if not integer(action.get('cost', 1)) or action.get('cost', 1) <= 0:
        raise ValueError('action cost must be a positive integer')
    if any(not positive(amount) for _, _, amount in action.get('capacity', [])):
        raise ValueError('provide a positive capacity increment')
    if any(u == v for u, v in action.get('added', [])):
        raise ValueError('added edges must be distinct nonedges')


def _update_capacity(data, fields, *, fraction=1, increment=0):
    """Validate the original and updated limit, including an implicit capacity field."""
    key = fields.get('capacity', 'capacity')
    if key not in data:
        raise ValueError('a capacity change requires an existing capacity')
    roles = fields if 'capacity' in fields else dict(fields, capacity=key)
    original = validate_data(data, roles)[key]
    value = exact_number(original) * exact_number(fraction) + exact_number(increment)
    # Keep a ratio only when converting it back to float would change the capacity.
    rounded = reported_number(value)
    data[key] = rounded if exact_number(rounded) == value else value
    validate_data(data, roles)


def _apply(graph, actions, connectivity, protected, unavailable, edge_fields=None, state=None, connectivity_kind='weak'):
    """Commit edits to a private working copy, checking whole-action feasibility."""

    if connectivity not in ['allow', 'preserve', 'require']:
        raise ValueError('unknown connectivity rule')
    fields = edge_fields or {}
    edge_key = tuple if graph.is_directed() else frozenset
    for action in _items(actions, 'actions'):
        _check_action(action, edge_key)
        nodes = action.get('removed_nodes', [])
        removed = action.get('removed', [])
        added = action.get('added', [])
        attributes = action.get('attributes', [{} for _ in added])
        relays = action.get('relays', [])
        if any(v in graph or (state and v in state['reference']) for v in relays):
            raise _Infeasible('relays must be new sites')
        if any(not any(v in edge for edge in added) for v in relays):
            raise ValueError('each relay needs an incident link')
        if not set(nodes) <= set(graph):
            raise _Infeasible('removed nodes must be distinct operating nodes')
        if set(nodes) & protected[0] or any(edge_key(e) in protected[1] for e in removed):
            raise _Infeasible('a protected asset cannot be retired')
        if any(edge_key(e) in unavailable for e in added):
            raise _Infeasible('failed edges require explicit repair')

        before = list(components(graph, connectivity_kind)) if connectivity == 'preserve' else []
        graph.remove_nodes_from(nodes)
        graph.add_nodes_from(relays)
        if state is not None:
            state['reference'].update(relays)
        repaired = action.get('repaired_nodes', [])
        for u in repaired:
            if state is None or u not in state['failed_nodes']:
                raise _Infeasible('site repair requires a previously failed node')
            graph.add_node(u)
            graph.nodes[u].update(state['failed_nodes'].pop(u))
        if len(repaired):
            for edge, data in list(state['incident'].items()):
                u, v = tuple(edge)
                if u in graph and v in graph and edge not in unavailable:
                    graph.add_edge(u, v)
                    graph[u][v].update(data)
                    del state['incident'][edge]
        for u, v in action.get('repaired', []):
            key = edge_key((u, v))
            if key not in unavailable or u not in graph or v not in graph:
                raise _Infeasible('repair requires a failed link with surviving endpoints')
            graph.add_edge(u, v)
            graph[u][v].update(unavailable.pop(key))
        if any(u not in graph or v not in graph or graph.has_edge(u, v) for u, v in added):
            raise _Infeasible('addition requires an available nonedge between surviving nodes')
        if any(not graph.has_edge(u, v) for u, v in removed):
            raise _Infeasible('retired edge is unavailable at the decision')
        _apply_edge_edit(graph, removed, added)
        for (u, v), data in zip(added, attributes):
            graph[u][v].update(validate_data(data, fields))
        for u, v, amount in action.get('capacity', []):
            if not graph.has_edge(u, v):
                raise _Infeasible('capacity requires an operating edge')
            _update_capacity(graph[u][v], fields, increment=amount)
        for key in ['blocked_nodes', 'blocked_edges', 'monitors']:
            for item in action.get(key, []):
                edge = key == 'blocked_edges'
                if not (graph.has_edge(*item) if edge else item in graph):
                    raise _Infeasible('blocking and detection require operating assets')
                if state is not None:
                    asset = edge_key(item) if edge else item
                    if asset in state[key]:
                        raise _Infeasible(f'{key} already includes this asset')
                    state[key].add(asset)
        for node in action.get('protected_nodes', []):
            if node not in graph:
                raise _Infeasible('protection requires an operating node')
            if node in protected[0]:
                raise _Infeasible('node is already protected')
            protected[0].add(node)
        for edge in action.get('protected_edges', []):
            if not graph.has_edge(*edge):
                raise _Infeasible('protection requires an operating edge')
            if edge_key(edge) in protected[1]:
                raise _Infeasible('edge is already protected')
            protected[1].add(edge_key(edge))

        if connectivity != 'allow':
            groups = list(components(graph, connectivity_kind))
            if connectivity == 'require' and len(groups) != 1:
                raise _Infeasible('the decision must leave a connected graph')
            membership = {v: i for i, group in enumerate(groups) for v in group}
            for group in before:
                if len({membership[v] for v in group.difference(nodes)}) > 1:
                    raise _Infeasible('the decision separates previously connected survivors')


def _observations(graph, reference, metrics, disconnected, prepared, seed, backend, outcomes,
                  fields, connectivity_kind, estimates):
    if disconnected == 'raise' and (not graph or len(next(components(graph, connectivity_kind))) != len(graph)):
        raise ValueError('measurement requires a connected graph')
    if disconnected == 'largest_component' and graph:
        graph = graph.subgraph(largest_component(graph, connectivity_kind)).copy()

    scores, status = {}, {}
    cache = {}
    for metric in metrics:
        name = _metric_name(metric)
        if name in outcomes and not callable(metric):
            value = outcomes[name]
        elif callable(metric):
            value = metric(_callback_copy(graph, graph))
        elif name == 'detection_delay':
            value = outcomes.get('detected_at')
            if value is None:
                value = prepared[name]
        else:
            if name not in prepared:
                raise ValueError(f"no process output for '{name}'")
            key, options, timeout = prepared[name]
            base, current, roles = reference, graph, fields
            if key in ROUTES and 'original_pair_efficiency' in outcomes:
                from graph_tiger.cascading import Cascading

                if 'efficiency' in fields:
                    base = Cascading.get_efficiency_graph(reference, fields)
                else:
                    base = reference.copy()
                    nx.set_edge_attributes(base, 1., 'distance')
                current = Cascading.get_efficiency_graph(graph, {'efficiency': Cascading._efficiency_field(fields)})
                roles = {'distance': 'distance'}
            sampled = estimated(key, options, current)
            if sampled and key in APPROXIMATIONS:
                options = dict(options, diagnostics=True)
            try:
                value = _run_score(current, key, options, roles, backend, seed, True, base, cache, timeout)
                if sampled:
                    if isinstance(value, dict):
                        sampled = not value['exact']
                        value = value['value']
                    if sampled:
                        estimates.add(name)
            except (FutureTimeoutError, TimeoutError):
                status[name] = 'timeout'
                value = None

        if value is not None and not isinstance(value, Real):
            raise ValueError('metric {} requires a scalar reduction'.format(name))
        if value is None or math.isnan(value):
            status.setdefault(name, 'undefined')
            value = None
        else:
            status[name] = 'infinite' if math.isinf(value) else 'ok'
        scores[name] = native_number(value)

    return scores, status, len(graph)


def _scenarios(scenarios, timeline):
    if timeline is None:
        return scenarios
    if scenarios is not None:
        raise ValueError('supply timeline or scenarios only once')
    return {'timeline': _items(timeline, 'timeline')}


def _outage(case):
    """Apply node failures before link failures at the same time."""
    return [{key: case[key]} for key in ('remove_nodes', 'remove_edges') if key in case]


def _timeline(case, at, has_plan):
    if 'timeline' in case:
        if set(case) - {'timeline', 'weight'}:
            raise ValueError('a timeline cannot also specify fixed outages')
        events = []
        for event in _items(case['timeline'], 'timeline'):
            if set(event) == {'remove_nodes', 'remove_edges'}:
                events.extend(_outage(event))
            else:
                events.append(event)
    else:
        if set(case) - {'remove_nodes', 'remove_edges', 'weight'}:
            raise ValueError('unknown scenario option')
        events = [{'decision': at or 'initial'}] + _outage(case)

    slots = [event['decision'] for event in events if 'decision' in event]
    if len(slots) > 1 or (at is not None and slots != [at]) or (has_plan and not slots):
        raise ValueError('supply one matching decision slot for the plan')
    return events


class _Coupling:
    """Evaluate all support rules on the same pre-round operating graph."""

    def __init__(self, reference, dependencies, solver):
        self.rules = []
        self.solver = solver
        self.outcomes = {}
        if solver is not None and not callable(solver):
            raise ValueError('provide a callable solver')
        for rule in dependencies:
            if (not isinstance(rule, dict) or set(rule) - {'target', 'providers', 'minimum', 'delay'}
                    or 'target' not in rule or rule['target'] not in reference):
                raise ValueError('invalid support rule or target')
            providers = rule.get('providers', [])
            weights = dict(providers) if isinstance(providers, Mapping) else dict.fromkeys(providers, 1)
            minimum = native_number(rule.get('minimum', 1))
            delay = native_number(rule.get('delay', 0))
            if (not weights or len(weights) != len(providers) or rule['target'] in weights
                    or not set(weights) <= reference or not all(map(positive, weights.values()))
                    or not positive(minimum) or not integer(delay) or delay < 0):
                raise ValueError('invalid support providers, minimum or delay')
            weights = {v: exact_number(w) for v, w in weights.items()}
            minimum = exact_number(minimum)
            if minimum > sum(weights.values()):
                raise ValueError('invalid support providers, minimum or delay')
            self.rules.append((rule['target'], weights, minimum, delay))
        self.missing = [0] * len(self.rules)
        if not self.rules and solver is None:
            raise ValueError('provide dependencies or a solver')

    def step(self, graph, step):
        nodes, edges = set(), []
        for i, (target, weights, minimum, delay) in enumerate(self.rules):
            supply = sum(w for v, w in weights.items() if v in graph)
            self.missing[i] = self.missing[i] + 1 if target in graph and supply < minimum else 0
            if self.missing[i] > delay:
                nodes.add(target)
                self.missing[i] = 0

        if self.solver is not None:
            result = self.solver(_callback_copy(graph, graph), step)
            if not isinstance(result, Mapping) or set(result) - {'failed_nodes', 'failed_edges', 'outcomes'}:
                raise ValueError('invalid solver result')
            nodes.update(result.get('failed_nodes', []))
            edges = list(result.get('failed_edges', []))
            if not nodes.issubset(graph) or any(not graph.has_edge(u, v) for u, v in edges):
                raise ValueError('solver failures must identify operating assets')
            outcomes = result.get('outcomes', {})
            if not isinstance(outcomes, Mapping) or any(
                    not isinstance(k, str) or not k or not isinstance(v, Real) or not math.isfinite(v)
                    for k, v in outcomes.items()):
                raise ValueError('provide named finite solver outcomes')
            self.outcomes = {'solver_' + k: native_number(v) for k, v in outcomes.items()}
        return nodes, edges


def _initial_inputs(graph, known, options):
    """Distinguish an unknown seed from one removed before the process starts."""
    model = options['start']
    seeds = []
    if model in ('SIS', 'SIR') and options.get('infected') is not None:
        seeds = _items(options['infected'], 'infected')
    elif model in ('independent_cascade', 'linear_threshold') and options.get('seeds') is not None:
        seeds = _items(options['seeds'], 'seeds')
    elif model == 'competitive_cascade' and options.get('message_seeds'):
        groups = options['message_seeds'].values()
        seeds = chain.from_iterable(_items(group, 'message seeds') for group in groups)
    required = set(seeds)
    if not required <= known:
        raise ValueError('initial infection or influence seeds must belong to the network')
    if not required.issubset(graph):
        raise _Infeasible('initial infection or influence seeds require operating nodes')

    # Accept a map for the initial network or just the sites still operating.
    if len(graph) == len(known):
        return
    for key in ('initial_state', 'threshold', 'initial_load', 'capacities'):
        values = options.get(key)
        if isinstance(values, Mapping) and set(values) == known:
            options[key] = {v: values[v] for v in graph}
            if key == 'initial_state':
                tracked = options.get('tracked_state', 1)
                if tracked in values.values() and tracked not in options[key].values():
                    raise _Infeasible('no operating node has the tracked initial state')


def _start_process(graph, event, seed, backend, fields, reference):
    """Initialize one existing TIGER model without an implicit second trigger."""

    from graph_tiger.cascading import Cascading
    from graph_tiger.diffusion import Diffusion
    from graph_tiger.influence import Influence
    from graph_tiger.lateral import LateralMovement

    model = event['start']
    cls = _models(timeline=True).get(model)
    options = dict(event)
    options.pop('start')
    if cls is not None:
        _check_parameters(model, options, _simulation_details(model, cls, None, timeline=True)['parameters'])
    common = dict(model=model, runs=1, steps=1, seed=seed, backend=backend,
                  _prepare_plots=False, edge_fields=fields)
    if cls is Cascading:
        return Cascading(graph, attack=None, k_a=0, **common, **options)
    if backend == 'gpu':
        raise ValueError('timed epidemic, influence and lateral movement steps require the CPU')
    if cls is LateralMovement:
        # Keep the initial draw fixed across plans, even if a site failed before start.
        if any(v not in reference for v in graph):
            reference = nx.compose(reference, graph)
        process = LateralMovement(reference, runs=1, steps=1, seed=seed, _prepare_plots=False, **options)
        if process.compromised[0] not in graph:
            process.compromised.clear()
            process.outcome = 'unavailable'
        return process
    if cls is Diffusion:
        process = Diffusion(graph, **common, **options)
        process.peak_infected = len(process.infected)
        return process
    if cls is Influence:
        return Influence(graph, **common, **options)
    raise ValueError('unsupported process')


def _advance(current, process):
    """Advance one synchronous round or one voter update on the current state."""

    model = process.prm['model']
    if model == 'local_load_sharing':
        process.failed.update(set(process.graph_og) - set(current))
        return process.run_local_load_sharing_step()

    if model == 'lateral_movement':
        process.run_step(current)
        return set()

    process.graph = current
    if model == 'motter_lai':
        return process.run_motter_lai_step()
    if model == 'crucitti':
        routing = process._routing_graph(current)
        process.load = process.get_load(routing, edge_fields={'distance': 'distance'})
        process.run_crucitti_step()
    elif model in ['SIS', 'SIR']:
        process.infected.intersection_update(current)
        if current:
            immune = process.vaccinated.difference(current)
            process._run_array_simulation('cpu')
            process.vaccinated.update(immune)
        process.peak_infected = max(process.peak_infected, len(process.infected))
    elif model == 'independent_cascade':
        process.frontier.intersection_update(current)
        process._run_progressive_array('cpu')
    elif model == 'competitive_cascade':
        for frontier in process.frontiers.values():
            frontier.intersection_update(current)
        process._run_competitive_array('cpu')
    else:
        process.node_order = tuple(current)
        if model == 'linear_threshold':
            process.frontier.intersection_update(current)
            process.active.intersection_update(current)
        getattr(process, 'run_' + model + '_step')()
    return set()


def _population(graph, **counts):
    """Use the operating population at the time of observation."""
    values = {}
    for name, count in counts.items():
        values[name + '_count'] = count
        values[name + '_fraction'] = _Ratio(count, len(graph)) if graph else None
    return values


def _outcomes(process, graph, reference):
    if process is None:
        return {}
    model = process.prm['model']
    if model in ['SIS', 'SIR']:
        values = _population(graph, infected=len(process.infected.intersection(graph)),
                             recovered=len(process.vaccinated.intersection(graph)))
        values.update(prevalence=values['infected_fraction'], peak_infected=process.peak_infected)
        return values
    if model == 'lateral_movement':
        return {'reached': int(process.outcome == 'reached'), 'compromised_count': len(process.compromised),
                'caught': int(process.outcome == 'caught')}
    if model == 'local_load_sharing':
        return {'lost_load': process.lost_load,
                'served_load': sum(process.load[v] for v in graph),
                'pending_load': sum(process.load[v] for v in process.graph_og
                                    if v not in graph and v not in process.processed)}
    if model == 'crucitti':
        current, original = process._efficiencies(graph, reference)
        return {'network_efficiency': current, 'original_pair_efficiency': original}
    if model == 'motter_lai':
        return {}
    return _population(graph, active=sum(process.state[v] == process.prm['tracked_state'] for v in graph))


def _run(graph, plan, case, at, seed, connectivity, backend, trace, fields, edge_attributes, connectivity_kind,
         observe=None, decision_only=False):
    """Execute one matched timeline. Only explicit observations reach a policy."""

    current = graph.copy()
    protected = (set(), set())
    unavailable = {}
    state = dict(reference=set(graph), blocked_edges=set(), blocked_nodes=set(), monitors=set(),
                 failed_nodes={}, incident={})
    observed = None
    detected = None
    period = None
    seen = {}
    history = []
    clock = 0
    process = None
    local_routes = None
    coupling = None
    rng = Random(seed)
    actions = plan.get('actions', [])
    decision_feasible = True
    capacity = fields.get('capacity', 'capacity')
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    edge_key = tuple if graph.is_directed() else frozenset
    decided = False

    def policy(method, name, **options):
        try:
            return method(current, name, **options)
        except _PolicyUnavailable as error:
            # A different decision may leave enough targets for this event.
            if decided:
                raise _Infeasible(str(error)) from error
            raise

    def check_node(node):
        if node not in state['reference']:
            raise ValueError('unknown node in scenario')

    def check_edge(u, v):
        if u not in state['reference'] or v not in state['reference'] or u == v:
            raise ValueError('invalid edge endpoints in scenario')

    def fail_node(node):
        state['failed_nodes'][node] = dict(current.nodes[node])
        incident = current.edges(node, data=True)
        if current.is_directed():
            incident = chain(incident, current.in_edges(node, data=True))
        for u, v, data in incident:
            state['incident'][edge_key((u, v))] = dict(data)
        current.remove_node(node)

    def process_outcomes():
        scores = _outcomes(process, current, graph)
        if coupling is not None:
            scores.update(coupling.outcomes)
        return scores

    def edit(moves):
        moves = [dict(move) for move in moves]
        repaired = [v for move in moves for v in move.get('repaired_nodes', [])]
        if process is not None and (any(len(move.get('relays', ())) for move in moves)
                                    or any(v not in process.graph_og for v in repaired)):
            raise ValueError('add new sites before initializing the process')
        for move in moves:
            if len(move.get('added', ())) and 'attributes' not in move and (fields or edge_attributes is not None):
                move['attributes'] = [resolve(u, v) for u, v in move['added']]
        _apply(current, moves, connectivity, protected, unavailable, fields, state, connectivity_kind)
        if process is not None and repaired:
            model = process.prm['model']
            if model in ['motter_lai', 'local_load_sharing']:
                process.failed.difference_update(repaired)
                process.processed.difference_update(repaired)
            elif model in ['SIS', 'SIR']:
                process.infected.difference_update(repaired)
            elif model in ['independent_cascade', 'linear_threshold']:
                process.active.update(v for v in repaired if process.state[v])

        if process is not None and process.prm['model'] in ['independent_cascade', 'competitive_cascade',
                                                            'linear_threshold']:
            process._validate_inputs(current)
        if process is not None and process.prm['model'] == 'crucitti':
            for move in moves:
                for u, v in move.get('added', []):
                    if current.has_edge(u, v):
                        data = current[u][v]
                        data[process._efficiency_key()] = process._initial_efficiency(data)
        if local_routes is not None:
            for move in moves:
                for u, v, _ in move.get('capacity', []):
                    if current.has_edge(u, v) and local_routes.has_edge(u, v):
                        local_routes[u][v].update(current[u][v])
            # Mirror link edits in order. A failed site keeps its last routes
            # until its load is transferred, even if it fails before advance.
            for move in moves:
                local_routes.remove_edges_from(move.get('removed', []))
                for key in ['added', 'repaired']:
                    for u, v in move.get(key, []):
                        if current.has_edge(u, v):
                            local_routes.add_edge(u, v)
                            local_routes[u][v].update(current[u][v])

    def cascade_state():
        return (tuple(current), tuple(d.get(process._efficiency_key(), 1)
                                      for _, _, d in current.edges(data=True)))

    def record(event, failed=(), blocked=(), failed_edges=()):
        nonlocal detected, period
        # A read-only observation cannot break an established cascade cycle.
        if 'advance' not in event and (period or seen):
            edits = ('actions', 'selected', 'degrade', 'degrade_nodes', 'set_nodes', 'set_edges')
            if failed or ('decision' in event and len(actions)) or any(len(event[k]) for k in edits if k in event):
                seen.clear()
                period = None
        if process is not None and detected is None:
            active = getattr(process, 'infected', getattr(process, 'active', set()))
            if process.prm['model'] in ['competitive_cascade', 'voter']:
                active = {v for v in current if process.state[v] == process.prm['tracked_state']}
            if process.prm['model'] == 'lateral_movement':
                active = process.compromised
            if state['monitors'].intersection(current, active or set()):
                detected = clock
        if trace:
            # A repeated advance contains only a step count. Other events can carry mutable attributes.
            saved = dict(event) if 'advance' in event else _callback_copy(event, state['reference'])
            history.append({'time': clock, 'event': saved, 'failed': list(failed),
                            'blocked': list(blocked), 'nodes': len(current),
                            'edges': current.number_of_edges(), 'outcomes': process_outcomes()})
            edges = 'remove_edges' in event or ('attack' in event and get_attack_category(event['attack']) == 'edge')
            history[-1]['failed_nodes'] = [] if edges else list(failed)
            history[-1]['failed_edges'] = list(failed if edges else failed_edges)
            if 'attack' in event:
                history[-1].update(_budget_report(event.get('budget', 1), len(failed) + len(blocked), len(blocked)))
            elif 'defense' in event:
                history[-1].update(_budget_report(event.get('budget', 1), len(event['selected'])))
            if trace in ('graph', 'both'):
                history[-1]['graph'] = _callback_copy(current, current)
            if observe is not None:
                outcomes = dict(history[-1]['outcomes'], detected_at=detected)
                history[-1]['scores'] = observe(current, outcomes, process is not None)
            history[-1]['outcomes'] = {key: reported_number(value) for key, value in history[-1]['outcomes'].items()}

    for event in _timeline(case, at, bool(actions) or 'feasible' in plan):
        if 'start' in event:
            if process is not None or coupling is not None:
                raise ValueError('only one process may be started in a timeline')
            options = dict(event)
            if event['start'] == 'coupled' or 'dependencies' in event or 'solver' in event:
                if backend == 'gpu':
                    raise ValueError('coupled timelines require the CPU')
                coupling = _Coupling(state['reference'], options.pop('dependencies', []), options.pop('solver', None))
            if event['start'] in ['motter_lai', 'crucitti'] and options.get('trips') is not None:
                trips = _trips(options['trips'])
                if any(u not in state['reference'] or v not in state['reference'] for u, v, _ in trips):
                    raise ValueError('trips require known endpoints')
                options['trips'] = [(u, v, d) for u, v, d in trips if u in current and v in current]
            if event['start'] != 'coupled':
                _initial_inputs(current, state['reference'], options)
                process = _start_process(current, options, seed, backend, fields, graph)
            elif len(options) != 1:
                raise ValueError('unknown coupled option')
            if event['start'] == 'crucitti':
                # A link already down at startup may return during the cascade.
                links = (data for _, _, data in current.edges(data=True))
                for data in chain(links, unavailable.values()):
                    data[process._efficiency_key()] = process._initial_efficiency(data)
            if event['start'] == 'local_load_sharing':
                local_routes = process.graph
            record(event)
            continue
        keys = set(event) - {'budget', 'budget_rule', 'direction', 'recalculate', 'attack_samples'}
        if len(keys) != 1:
            raise ValueError('each event must specify exactly one operation')
        key = keys.pop()
        if 'attack_samples' in event and key != 'attack':
            raise ValueError('attack_samples requires an attack')
        if 'direction' in event and key not in ('attack', 'defense'):
            raise ValueError('direction requires an attack or defense')
        if 'recalculate' in event and key not in ('attack', 'defense'):
            raise ValueError('recalculate requires an attack or defense')
        if 'budget_rule' in event and (key != 'attack' or event['budget_rule'] not in ['attempts', 'successes']):
            raise ValueError('budget_rule is attempts or successes for attacks')
        if 'budget' in event and (key not in ['attack', 'defense', 'policy']
                                  or not integer(event['budget']) or event['budget'] < 0):
            raise ValueError('invalid event option')
        value = event[key]
        if key in ('remove_nodes', 'remove_edges', 'set_nodes', 'set_edges', 'degrade_nodes', 'degrade'):
            _items(value, key, key == 'remove_edges')
        if key == 'decision':
            if decision_only:
                return current, state['reference'], unavailable, protected
            edit(actions)
            decided = True
            # An empty decision still has a measurable baseline. Later outages
            # must not change whether it satisfied the constraint at this slot.
            if not actions and connectivity == 'require':
                decision_feasible = bool(_binary_connectivity(current, connectivity_kind))
        elif key == 'actions':
            edit(value)
        elif key in ['set_nodes', 'set_edges']:
            for item in value:
                *asset, data = item
                if not isinstance(data, dict) or not data:
                    raise ValueError('supply a nonempty attribute dictionary')
                if key == 'set_nodes':
                    node, = asset
                    check_node(node)
                    if node in current and node not in protected[0]:
                        current.nodes[node].update(_callback_copy(data, current))
                else:
                    u, v = asset
                    check_edge(u, v)
                    if current.has_edge(u, v) and edge_key(asset) not in protected[1]:
                        attrs = current[u][v]
                        attrs.update(_callback_copy(data, current))
                        attrs.update(validate_data(attrs, fields))
                        if (process is not None and process.prm['model'] == 'crucitti'
                                and fields.get('efficiency') in data):
                            attrs[process._efficiency_key()] = process._initial_efficiency(attrs)
                        if local_routes is not None:
                            local_routes[u][v].update(attrs)
            if process is not None and hasattr(process, '_validate_inputs'):
                process._validate_inputs(current)
        elif key == 'degrade_nodes':
            if process is None or not hasattr(process, 'capacity'):
                raise ValueError('node derating requires a running cascade')
            for node, fraction in value:
                check_node(node)
                if not probability(fraction):
                    raise ValueError('degradation requires a retained fraction from zero to one')
                if node in current and node not in protected[0]:
                    process.capacity[node] *= native_number(fraction)
        elif key == 'degrade':
            for u, v, fraction in value:
                check_edge(u, v)
                if not probability(fraction):
                    raise ValueError('degradation requires a retained fraction from zero to one')
                if not current.has_edge(u, v):
                    continue
                if capacity not in current[u][v]:
                    raise ValueError('degradation requires edge capacities')
                if edge_key((u, v)) not in protected[1]:
                    _update_capacity(current[u][v], fields, fraction=fraction)
                    if local_routes is not None:
                        local_routes[u][v].update(current[u][v])
        elif key == 'observe':
            observation = value(_callback_copy(current, current))
            observed = (_callback_copy(observation, current),)
        elif key == 'policy':
            if observed is None or 'budget' not in event:
                raise ValueError('a policy requires an explicit observation and budget')
            moves = value(_callback_copy(observed[0], state['reference']))
            if isinstance(moves, Mapping):
                moves = _plan_actions(moves)
            moves = _snapshot(list(moves))
            if sum(native_number(move.get('cost', 1)) for move in moves) > event['budget']:
                raise _Infeasible('response exceeds its budget')
            edit(moves)
            event = {'actions': moves}
            observed = None
        elif key == 'advance':
            if (process is None and coupling is None) or not integer(value) or value < 0:
                raise ValueError('advance requires a started process and nonnegative integer steps')
            for _ in range(value):
                model = process.prm['model'] if process is not None else 'coupled'
                operating = current
                if state['blocked_nodes'] or state['blocked_edges']:
                    if model in ['motter_lai', 'crucitti', 'local_load_sharing', 'coupled']:
                        raise ValueError('transmission blocking requires diffusion, influence or lateral movement')
                    operating = current.copy()
                    operating.remove_edges_from(list(operating.edges(state['blocked_nodes'])))
                    if operating.is_directed():
                        operating.remove_edges_from(list(operating.in_edges(state['blocked_nodes'])))
                    operating.remove_edges_from([tuple(edge) for edge in state['blocked_edges']])
                if coupling is None and model in ['motter_lai', 'crucitti']:
                    seen[cascade_state()] = clock
                failed, links = coupling.step(current, clock + 1) if coupling else (set(), [])
                if process is not None:
                    failed.update(_advance(operating, process))
                for u, v in links:
                    if current.has_edge(u, v):
                        unavailable[edge_key((u, v))] = dict(current[u][v])
                        current.remove_edge(u, v)
                if links and local_routes is not None:
                    local_routes.remove_edges_from(links)
                ordered_failures = [v for v in current if v in failed] if failed else []
                for node in ordered_failures:
                    fail_node(node)
                clock += 1
                if coupling is None and model in ['motter_lai', 'crucitti']:
                    signature = cascade_state()
                    period = clock - seen[signature] if signature in seen else None
                elif coupling is None and model == 'local_load_sharing':
                    period = 1 if not failed and not (process.failed - process.processed) else None
                record(event, ordered_failures, failed_edges=links)
            continue
        elif key in ['remove_nodes', 'remove_edges', 'attack']:
            nodes = key == 'remove_nodes'
            if key == 'attack':
                nodes = get_attack_category(value) == 'node'
                attempts = int(event.get('budget', 1))
                if attempts and event.get('budget_rule') == 'successes':
                    attempts = min(len(current) if nodes else current.size(),
                                   attempts + len(protected[0 if nodes else 1]))
                value = policy(_attack_targets, value, k=attempts, edge_fields=fields,
                               protected=protected[0 if nodes else 1],
                               approx=event.get('attack_samples'), direction=event.get('direction'),
                               recalculate=event.get('recalculate', False),
                               seed=rng.randrange(2**31) if attempts else None, backend=backend)
            failed, blocked = [], []
            for asset in value:
                if key == 'attack' and len(failed) >= event.get('budget', 1):
                    break
                if nodes:
                    check_node(asset)
                    if asset in protected[0] or asset not in current:
                        blocked.append(asset)
                        continue
                    fail_node(asset)
                else:
                    u, v = asset
                    check_edge(u, v)
                    edge = edge_key(asset)
                    # A site lost to overload or retirement can still have
                    # pending load even though it is no longer in current.
                    pending = (local_routes is not None and (u not in current or v not in current)
                               and local_routes.has_edge(u, v)
                               and u not in process.processed and v not in process.processed)
                    if edge not in protected[1] and (edge in state['incident'] or pending):
                        unavailable[edge] = state['incident'].pop(edge, {})
                        failed.append(asset)
                        continue
                    if edge in protected[1] or not current.has_edge(u, v):
                        blocked.append(asset)
                        continue
                    unavailable[edge] = dict(current[u][v])
                    current.remove_edge(u, v)
                failed.append(asset)
            if not nodes and local_routes is not None:
                local_routes.remove_edges_from(failed)
            record(event, failed, blocked)
            continue
        elif key == 'defense':
            budget = event.get('budget', 1)
            nodes = get_defense_category(value) == 'node'
            changes = policy(run_defense_method, value, k=budget, direction=event.get('direction'),
                             protected=protected[0 if nodes else 1],
                             recalculate=event.get('recalculate', False),
                             seed=rng.randrange(2**31) if budget else None, backend=backend,
                             excluded=set(unavailable), edge_fields=fields, edge_attributes=edge_attributes)
            if nodes:
                protected[0].update(changes)
                event = dict(event, selected=list(changes))
            else:
                edits = [{'added': [edge], 'removed': changes.get('removed', [])[i:i + 1]}
                         for i, edge in enumerate(changes['added'])]
                if 'attributes' in changes:
                    for move, data in zip(edits, changes['attributes']):
                        move['attributes'] = [data]
                edit(edits)
                event = dict(event, selected=edits)
        else:
            raise ValueError("unknown event '{}'".format(key))
        record(event)

    outcomes = process_outcomes()
    outcomes['detected_at'] = detected
    termination = 'horizon'
    if period:
        termination = 'stable' if period == 1 else 'cycle'
    elif process is not None and process.prm['model'] in ['SIS', 'SIR'] and outcomes['infected_count'] == 0:
        termination = 'extinct'
    elif process is not None and process.prm['model'] == 'lateral_movement' and process.outcome != 'active':
        termination = process.outcome
    return current, history, outcomes, termination, period, decision_feasible


def _trials(cases, trials, seed):
    """Draw matched seeds in case-major order regardless of worker scheduling."""
    rng = Random(seed)
    for case in cases:
        for _ in range(trials):
            yield case, rng.randrange(2**31)


def _standard_error(samples, mean):
    """Return uncertainty only for repeated trials with finite means."""
    if len(samples) > 1 and mean is not None and math.isfinite(mean):
        if all(integer(v) or isinstance(v, Fraction) for v in samples):
            # Subtract the common offset before converting adjacent large counts to floats.
            samples = [native_number(v) - native_number(samples[0]) for v in samples]
            mean = sum(samples) / len(samples)
        scale = math.sqrt(len(samples) * (len(samples) - 1))
        return math.hypot(*(v / scale - mean / scale for v in samples))


def _mean(values, weights=None, exact=False):
    """Keep integral means exact and scale floating weights before multiplication."""
    if None in values or (math.inf in values and -math.inf in values):
        return None
    if math.inf in values or -math.inf in values:
        return math.inf if math.inf in values else -math.inf
    if min(values) == max(values):
        if exact and isinstance(values[0], Fraction):
            return values[0]
        return int(values[0]) if integer(values[0]) else float(values[0])
    if weights is not None and min(weights) == max(weights):
        weights = None
    if all(integer(v) or isinstance(v, Fraction) for v in values):
        values = [native_number(v) for v in values]
        if weights is None:
            total, count = sum(values), len(values)
        else:
            # Preserve exact ratios when integer counts have nonuniform scenario weights.
            weights = list(map(exact_number, weights))
            total = sum(v * w for v, w in zip(values, weights))
            count = sum(weights)
        if total % count == 0:
            return total // count
        return Fraction(total, count) if exact else float(total / count)
    if weights is None:
        try:
            return math.fsum(values) / len(values)
        except OverflowError:
            weights = [1.] * len(values)
    else:
        scale = max(weights)
        weights = [w / scale for w in weights]
    total = math.fsum(weights)
    try:
        return math.fsum(v * (w / total) for v, w in zip(values, weights))
    except OverflowError:
        # Rounded shares can sum to just over one near the largest finite float.
        scale = max(map(abs, values))
        return math.fsum((v / scale) * w for v, w in zip(values, weights)) / total * scale


def evaluate(graph, plan=None, metrics=None, scenarios=..., aggregate=None, at=None,
             connectivity=None, disconnected=None, measure_options=None,
             seed=None, backend=None, trace=False, trials=None, reducers=None,
             edge_fields=None, edge_attributes=None, n_jobs=1, connectivity_kind=None, *, timeline=None, trial_seed=None):
    """Replay an ordered plan on independent copies and measure final outcomes.

    :param graph: simple Graph or DiGraph. Each selected metric and policy must support the graph.
    :param plan: feasible result of optimize, or a dictionary with an actions list
    :param metrics: scalar names, graph callbacks or a mapping of names to options.
        Omit to replay the saved objective or use 'process' for a model's default score.
        Without a plan the default is largest component or reached for directed lateral movement.
    :param scenarios: fixed outages or ordered timelines, optionally weighted. Omit to replay
        the saved scenarios or pass None to evaluate the plan without them.
    :param aggregate: mean (weighted), min or max. Defaults to the saved rule or mean.
    :param timeline: ordered events for a single scenario. Omit scenarios when using this option.
    :param at: name of the decision slot, inferred for a single slot
    :param connectivity_kind: weak (default) or strong for directed components, constraints and observations
    :param connectivity: allow, preserve or require at each complete decision
    :param disconnected: by_measure, raise or largest_component at observation
    :param measure_options: per-measure keywords. Delivery metrics default to the delivered options
    :param seed: local seed for policy selections and sampled measures
    :param trial_seed: replay one recorded trial on a single scenario, without drawing a new seed
    :param backend: cpu, auto or gpu for supported measures and policies
    :param trace: True for events, 'metrics' for per-event scores, 'graph' for snapshots or 'both' for scores and snapshots
    :param n_jobs: CPU workers across cases and trials, 1 for serial or -1 for all available CPUs
    :param trials: independent trials per case, defaults to the plan's trial count or one
    :param reducers: named scalar functions of the ordered trial history
    :param edge_fields: attribute names by role, inherited from a supplied plan by default
    :param edge_attributes: mapping or function of two endpoints for new links
    :return: dictionary with aggregate scores and individual case records
    """

    report = _evaluate(graph, plan, metrics, scenarios, aggregate, at, connectivity, disconnected, measure_options,
                       seed, backend, trials, reducers, edge_fields, edge_attributes, connectivity_kind,
                       trace=trace, n_jobs=n_jobs, timeline=timeline, trial_seed=trial_seed)
    records = [report] + report['cases']
    records.extend(trial for case in report['cases'] for trial in case.get('trials', ()))
    for record in records:
        for name, value in record['scores'].items():
            record['scores'][name] = reported_number(value)
    return report


def _evaluate(graph, plan, metrics, scenarios, aggregate, at, connectivity, disconnected, measure_options,
              seed, backend, trials, reducers, edge_fields, edge_attributes, connectivity_kind,
              *, trace=False, n_jobs=1, timeline=None, trial_seed=None, search=False):
    """Keep fractional means of counts exact until search and feasibility checks finish."""
    trace = check_trace(trace)
    plan = {'actions': []} if plan is None else _snapshot(plan)
    _plan_actions(plan)
    metadata = plan.get('metadata', {})
    process_output = None
    if metrics is None:
        metrics = metadata.get('objective_fn', metadata.get('objective'))
        process_output = metadata.get('process_output')
    if reducers is None:
        reducers = metadata.get('reducers')
    if scenarios is ...:
        scenarios = plan.get('scenarios') if timeline is None else None
    elif timeline is not None:
        raise ValueError('supply timeline or scenarios only once')
    scenarios = _scenarios(scenarios, timeline)
    inherited = saved_options(metadata)
    metrics, measure_options = selections(metrics, measure_options, inherited=inherited)
    if measure_options is None:
        measure_options = inherited or {}
    if connectivity is None:
        connectivity = metadata.get('connectivity', 'allow')
    if disconnected is None:
        disconnected = metadata.get('disconnected', 'by_measure')
    if backend is None:
        backend = metadata.get('backend', 'cpu')
    jobs = workers(n_jobs, backend)
    fields = metadata.get('edge_fields') if edge_fields is None else edge_fields
    if connectivity_kind is None:
        connectivity_kind = metadata.get('connectivity_kind', 'weak')
    streams = {}
    graph, fields, scenarios, measure_options = _validate_graph(
        graph, fields, scenarios, connectivity_kind, measure_options, streams)
    if 'reference' in metadata and any(not items for _, items in streams.values()):
        raise ValueError("empty iterator during replay. Use plan['scenarios'] for streamed scenarios "
                         "or an explicit empty list for an intentional empty input")
    if edge_attributes is None:
        edge_attributes = metadata.get('edge_attributes')
    elif not search:
        cases = [scenarios] if isinstance(scenarios, dict) else scenarios or ()
        check_edge_attributes(edge_attributes, any(move.get('added') for move in plan['actions']), cases)
    if 'edge_fields' in metadata and fields != metadata['edge_fields']:
        raise ValueError('replay requires the original edge_fields')
    if 'reference' in metadata:
        reference = metadata['reference']
        version = {'v4': 4, 'v3': 3, 'v2': 2}.get(str(reference).rpartition(':')[0], 1)
        if reference != _fingerprint(graph, fields, version=version,
                                     node_fields=metadata.get('node_fields', ()),
                                     extra_edges=metadata.get('extra_edge_fields', ())):
            raise ValueError('the plan was selected for a different reference graph, node order or edge order, or changed node inputs')
    at = metadata.get('at') if at is None else at
    if trial_seed is None:
        seed = check_seed(metadata.get('seed') if seed is None else seed)
        if trials is None:
            trials = metadata.get('trials', 1)
    else:
        if trials is None:
            trials = 1
        trial_seed = check_trial_seed(trial_seed, seed, trials)
    if aggregate is None:
        aggregate = metadata.get('aggregate') or 'mean'
    cases = [{}] if scenarios is None else scenarios
    cases = [cases] if isinstance(cases, dict) else cases
    if trial_seed is not None and len(cases) != 1:
        raise ValueError('select one scenario to replay a trial')
    if metrics is None:
        lateral = graph.is_directed() and all(any(event.get('start') == 'lateral_movement'
                                                  for event in case.get('timeline', [])) for case in cases)
        metrics = ['reached' if lateral else 'largest_connected_component']
    if isinstance(metrics, str) or callable(metrics):
        metrics = [metrics]
    metrics = list(metrics)
    if any(not isinstance(metric, str) and not callable(metric) for metric in metrics):
        raise TypeError('metrics requires names, callbacks or a mapping of names to options')
    if not isinstance(measure_options, dict):
        raise ValueError('measure_options must map names to option dictionaries')
    resolved = [_process_metric(m, cases, measure_options, reducers) for m in metrics]
    if 'process' in metrics and 'process' not in resolved:
        process_output = resolved[metrics.index('process')]
    metrics = resolved
    if connectivity not in ['allow', 'preserve', 'require']:
        raise ValueError('unknown connectivity rule')
    if disconnected not in ['by_measure', 'raise', 'largest_component']:
        raise ValueError('unknown disconnected graph rule')
    registered = names() | {'detection_delay'}
    if reducers and set(reducers).intersection(registered):
        raise ValueError('a reducer cannot override a registered measure')
    configured = {}
    selected = [_metric_name(metric) for metric in metrics]
    if len(set(selected)) != len(selected):
        raise ValueError('metric names must be unique')
    for name in dict.fromkeys([*measure_options, *(m for m in metrics if isinstance(m, str))]):
        options = measure_options.get(name, {})
        if not isinstance(options, dict):
            raise ValueError('each measure requires a dictionary of options')
        configured[name] = labeled_measure(name, options, reducers)

    # Resolve labels first so any demand score can provide the shared trips.
    demand = [opts for key, opts in configured.values() if key in DEMAND and opts]
    shared = measure_options.get('delivered')
    prepared = {}
    for name, (metric, options) in configured.items():
        if metric not in registered:
            if name in (reducers or {}) or name.startswith('solver_') or name in _PROCESS_OUTPUTS:
                if options:
                    raise ValueError(f'{name} does not accept measure options')
                continue
            if name in measure_options:
                raise ValueError(f'unknown measure_options key {name!r}')
            raise ValueError(f"measure '{name}' is not implemented")
        if name == 'detection_delay':
            miss = options.get('miss')
            if set(options) - {'miss'}:
                raise TypeError('detection_delay accepts only miss')
            if isinstance(miss, bool) or not isinstance(miss, Real) or not math.isfinite(miss) or miss < 0:
                raise ValueError('specify a finite nonnegative miss penalty')
            prepared[name] = native_number(miss)
            continue
        if metric in DEMAND and not options and demand:
            if not shared:
                shared = demand[0]
                if len(demand) > 1:
                    inputs = _demand_inputs(shared)
                    if any(_demand_inputs(item) != inputs for item in demand[1:]):
                        raise ValueError(f'supply trips for {name} when multiple demand settings are in use')
            options = shared
        if set(options).intersection({'n_jobs', 'raw', 'backend', 'use_gpu', 'seed'}):
            raise ValueError('evaluate uses raw scores. Supply backend, n_jobs and seed at the top level')
        timeout = native_number(options.get('timeout'))
        if 'timeout' in options:
            options = {key: value for key, value in options.items() if key != 'timeout'}
        if metric in COMPONENT_SCORES and 'connectivity_kind' not in options:
            options = dict(options, connectivity_kind=connectivity_kind)
        key, settings = prepare(graph, metric, options, fields, backend, graph, timeout)
        if (key == 'effective_resistance' and 'reference' in metadata and 'probe_stream' not in metadata
                and name in (inherited or {}) and measure_options[name] == inherited[name]):
            settings = dict(settings, _paired_probes=True)
        prepared[name] = key, settings, timeout
    if not metrics:
        raise ValueError('supply at least one metric')
    if not cases:
        raise ValueError('supply at least one scenario')
    if aggregate not in ['mean', 'min', 'max']:
        raise ValueError('aggregate must be mean, min or max')
    if backend not in ['auto', 'cpu', 'gpu']:
        raise ValueError('unknown backend')

    if not integer(trials) or trials < 1:
        raise ValueError('trials must be a positive integer')
    trials = int(trials)
    if any(not positive(case.get('weight', 1)) for case in cases):
        raise ValueError('scenario weights must be positive and finite')
    if len(cases) == trials == 1 and jobs > 1:
        for label in selected:
            if label in prepared and label != 'detection_delay' and prepared[label][0] == 'alternative_betweenness':
                prepared[label][1]['n_jobs'] = jobs

    labels = None
    if jobs > 1 and trace:
        labels = trace_labels(graph)
        events = (event for case in cases for event in case.get('timeline', []))
        for event in chain([plan], events):
            for action in event.get('actions', []):
                labels.extend(trace_labels(action.get('relays', [])))

    def trial(item):
        case, child = item
        last = None
        estimates = set()
        tracked = metrics if trace in ('metrics', 'both') else []
        if trace and not tracked:
            # Some processes report a graph measure rather than a state variable.
            for event in case.get('timeline', []):
                if 'start' in event and event['start'] in _models(timeline=True):
                    output = _default_output(event['start'])
                    if output in prepared and output in metrics:
                        tracked = [output]

        def observe(current, outcomes, started):
            # A process score starts with the model. Independent measures can start earlier.
            nonlocal last
            available = [m for m in tracked if (started or m != process_output)
                         and (callable(m) or m in prepared or m in outcomes)]
            if not available or (trace in (True, 'graph') and disconnected == 'raise'
                                 and not _binary_connectivity(current, connectivity_kind)):
                last = None
                return {}
            last = _observations(current, graph, available, disconnected, prepared, child, backend,
                                 outcomes, fields, connectivity_kind, estimates)
            return {name: reported_number(value) for name, value in last[0].items()}

        current, history, outcomes, termination, period, decision_feasible = _run(
            graph, plan, case, at, child, connectivity, backend, trace or bool(reducers), fields, edge_attributes,
            connectivity_kind, observe if tracked else None)
        for name, reducer in (reducers or {}).items():
            if name in outcomes:
                raise ValueError('a reducer cannot replace a process output')
            outcomes[name] = reducer(_callback_copy(history, graph))
        # Reuse the last frame, including the exact sampled values and timeout status.
        values, status, count = last if last is not None else ({}, {}, None)
        missing = [m for m in metrics if _metric_name(m) not in values]
        if missing:
            final, states, count = _observations(current, graph, missing, disconnected, prepared, child,
                                                  backend, outcomes, fields, connectivity_kind, estimates)
            values = {**values, **final}
            status = {**status, **states}
        return {'scores': values, 'status': status, 'seed': child, 'estimated': sorted(estimates),
                'observed_nodes': count, 'reference_nodes': len(graph), 'trace': history if trace else [],
                'termination': termination, 'period': period, 'decision_feasible': decision_feasible}, labels

    tasks = _trials(cases, trials, seed) if trial_seed is None else [(cases[0], trial_seed)]
    results = (restore_labels(run, keys, labels) for _, (run, keys) in ordered(trial, tasks, jobs))
    records = []
    for case in cases:
        case_weight = native_number(case.get('weight', 1))
        runs = [next(results) for _ in range(trials)]
        if trials == 1:
            records.append(dict(runs[0], weight=case_weight))
        else:
            means, errors = {}, {}
            for name in runs[0]['scores']:
                samples = [run['scores'][name] for run in runs]
                means[name] = _mean(samples, exact=True)
                error = _standard_error(samples, means[name])
                if error is not None:
                    errors[name] = error
            records.append({'scores': means, 'standard_error': errors, 'trials': runs, 'weight': case_weight})

    return {'scores': _aggregate(records, aggregate), 'cases': records, 'edge_fields': fields}


def _aggregate(records, aggregate):
    """Combine scenario means after all trials have finished."""
    scores = {}
    weights = [record['weight'] for record in records]
    for name in records[0]['scores']:
        values = [record['scores'][name] for record in records]
        if None in values:
            scores[name] = None
        elif aggregate in ['min', 'max']:
            scores[name] = (min if aggregate == 'min' else max)(values)
        elif len(records) == 1:
            scores[name] = values[0]
        else:
            scores[name] = _mean(values, weights, exact=True)

    return scores
