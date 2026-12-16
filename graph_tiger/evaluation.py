"""Replay graph decisions and compare outcomes on matched scenarios."""

from collections.abc import Iterator
from concurrent.futures import TimeoutError as FutureTimeoutError
from copy import deepcopy
from functools import partial
from hashlib import sha256
from itertools import chain
import math
from numbers import Integral, Real
from random import Random

import networkx as nx

from graph_tiger._edge_fields import attribute_source, native_number, validate_data, validated_graph
from graph_tiger._parallel import ordered, workers
from graph_tiger.attacks import get_attack_category, run_attack_method
from graph_tiger.defenses import get_defense_category, run_defense_method
from graph_tiger.edge_manipulation import _apply_edge_edit
from graph_tiger.measures import measures, run_measure, _normalized, _in_bound_units, _validate_references
from graph_tiger.structure import structural_scores
from graph_tiger.indices import cut_indices, _electrical, _resistance_decrease
from graph_tiger.service import delivery, pair_service, _positive, _trips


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
    if isinstance(value, dict):
        return {key: _snapshot(item, iterators) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot(item, iterators) for item in value]
    if type(value) is tuple:
        return tuple(_snapshot(item, iterators) for item in value)
    if isinstance(value, set):
        return value.copy()
    return value


def _metric_name(metric):
    if isinstance(metric, str):
        return metric
    if isinstance(metric, partial):
        return _metric_name(metric.func)
    return getattr(metric, '__name__', type(metric).__name__)


def _callback_copy(value, graph):
    """Isolate mutable graph, node and edge attributes, retaining node labels."""

    return deepcopy(value, {id(node): node for node in graph})


def _fingerprint(graph, edge_fields=None):
    """Identify the reference topology and the tie-breaking node order."""

    order = {v: i for i, v in enumerate(graph)}
    edges = sorted((min(order[u], order[v]), max(order[u], order[v])) for u, v in graph.edges)
    fields = edge_fields or {}
    keys = sorted(set(fields.values()) | {fields.get('capacity', 'capacity')})
    nodes = list(graph)
    edges = [(i, j, tuple(graph[nodes[i]][nodes[j]].get(key) for key in keys)) for i, j in edges]
    return sha256(repr((tuple(graph), edges)).encode('utf8')).hexdigest()


def _validate_graph(graph, edge_fields=None):
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('plans require a simple undirected graph')
    return validated_graph(graph, edge_fields)


def _apply(graph, actions, connectivity, protected, unavailable, edge_fields=None, state=None):
    """Commit edits to a private working copy, checking whole-action feasibility."""

    if connectivity not in ['allow', 'preserve', 'require']:
        raise ValueError('unknown connectivity rule')
    fields = edge_fields or {}
    capacity = fields.get('capacity', 'capacity')
    for action in actions:
        allowed = {'removed_nodes', 'removed', 'added', 'cost', 'protected_nodes', 'protected_edges',
                   'capacity', 'attributes', 'relays', 'repaired', 'repaired_nodes', 'blocked_nodes', 'blocked_edges', 'monitors'}
        if set(action) - allowed or not any(action.get(k) for k in allowed - {'cost', 'attributes'}):
            raise ValueError('unknown or empty plan action')
        if not isinstance(action.get('cost', 1), Integral) or action.get('cost', 1) <= 0:
            raise ValueError('action cost must be a positive integer')
        nodes = action.get('removed_nodes', [])
        removed = action.get('removed', [])
        added = action.get('added', [])
        attributes = action.get('attributes', [{} for _ in added])
        if len(attributes) != len(added) or any(not isinstance(data, dict) for data in attributes):
            raise ValueError('supply one attribute dictionary per addition')
        relays = action.get('relays', [])
        if len(set(relays)) != len(relays) or any(v in graph or (state and v in state['reference']) for v in relays):
            raise _Infeasible('relays must be new sites')
        if any(not any(v in edge for edge in added) for v in relays):
            raise ValueError('each relay needs an incident link')
        if len(set(nodes)) != len(nodes) or not set(nodes) <= set(graph):
            raise _Infeasible('removed nodes must be distinct operating nodes')
        if set(nodes) & protected[0] or any(frozenset(e) in protected[1] for e in removed):
            raise _Infeasible('a protected asset cannot be retired')
        if any(frozenset(e) in unavailable for e in added):
            raise _Infeasible('failed edges require explicit repair')

        before = list(nx.connected_components(graph)) if connectivity == 'preserve' else []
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
        if repaired:
            for edge, data in list(state['incident'].items()):
                u, v = tuple(edge)
                if u in graph and v in graph and edge not in unavailable:
                    graph.add_edge(u, v)
                    graph[u][v].update(data)
                    del state['incident'][edge]
        for u, v in action.get('repaired', []):
            key = frozenset((u, v))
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
            if not _positive(amount):
                raise ValueError('provide a positive capacity increment')
            if not graph.has_edge(u, v):
                raise _Infeasible('capacity requires an operating edge')
            if capacity not in graph[u][v]:
                raise ValueError('an upgrade requires an existing capacity')
            graph[u][v][capacity] = native_number(graph[u][v][capacity]) + native_number(amount)
            validate_data(graph[u][v], fields)
        for key in ['blocked_nodes', 'blocked_edges', 'monitors']:
            for item in action.get(key, []):
                edge = key == 'blocked_edges'
                if not (graph.has_edge(*item) if edge else item in graph):
                    raise _Infeasible('blocking and detection require operating assets')
                if state is not None:
                    state[key].add(frozenset(item) if edge else item)
        for node in action.get('protected_nodes', []):
            if node not in graph:
                raise _Infeasible('protection requires an operating node')
            protected[0].add(node)
        for edge in action.get('protected_edges', []):
            if not graph.has_edge(*edge):
                raise _Infeasible('protection requires an operating edge')
            protected[1].add(frozenset(edge))

        if connectivity == 'require' and (not graph or not nx.is_connected(graph)):
            raise _Infeasible('the decision must leave a connected graph')
        for component in before:
            survivors = component.difference(nodes)
            if survivors and not survivors <= nx.node_connected_component(graph, next(iter(survivors))):
                raise _Infeasible('the decision separates previously connected survivors')


def _pairs(graph):
    return sum(len(c) * (len(c) - 1) // 2 for c in nx.connected_components(graph))


def _observations(graph, reference, metrics, disconnected, measure_options, seed, backend, outcomes,
                  fields):
    if disconnected not in ['by_measure', 'raise', 'largest_component']:
        raise ValueError('unknown disconnected graph rule')
    if disconnected == 'raise' and (not graph or not nx.is_connected(graph)):
        raise ValueError('measurement requires a connected graph')
    if disconnected == 'largest_component' and graph:
        graph = graph.subgraph(max(nx.connected_components(graph), key=len)).copy()

    scores, status = {}, {}
    service = cuts = None
    deliveries = {}
    for metric in metrics:
        name = _metric_name(metric)
        if name in scores:
            raise ValueError('metric names must be unique')
        if name in outcomes and not callable(metric):
            value = outcomes[name]
        elif callable(metric):
            value = metric(_callback_copy(graph, graph))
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
            value = connected / total if total else None
        elif name in ['delivered', 'lost_demand', 'reachable_demand', 'delivery_fraction']:
            key = name if name in measure_options else 'delivered'
            if key not in deliveries:
                options = measure_options.get(key, {})
                if 'trips' not in options:
                    raise ValueError("supply trips in measure_options['delivered'] or the metric's own options")
                deliveries[key] = delivery(graph, edge_fields=fields, **options)
            value = deliveries[key][name]
        elif name in ['retained_efficiency', 'detour_fraction']:
            if service is None:
                base, current, routes = reference, graph, fields
                if 'original_pair_efficiency' in outcomes:
                    from graph_tiger.cascading import Cascading

                    if 'efficiency' in fields:
                        base = Cascading.get_efficiency_graph(reference, fields)
                    else:
                        base = reference.copy()
                        nx.set_edge_attributes(base, 1., 'distance')
                    key = Cascading._efficiency_field(fields)
                    current = Cascading.get_efficiency_graph(graph, {'efficiency': key})
                    routes = {'distance': 'distance'}
                service = pair_service(base, current, routes, **measure_options.get('detour_fraction', {}))
            value = service[name]
        elif name == 'detection_delay':
            miss = measure_options.get(name, {}).get('miss')
            if not isinstance(miss, Real) or not math.isfinite(miss) or miss < 0:
                raise ValueError('specify a finite nonnegative miss penalty')
            value = outcomes.get('detected_at')
            if value is None:
                value = miss
        elif name in ['edge_expansion', 'toughness', 'vertex_integrity', 'scattering_number', 'vertex_tenacity']:
            if cuts is None:
                cuts = cut_indices(graph, edge_fields=fields) if graph else {}
            value = cuts.get(name)
            if name == 'vertex_integrity' and _normalized(graph, measure_options.get(name, {})) and graph:
                value /= len(graph)
        elif name == 'relative_spectral_gap':
            radius = run_measure(graph, 'spectral_radius', raw=True, edge_fields=fields, backend=backend)
            value = (run_measure(graph, 'spectral_gap', raw=True, edge_fields=fields, backend=backend)
                     / radius if radius > 0 and len(graph) > 1 else None)
        elif name == 'relative_conductance':
            options = dict(measure_options.get(name, {}), normalized=True, edge_fields=fields)
            _normalized(graph, options, 'conductance')
            scaled, roles = _in_bound_units(graph, options, 'conductance')
            total = run_measure(scaled, 'effective_resistance', raw=True, edge_fields=roles, backend=backend)
            value = (len(graph) - 1) / total if len(graph) > 1 and math.isfinite(total) else None
        elif name in ['pair_resistance', 'log_spanning_trees']:
            value = _electrical(graph, name, fields.get('conductance'), **measure_options.get(name, {}))
        elif name == 'resistance_decrease':
            if backend == 'gpu':
                raise ValueError('resistance_decrease requires the CPU')
            value = _resistance_decrease(reference, graph, fields)
        elif name in structural_scores:
            if backend == 'gpu':
                raise ValueError('structural scores require the CPU')
            options = measure_options.get(name, {})
            if name in ['vertex_score', 'edge_score', 'alternative_betweenness', 'eccentricity',
                        'modularity', 'boundary_size', 'conductance', 'weighted_transitivity',
                        'normalized_laplacian_connectivity']:
                options = dict(options, edge_fields=fields)
            if name in ['vertex_score', 'edge_score'] and options.get('kind') == 'betweenness':
                options = dict(options, seed=seed)
            if name == 'alternative_betweenness':
                if options.get('node') is None and options.get('edge') is None:
                    raise ValueError('alternative_betweenness requires a node or edge for scalar evaluation')
                options = dict(options, seed=seed)
            try:
                value = structural_scores[name](graph, **options)
            except TypeError as exc:
                raise ValueError('check measure_options for {}'.format(name)) from exc
        elif name in ['reachable_pair_fraction', 'reference_pair_fraction']:
            nodes = reference if name == 'reference_pair_fraction' else graph
            total = len(nodes) * (len(nodes) - 1) // 2
            reached = 0
            for component in nx.connected_components(graph):
                count = sum(v in nodes for v in component)
                reached += count * (count - 1) // 2
            value = reached / total if total else 0.
        elif name == 'reference_efficiency_ratio':
            if backend == 'gpu':
                raise ValueError('reference efficiency requires the CPU')
            def efficiency_sum(network):
                return sum(1 / d for u in reference if u in network
                           for v, d in nx.single_source_dijkstra_path_length(network, u, weight=fields.get('distance')).items()
                           if d and v in reference)

            original = efficiency_sum(reference)
            value = efficiency_sum(graph) / original if original else None
        elif name == 'reachable_pairs':
            value = _pairs(graph)
        elif name == 'component_count':
            value = nx.number_connected_components(graph)
            if _normalized(graph, measure_options.get(name, {})):
                value = (value - 1) / (len(graph) - 1) if len(graph) > 1 else None
        elif name == 'operating_edge_fraction':
            count = sum(graph.has_edge(u, v) for u, v in reference.edges())
            value = count / reference.number_of_edges() if reference.number_of_edges() else None
        elif name == 'available_capacity_fraction':
            key = fields.get('capacity')
            if not key:
                raise ValueError('available_capacity_fraction requires a capacity field')
            scale = max((data[key] for _, _, data in reference.edges(data=True)), default=0)
            value = None
            if scale:
                installed = math.fsum(data[key] / scale for _, _, data in reference.edges(data=True))
                available = math.fsum(min(data[key], graph[u][v][key]) / scale
                                      for u, v, data in reference.edges(data=True) if graph.has_edge(u, v))
                value = available / installed
        elif name == 'operating_fraction':
            value = len(set(graph) & set(reference)) / len(reference) if reference else None
        elif not graph and name in ['node_connectivity', 'edge_connectivity']:
            value = 0 if _normalized(graph, measure_options.get(name, {})) else None
        elif name in ['diameter', 'average_distance', 'radius'] and (not graph or not nx.is_connected(graph)):
            # Validate the requested scale even when no finite distance exists.
            _normalized(graph, dict(measure_options.get(name, {}), edge_fields=fields), 'distance')
            value = None
        elif name == 'radius':
            paths = nx.all_pairs_dijkstra_path_length(graph, weight=fields.get('distance'))
            value = min(max(row.values()) for _, row in paths)
        elif name in ['bridges', 'articulation_points']:
            value = sum(1 for _ in (nx.bridges(graph) if name == 'bridges' else nx.articulation_points(graph)))
            if _normalized(graph, measure_options.get(name, {})):
                population = graph.number_of_edges() if name == 'bridges' else len(graph)
                value = value / population if population else None
        else:
            try:
                value = run_measure(graph, name, raw=True, seed=seed, backend=backend, edge_fields=fields,
                                    **measure_options.get(name, {}))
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
        scores[name] = value

    return scores, status, len(graph)


def _timeline(case, at, has_plan):
    if 'timeline' in case:
        if set(case) - {'timeline', 'weight'}:
            raise ValueError('a timeline cannot also specify fixed outages')
        events = list(case['timeline'])
    else:
        if set(case) - {'remove_nodes', 'remove_edges', 'weight'}:
            raise ValueError('unknown scenario option')
        events = [{'decision': at or 'initial'}]
        events.extend({key: case[key]} for key in ['remove_nodes', 'remove_edges'] if key in case)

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
            weights = dict(providers) if isinstance(providers, dict) else dict.fromkeys(providers, 1)
            minimum = rule.get('minimum', 1)
            delay = rule.get('delay', 0)
            if (not weights or len(weights) != len(providers) or rule['target'] in weights
                    or not set(weights) <= reference or not all(map(_positive, weights.values()))
                    or not _positive(minimum) or minimum > math.fsum(weights.values())
                    or not isinstance(delay, Integral) or delay < 0):
                raise ValueError('invalid support providers, minimum or delay')
            self.rules.append((rule['target'], weights, minimum, delay))
        self.missing = [0] * len(self.rules)
        if not self.rules and solver is None:
            raise ValueError('provide dependencies or a solver')

    def step(self, graph, step):
        nodes, edges = set(), []
        for i, (target, weights, minimum, delay) in enumerate(self.rules):
            supply = math.fsum(w for v, w in weights.items() if v in graph)
            self.missing[i] = self.missing[i] + 1 if target in graph and supply < minimum else 0
            if self.missing[i] > delay:
                nodes.add(target)
                self.missing[i] = 0

        if self.solver is not None:
            result = self.solver(_callback_copy(graph, graph), step)
            if not isinstance(result, dict) or set(result) - {'failed_nodes', 'failed_edges', 'outcomes'}:
                raise ValueError('invalid solver result')
            nodes.update(result.get('failed_nodes', []))
            edges = list(result.get('failed_edges', []))
            if not nodes.issubset(graph) or any(not graph.has_edge(u, v) for u, v in edges):
                raise ValueError('solver failures must identify operating assets')
            outcomes = result.get('outcomes', {})
            if not isinstance(outcomes, dict) or any(
                    not isinstance(k, str) or not k or not isinstance(v, Real) or not math.isfinite(v)
                    for k, v in outcomes.items()):
                raise ValueError('provide named finite solver outcomes')
            self.outcomes = {'solver_' + k: native_number(v) for k, v in outcomes.items()}
        return nodes, edges


def _start_process(graph, event, seed, backend, fields):
    """Initialize one existing TIGER model without an implicit second trigger."""

    from graph_tiger.cascading import Cascading
    from graph_tiger.diffusion import Diffusion
    from graph_tiger.influence import Influence

    model = event['start']
    options = dict(event)
    options.pop('start')
    common = dict(model=model, runs=1, steps=1, seed=seed, backend=backend,
                  _prepare_plots=False, edge_fields=fields)
    if model in ['motter_lai', 'crucitti', 'local_load_sharing']:
        if set(options) - {'r', 'initial_load', 'capacities', 'allocation', 'beta', 'overload_tolerance', 'trips'}:
            raise ValueError('unknown cascade option')
        return Cascading(graph, attack=None, k_a=0, **common, **options)
    if backend == 'gpu':
        raise ValueError('timed epidemic and influence steps require the CPU')
    if model in ['SIS', 'SIR']:
        if set(options) - {'infected', 'b', 'c', 'd'}:
            raise ValueError('unknown epidemic option')
        infected = options.pop('infected', None)
        if infected is not None and 'c' in options:
            raise ValueError('supply infected nodes or a starting fraction')
        process = Diffusion(graph, **common, **options)
        if infected is not None:
            if not set(infected) <= set(graph):
                raise _Infeasible('initial infection requires operating nodes')
            process.infected = set(infected)
        process.peak_infected = len(process.infected)
        return process
    if model in Influence.models:
        if set(options) - {'seeds', 'probability', 'threshold', 'initial_state',
                           'message_seeds', 'tracked_state', 'tie_break', 'priority'}:
            raise ValueError('unknown influence option')
        return Influence(graph, **common, **options)
    raise ValueError('unsupported process')


def _advance(current, process):
    """Advance one synchronous round or one voter update on the current state."""

    model = process.prm['model']
    if model == 'local_load_sharing':
        process.failed.update(set(process.graph_og) - set(current))
        return process.run_local_load_sharing_step()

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
    else:
        process.node_order = tuple(current)
        if model in ['independent_cascade', 'linear_threshold']:
            process.frontier.intersection_update(current)
            process.active.intersection_update(current)
        elif model == 'competitive_cascade':
            for frontier in process.frontiers.values():
                frontier.intersection_update(current)
        getattr(process, 'run_' + model + '_step')()
    return set()


def _outcomes(process, graph):
    if process is None:
        return {}
    model = process.prm['model']
    if model in ['SIS', 'SIR']:
        infected = len(process.infected.intersection(graph))
        return {'infected_count': infected, 'peak_infected': process.peak_infected,
                'prevalence': infected / len(graph) if graph else None,
                'recovered_count': len(process.vaccinated.intersection(graph))}
    if model == 'local_load_sharing':
        return {'lost_load': process.lost_load,
                'served_load': sum(process.load[v] for v in graph),
                'pending_load': sum(process.load[v] for v in process.graph_og
                                    if v not in graph and v not in process.processed)}
    if model == 'crucitti':
        return {'network_efficiency': process.get_efficiency(graph)}
    if model == 'motter_lai':
        return {}
    return {'active_count': sum(process.state[v] == process.prm['tracked_state'] for v in graph)}


def _run(graph, plan, case, at, seed, connectivity, backend, trace, fields, edge_attributes):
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
    capacity = fields.get('capacity', 'capacity')
    resolve = attribute_source(edge_attributes, fields)

    def fail_node(node):
        state['failed_nodes'][node] = dict(current.nodes[node])
        for u, v, data in current.edges(node, data=True):
            state['incident'][frozenset((u, v))] = dict(data)
        current.remove_node(node)

    def process_outcomes():
        scores = _outcomes(process, current)
        if coupling is not None:
            scores.update(coupling.outcomes)
        return scores

    def edit(moves):
        moves = [dict(move) for move in moves]
        repaired = [v for move in moves for v in move.get('repaired_nodes', [])]
        if process is not None and (any(move.get('relays') for move in moves)
                                    or any(v not in process.graph_og for v in repaired)):
            raise ValueError('add new sites before initializing the process')
        for move in moves:
            if move.get('added') and 'attributes' not in move and (fields or edge_attributes is not None):
                move['attributes'] = [resolve(u, v) for u, v in move['added']]
        _apply(current, moves, connectivity, protected, unavailable, fields, state)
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
            process._validate_links(current)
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
        nonlocal detected
        if process is not None and detected is None:
            active = getattr(process, 'infected', getattr(process, 'active', set()))
            if process.prm['model'] in ['competitive_cascade', 'voter']:
                active = {v for v in current if process.state[v] == process.prm['tracked_state']}
            if state['monitors'].intersection(current, active or set()):
                detected = clock
        if trace:
            history.append({'time': clock, 'event': event, 'failed': list(failed),
                            'blocked': list(blocked), 'nodes': len(current),
                            'edges': current.number_of_edges(), 'outcomes': process_outcomes()})
            if failed_edges:
                history[-1]['failed_edges'] = failed_edges
            if trace == 'graph':
                history[-1]['graph'] = _callback_copy(current, current)

    for event in _timeline(case, at, bool(actions)):
        if 'advance' not in event:
            seen.clear()
            period = None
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
                process = _start_process(current, options, seed, backend, fields)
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
        keys = set(event) - {'budget', 'budget_rule'}
        if len(keys) != 1:
            raise ValueError('each event must specify exactly one operation')
        key = keys.pop()
        if 'budget_rule' in event and (key != 'attack' or event['budget_rule'] not in ['attempts', 'successes']):
            raise ValueError('budget_rule is attempts or successes for attacks')
        if 'budget' in event and (key not in ['attack', 'defense', 'policy']
                                  or not isinstance(event['budget'], Integral) or event['budget'] < 0):
            raise ValueError('invalid event option')
        value = event[key]
        if key == 'decision':
            edit(actions)
        elif key == 'actions':
            edit(value)
        elif key in ['set_nodes', 'set_edges']:
            for item in value:
                *asset, data = item
                if not isinstance(data, dict) or not data:
                    raise ValueError('supply a nonempty attribute dictionary')
                if key == 'set_nodes':
                    node, = asset
                    if node in current and node not in protected[0]:
                        current.nodes[node].update(_callback_copy(data, current))
                else:
                    u, v = asset
                    if current.has_edge(u, v) and frozenset(asset) not in protected[1]:
                        attrs = current[u][v]
                        attrs.update(_callback_copy(data, current))
                        attrs.update(validate_data(attrs, fields))
                        if (process is not None and process.prm['model'] == 'crucitti'
                                and fields.get('efficiency') in data):
                            attrs[process._efficiency_key()] = process._initial_efficiency(attrs)
                        if local_routes is not None:
                            local_routes[u][v].update(attrs)
            if process is not None and hasattr(process, '_validate_links'):
                process._validate_links(current)
        elif key == 'degrade_nodes':
            if process is None or not hasattr(process, 'capacity'):
                raise ValueError('node derating requires a running cascade')
            for node, fraction in value:
                if not isinstance(fraction, Real) or not 0 <= fraction <= 1:
                    raise ValueError('degradation requires a retained fraction from zero to one')
                if node in current and node not in protected[0]:
                    process.capacity[node] *= native_number(fraction)
        elif key == 'degrade':
            for u, v, fraction in value:
                if not isinstance(fraction, Real) or not 0 <= fraction <= 1:
                    raise ValueError('degradation requires a retained fraction from zero to one')
                if not current.has_edge(u, v):
                    continue
                if capacity not in current[u][v]:
                    raise ValueError('degradation requires edge capacities')
                if frozenset((u, v)) not in protected[1]:
                    current[u][v][capacity] = native_number(current[u][v][capacity]) * native_number(fraction)
                    validate_data(current[u][v], fields)
                    if local_routes is not None:
                        local_routes[u][v].update(current[u][v])
        elif key == 'observe':
            observation = value(_callback_copy(current, current))
            observed = (_callback_copy(observation, current),)
        elif key == 'policy':
            if observed is None or 'budget' not in event:
                raise ValueError('a policy requires an explicit observation and budget')
            moves = value(_callback_copy(observed[0], state['reference']))
            if isinstance(moves, dict):
                moves = moves['actions']
            moves = _snapshot(list(moves))
            if sum(native_number(move.get('cost', 1)) for move in moves) > event['budget']:
                raise _Infeasible('response exceeds its budget')
            edit(moves)
            event = {'actions': moves}
            observed = None
        elif key == 'advance':
            if (process is None and coupling is None) or not isinstance(value, Integral) or value < 0:
                raise ValueError('advance requires a started process and nonnegative integer steps')
            for _ in range(value):
                model = process.prm['model'] if process is not None else 'coupled'
                operating = current
                if state['blocked_nodes'] or state['blocked_edges']:
                    if model in ['motter_lai', 'crucitti', 'local_load_sharing', 'coupled']:
                        raise ValueError('transmission blocking requires diffusion or influence')
                    operating = current.copy()
                    operating.remove_edges_from(list(operating.edges(state['blocked_nodes'])))
                    operating.remove_edges_from([tuple(edge) for edge in state['blocked_edges']])
                if coupling is None and model in ['motter_lai', 'crucitti']:
                    seen[cascade_state()] = clock
                failed, links = coupling.step(current, clock + 1) if coupling else (set(), [])
                if process is not None:
                    failed.update(_advance(operating, process))
                for u, v in links:
                    if current.has_edge(u, v):
                        unavailable[frozenset((u, v))] = dict(current[u][v])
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
                attempts = event.get('budget', 1)
                if attempts and event.get('budget_rule') == 'successes':
                    attempts = min(len(current) if nodes else current.size(),
                                   attempts + len(protected[0 if nodes else 1]))
                value = run_attack_method(current, value, k=attempts, edge_fields=fields,
                                          seed=rng.randrange(2**31) if attempts else None, backend=backend)
            failed, blocked = [], []
            for asset in value:
                if key == 'attack' and len(failed) >= event.get('budget', 1):
                    break
                if nodes:
                    if asset not in state['reference']:
                        raise ValueError('unknown node in scenario')
                    if asset in protected[0] or asset not in current:
                        blocked.append(asset)
                        continue
                    fail_node(asset)
                else:
                    u, v = asset
                    if u not in state['reference'] or v not in state['reference'] or u == v:
                        raise ValueError('invalid edge endpoints in scenario')
                    edge = frozenset(asset)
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
            changes = run_defense_method(current, value, k=budget,
                                         seed=rng.randrange(2**31) if budget else None, backend=backend,
                                         excluded=set(unavailable), edge_fields=fields, edge_attributes=edge_attributes)
            if get_defense_category(value) == 'node':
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
    if process is not None and process.prm['model'] == 'crucitti':
        n = len(graph)
        outcomes['original_pair_efficiency'] = (outcomes['network_efficiency'] * len(current) *
                                                (len(current) - 1) / (n * (n - 1))) if n > 1 else None
    return current, history, outcomes, termination, period


def evaluate(graph, plan=None, metrics=None, scenarios=None, aggregate=None, at=None,
             connectivity=None, disconnected=None, measure_options=None,
             seed=None, backend=None, trace=False, trials=None, reducers=None,
             edge_fields=None, edge_attributes=None, n_jobs=1):
    """Replay an ordered plan on independent copies and measure final outcomes.

    :param graph: simple undirected NetworkX graph
    :param plan: result of optimize, or a dictionary with an actions list
    :param metrics: scalar names or graph callbacks, defaults to largest component
    :param scenarios: fixed outages or ordered timelines, optionally weighted
    :param aggregate: mean (weighted), min or max, required for multiple cases
    :param at: name of the decision slot, inferred for a single slot
    :param connectivity: allow, preserve or require at each complete decision
    :param disconnected: by_measure, raise or largest_component at observation
    :param measure_options: per-measure keywords. Delivery metrics default to the delivered options
    :param seed: local seed for policy selections and sampled measures
    :param backend: cpu, auto or gpu for supported measures and policies
    :param trace: include ordered event histories, or 'graph' for independent graph snapshots
    :param n_jobs: CPU workers across cases and trials, 1 for serial or -1 for all available CPUs
    :param trials: independent trials per case, defaults to the plan's trial count or one
    :param reducers: named scalar functions of the ordered trial history
    :param edge_fields: attribute names by role, inherited from a supplied plan by default
    :param edge_attributes: mapping or function of two endpoints for new links
    :return: dictionary with aggregate scores and individual case records
    """

    plan = {'actions': []} if plan is None else _snapshot(plan)
    if not isinstance(plan, dict) or 'actions' not in plan:
        raise ValueError('plan must contain actions')
    metadata = plan.get('metadata', {})
    if connectivity is None:
        connectivity = metadata.get('connectivity', 'allow')
    if disconnected is None:
        disconnected = metadata.get('disconnected', 'by_measure')
    if backend is None:
        backend = metadata.get('backend', 'cpu')
    jobs = workers(n_jobs, backend)
    graph, fields = _validate_graph(graph, metadata.get('edge_fields') if edge_fields is None else edge_fields)
    if 'edge_fields' in metadata and fields != metadata['edge_fields']:
        raise ValueError('replay requires the original edge_fields')
    if 'reference' in metadata and metadata['reference'] != _fingerprint(graph, fields):
        raise ValueError('the plan was selected for a different reference graph or node order')
    at = metadata.get('at') if at is None else at
    seed = metadata.get('seed') if seed is None else seed
    if aggregate is None:
        aggregate = metadata.get('aggregate')
    if trials is None:
        trials = metadata.get('trials', 1)
    if measure_options is None:
        measure_options = metadata.get('measure_options', {})
    else:
        measure_options = _snapshot(measure_options)
    metrics = ['largest_connected_component'] if metrics is None else metrics
    if isinstance(metrics, str) or callable(metrics):
        metrics = [metrics]
    metrics = list(metrics)
    if not isinstance(measure_options, dict):
        raise ValueError('measure_options must map names to option dictionaries')
    for name, options in measure_options.items():
        if not isinstance(options, dict):
            raise ValueError('each measure requires a dictionary of options')
        role = _validate_references(name, options)
        if role and name in metrics:
            _normalized(graph, dict(options, normalized=True, edge_fields=fields), role)
        if (options.get('normalized') and name not in measures
                and name not in ['log_spanning_trees', 'alternative_betweenness', 'component_count',
                                 'vertex_integrity', 'bridges', 'articulation_points', 'triangle_support']
                and not (name == 'vertex_score' and options.get('kind') in ['strength', 'harmonic', 'betweenness'])
                and not (name == 'edge_score' and options.get('kind') == 'betweenness')):
            raise ValueError('normalized=True is not supported for {}'.format(name))
        if 'n_jobs' in options:
            raise ValueError('supply n_jobs at the top level')
        if set(options).intersection({'raw', 'backend', 'use_gpu', 'seed'}):
            raise ValueError('evaluate uses raw scores. Supply backend and seed at the top level')
        if name in measures and set(options) - {'normalized', 'weight_bound', 'ideal_efficiency', 'k',
                                                'timeout', 'distance_block_size', 'min_gpu_nodes'}:
            raise ValueError(f'unknown measure option for {name}')
    if connectivity not in ['allow', 'preserve', 'require']:
        raise ValueError('unknown connectivity rule')
    if reducers:
        reserved = {'reachable_pair_retention', 'reachable_pairs', 'operating_fraction', 'component_count',
                    'delivered', 'lost_demand', 'reachable_demand', 'delivery_fraction', 'retained_efficiency',
                    'detour_fraction', 'detection_delay', 'edge_expansion', 'toughness', 'vertex_integrity',
                    'scattering_number', 'vertex_tenacity', 'pair_resistance', 'log_spanning_trees',
                    'resistance_decrease', 'radius', 'bridges', 'articulation_points'}
        reserved.update(['relative_spectral_gap', 'relative_conductance'])
        reserved.update(['operating_edge_fraction', 'available_capacity_fraction'])
        reserved.update(structural_scores)
        reserved.update(['reference_pair_fraction', 'reachable_pair_fraction', 'reference_efficiency_ratio'])
        if set(reducers).intersection(set(measures) | reserved):
            raise ValueError('a reducer cannot override a registered measure')
    if not metrics:
        raise ValueError('supply at least one metric')
    cases = [{}] if scenarios is None else scenarios
    cases = _snapshot([cases] if isinstance(cases, dict) else list(cases))
    if not cases or (len(cases) > 1 and aggregate is None):
        raise ValueError('supply scenarios and an explicit aggregate for multiple cases')
    if aggregate not in [None, 'mean', 'min', 'max']:
        raise ValueError('aggregate must be mean, min or max')
    if backend not in ['auto', 'cpu', 'gpu']:
        raise ValueError('unknown backend')

    if not isinstance(trials, Integral) or trials < 1:
        raise ValueError('trials must be a positive integer')
    if any(not _positive(case.get('weight', 1)) for case in cases):
        raise ValueError('scenario weights must be positive and finite')
    if len(cases) == trials == 1 and jobs > 1 and 'alternative_betweenness' in metrics:
        measure_options.setdefault('alternative_betweenness', {})['n_jobs'] = jobs

    def trial(item):
        case, child = item
        current, history, outcomes, termination, period = _run(
            graph, plan, case, at, child, connectivity, backend, trace or bool(reducers), fields, edge_attributes)
        for name, reducer in (reducers or {}).items():
            if name in outcomes:
                raise ValueError('a reducer cannot replace a process output')
            outcomes[name] = reducer(_callback_copy(history, graph))
        values, status, count = _observations(current, graph, metrics, disconnected,
                                              measure_options or {}, child, backend, outcomes, fields)
        return {'scores': values, 'status': status, 'seed': child,
                'observed_nodes': count, 'reference_nodes': len(graph), 'trace': history if trace else [],
                'termination': termination, 'period': period}

    # Draw the same seeds in case-major order regardless of worker scheduling.
    rng = Random(seed)
    tasks = ((case, rng.randrange(2**31)) for case in cases for _ in range(trials))
    results = ordered(trial, tasks, jobs)
    records = []
    for case in cases:
        case_weight = case.get('weight', 1)
        runs = [next(results)[1] for _ in range(trials)]
        if trials == 1:
            records.append(dict(runs[0], weight=case_weight))
        else:
            means, errors = {}, {}
            for name in runs[0]['scores']:
                samples = [run['scores'][name] for run in runs]
                if None in samples:
                    means[name] = None
                    continue
                means[name] = sum(v / trials for v in samples)
                if math.isfinite(means[name]):
                    scale = math.sqrt(trials * (trials - 1))
                    errors[name] = math.hypot(*((v - means[name]) / scale for v in samples))
            records.append({'scores': means, 'standard_error': errors, 'trials': runs, 'weight': case_weight})

    scores = {}
    # Normalize before multiplication so a common weight scale cannot overflow.
    scale = max(record['weight'] for record in records)
    weights = [record['weight'] / scale for record in records]
    total = sum(weights)
    for name in records[0]['scores']:
        values = [record['scores'][name] for record in records]
        if None in values:
            scores[name] = None
        elif aggregate in ['min', 'max']:
            scores[name] = (min if aggregate == 'min' else max)(values)
        elif len(records) == 1:
            scores[name] = values[0]
        elif any(math.isinf(v) for v in values):
            # A positive weight can round to zero and turn 0 * infinity into NaN.
            if math.inf in values and -math.inf in values:
                scores[name] = None
            else:
                scores[name] = math.inf if math.inf in values else -math.inf
        else:
            scores[name] = sum((w / total) * value for w, value in zip(weights, values))

    return {'scores': scores, 'cases': records, 'edge_fields': fields}
