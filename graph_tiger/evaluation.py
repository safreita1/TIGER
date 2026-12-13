"""Replay graph decisions and compare outcomes on matched scenarios."""

from collections.abc import Iterator
from concurrent.futures import TimeoutError as FutureTimeoutError
from copy import deepcopy
from functools import partial
from hashlib import sha256
import math
from numbers import Integral, Real
from random import Random

import networkx as nx

from graph_tiger._parallel import ordered, workers
from graph_tiger.attacks import get_attack_category, run_attack_method
from graph_tiger.defenses import get_defense_category, run_defense_method
from graph_tiger.edge_manipulation import _apply_edge_edit
from graph_tiger.measures import run_measure
from graph_tiger.structure import structural_scores
from graph_tiger.indices import cut_indices, _electrical, _resistance_decrease
from graph_tiger.service import delivery, pair_service, _positive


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


def _fingerprint(graph, weight=None):
    """Identify the reference topology and the tie-breaking node order."""

    order = {v: i for i, v in enumerate(graph)}
    edges = sorted((min(order[u], order[v]), max(order[u], order[v])) for u, v in graph.edges)
    if weight is not None or any('capacity' in data for _, _, data in graph.edges(data=True)):
        nodes = list(graph)
        edges = [(i, j, graph[nodes[i]][nodes[j]].get(weight), graph[nodes[i]][nodes[j]].get('capacity'))
                 for i, j in edges]
    return sha256(repr((tuple(graph), edges)).encode('utf8')).hexdigest()


def _validate_graph(graph, weight=None):
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('plans require a simple undirected graph')
    if weight is not None:
        if not isinstance(weight, str) or any(not _positive(data.get(weight)) for _, _, data in graph.edges(data=True)):
            raise ValueError('every edge needs a finite positive weight in the chosen field')
    elif any(data.get('weight', 1) != 1 for _, _, data in graph.edges(data=True)):
        raise ValueError('plans require unit weights, use an explicit unweighted copy')


def _apply(graph, actions, connectivity, protected, unavailable, weight=None, state=None):
    """Commit edits to a private working copy, checking whole-action feasibility."""

    if connectivity not in ['allow', 'preserve', 'require']:
        raise ValueError('unknown connectivity rule')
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
            graph[u][v].update(data)
        if added:
            _validate_graph(graph, weight)
        for u, v, amount in action.get('capacity', []):
            if not _positive(amount):
                raise ValueError('provide a positive capacity increment')
            if not graph.has_edge(u, v):
                raise _Infeasible('capacity requires an operating edge')
            if 'capacity' not in graph[u][v]:
                raise ValueError('an upgrade requires an existing capacity')
            graph[u][v]['capacity'] += amount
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
                  weight=None, weight_kind='distance'):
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
                deliveries[key] = delivery(graph, weight=weight, **options)
            value = deliveries[key][name]
        elif name in ['retained_efficiency', 'detour_fraction']:
            if service is None:
                base, current, distance = reference, graph, weight
                if 'original_pair_efficiency' in outcomes:
                    from graph_tiger.cascading import Cascading

                    base = reference.copy()
                    nx.set_edge_attributes(base, 1., 'distance')
                    current = Cascading.get_efficiency_graph(graph)
                    distance = 'distance'
                service = pair_service(base, current, distance, **measure_options.get('detour_fraction', {}))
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
                cuts = cut_indices(graph)
            value = cuts[name]
        elif name in ['pair_resistance', 'log_spanning_trees']:
            if weight is not None and weight_kind != 'conductance':
                raise ValueError('electrical metrics require conductance weights')
            value = _electrical(graph, name, weight, **measure_options.get(name, {}))
        elif name == 'resistance_decrease':
            if weight is not None or backend == 'gpu':
                raise ValueError('resistance_decrease requires a CPU unit graph')
            value = _resistance_decrease(reference, graph)
        elif name in structural_scores:
            if weight is not None or backend == 'gpu':
                raise ValueError('structural scores require a CPU unit graph')
            options = measure_options.get(name, {})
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
            if weight is not None or backend == 'gpu':
                raise ValueError('reference efficiency requires a CPU unit graph')
            def efficiency_sum(network):
                return sum(1 / d for u in reference if u in network
                           for v, d in nx.single_source_shortest_path_length(network, u).items()
                           if d and v in reference)

            original = efficiency_sum(reference)
            value = efficiency_sum(graph) / original if original else None
        elif name == 'reachable_pairs':
            value = _pairs(graph)
        elif name == 'component_count':
            value = nx.number_connected_components(graph)
        elif name == 'operating_fraction':
            value = len(set(graph) & set(reference)) / len(reference) if reference else None
        elif not graph and name in ['node_connectivity', 'edge_connectivity']:
            value = None
        elif name in ['diameter', 'average_distance', 'radius'] and (not graph or not nx.is_connected(graph)):
            value = None
        elif weight is not None and name in ['diameter', 'average_distance', 'radius']:
            distances = nx.all_pairs_dijkstra_path_length(graph, weight=weight)
            if name == 'average_distance':
                value = sum(sum(d.values()) for _, d in distances) / (len(graph) * (len(graph) - 1)) if len(graph) > 1 else 0
            else:
                value = (max if name == 'diameter' else min)(max(d.values()) for _, d in distances)
        elif name == 'radius':
            value = nx.radius(graph) if graph and nx.is_connected(graph) else None
        elif name in ['bridges', 'articulation_points']:
            value = sum(1 for _ in (nx.bridges(graph) if name == 'bridges' else nx.articulation_points(graph)))
        else:
            try:
                working = graph
                if weight is not None:
                    families = {'distance': set(), 'strength': {'spectral_radius', 'spectral_gap', 'natural_connectivity'},
                                'conductance': {'number_spanning_trees', 'effective_resistance', 'algebraic_connectivity'}}
                    if name not in families[weight_kind] | {'largest_connected_component'}:
                        raise ValueError('unsupported weight interpretation for {}'.format(name))
                    working = graph.copy()
                    for _, _, data in working.edges(data=True):
                        data['weight'] = data[weight]
                value = run_measure(working, name, raw=True, seed=seed, backend=backend,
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


def _start_process(graph, event, seed, backend):
    """Initialize one existing TIGER model without an implicit second trigger."""

    from graph_tiger.cascading import Cascading
    from graph_tiger.diffusion import Diffusion
    from graph_tiger.influence import Influence

    model = event['start']
    options = dict(event)
    options.pop('start')
    common = dict(model=model, runs=1, steps=1, seed=seed, backend=backend,
                  _prepare_plots=False)
    if model in ['motter_lai', 'crucitti', 'local_load_sharing']:
        if set(options) - {'r', 'initial_load', 'capacities', 'allocation', 'beta', 'overload_tolerance'}:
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
        if set(options) - {'seeds', 'probability', 'weight', 'threshold', 'initial_state',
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
        routing = process.get_efficiency_graph(current)
        process.load = process.get_load(routing, weight='distance')
        process.run_crucitti_step()
    elif model in ['SIS', 'SIR']:
        process.infected.intersection_update(current)
        process.vaccinated.intersection_update(current)
        if current:
            process._run_array_simulation('cpu')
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


def _run(graph, plan, case, at, seed, connectivity, backend, trace, weight):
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
    rng = Random(seed)
    actions = plan.get('actions', [])

    def edit(moves):
        if process is not None and any(move.get('relays') or move.get('repaired_nodes') for move in moves):
            raise ValueError('add or restore sites before initializing the process')
        _apply(current, moves, connectivity, protected, unavailable, weight, state)
        if process is not None and process.prm['model'] in ['independent_cascade', 'competitive_cascade',
                                                            'linear_threshold']:
            process._validate_links(current)
        if local_routes is not None:
            # Mirror link edits in order. A failed site keeps its last routes
            # until its load is transferred, even if it fails before advance.
            for move in moves:
                local_routes.remove_edges_from(move.get('removed', []))
                local_routes.add_edges_from(move.get('added', []))
                local_routes.add_edges_from(move.get('repaired', []))

    def cascade_state():
        return (tuple(current), tuple(round(d.get('efficiency', 1), 12)
                                      for _, _, d in current.edges(data=True)))

    def record(event, failed=(), blocked=()):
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
                            'edges': current.number_of_edges(), 'outcomes': _outcomes(process, current)})

    for event in _timeline(case, at, bool(actions)):
        if 'advance' not in event:
            seen.clear()
            period = None
        if 'start' in event:
            if weight is not None:
                raise ValueError('weighted service and structural process models require separate projections')
            if process is not None:
                raise ValueError('only one process may be started in a timeline')
            process = _start_process(current, event, seed, backend)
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
        elif key == 'degrade':
            for u, v, fraction in value:
                if not isinstance(fraction, Real) or not 0 <= fraction <= 1:
                    raise ValueError('degradation requires a retained fraction from zero to one')
                if not current.has_edge(u, v):
                    continue
                if 'capacity' not in current[u][v]:
                    raise ValueError('degradation requires edge capacities')
                if frozenset((u, v)) not in protected[1]:
                    current[u][v]['capacity'] *= fraction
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
            if sum(move.get('cost', 1) for move in moves) > event['budget']:
                raise _Infeasible('response exceeds its budget')
            edit(moves)
            event = {'actions': moves}
            observed = None
        elif key == 'advance':
            if process is None or not isinstance(value, Integral) or value < 0:
                raise ValueError('advance requires a started process and nonnegative integer steps')
            for _ in range(value):
                model = process.prm['model']
                operating = current
                if state['blocked_nodes'] or state['blocked_edges']:
                    if model in ['motter_lai', 'crucitti', 'local_load_sharing']:
                        raise ValueError('transmission blocking requires diffusion or influence')
                    operating = current.copy()
                    operating.remove_edges_from(list(operating.edges(state['blocked_nodes'])))
                    operating.remove_edges_from([tuple(edge) for edge in state['blocked_edges']])
                if model in ['motter_lai', 'crucitti']:
                    signature = cascade_state()
                    seen[signature] = clock
                failed = _advance(operating, process)
                current.remove_nodes_from(failed)
                clock += 1
                if model in ['motter_lai', 'crucitti']:
                    signature = cascade_state()
                    period = clock - seen[signature] if signature in seen else None
                elif model == 'local_load_sharing':
                    period = 1 if not failed and not (process.failed - process.processed) else None
                record(event, [v for v in process.graph_og if v in failed])
            continue
        elif key in ['remove_nodes', 'remove_edges', 'attack']:
            nodes = key == 'remove_nodes'
            if key == 'attack':
                nodes = get_attack_category(value) == 'node'
                if weight is not None:
                    raise ValueError('named attacks require an unweighted projection')
                attempts = event.get('budget', 1)
                if attempts and event.get('budget_rule') == 'successes':
                    attempts = min(len(current) if nodes else current.size(),
                                   attempts + len(protected[0 if nodes else 1]))
                value = run_attack_method(current, value, k=attempts,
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
                    state['failed_nodes'][asset] = dict(current.nodes[asset])
                    for u, v, data in current.edges(asset, data=True):
                        state['incident'][frozenset((u, v))] = dict(data)
                    current.remove_node(asset)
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
            if weight is not None:
                raise ValueError('named defenses require an unweighted projection')
            budget = event.get('budget', 1)
            changes = run_defense_method(current, value, k=budget,
                                         seed=rng.randrange(2**31) if budget else None, backend=backend,
                                         excluded=set(unavailable))
            if get_defense_category(value) == 'node':
                protected[0].update(changes)
                event = dict(event, selected=list(changes))
            else:
                edits = [{'added': [edge], 'removed': changes.get('removed', [])[i:i + 1]}
                         for i, edge in enumerate(changes['added'])]
                edit(edits)
                event = dict(event, selected=edits)
        else:
            raise ValueError("unknown event '{}'".format(key))
        record(event)

    outcomes = _outcomes(process, current)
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
             weight=None, weight_kind=None, n_jobs=1):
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
    :param trace: include ordered event histories
    :param n_jobs: CPU workers across cases and trials, 1 for serial or -1 for all available CPUs
    :param trials: independent trials per case, defaults to the plan's trial count or one
    :param reducers: named scalar functions of the ordered trial history
    :param weight: optional positive edge attribute. Supply attributes on additions
    :param weight_kind: distance, strength or conductance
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
    weight = metadata.get('weight') if weight is None else weight
    weight_kind = metadata.get('weight_kind', 'distance') if weight_kind is None else weight_kind
    if weight_kind not in ['distance', 'strength', 'conductance']:
        raise ValueError('unknown weight interpretation')
    _validate_graph(graph, weight)
    if 'weight' in metadata and (weight != metadata['weight'] or weight_kind != metadata['weight_kind']):
        raise ValueError('replay requires the original weight interpretation')
    if 'reference' in metadata and metadata['reference'] != _fingerprint(graph, weight):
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
    for options in measure_options.values():
        if not isinstance(options, dict):
            raise ValueError('each measure requires a dictionary of options')
        if 'n_jobs' in options:
            raise ValueError('supply n_jobs at the top level')
        if set(options).intersection({'raw', 'backend', 'use_gpu', 'seed'}):
            raise ValueError('evaluate uses raw scores. Supply backend and seed at the top level')
    metrics = ['largest_connected_component'] if metrics is None else metrics
    if isinstance(metrics, str) or callable(metrics):
        metrics = [metrics]
    metrics = list(metrics)
    if weight is not None and weight_kind != 'distance' and set(metrics).intersection({
            'delivery_fraction', 'delivered', 'reachable_demand', 'lost_demand', 'detour_fraction',
            'diameter', 'average_distance', 'radius', 'retained_efficiency'}):
        raise ValueError('distance measures require length weights')
    if connectivity not in ['allow', 'preserve', 'require']:
        raise ValueError('unknown connectivity rule')
    if weight is not None and backend == 'gpu':
        raise ValueError('weighted plans require CPU evaluation')
    if reducers:
        from graph_tiger.measures import measures

        reserved = {'reachable_pair_retention', 'reachable_pairs', 'operating_fraction', 'component_count',
                    'delivered', 'lost_demand', 'reachable_demand', 'delivery_fraction', 'retained_efficiency',
                    'detour_fraction', 'detection_delay', 'edge_expansion', 'toughness', 'vertex_integrity',
                    'scattering_number', 'vertex_tenacity', 'pair_resistance', 'log_spanning_trees',
                    'resistance_decrease', 'radius', 'bridges', 'articulation_points'}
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
            graph, plan, case, at, child, connectivity, backend, trace or bool(reducers), weight)
        for name, reducer in (reducers or {}).items():
            if name in outcomes:
                raise ValueError('a reducer cannot replace a process output')
            outcomes[name] = reducer(_callback_copy(history, graph))
        values, status, count = _observations(current, graph, metrics, disconnected,
                                              measure_options or {}, child, backend, outcomes, weight, weight_kind)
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
                means[name] = None if None in samples else sum(samples) / trials
                if means[name] is not None and math.isfinite(means[name]):
                    variance = sum((v - means[name]) ** 2 for v in samples) / (trials - 1)
                    errors[name] = math.sqrt(variance / trials)
            records.append({'scores': means, 'standard_error': errors, 'trials': runs, 'weight': case_weight})

    scores = {}
    for name in records[0]['scores']:
        values = [record['scores'][name] for record in records]
        if None in values:
            scores[name] = None
        elif aggregate in ['min', 'max']:
            scores[name] = (min if aggregate == 'min' else max)(values)
        elif len(records) == 1:
            scores[name] = values[0]
        else:
            total = sum(record['weight'] for record in records)
            scores[name] = sum(record['weight'] * record['scores'][name] for record in records) / total

    return {'scores': scores, 'cases': records}
