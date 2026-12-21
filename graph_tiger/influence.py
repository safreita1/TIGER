from collections import Counter, defaultdict
from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from graph_tiger._validation import (native_number, positive, probability as valid_probability, reported_number,
                                     threshold_number)
from graph_tiger.simulations import Simulation, _simulation_options
from graph_tiger.utils import _items, counter_random, select_backend


class Influence(Simulation):
    """
    Simulate progressive or reversible influence on a NetworkX graph.

    Independent-cascade and linear-threshold conventions follow :cite:`kempe2003maximizing`.
    The voter model follows :cite:`clifford1973model`; the competitive process is
    based on :cite:`bharathi2007competitive` with an explicit same-round tie rule.

    :param graph: simple Graph or DiGraph. A voter copies an incoming neighbor.
    :param model: independent_cascade, linear_threshold, voter, or competitive_cascade
    :param runs: positive number of independent realizations to average
    :param steps: number of synchronous rounds or asynchronous voter updates
    :param seeds: initially active nodes for independent cascade or linear threshold
    :param probability: per-contact probability in [0, 1] or a competitive message mapping. Omit
        with mapped edge probabilities.
    :param edge_fields: strength for linear threshold and voter, probability for cascades
    :param threshold: scalar, node-attribute name, or node-to-threshold mapping
    :param initial_state: complete node-to-state mapping for the voter model
    :param message_seeds: message-to-seed-set mapping for competitive cascade
    :param tracked_state: state or message counted in the returned trajectory
    :param tie_break: random or priority for simultaneous competitive-cascade arrivals
    :param priority: message order used when tie_break is priority
    :param backend: cpu, gpu, or auto. The asynchronous voter model is CPU-only
    :param kwargs: see parent class Simulation for random seed and plotting options
    """

    models = {
        'independent_cascade',
        'linear_threshold',
        'voter',
        'competitive_cascade'
    }

    _allows_directed = True
    _batch_history = 'none'

    @_simulation_options
    def __init__(self, graph, model='independent_cascade', runs=10, steps=100,
                 seeds=None, probability=..., threshold='threshold',
                 initial_state=None, message_seeds=None, tracked_state=1,
                 tie_break='random', priority=None, **kwargs):
        super().__init__(graph, runs, steps, **kwargs)

        if model in ['independent_cascade', 'competitive_cascade']:
            if 'probability' in self.edge_fields:
                if probability is not ...:
                    raise ValueError('choose a scalar or an edge probability')
                probability = self.edge_fields['probability']
            elif isinstance(probability, str):
                raise ValueError('use edge_fields for edge probabilities')
        if isinstance(probability, Mapping):
            probability = dict(probability)
        self.prm.update({
            'model': model,
            'seeds': set() if seeds is None else set(_items(seeds, 'seeds')),
            'probability': 0.1 if probability is ... else probability,
            'threshold': dict(threshold) if isinstance(threshold, Mapping) else threshold,
            'initial_state': None if initial_state is None else dict(initial_state),
            'message_seeds': None if message_seeds is None else {
                message: set(_items(nodes, 'message seeds')) for message, nodes in message_seeds.items()
            },
            'tracked_state': tracked_state,
            'tie_break': tie_break,
            'priority': None if priority is None else tuple(priority),
            'backend': 'cpu',
            'min_gpu_nodes': None
        })
        self._set_options(kwargs)

        self.node_order = tuple(self.graph_og.nodes)
        self.node_index = {node: index for index, node in enumerate(self.node_order)}
        self.validate_parameters()

        self._configure_measure(counts=True)
        self._prepare_plots()
        self.reset_simulation()

    def validate_parameters(self):
        """Validate graph, model, initial-state, and model-specific parameters.

        :return: None on success. Raises ValueError for invalid model inputs.
        """
        if self.prm['model'] not in self.models:
            raise ValueError('unknown influence model')
        if self.prm['model'] == 'voter' and self.prm['backend'] == 'gpu':
            raise ValueError('the asynchronous voter model is CPU-only')
        if self.graph_og.is_multigraph():
            raise ValueError('influence models require a simple graph')

        nodes = set(self.graph_og.nodes)
        model = self.prm['model']

        if model in {'independent_cascade', 'linear_threshold'}:
            if not self.prm['seeds'].issubset(nodes):
                raise ValueError('seeds must belong to the graph')

        if model == 'voter':
            state = self.prm['initial_state']
            if state is None or set(state) != nodes:
                raise ValueError('initial_state must assign every graph node')
            try:
                state_values = set(state.values())
            except TypeError as error:
                raise ValueError('voter states must be hashable') from error
            if self.prm['tracked_state'] not in state_values:
                raise ValueError('tracked_state must occur in initial_state')

        if model == 'competitive_cascade':
            message_seeds = self.prm['message_seeds']
            if message_seeds and None in message_seeds:
                raise ValueError('None is reserved for unclaimed nodes')
            if not message_seeds:
                raise ValueError('message_seeds must contain at least one message')
            assigned = set()
            for seeds in message_seeds.values():
                if not seeds.issubset(nodes):
                    raise ValueError('message seeds must belong to the graph')
                if assigned.intersection(seeds):
                    raise ValueError('message seed sets must be disjoint')
                assigned.update(seeds)
            if self.prm['tracked_state'] not in message_seeds:
                raise ValueError('tracked_state must name a competitive message')
            if self.prm['tie_break'] not in {'random', 'priority'}:
                raise ValueError("tie_break must be 'random' or 'priority'")
            if self.prm['tie_break'] == 'priority':
                priority = self.prm['priority'] or ()
                if len(priority) != len(message_seeds) or set(priority) != set(message_seeds):
                    raise ValueError('priority must contain every message exactly once')

        self._validate_inputs(self.graph_og)

    def _validate_inputs(self, graph):
        """Check the current thresholds or transmission probabilities after graph edits."""

        if self.prm['model'] == 'linear_threshold':
            return self._validate_linear_threshold(graph)
        if self.prm['model'] not in {'independent_cascade', 'competitive_cascade'}:
            return

        probability = self.prm['probability']
        if self.prm['model'] == 'competitive_cascade' and isinstance(probability, dict):
            if set(probability) != set(self.prm['message_seeds']):
                raise ValueError('probability mapping must contain every message')
            values = probability.values()
        else:
            values = [probability]

        for value in values:
            if isinstance(value, str):
                for _, _, data in graph.edges(data=True):
                    if not valid_probability(data.get(value)):
                        raise ValueError('edge probabilities must be in [0, 1]')
            elif not valid_probability(value):
                raise ValueError('probability must be in [0, 1]')

    def _validate_linear_threshold(self, graph):
        threshold = self.prm['threshold']
        if isinstance(threshold, dict):
            if set(threshold) != set(self.graph_og.nodes):
                raise ValueError('threshold mapping must contain every graph node')
            values = threshold.values()
        elif isinstance(threshold, str):
            values = []
            for _, data in graph.nodes(data=True):
                if threshold not in data:
                    raise ValueError('every node must have the threshold attribute')
                values.append(data[threshold])
        else:
            values = [threshold]
        if any(not positive(value) for value in values):
            raise ValueError('linear-threshold values must be positive')

    def reset_simulation(self):
        """Reset graph state and advance to the next reproducible random stream.

        :return: None. Restores initial conditions and advances the local random stream.
        """
        self.begin_reset()
        # Array transitions read the graph. Only expose an independent copy outside a batch.
        self.graph = self.graph_og.copy() if self._record_history else self.graph_og
        if self._record_history:
            self._batch_edges = None
        self.sim_info = defaultdict()
        self.changed = set()
        self.influence = dict.fromkeys(self.node_order, 0.)
        self._received = {}

        model = self.prm['model']
        if model in {'independent_cascade', 'linear_threshold'}:
            self.active = set(self.prm['seeds'])
            self.frontier = set(self.active)
            self.state = {node: int(node in self.active) for node in self.node_order}
            self.changed = set(self.active)
            self.state_values = [0, 1]
        elif model == 'voter':
            self.state = dict(self.prm['initial_state'])
            self.state_values = list(dict.fromkeys(self.state.values()))
        else:
            self.messages = tuple(self.prm['message_seeds'])
            self.state = dict.fromkeys(self.node_order)
            self.frontiers = {}
            for message, seeds in self.prm['message_seeds'].items():
                self.frontiers[message] = set(seeds)
                for node in seeds:
                    self.state[node] = message
                    self.changed.add(node)
            self.state_values = [None, *self.messages]

        self.prm['max_val'] = max(1, len(self.state_values) - 1)
        self.track_simulation(0)

    def _ordered(self, nodes):
        return sorted(nodes, key=self.node_index.__getitem__)

    def _targets(self, node):
        if self.graph.is_directed():
            return self._ordered(self.graph.successors(node))
        return self._ordered(self.graph.neighbors(node))

    def _strength(self, source, target):
        key = self.edge_fields.get('strength')
        return self.graph[source][target][key] if key else 1.

    def _edge_probability(self, source, target, message=None):
        probability = self.prm['probability']
        if isinstance(probability, dict):
            probability = probability[message]
        if isinstance(probability, str):
            probability = self.graph[source][target][probability]
        return native_number(probability)

    def _threshold(self, node):
        threshold = self.prm['threshold']
        if isinstance(threshold, dict):
            threshold = threshold[node]
        elif isinstance(threshold, str):
            threshold = self.graph.nodes[node][threshold]
        return native_number(threshold)

    def run_independent_cascade_step(self):
        """Advance one synchronous independent-cascade frontier.

        :return: set of nodes activated in this round
        """
        activated = set()
        for source in self._ordered(self.frontier):
            for target in self._targets(source):
                if target in self.active:
                    continue
                if self.random.random() < self._edge_probability(source, target):
                    activated.add(target)
        self.active.update(activated)
        self.frontier = activated
        for node in activated:
            self.state[node] = 1
        return activated

    def run_linear_threshold_step(self):
        """Advance one synchronous linear-threshold frontier.

        :return: set of nodes activated in this round
        """
        for source in self._ordered(self.frontier):
            for target in self._targets(source):
                if target in self.active:
                    continue
                # A timeline can change links after the source has contributed.
                total = self._received.get(target)
                if total is None:
                    total = threshold_number(self.influence[target])
                self._received[target] = total + threshold_number(self._strength(source, target))
                self.influence[target] = reported_number(self._received[target])

        activated = {
            node for node in self.node_order
            if node not in self.active
            and self._received.get(node, self.influence[node]) >= threshold_number(self._threshold(node))
        }
        self.active.update(activated)
        self.frontier = activated
        for node in activated:
            self.state[node] = 1
        return activated

    def run_voter_step(self):
        """Perform one asynchronous node-copying event.

        :return: the changed node as a set, or an empty set
        """
        if not self.node_order:
            return set()
        node = self.random.choice(self.node_order)
        incoming = self.graph.pred if self.graph.is_directed() else self.graph.adj
        neighbors = tuple(incoming[node])
        if not neighbors:
            return set()
        strength = self.edge_fields.get('strength')
        if strength:
            weights = [incoming[node][v][strength] for v in neighbors]
            scale = max(weights)
            if not scale:
                return set()
            source = self.random.choices(neighbors, weights=[w / scale for w in weights])[0]
        else:
            source = self.random.choice(neighbors)
        if self.state[node] == self.state[source]:
            return set()
        self.state[node] = self.state[source]
        return {node}

    def run_competitive_cascade_step(self):
        """Advance all competitive-message frontiers by one synchronous round.

        :return: set of nodes that received at least one successful proposal
        """
        proposals = defaultdict(set)
        for message in self.messages:
            for source in self._ordered(self.frontiers[message]):
                for target in self._targets(source):
                    if self.state[target] is not None:
                        continue
                    if self.random.random() < self._edge_probability(source, target, message):
                        proposals[target].add(message)

        next_frontiers = {message: set() for message in self.messages}
        for target in self._ordered(proposals):
            candidates = proposals[target]
            if len(candidates) == 1:
                message = next(iter(candidates))
            elif self.prm['tie_break'] == 'priority':
                message = next(item for item in self.prm['priority'] if item in candidates)
            else:
                message = self.random.choice([
                    item for item in self.messages if item in candidates
                ])
            self.state[target] = message
            next_frontiers[message].add(target)

        self.frontiers = next_frontiers
        return set(proposals)

    def _absorbed(self):
        model = self.prm['model']
        if model in {'independent_cascade', 'linear_threshold'}:
            return not self.frontier
        if model == 'competitive_cascade':
            return not any(self.frontiers.values())
        return not any(
            self.state[source] != self.state[target]
            for source, target in self.graph.edges
        )

    def _edge_arrays(self):
        """Return stable directed-edge indices for vectorized models."""

        if self.graph is self.graph_og and self._batch_edges is not None:
            return self._batch_edges
        sources = []
        targets = []
        edges = []
        for source in self.node_order:
            # A timeline can take a node offline and restore it at its original index.
            if source not in self.graph:
                continue
            for target in self._targets(source):
                sources.append(self.node_index[source])
                targets.append(self.node_index[target])
                edges.append((source, target))
        contacts = np.asarray(sources), np.asarray(targets), edges
        if self.graph is self.graph_og:
            self._batch_edges = contacts
        return contacts

    def _run_progressive_array(self, selected):
        """Run progressive influence with equivalent NumPy or CuPy arrays."""

        if selected == 'gpu':
            import cupy as xp
        else:
            xp = np

        sources_host, targets_host, edges = self._edge_arrays()
        sources = xp.asarray(sources_host, dtype=xp.int64)
        targets = xp.asarray(targets_host, dtype=xp.int64)
        active = xp.asarray([node in self.active for node in self.node_order], dtype=xp.bool_)
        frontier = xp.asarray([node in self.frontier for node in self.node_order], dtype=xp.bool_)
        influence = xp.asarray([self.influence[node] for node in self.node_order], dtype=xp.float64)

        if self.prm['model'] == 'independent_cascade':
            probabilities = xp.asarray([
                self._edge_probability(source, target) for source, target in edges
            ])
        else:
            weights = xp.asarray([
                self._strength(source, target) for source, target in edges
            ], dtype=xp.float64)
            thresholds = xp.asarray([
                self._threshold(node) for node in self.node_order
            ], dtype=xp.float64)

        self.track_simulation(0)
        for step in range(self.prm['steps']):
            activated = xp.zeros(len(self.node_order), dtype=xp.bool_)
            if self.prm['model'] == 'independent_cascade':
                random_values = counter_random(
                    xp, len(edges), self._run_seed, self._reserve_draws(len(edges))
                )
                successful = (frontier[sources] & ~active[targets]
                              & (random_values < probabilities))
                activated[targets[successful]] = True
            else:
                contribution = xp.zeros(len(self.node_order), dtype=xp.float64)
                xp.add.at(contribution, targets, weights * frontier[sources])
                influence = influence + contribution
                activated = ~active & (contribution > 0) & (influence >= thresholds)
                if 'strength' in self.edge_fields:
                    # The static graph lets us recheck just the borderline sums from active
                    # neighbors. The error bound selects sums to recompute, never activations.
                    near = xp.abs(influence - thresholds) <= thresholds * (len(active) * np.finfo(float).eps)
                    indices = xp.flatnonzero(~active & (contribution > 0) & near)
                    if indices.size:
                        previous = xp.asnumpy(active) if selected == 'gpu' else active
                        incoming = self.graph.pred if self.graph.is_directed() else self.graph.adj
                        for i in indices.tolist():
                            node = self.node_order[i]
                            total = sum(threshold_number(self._strength(v, node)) for v in incoming[node]
                                        if previous[self.node_index[v]])
                            influence[i] = reported_number(total)
                            activated[i] = total >= threshold_number(self._threshold(node))

            active = active | activated
            frontier = activated
            if not self._record_history and selected == 'cpu':
                count = int(np.count_nonzero(active))
                self.sim_info[step + 1] = {'active': count}
                if not frontier.any():
                    for remaining in range(step + 2, self.prm['steps'] + 1):
                        self.sim_info[remaining] = {'active': count}
                    break
                continue
            if selected == 'gpu':
                active_host = xp.asnumpy(active)
                frontier_host = xp.asnumpy(frontier)
                influence_host = xp.asnumpy(influence)
            else:
                active_host = active
                frontier_host = frontier
                influence_host = influence

            self.active = {
                node for node, value in zip(self.node_order, active_host) if value
            }
            self.frontier = {
                node for node, value in zip(self.node_order, frontier_host) if value
            }
            self.changed = set(self.frontier)
            self.state = {
                node: int(value) for node, value in zip(self.node_order, active_host)
            }
            self.influence = {
                node: float(value)
                for node, value in zip(self.node_order, influence_host)
            }
            self.track_simulation(step + 1)

    def _run_competitive_array(self, selected):
        """Run competitive cascade proposals and tie resolution on arrays."""

        if selected == 'gpu':
            import cupy as xp
        else:
            xp = np

        sources_host, targets_host, edges = self._edge_arrays()
        sources = xp.asarray(sources_host, dtype=xp.int64)
        targets = xp.asarray(targets_host, dtype=xp.int64)
        indices = {message: i for i, message in enumerate(self.messages)}
        state = xp.asarray([indices.get(self.state[node], -1) for node in self.node_order], dtype=xp.int64)
        frontiers = xp.zeros(
            (len(self.messages), len(self.node_order)), dtype=xp.bool_
        )
        for message_index, message in enumerate(self.messages):
            for node in self.frontiers[message]:
                frontiers[message_index, self.node_index[node]] = True
        probabilities = xp.asarray([
            [self._edge_probability(source, target, message)
             for source, target in edges]
            for message in self.messages
        ])
        priority = (self.prm['priority'] if self.prm['tie_break'] == 'priority'
                    else self.messages)
        priority_indices = [self.messages.index(message) for message in priority]
        # Tie draws must not reuse the next round's transmission counters.
        attempts = len(edges) * len(self.messages)
        random_span = attempts + (len(self.node_order) if self.prm['tie_break'] == 'random' else 0)

        self.track_simulation(0)
        for step in range(self.prm['steps']):
            offset = self._reserve_draws(random_span)
            proposals = xp.zeros_like(frontiers)
            for message_index in range(len(self.messages)):
                random_values = counter_random(
                    xp, len(edges), self._run_seed,
                    offset + message_index * len(edges)
                )
                successful = (frontiers[message_index, sources]
                              & (state[targets] < 0)
                              & (random_values < probabilities[message_index]))
                proposals[message_index, targets[successful]] = True

            unclaimed = state < 0
            winner = xp.full(len(self.node_order), -1, dtype=xp.int64)
            if self.prm['tie_break'] == 'priority':
                for message_index in reversed(priority_indices):
                    winner = xp.where(proposals[message_index], message_index, winner)
            else:
                counts = proposals.sum(axis=0)
                choices = (counter_random(
                    xp, len(self.node_order), self._run_seed,
                    offset + attempts
                ) * xp.maximum(counts, 1)).astype(xp.int64)
                seen = xp.zeros(len(self.node_order), dtype=xp.int64)
                for message_index in range(len(self.messages)):
                    choose = proposals[message_index] & (seen == choices)
                    winner = xp.where(choose, message_index, winner)
                    seen = seen + proposals[message_index]

            changed = unclaimed & (winner >= 0)
            state = xp.where(changed, winner, state)
            frontiers = xp.asarray([
                changed & (winner == message_index)
                for message_index in range(len(self.messages))
            ])
            if not self._record_history and selected == 'cpu':
                tracked = self.messages.index(self.prm['tracked_state'])
                self.sim_info[step + 1] = {'tracked': int(np.count_nonzero(state == tracked))}
                continue
            if selected == 'gpu':
                state_host = xp.asnumpy(state)
                frontiers_host = xp.asnumpy(frontiers)
                changed_host = xp.asnumpy(changed)
            else:
                state_host = state
                frontiers_host = frontiers
                changed_host = changed

            self.state = {
                node: (None if value < 0 else self.messages[int(value)])
                for node, value in zip(self.node_order, state_host)
            }
            self.frontiers = {
                message: {
                    node for node, value in zip(
                        self.node_order, frontiers_host[message_index]
                    ) if value
                }
                for message_index, message in enumerate(self.messages)
            }
            self.changed = {
                node for node, value in zip(self.node_order, changed_host) if value
            }
            self.track_simulation(step + 1)

    def track_simulation(self, step):
        """Record the current state and outcome for one step.

        :param step: zero-based step, including the initial state at zero
        :return: None. Updates sim_info at this step.
        """
        counts = Counter(self.state.values())
        if not self._record_history:
            self.sim_info[step] = {'active': counts.get(1, 0),
                                   'tracked': counts.get(self.prm['tracked_state'], 0)}
            return
        model = self.prm['model']
        if model in {'independent_cascade', 'linear_threshold'}:
            active = len(self.active)
            frontier = set(self.frontier)
        elif model == 'competitive_cascade':
            active = len(self.graph) - counts.get(None, 0)
            frontier = {
                message: set(nodes) for message, nodes in self.frontiers.items()
            }
        else:
            active = counts.get(self.prm['tracked_state'], 0)
            frontier = set()

        self.sim_info[step] = {
            'status': [self.state[node] for node in self.node_order],
            'counts': dict(counts),
            'changed': set(self.changed),
            'frontier': frontier,
            'active': active,
            'tracked': counts.get(self.prm['tracked_state'], 0)
        }

    def run_single_sim(self):
        """Run one realization for the configured number of steps.

        :return: list of steps + 1 values including time zero, with active counts for progressive models
            or tracked-state counts for voter and competitive models. With normalized=True,
            return the corresponding fractions of the initial population.
        """
        if self.prm['model'] == 'voter':
            self.track_simulation(0)
            for step in range(self.prm['steps']):
                self.changed = set() if self._absorbed() else self.run_voter_step()
                self.track_simulation(step + 1)
        else:
            selected = select_backend(
                self.graph, backend=self.prm['backend'], k=1,
                min_gpu_nodes=self.prm['min_gpu_nodes'],
                operation=self.prm['model']
            )['selected']
            if self.prm['model'] == 'competitive_cascade':
                self._run_competitive_array(selected)
            else:
                self._run_progressive_array(selected)

        if self.prm['model'] in {'independent_cascade', 'linear_threshold'}:
            field = 'active'
        else:
            field = 'tracked'
        return self._count_series([self.sim_info[step][field] for step in range(self.prm['steps'] + 1)])

    def get_plot_title(self, step):
        """Return a stable filename stem for an influence plot.

        :param step: zero-based index of the stored state
        :return: string used as the filename stem
        """
        return 'Influence--model={},step={}'.format(self.prm['model'], step)

    def plot_results(self, results):
        """Plot a normalized active-state or tracked-state trajectory.

        :param results: ordered simulation values including the initial observation
        :return: None. Writes a trajectory figure.
        """
        progressive = self.prm['model'] in ['independent_cascade', 'linear_threshold']
        self._plot_series(results, 'Active fraction' if progressive else 'Tracked-state fraction', True)

    def get_visual_settings(self, step):
        """Return node and edge styles for a stored influence state.

        :param step: zero-based index of the stored state
        :return: tuple of node colors, node sizes, edge colors, edge widths and color map
        """
        colors = ['#d9e0e3', '#cf6636', '#5765b0', '#157a79', '#a65f9e']
        if len(self.state_values) > len(colors):
            tab20 = plt.get_cmap('tab20')
            colors.extend(
                tab20(index % tab20.N)
                for index in range(len(self.state_values) - len(colors))
            )
        state_index = {state: index for index, state in enumerate(self.state_values)}
        node_colors = np.asarray([
            state_index[state] for state in self.sim_info[step]['status']
        ])
        node_sizes = np.asarray([
            120 if node in self.sim_info[step]['changed'] else 45
            for node in self.node_order
        ])
        cmap = ListedColormap(colors[:len(self.state_values)])
        return node_colors, node_sizes, '#9aa8ae', 1, cmap

    def plot_graph_transition(self, sim_info):
        """Save representative snapshots from one influence realization.

        :param sim_info: step-indexed state history from a single realization
        :return: None. Saves snapshots from the supplied history.
        """
        steps = sorted(sim_info)
        if not steps:
            return
        selected = {steps[0], steps[-1]}
        selected.update(steps[1:3])
        selected.add(steps[len(steps) // 2])
        for step in sorted(selected):
            self.plot_network(step)
