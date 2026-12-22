import networkx as nx
import numpy as np
from collections import defaultdict
from collections.abc import Mapping

from graph_tiger._direction import degree_function
from graph_tiger._edge_fields import validated_graph
from graph_tiger._validation import check_seed, exact_number, nonnegative, probability, reported_number
from graph_tiger.service import _trips
from graph_tiger.simulations import Simulation, _attack_budget, _simulation_options
from graph_tiger.graphs import graph_loader
from graph_tiger.measures import _betweenness_samples
from graph_tiger.attacks import run_attack_method, get_attack_category
from graph_tiger.defenses import run_defense_method, get_defense_category
from graph_tiger.edge_manipulation import _apply_defense_step
from graph_tiger.utils import networkx_backend_kwargs


def _trip_load(graph, trips, weight):
    """Accumulate demand back through shortest-path predecessors, excluding endpoints."""

    demand = defaultdict(lambda: defaultdict(float))
    for u, v, amount in trips:
        if u in graph and v in graph:
            demand[u][v] += amount

    load = dict.fromkeys(graph, 0.)
    for source, targets in demand.items():
        if weight is None:
            parents, distance = nx.predecessor(graph, source, return_seen=True)
        else:
            parents, distance = nx.dijkstra_predecessor_and_distance(graph, source, weight=weight)
        order = sorted(distance, key=distance.get)
        count = {source: 1}
        for v in order[1:]:
            count[v] = sum(count[u] for u in parents[v])

        through = defaultdict(float)
        for v in reversed(order[1:]):
            load[v] += through[v]
            total = through[v] + targets.get(v, 0)
            for u in parents[v]:
                through[u] += total * (count[u] / count[v])
    return load


def _largest_surviving_component(graph, remaining):
    """Count components directly on the original adjacency, consuming a fresh survivor set."""

    if graph.is_directed():
        graph = graph.to_undirected(as_view=True)
    largest = 0
    while len(remaining) > largest:
        before = len(remaining)
        stack = [remaining.pop()]
        while stack and remaining:
            neighbors = remaining.intersection(graph[stack.pop()])
            remaining.difference_update(neighbors)
            stack.extend(neighbors)
        largest = max(largest, before - len(remaining))
    return largest


class Cascading(Simulation):
    """
    Simulate how load moves through a network after a disruption.

    The default Motter-Lai model uses unnormalized shortest-path betweenness as
    node load and fixes capacity at ``(1 + r)`` times the initial load. After an
    attack, overloaded nodes fail synchronously :cite:`motter2002cascade`.

    In the Crucitti model, ``1 + r`` is the paper's tolerance parameter. An
    overloaded node remains in the network while the efficiencies of its incident
    edges decrease by its capacity-to-load ratio. Traffic is synchronously rerouted
    over the most efficient weighted paths and results report average network
    efficiency :cite:`crucitti2004model`.

    In local load sharing the initial load defaults to intact degree or mapped
    strength. Each failed site transfers its load once. The exponent beta
    controls how strongly the degree rule favors well-connected neighbors.
    Zero splits the load equally :cite:`wei2012analysis`. Other policies use
    spare capacity or maximum flow. Work without a recipient and transfers
    above a link's capacity count as lost load.

    The historical TIGER redistribution rule remains available as
    ``model='legacy_redistribution'``. It is a TIGER-specific model.

    :param graph: an undirected NetworkX graph
    :param model: cascading model (``motter_lai``, ``crucitti``, ``local_load_sharing``,
        or ``legacy_redistribution``)
    :param runs: positive number of independent realizations to average
    :param steps: nonnegative transition count. Time zero adds one observation.
    :param l: maximum initial load fraction in [0, 1] for legacy redistribution
    :param r: nonnegative spare capacity fraction. Crucitti requires a positive value.
    :param beta: a nonnegative degree-preference exponent for local load sharing
    :param allocation: local policy, one of degree, greedy, proportional or
        max_flow. Greedy ties follow graph node insertion order. Maximum flow
        uses Edmonds-Karp with that order; ties can affect subsequent failures.
    :param initial_load: optional complete node-to-load mapping for local sharing;
        finite nonnegative values, default intact degrees or strengths
    :param capacities: optional complete node-to-capacity mapping for local sharing;
        finite nonnegative values, default (1+r) times initial load. Explicit
        capacities replace the reserve margin. Omit r when supplying capacities.
    :param trips: optional (source, target, demand) triples split across equal shortest
        paths in exact CPU Motter–Lai or Crucitti runs. Unreachable trips carry no load.
    :param load_seed: seed for the intact load sample shared across trials when c is below graph order
    :param overload_tolerance: local overload margin scaled by max(1, capacity), zero for strict comparison
    :param initial_failures: optional iterable of initially failed nodes for local
        sharing. Omit attack and attack_budget when supplying this set, even if empty.
    :param robust_measure: measure recorded after each round. Crucitti always reports network efficiency.
    :param backend: cpu, gpu, or auto. Unweighted Motter–Lai can use nx-cugraph.
        Crucitti weighted betweenness and local allocation remain CPU operations
    :param kwargs: see parent class Simulation for additional options
    """

    _aliases = Simulation._policy_aliases
    _allows_directed = True
    models = ('motter_lai', 'crucitti', 'local_load_sharing', 'legacy_redistribution')
    _batch_history = 'none'

    @_simulation_options
    def __init__(self, graph, model='motter_lai', runs=10, steps=100, l=0.8, r=0.2,
                 beta=0, allocation='degree', initial_load=None, capacities=None,
                 initial_failures=None, overload_tolerance=0, trips=None, load_seed=None, **kwargs):
        if model not in self.models:
            raise ValueError('unknown cascading model')
        super().__init__(graph, runs, steps, **kwargs)

        self.prm.update({
            'model': model,
            'l': l,
            'r': r,
            'beta': beta,
            'allocation': allocation,
            'initial_load': initial_load,
            'capacities': capacities,
            'initial_failures': initial_failures,
            'overload_tolerance': overload_tolerance,
            'trips': trips,
            'c': len(self.graph_og),

            'robust_measure': 'largest_connected_component',

            'k_a': _attack_budget(graph, model, kwargs.get('attack', 'id_node')),
            'attack': 'id_node',
            'attack_approx': None,

            'k_d': 0,
            'defense': None,

            'backend': 'cpu',
            'min_gpu_nodes': 1000
        })

        self._set_options(kwargs, 'attack')
        self.validate_parameters()
        self.load_seed = check_seed(load_seed)

        if self.prm['model'] == 'crucitti':
            if 'robust_measure' in kwargs and self.prm['robust_measure'] != 'network_efficiency':
                raise ValueError('Crucitti reports network_efficiency')
            self.prm['robust_measure'] = 'network_efficiency'

        self._configure_measure()
        self._prepare_plots()

        if self.prm['model'] == 'local_load_sharing':
            degree = degree_function(self.graph_og, self.prm.get('direction'), self.edge_fields.get('strength'))
            self._intact_degree = {n: reported_number(degree(n)) for n in self.graph_og}
            self.capacity_og = (self._intact_degree if self.prm['initial_load'] is None
                                else self.prm['initial_load'].copy())
            if self.prm['capacities'] is None:
                reserve = 1 + exact_number(self.prm['r'])
                self.capacity_initial = {n: reserve * exact_number(value)
                                         for n, value in self.capacity_og.items()}
            else:
                self.capacity_initial = self.prm['capacities'].copy()
        else:
            self.capacity_og = self._initial_load()
            self.capacity_initial = {n: (1.0 + self.prm['r']) * value
                                     for n, value in self.capacity_og.items()}
        self.max_val = max(self.capacity_initial.values(), default=0)
        self.prm['max_val'] = self.max_val

        self.protected = set()
        self.failed = set()
        self.failed_edges = set()
        self.processed = set()
        self.overloaded = set()
        self.shed_load = 0
        self.load = {}
        self.sim_info = defaultdict()

        self.reset_simulation()

    def validate_parameters(self):
        """
        Validate cascading-model parameters.

        :return: None on success. Raises ValueError for invalid model inputs.
        """

        if not probability(self.prm['l']):
            raise ValueError('l must satisfy 0 <= l <= 1')
        if not nonnegative(self.prm['r']):
            raise ValueError('r must be nonnegative')
        if self.prm['model'] == 'local_load_sharing':
            # Keep capacity arithmetic consistent for Python and NumPy scalar margins.
            self.prm['r'] = float(self.prm['r'])
        if not nonnegative(self.prm['beta']):
            raise ValueError('beta must be nonnegative')
        if self.prm['allocation'] not in ['degree', 'greedy', 'proportional', 'max_flow']:
            raise ValueError('unknown local allocation policy')
        tolerance = self.prm['overload_tolerance']
        if not nonnegative(tolerance):
            raise ValueError('overload_tolerance must be finite and nonnegative')
        if tolerance and self.prm['model'] != 'local_load_sharing':
            raise ValueError('overload_tolerance requires local_load_sharing')
        if self.prm['trips'] is not None:
            samples = self.prm['c']
            if (self.prm['model'] not in ['motter_lai', 'crucitti'] or self.prm['backend'] == 'gpu'
                    or (samples is not None and samples < len(self.graph_og))):
                raise ValueError('trips require exact CPU Motter–Lai or Crucitti routing')
            self.prm['trips'] = _trips(self.prm['trips'])
            if any(u not in self.graph_og or v not in self.graph_og for u, v, _ in self.prm['trips']):
                raise ValueError('trips require endpoints in the initial graph')
        local_options = ['initial_load', 'capacities', 'initial_failures']
        if self.prm['model'] != 'local_load_sharing':
            if self.prm['allocation'] != 'degree' or any(self.prm[k] is not None for k in local_options):
                raise ValueError('allocation and supplied load/capacity/failure inputs require local_load_sharing')
        for key in ['initial_load', 'capacities']:
            values = self.prm[key]
            if values is not None:
                if not isinstance(values, Mapping) or set(values) != set(self.graph_og):
                    raise ValueError(key + ' must map every graph node exactly once')
                if not all(nonnegative(v) for v in values.values()):
                    raise ValueError(key + ' must contain finite nonnegative numbers')
                self.prm[key] = {n: reported_number(exact_number(values[n])) for n in self.graph_og}
        if self.prm['initial_failures'] is not None:
            if isinstance(self.prm['initial_failures'], (str, bytes)):
                raise ValueError('initial_failures must be an iterable of node labels')
            failed = set(self.prm['initial_failures'])
            if not failed.issubset(self.graph_og):
                raise ValueError('initial_failures contains unknown nodes')
            self.prm['initial_failures'] = tuple(n for n in self.graph_og if n in failed)
        if self.prm['model'] == 'crucitti' and self.prm['r'] == 0:
            raise ValueError('r must be positive for the Crucitti model')
        if self.prm['model'] in ['crucitti', 'local_load_sharing']:
            if self.prm['attack'] is not None and self.prm['initial_failures'] is None:
                if get_attack_category(self.prm['attack']) != 'node':
                    raise ValueError('the selected cascading model requires a node attack')
        if self.graph_og and self.prm['c'] is not None and self.prm['model'] != 'local_load_sharing':
            _betweenness_samples(self.graph_og, self.prm['c'], vertex=True)

    def _initial_load(self):
        """Reuse intact CPU betweenness across sweeps, never the evolving load."""

        graph = self.graph_og
        efficiency = self.edge_fields.get('efficiency') if self.prm['model'] == 'crucitti' else None
        if efficiency:
            graph = self.get_efficiency_graph(graph, self.edge_fields)
        samples = self.prm['c']
        sampled = samples is not None and samples < len(self.graph_og)
        if self.load_seed is not None and not sampled:
            raise ValueError('load_seed requires a sampled initial load')
        if type(self) is not Cascading and self.load_seed is None:
            # Custom loaders can still implement get_load(graph, edge_fields=None).
            return self.get_load(graph)
        if sampled and self.load_seed is None:
            self.load_seed = getattr(self._trial_seed, 'load_seed', None)
        if sampled and self.load_seed is None:
            self.load_seed = self.get_random_seed()
        if (self._prepared is None or self.prm['backend'] != 'cpu' or type(self) is not Cascading
                or self.prm['trips'] is not None or (sampled and self.prm['seed'] is None)):
            return self.get_load(graph, seed=self.load_seed)

        key = (self.prm['model'], self.edge_fields.get('distance'), efficiency,
               (samples, self.load_seed) if sampled else None)
        cached = self._prepared.cascade_load
        if cached is None or cached[0] != key:
            load = self.get_load(graph, seed=self.load_seed)
            self._prepared.cascade_load = (key, load.copy())
            return load
        return cached[1].copy()

    def get_load(self, graph, edge_fields=None, seed=None):
        """
        Compute unnormalized shortest-path node load.

        :param graph: functioning NetworkX graph
        :param edge_fields: optional distance mapping for a routing graph
        :param seed: optional source sampling seed. Omit to draw from the current run.
        :return: dictionary mapping node labels to load
        """

        if len(graph) == 0:
            return {}

        fields = self.edge_fields
        if edge_fields is not None:
            graph, fields = validated_graph(graph, edge_fields)
        weight = fields.get('distance')
        if edge_fields is None and self.prm['model'] == 'crucitti':
            weight = 'distance' if 'efficiency' in fields else None
        if self.prm['trips'] is not None:
            return _trip_load(graph, self.prm['trips'], weight)
        dispatch = {}
        if weight is None:
            dispatch = networkx_backend_kwargs(
                graph, self.prm['backend'], self.prm['min_gpu_nodes']
            )

        if self.prm['c'] is None or self.prm['c'] >= len(graph):
            return nx.betweenness_centrality(
                graph, normalized=False, endpoints=False, weight=weight,
                **dispatch
            )

        return nx.betweenness_centrality(
            graph, k=int(self.prm['c']), normalized=False, endpoints=False,
            weight=weight, seed=self.get_random_seed() if seed is None else check_seed(seed), **dispatch
        )

    @property
    def shed_load(self):
        """Read the cumulative lost load under its earlier name.

        :return: nonnegative amount in the same units as initial_load
        """
        return self.lost_load

    @shed_load.setter
    def shed_load(self, value):
        self.lost_load = value

    @staticmethod
    def get_efficiency_graph(graph, edge_fields=None):
        """
        Convert edge efficiencies into positive routing distances.

        Zero-efficiency edges remain in the simulation graph but are unavailable
        to the most-efficient-path calculation.

        :param graph: current Crucitti simulation graph
        :return: graph copy with reciprocal edge distances
        """

        key = (edge_fields or {}).get('efficiency', 'efficiency')
        graph_ = graph.copy()

        for u, v, data in list(graph_.edges(data=True)):
            efficiency = data.get(key, 1)

            if efficiency <= 0:
                graph_.remove_edge(u, v)
            else:
                graph_[u][v]['distance'] = 1 / efficiency

        return graph_

    @staticmethod
    def _efficiency_field(fields):
        # Keep all mapped inputs intact for replay and recovery.
        key = 'efficiency'
        while key in fields.values():
            key = '_tiger_' + key
        return key

    def _efficiency_key(self):
        return self._efficiency_field(self.edge_fields)

    def _routing_graph(self, graph):
        return self.get_efficiency_graph(graph, {'efficiency': self._efficiency_key()})

    def _initial_efficiency(self, data):
        key = self.edge_fields.get('efficiency')
        return data[key] if key else 1.

    def get_efficiency(self, graph):
        """
        Compute average weighted network efficiency from the Crucitti model.

        Path efficiency is the reciprocal of the sum of reciprocal edge
        efficiencies, matching the harmonic path composition in
        :cite:`crucitti2004model`.

        :param graph: current functioning graph
        :return: average efficiency over ordered node pairs
        """

        return self._efficiencies(graph)[0]

    def _efficiencies(self, graph, reference=None):
        """Average over current and original endpoints in one traversal. Relays can carry either route."""
        n = len(graph)
        m = len(reference) if reference is not None else 0
        if n <= 1:
            return 0, 0 if m > 1 else None

        graph_ = self._routing_graph(graph)
        efficiency = original = 0

        dispatch = networkx_backend_kwargs(
            graph_, self.prm['backend'], self.prm['min_gpu_nodes']
        )
        for source, distances in nx.all_pairs_dijkstra_path_length(
                graph_, weight='distance', **dispatch):
            included = reference is not None and source in reference
            for target, distance in distances.items():
                if source != target and distance > 0:
                    value = 1 / distance
                    efficiency += value
                    if included and target in reference:
                        original += value

        return efficiency / (n * (n - 1)), original / (m * (m - 1)) if m > 1 else None

    def reset_simulation(self):
        """
        Resets the simulation between each run.

        :return: None. Restores initial conditions and advances the local random stream.
        """

        self.begin_reset()

        # Node failures change sets, whereas edge policies and Crucitti change the graph.
        edits = (self.prm['model'] == 'crucitti' or get_attack_category(self.prm['attack']) == 'edge'
                 or get_defense_category(self.prm['defense']) == 'edge')
        self.graph = self.graph_og.copy() if edits or self._record_history else self.graph_og
        self.protected = set()
        self.failed = set()
        self.failed_edges = set()
        self.processed = set()
        self.overloaded = set()
        self.shed_load = 0
        self.sim_info = defaultdict()
        self.last_transfers = {}
        self.capacity = self.capacity_initial.copy()

        if self.prm['model'] in ['motter_lai', 'crucitti', 'local_load_sharing']:
            self.load = self.capacity_og.copy()
        else:
            self.load = {}
            for n in self.graph.nodes:
                self.load[n] = self.capacity_og[n] * self.rng.uniform(0, self.prm['l'])

        # attacked nodes or edges
        if self.prm['initial_failures'] is not None:
            self.failed = set(self.prm['initial_failures'])
        elif self.prm['attack'] is not None and self.prm['k_a'] > 0:
            attacked = run_attack_method(self.graph, self.prm['attack'], self.prm['k_a'],
                                         direction=self._policy_direction('attack'),
                                         recalculate=self.prm['recalculate'],
                                         approx=self.prm['attack_approx'], seed=self.get_random_seed(),
                                         backend=self.prm['backend'],
                                         edge_fields=self.edge_fields,
                                         min_gpu_nodes=self.prm['min_gpu_nodes'])

            if get_attack_category(self.prm['attack']) == 'node':
                self.failed = set(attacked)

            elif get_attack_category(self.prm['attack']) == 'edge':
                self.failed_edges = set(attacked)
                self.graph.remove_edges_from(self.failed_edges)

        elif self.prm['attack'] is not None:
            self._logger.info('Skipping attack %s', self.prm['attack'])

        # defended nodes or edges
        if self.prm['defense'] is not None and self.prm['k_d'] > 0:

            if get_defense_category(self.prm['defense']) == 'node':
                self.protected = set(run_defense_method(self.graph, self.prm['defense'],
                                                        self.prm['k_d'], seed=self.get_random_seed(),
                                                        direction=self._policy_direction('defense'),
                                                        backend=self.prm['backend'],
                                                        edge_fields=self.edge_fields, edge_attributes=self.prm.get('edge_attributes'),
                                                        min_gpu_nodes=self.prm['min_gpu_nodes']))
                for n in self.protected:
                    self.capacity[n] = 2 * self.capacity[n]
                self.prm['max_val'] = max(self.capacity.values(), default=0)

            elif get_defense_category(self.prm['defense']) == 'edge':
                # Keep failed sources for load accounting, but only select
                # changes among operating nodes and available links.
                surviving = self.graph.subgraph(set(self.graph) - self.failed).copy()
                edge_info = run_defense_method(
                    surviving, self.prm['defense'], self.prm['k_d'], direction=self._policy_direction('defense'),
                    seed=self.get_random_seed(), backend=self.prm['backend'],
                    edge_fields=self.edge_fields, edge_attributes=self.prm.get('edge_attributes'),
                    min_gpu_nodes=self.prm['min_gpu_nodes'], excluded=self.failed_edges
                )
                for step in range(len(edge_info['added'])):
                    _apply_defense_step(self.graph, edge_info, step)

        elif self.prm['defense'] is not None:
            self._logger.info('Skipping defense %s', self.prm['defense'])

        if self.prm['model'] == 'crucitti':
            for u, v in self.graph.edges:
                self.graph[u][v][self._efficiency_key()] = self._initial_efficiency(self.graph[u][v])

            nodes_functioning = set(self.graph.nodes).difference(self.failed)
            graph_ = self._routing_graph(self.graph.subgraph(nodes_functioning))
            load = self.get_load(graph_, edge_fields={'distance': 'distance'})
            self.load = {n: load.get(n, 0) for n in self.graph_og.nodes}
            self.overloaded = {n for n in nodes_functioning if self.load[n] > self.capacity[n]}

        self.track_simulation(step=0)

    def track_simulation(self, step):
        """
        Record the current state and outcome for one step.

        :param step: zero-based step, including the initial state at zero
        :return: None. Updates sim_info at this step.
        """

        nodes_functioning = set(self.graph.nodes).difference(self.failed)

        if (not self._record_history and self.prm['backend'] == 'cpu' and not self.measure_options
                and self.prm['robust_measure'] == 'largest_connected_component'):
            self.sim_info[step] = {'measure': _largest_surviving_component(self.graph, nodes_functioning)}
            return

        graph_ = self.graph.subgraph(nodes_functioning)

        if self.prm['model'] == 'crucitti':
            measure = self.get_efficiency(graph_)
            if self.normalized:
                measure /= self.ideal_efficiency
        else:
            measure = self._measure(graph_)

        if not self._record_history:
            self.sim_info[step] = {'measure': measure}
            return

        self.sim_info[step] = {
            'status': [self.load.get(n, 0) for n in self.graph_og.nodes],
            'failed': len(self.failed),
            'failed_edges': self.failed_edges,
            'failed_nodes': self.failed.copy(),
            'overloaded': self.overloaded,
            'edge_efficiency': {(u, v): data.get(self._efficiency_key(), 1)
                                for u, v, data in self.graph.edges(data=True)},
            'shed_load': self.shed_load,
            'lost_load': self.lost_load,
            'measure': measure,
            'protected': self.protected
        }

    def run_motter_lai_step(self):
        """
        Recompute load and synchronously fail overloaded functioning nodes.

        :return: set of nodes that fail in this step
        """

        nodes_functioning = set(self.graph.nodes).difference(self.failed)
        load = self.get_load(self.graph.subgraph(nodes_functioning).copy())

        self.load = {n: load.get(n, 0) for n in self.graph_og.nodes}
        failed_new = {n for n in nodes_functioning if self.load[n] > self.capacity[n]}
        self.failed.update(failed_new)

        return failed_new

    def run_crucitti_step(self):
        """
        Update incident edge efficiencies without removing overloaded nodes.

        All edge updates use the loads at the beginning of the step. If both
        endpoints are overloaded, the lower capacity-to-load ratio determines
        the efficiency of each incident link.

        :return: whether any edge efficiency changed
        """

        nodes_functioning = set(self.graph.nodes).difference(self.failed)
        factor = {}

        for n in nodes_functioning:
            if self.load.get(n, 0) > self.capacity[n]:
                factor[n] = self.capacity[n] / self.load[n]
            else:
                factor[n] = 1

        changed = False
        for u, v in self.graph.subgraph(nodes_functioning).edges:
            efficiency = self._initial_efficiency(self.graph[u][v]) * min(factor[u], factor[v])

            previous = self.graph[u][v].get(self._efficiency_key(), 1)
            if not np.isclose(previous, efficiency, atol=0, rtol=1e-12):
                changed = True

            self.graph[u][v][self._efficiency_key()] = efficiency

        graph_ = self._routing_graph(self.graph.subgraph(nodes_functioning))
        load = self.get_load(graph_, edge_fields={'distance': 'distance'})
        self.load = {n: load.get(n, 0) for n in self.graph_og.nodes}
        self.overloaded = {n for n in nodes_functioning if self.load[n] > self.capacity[n]}

        return changed

    def run_local_load_sharing_step(self):
        """
        Transfer complete failed workloads, then synchronously fail overloads.

        Degree weights use the intact graph. Greedy and proportional allocations
        use pre-round headroom independently for each source. Maximum flow
        coordinates the capacity-fitting pass across all sources. Greedy and
        maximum-flow leftovers are divided equally among eligible recipients;
        proportional sharing uses equal shares when all headroom is zero.
        last_transfers maps (failed source, recipient) to the completed transfer.
        lost_load includes work with no recipient and any excess above link capacity.
        The older name shed_load reads the same value.

        :return: set of nodes that fail in this step
        """

        sources = [n for n in self.graph_og if n in self.failed and n not in self.processed]
        order = {n: i for i, n in enumerate(self.graph_og)}
        eligible = {n: sorted((j for j in self.graph.neighbors(n) if j not in self.failed),
                              key=order.__getitem__) for n in sources}
        spare = {n: max(0.0, self.capacity[n] - self.load[n])
                 for n in self.graph if n not in self.failed}
        policy = self.prm['allocation']
        flow = self._local_capacity_flow(sources, eligible, spare) if policy == 'max_flow' else {}
        transfers = defaultdict(int)
        self.last_transfers = {}

        for n in sources:
            nbrs = eligible[n]
            demand = self.load[n]

            if len(nbrs) == 0:
                self.lost_load += demand
            else:
                if policy == 'degree':
                    degrees = {j: self._intact_degree[j] for j in nbrs}
                    scale = max(degrees.values()) or 1.
                    weights = {j: (degrees[j] / scale) ** self.prm['beta']
                               if scale else 1.0 for j in nbrs}
                    if not any(weights.values()):
                        weights = dict.fromkeys(nbrs, 1.)
                    total = sum(weights.values())
                    assigned = {j: demand * (weights[j] / total) for j in nbrs}
                elif policy == 'proportional':
                    scale = max(spare[j] for j in nbrs)
                    weights = {j: spare[j] / scale if scale else 1.0 for j in nbrs}
                    total = sum(weights.values())
                    assigned = {j: demand * (weights[j] / total) for j in nbrs}
                else:
                    assigned = {j: 0.0 for j in nbrs}
                    remaining = demand
                    if policy == 'greedy':
                        for j in sorted(nbrs, key=lambda j: -spare[j]):
                            assigned[j] = min(remaining, spare[j], self._link_capacity(n, j))
                            remaining -= assigned[j]
                    else:
                        assigned = {j: flow.get(n, {}).get(j, 0.0) for j in nbrs}
                        remaining = max(0.0, demand - sum(assigned.values()))
                    for j in nbrs:
                        assigned[j] += remaining / len(nbrs)
                for nb in nbrs:
                    allowed = min(assigned[nb], self._link_capacity(n, nb))
                    self.lost_load += assigned[nb] - allowed
                    assigned[nb] = allowed
                    self.last_transfers[n, nb] = assigned[nb]
                    transfers[nb] += exact_number(allowed)

            self.load[n] = 0

        # Compare simultaneous transfers before rounding the reported load.
        self.processed.update(sources)
        tolerance = exact_number(self.prm['overload_tolerance'])
        failed_new = set()
        for n in self.graph:
            if n in self.failed:
                continue
            load = exact_number(self.load[n]) + transfers.get(n, 0)
            capacity = exact_number(self.capacity[n])
            if load > capacity + tolerance * max(1, capacity):
                failed_new.add(n)
            self.load[n] = reported_number(load)
        self.failed.update(failed_new)

        return failed_new

    def _link_capacity(self, u, v):
        key = self.edge_fields.get('capacity')
        return self.graph[u][v][key] if key else np.inf

    def _local_capacity_flow(self, sources, eligible, spare):
        """Joint headroom-fitting pass with deterministic insertion-order ties."""
        network = nx.DiGraph()
        source, sink = object(), object()
        network.add_nodes_from([source, sink])
        for n in sources:
            network.add_edge(source, ('failed', n), capacity=self.load[n])
            for j in eligible[n]:
                network.add_edge(('failed', n), ('recipient', j),
                                 capacity=min(self.load[n], self._link_capacity(n, j)))
        for j in self.graph_og:
            if ('recipient', j) in network:
                network.add_edge(('recipient', j), sink, capacity=spare[j])
        _, flows = nx.maximum_flow(network, source, sink,
                                   flow_func=nx.algorithms.flow.edmonds_karp)
        return {n: {j: flows[('failed', n)].get(('recipient', j), 0.0)
                    for j in eligible[n]} for n in sources}

    def run_legacy_step(self):
        """
        Redistribute each newly failed node's load once among functioning neighbors.

        :return: set of nodes that fail in this step
        """

        sources = self.failed.difference(self.processed)

        for n in sources:
            nbrs = set(self.graph.neighbors(n)).difference(self.failed)

            if len(nbrs) > 0:
                share = self.load[n] / len(nbrs)
                for nb in nbrs:
                    self.load[nb] += share

        self.processed.update(sources)

        nodes_functioning = set(self.graph.nodes).difference(self.failed)
        failed_new = {n for n in nodes_functioning if self.load[n] > self.capacity[n]}
        self.failed.update(failed_new)

        return failed_new

    def run_single_sim(self):
        """
        Run the cascading-failure simulation.

        :return: list of steps + 1 values including time zero, with efficiency for Crucitti or the
            chosen robustness score for the other models
        """

        if 0 not in self.sim_info:
            self.track_simulation(step=0)

        stable = False
        for step in range(self.prm['steps']):
            if not stable:
                if self.prm['model'] == 'motter_lai':
                    failed_new = self.run_motter_lai_step()
                    stable = len(failed_new) == 0

                elif self.prm['model'] == 'crucitti':
                    stable = not self.run_crucitti_step()

                elif self.prm['model'] == 'local_load_sharing':
                    failed_new = self.run_local_load_sharing_step()
                    stable = len(failed_new) == 0

                else:
                    failed_new = self.run_legacy_step()
                    stable = len(failed_new) == 0

            self.track_simulation(step + 1)

        robustness = [self.sim_info[step]['measure'] for step in range(self.prm['steps'] + 1)]
        return robustness


def main():
    graph = graph_loader('electrical')

    params = {
        'model': 'motter_lai',
        'runs': 1,
        'steps': 100,
        'seed': 1,

        'r': 0.2,
        'c': int(0.1 * len(graph)),

        'k_a': 5,
        'attack': 'id_node',
        'attack_approx': None,

        'k_d': 0,
        'defense': None,

        'robust_measure': 'largest_connected_component',

        'plot_transition': False,
        'gif_animation': True,
        'gif_snaps': True,

        'edge_style': None,
        'node_style': 'spectral',
        'fa_iter': 2000,
    }

    cf = Cascading(graph, **params)
    results = cf.run_simulation()
    cf.plot_results(results)


if __name__ == '__main__':
    main()
