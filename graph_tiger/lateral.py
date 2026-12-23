import math
from collections import defaultdict
from collections.abc import Mapping
from numbers import Real
from random import Random

import networkx as nx
import numpy as np
from matplotlib.colors import ListedColormap

from graph_tiger._direction import policy_method
from graph_tiger._validation import check_seed
from graph_tiger.simulations import Simulation, _simulation_options
from graph_tiger.utils import _items


# The chance that a user also logs on to a server, then the share of computers where each
# support account and the domain administrators leave a login.
hygiene_levels = {
    'low': {'server_logons': 0.25, 'support_logons': 0.007, 'admin_logons': 0.045},
    'medium': {'server_logons': 0.12, 'support_logons': 0.0035, 'admin_logons': 0.014},
    'high': {'server_logons': 0.03, 'support_logons': 0.0015, 'admin_logons': 0.002}
}


def _check_graph(graph):
    if not graph or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('lateral movement requires a nonempty simple graph')


def _nodes(graph, values, name):
    """Materialize node collections once so generators also work across resets."""
    try:
        nodes = set(_items(values, name))
    except TypeError as exc:
        raise ValueError(name + ' must be a collection of nodes') from exc
    if any(node not in graph for node in nodes):
        raise ValueError(name + ' must name nodes in the graph')
    return nodes


def _probability(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(name + ' must be in [0, 1]')


def _servers(graph):
    """Servers receive more connections than they make. Undirected graphs have none."""

    return {v for v in graph if graph.is_directed() and graph.in_degree(v) > graph.out_degree(v)}


def place_credentials(graph, hygiene='medium', targets=(), seed=None):
    """Generate synthetic account labels and their access sets on a graph.

    Each workstation has one user, who has often logged on to other computers too. Support
    accounts have logged on to many computers. A domain administrator can open all of them.

    :param graph: simple DiGraph recommended. Use a Graph only for symmetric connections.
    :param hygiene: low, medium or high, or a mapping with the same settings as in hygiene_levels.
        On an undirected graph every node is a workstation and server_logons has no effect.
    :param targets: computers where only the domain administrator logs on, such as domain controllers
    :param seed: local seed for the random placement
    :return: dictionary from account to the computers where its login is stored and those that it opens
    """

    _check_graph(graph)
    settings = hygiene_levels.get(hygiene) if isinstance(hygiene, str) else hygiene
    if not isinstance(settings, Mapping) or settings.keys() != hygiene_levels['medium'].keys():
        raise ValueError('hygiene must be low, medium, high or a mapping of the three logon rates')
    for name, value in settings.items():
        _probability(value, name)
    targets = _nodes(graph, targets, 'targets')
    rng = seed if isinstance(seed, Random) else nx.utils.create_py_random_state(check_seed(seed))
    servers = _servers(graph)
    computers = [v for v in graph if v not in targets]
    workstations = [v for v in computers if v not in servers]

    def pick(group, k):
        return rng.sample(group, min(k, len(group)))

    def share(value):
        return max(1, round(value * len(computers))) if value else 0

    credentials = {}
    for home in workstations:
        near = [v for v in graph[home] if v not in targets]
        near_servers = [v for v in near if v in servers]
        near_workstations = [v for v in near if v not in servers]
        stored = {home}
        for _ in range(round(math.exp(rng.gauss(0, 1.25))) - 1):
            stored.update(pick(near_workstations if rng.random() < 0.5 else workstations, 1))
        if rng.random() < settings['server_logons']:
            stored.update(pick(near_servers, 1))
        credentials['user', home] = {'stored': stored, 'opens': stored.union(pick(near_servers, 3))}
    for i in range(share(0.002)):
        stored = set(pick(computers, share(settings['support_logons'])))
        credentials['support', i] = {'stored': stored, 'opens': stored}
    stored = targets.union(pick(computers, share(settings['admin_logons'])))
    credentials['admin', 0] = {'stored': stored, 'opens': set(graph)}
    return credentials


class LateralMovement(Simulation):
    """
    Simulate lateral movement using abstract account labels :cite:`freitas2020d2m`.

    At each step the attacker moves to one new computer. It must accept a connection from a
    compromised computer and a stolen login must open it. The attack ends when it reaches a
    target, gets caught or has nowhere left to go.

    :param graph: simple DiGraph recommended. Use a Graph only for symmetric connections.
    :param runs: positive number of independent attacks to average
    :param steps: maximum number of moves after the first computer
    :param method: random_node, degree or pagerank for uniform, degree or PageRank sampling
    :param hygiene: level passed to place_credentials, which draws new logins for each run
    :param credentials: fixed mapping of synthetic account IDs to stored and opens node sets for every run.
        Recommended for undirected graphs. Supplying this mapping bypasses automatic placement.
    :param source: first compromised computer. None draws a nontarget workstation holding a login.
    :param targets: computers that the attacker wants to reach. None uses the highest PageRank.
    :param steal: probability in [0, 1] of stealing each login found on a compromised computer
    :param detection: probability in [0, 1] of being caught at each move
    :param kwargs: see parent class Simulation for random seed and plotting options
    """

    methods = {'rnd_node', 'id_node', 'pr_node'}
    _allows_directed = True
    _batch_history = 'none'

    @_simulation_options
    def __init__(self, graph, runs=100, steps=100, method='rnd_node', hygiene='medium', credentials=None,
                 source=None, targets=None, steal=0.5, detection=0, **kwargs):
        super().__init__(graph, runs, steps, **kwargs)

        if method in ('random_node', 'degree', 'pagerank'):
            method = policy_method(method)
        self.prm.update({
            'method': method,
            'hygiene': hygiene,
            'credentials': credentials,
            'source': source,
            'targets': targets,
            'steal': steal,
            'detection': detection
        })
        self._set_options(kwargs)
        self._configure_measure(counts=True)
        self.prm['model'] = 'lateral_movement'
        self.validate_parameters()

        rank = nx.pagerank(self.graph_og, weight=None) if targets is None or method == 'pr_node' else None
        self.targets = {max(rank, key=rank.get)} if targets is None else self.prm['targets']
        self.weights = rank if method == 'pr_node' else None
        if method == 'id_node':
            self.weights = dict(self.graph_og.degree())
        self.servers = _servers(self.graph_og)
        self.node_index = {node: index for index, node in enumerate(self.graph_og)}

        self._prepare_plots()
        self.reset_simulation()

    def validate_parameters(self):
        """Check the graph, strategy, probabilities and supplied computers.

        :return: None on success. Raises ValueError for invalid model inputs.
        """
        graph = self.graph_og
        _check_graph(graph)
        if self.edge_fields or self.normalized or self.prm.get('edge_attributes') is not None:
            raise ValueError('lateral movement does not use edge attributes or normalized')
        if self.prm['method'] not in self.methods:
            raise ValueError('method must be random_node, degree or pagerank')
        for key in ('steal', 'detection'):
            _probability(self.prm[key], key)
        if self.prm['source'] is not None and self.prm['source'] not in graph:
            raise ValueError('source must belong to the graph')
        if self.prm['targets'] is not None:
            self.prm['targets'] = _nodes(graph, self.prm['targets'], 'targets')
            if not self.prm['targets']:
                raise ValueError('targets must be a nonempty subset of the graph')

        credentials = self.prm['credentials']
        if credentials is not None:
            if not isinstance(credentials, Mapping):
                raise ValueError('credentials must map account labels to node sets')
            fixed = {}
            for label, account in credentials.items():
                if not isinstance(account, Mapping) or account.keys() != {'stored', 'opens'}:
                    raise ValueError('each account requires stored and opens node sets')
                fixed[label] = {key: _nodes(graph, nodes, key) for key, nodes in account.items()}
            self.prm['credentials'] = fixed

    def reset_simulation(self):
        """Place the logins and compromise the first computer.

        :return: None. Advances the random stream and replaces the current attack.
        """
        self.begin_reset()
        self.graph = self.graph_og
        self.sim_info = defaultdict()

        self.credentials = self.prm['credentials']
        if self.credentials is None:
            self.credentials = place_credentials(self.graph, self.prm['hygiene'], self.targets, self.random)
        self.stored = defaultdict(list)
        for account, places in self.credentials.items():
            for node in places['stored']:
                self.stored[node].append(account)

        source = self.prm['source']
        if source is None:
            sources = [v for v in self.graph if v in self.stored and v not in self.servers and v not in self.targets]
            if not sources:
                raise ValueError('no workstation holds a login, so supply a source')
            source = self.random.choice(sources)

        self.compromised = []
        self.stolen, self.connected, self.opened = set(), set(), set()
        self.outcome = 'active'
        self._compromise(source)

    def _compromise(self, node):
        """Take over a computer, steal its logins and record where they lead."""
        self.compromised.append(node)
        self.connected.update(self.graph[node])
        for account in self.stored[node]:
            if account not in self.stolen and self.random.random() < self.prm['steal']:
                self.stolen.add(account)
                self.opened.update(self.credentials[account]['opens'])
        if node in self.targets:
            self.outcome = 'reached'

    def run_step(self, graph=None):
        """Move to a target if possible and otherwise to a computer picked by the chosen method.

        :param graph: optional current topology after timeline edits and transmission blocks
        :return: None. Updates the compromised computers and the outcome of the attack.
        """
        if self.outcome != 'active':
            return
        if graph is not None:
            # Only surviving sites contribute links. Earlier visits still count.
            self.graph = graph
            self.connected = {v for u in self.compromised if u in graph for v in graph[u]}
        options = (self.connected & self.opened).difference(self.compromised)
        options = sorted(options & self.targets or options, key=self.node_index.get)
        if not options:
            self.outcome = 'stuck'
        elif self.random.random() < self.prm['detection']:
            self.outcome = 'caught'
        else:
            weights = self.weights and [self.weights[v] for v in options]
            # New links can make previously isolated, zero-degree sites eligible.
            if weights and not any(weights):
                weights = None
            self._compromise(self.random.choices(options, weights)[0])

    def track_simulation(self, step):
        """Record the compromised computers and the outcome so far.

        :param step: zero-based step, including the first computer at zero
        :return: None. Updates sim_info at this step.
        """
        self.sim_info[step] = {'reached': int(self.outcome == 'reached')}
        if self._record_history:
            compromised = set(self.compromised)
            self.sim_info[step].update({
                'status': [2 if v in compromised else int(v in self.targets) for v in self.graph],
                'failed': len(self.compromised),
                'compromised': tuple(self.compromised),
                'outcome': self.outcome
            })

    def run_single_sim(self):
        """Run one attack for the configured number of steps.

        :return: list of steps + 1 values including time zero, with 1 once the attacker has reached a target.
            Averaged over runs, this is the chance of reaching a target within each number of moves.
        """
        self.track_simulation(0)
        for step in range(self.prm['steps']):
            self.run_step()
            self.track_simulation(step + 1)
        return [self.sim_info[step]['reached'] for step in range(self.prm['steps'] + 1)]

    def get_plot_title(self, step):
        """Return a stable filename stem for a lateral movement plot.

        :param step: zero-based index of the stored state
        :return: string used as the filename stem
        """
        return 'LateralMovement--step={},method={},steal={},detection={}'.format(
            step, self.prm['method'], self.prm['steal'], self.prm['detection'])

    def plot_results(self, results):
        """Plot the chance that the attacker has reached a target.

        :param results: ordered simulation values including the initial observation
        :return: None. Writes a trajectory figure.
        """
        self._plot_series(results, 'Chance of reaching a target', False)

    def get_visual_settings(self, step):
        """Return node and edge styles for a stored attack.

        :param step: zero-based index of the stored state
        :return: tuple of node colors, node sizes, edge colors, edge widths and color map
        """
        status = np.array(self.sim_info[step]['status'])
        cmap = ListedColormap(['#d9e0e3', '#5765b0', '#cf6636'])
        return status / 2, np.where(status > 0, 120, 45), '#9aa8ae', 1, cmap
