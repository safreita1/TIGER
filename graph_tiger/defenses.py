import os
import numpy as np
import networkx as nx
from collections import defaultdict
from itertools import combinations, permutations

from graph_tiger.graphs import graph_loader
from graph_tiger.measures import run_measure
from graph_tiger.simulations import Simulation
from graph_tiger.utils import networkx_backend_kwargs
from graph_tiger.edge_manipulation import get_edge_netgel, leading_eigenpair, _apply_defense_step
from graph_tiger.attacks import get_node_ns as get_node_ns_attack
from graph_tiger.attacks import get_node_pr as get_node_pr_attack
from graph_tiger.attacks import get_node_eig as get_node_eig_attack
from graph_tiger.attacks import get_node_rnd as get_node_rnd_attack
from graph_tiger.attacks import get_node_ib as get_node_ib_attack
from graph_tiger.attacks import get_node_rb as get_node_rb_attack
from graph_tiger.attacks import get_node_id as get_node_id_attack
from graph_tiger.attacks import get_node_rd as get_node_rd_attack
from graph_tiger.attacks import get_attack_category, run_attack_method, _component_status


def run_defense_method(graph, method, k=3, seed=None, backend='cpu',
                       min_gpu_nodes=None, excluded=None):
    """
    Runs a specified defense on an undirected graph.
    Missing links follow graph node order for seeded draws and centrality ties.
    Apply a sequence of rewires in order on a working copy.

    :param graph: an undirected NetworkX graph
    :param method: a string representing one of the defense methods
    :param k: number of nodes or edges to defend
    :param seed: sets the seed in order to obtain reproducible defense runs
    :param backend: cpu, gpu, or auto for supported centrality methods
    :param min_gpu_nodes: auto-selection threshold
    :param excluded: unavailable undirected links that cannot be rebuilt
    :return: a list of nodes or a dictionary of edge changes
    """

    if method not in methods:
        raise ValueError("defense method '{}' is not implemented".format(method))
    if backend not in ['auto', 'cpu', 'gpu']:
        raise ValueError("backend must be one of 'auto', 'cpu', or 'gpu'")
    if min_gpu_nodes is not None and min_gpu_nodes < 0:
        raise ValueError('min_gpu_nodes must be nonnegative')
    if not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError('k must be a nonnegative integer')

    category = get_defense_category(method)
    if k == 0:
        return [] if category == 'node' else defaultdict(list)

    if category == 'node' and k > len(graph):
        raise ValueError('k exceeds the number of available nodes')

    options = {}
    if category == 'edge' and excluded:
        if graph.is_directed():
            raise ValueError('excluded links require an undirected graph')
        options['excluded'] = {frozenset(edge) for edge in excluded}
    if method.startswith('add_edge'):
        n = len(graph)
        possible = n * (n - 1) if graph.is_directed() else n * (n - 1) // 2
        if k > possible - graph.number_of_edges():
            raise ValueError('k exceeds the number of available nonedges')

    if method.startswith('rewire_edge') and k > len(graph.edges):
        raise ValueError('k exceeds the number of available edges')

    rng = np.random.RandomState(seed)
    if method in ['rnd_node', 'add_edge_random', 'rewire_edge_random',
                  'rewire_edge_random_neighbor', 'rewire_edge_preferential',
                  'rewire_edge_preferential_random']:
        return methods[method](graph, k, rng=rng, **options)

    if method in ['ns_node', 'pr_node', 'eig_node', 'ib_node', 'rb_node',
                  'add_edge_pr', 'add_edge_eig']:
        return methods[method](graph, k, seed=seed, backend=backend,
                               min_gpu_nodes=min_gpu_nodes, **options)

    return methods[method](graph, k, **options)

def get_defense_methods():
    """
    Gets a list of available defense methods as a list of functions.

    :return: a list of all defense functions
    """

    return methods.keys()


def get_defense_category(method):
    """
    Gets the defense category e.g., 'node', 'edge' defense.

    :param method: a string representing the defense method
    :return: a string representing the defense type ('node' or 'edge')
    """

    category = None

    if method in categories:
        category = categories[method]

    return category


def get_node_ns(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None):
    """
    Get k nodes to defend based on the Netshield algorithm :cite:`tong2010vulnerability`.

    :param graph: an undirected NetworkX graph
    :param k: number of nodes to defend

    :return: a list of nodes to defend
    """

    return get_node_ns_attack(
        graph, k, backend=backend, min_gpu_nodes=min_gpu_nodes
    )


def get_node_pr(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None):
    """
    Get k nodes to defend based on top PageRank entries :cite:`page1999pagerank`.

    :param graph: an undirected NetworkX graph
    :param k: number of nodes to defend

    :return: a list of nodes to defend
    """

    return get_node_pr_attack(
        graph, k, backend=backend, min_gpu_nodes=min_gpu_nodes
    )


def get_node_eig(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None):
    """
    Get k nodes to defend based on top eigenvector centrality entries

    :param graph: an undirected NetworkX graph
    :param k: number of nodes to defend
    :return: a list of nodes to defend
    """

    return get_node_eig_attack(
        graph, k, backend=backend, min_gpu_nodes=min_gpu_nodes
    )


def get_node_ib(graph, k=3, approx=np.inf, seed=None, backend='cpu',
                min_gpu_nodes=None):
    """
    Get k nodes to defend based on Initial Betweenness (IB) Removal :cite:`holme2002attack`.

    :param graph: an undirected NetworkX graph
    :param k: number of nodes to defend
    :param approx: number of nodes to approximate the betweenness centrality, k=0.1n is a good approximation, where n
        is the number of nodes in the graph

    :return: a list of nodes to defend
    """

    return get_node_ib_attack(
        graph, k, approx, seed=seed, backend=backend,
        min_gpu_nodes=min_gpu_nodes
    )


def get_node_rb(graph, k=3, approx=np.inf, seed=None, backend='cpu',
                min_gpu_nodes=None):
    """
    Get k nodes to defend based on Recalculated Betweenness (RB) Removal :cite:`holme2002attack`

    :param graph: an undirected NetworkX graph
    :param k: number of nodes to defend
    :param approx: number of nodes to approximate the betweenness centrality, k=0.1n is a good approximation, where n
        is the number of nodes in the graph

    :return: a list of nodes to defend
    """

    return get_node_rb_attack(
        graph, k, approx, seed=seed, backend=backend,
        min_gpu_nodes=min_gpu_nodes
    )


def get_node_id(graph, k=3):
    """
    Get k nodes to defend based on Initial Degree (ID) Removal :cite:`holme2002attack`.

    :param graph: an undirected NetworkX graph
    :param k: number of nodes to defend

    :return: a list of nodes to defend
    """

    return get_node_id_attack(graph, k)


def get_node_rd(graph, k=3):
    """
    Get k nodes to defend based on Recalculated Degree (RD) Removal :cite:`holme2002attack`.

    :param graph: an undirected NetworkX graph
    :param k: number of nodes to defend

    :return: a list of nodes to defend
    """

    return get_node_rd_attack(graph, k)


def get_node_rnd(graph, k=3, rng=None):
    """
    Randomly select k distinct nodes to defend

    :param graph: an undirected NetworkX graph
    :param k: number of nodes to defend

    :return: a list of nodes to defend
    """
    rng = np.random if rng is None else rng
    return get_node_rnd_attack(graph, k, rng=rng)


def _nonedges(graph, excluded):
    # Seeded draws and centrality ties must not depend on process-local label hashes.
    pairs = permutations if graph.is_directed() else combinations
    return [(u, v) for u, v in pairs(graph, 2) if not graph.has_edge(u, v)
            and (not excluded or frozenset((u, v)) not in excluded)]


def _principal_centrality(graph):
    """Project the uniform start of power iteration onto the leading eigenspace."""
    pairs = [leading_eigenpair(graph.subgraph(nodes)) for nodes in nx.connected_components(graph)]
    largest = max(value for value, _, _, _ in pairs)
    scores = dict.fromkeys(graph, 0.)
    for value, left, right, nodes in pairs:
        if np.isclose(value, largest, rtol=1e-10, atol=1e-12):
            scores.update(zip(nodes, right * left.sum()))
    norm = np.linalg.norm(list(scores.values()))
    return {node: score / norm for node, score in scores.items()}


def get_central_edges(graph, k, method='eig', backend='cpu',
                      min_gpu_nodes=None, excluded=None):
    """
    Internal function to compute edge PageRank, eigenvector centrality and degree centrality.

    :param graph: undirected NetworkX graph
    :param k: int number of edges to add
    :param method: string representing defense method
    :return: list of edges to add
    """

    if method == 'pr':
        centrality = nx.pagerank(
            graph, **networkx_backend_kwargs(
                graph, backend, min_gpu_nodes, operation='pagerank'
            )
        )
    elif method == 'eig':
        dispatch = networkx_backend_kwargs(graph, backend, min_gpu_nodes, operation='eigenvector')
        try:
            centrality = nx.eigenvector_centrality(graph, max_iter=500, **dispatch)
        except nx.PowerIterationFailedConvergence:
            # A small spectral gap can make power iteration slow even on a path.
            if dispatch.get('backend') == 'cugraph' or graph.is_directed():
                raise
            centrality = _principal_centrality(graph)
    elif method == 'deg':
        centrality = dict(graph.degree)
    else:
        raise ValueError("central edge method '{}' is not implemented".format(method))

    candidates = _nonedges(graph, excluded)
    if k > len(candidates):
        raise ValueError('k exceeds the number of available nonedges')
    score = {edge: centrality[edge[0]] * centrality[edge[1]]
             for edge in candidates}
    order = {edge: index for index, edge in enumerate(candidates)}
    return sorted(
        candidates,
        key=lambda edge: (-round(float(score[edge]), 7), order[edge])
    )[:k]


def add_edge_pr(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None, excluded=None):
    """
    Get k edges to defend based on top edge PageRank entries :cite:`tong2012gelling`.

    :param graph: an undirected NetworkX graph
    :param k: number of edges to add
    :return: a dictionary of the edges to be 'added'
    """

    info = defaultdict(list)
    info['added'] = get_central_edges(
        graph, k, method='pr', backend=backend, excluded=excluded,
        min_gpu_nodes=min_gpu_nodes
    )

    return info


def add_edge_eig(graph, k=3, seed=None, backend='cpu', min_gpu_nodes=None, excluded=None):
    """
    Get k edges to defend based on top edge eigenvector centrality entries :cite:`tong2012gelling`.

    :param graph: an undirected NetworkX graph
    :param k: number of edges to add
    :return: a dictionary of the edges to be 'added'
    """

    info = defaultdict(list)
    info['added'] = get_central_edges(
        graph, k, method='eig', backend=backend, excluded=excluded,
        min_gpu_nodes=min_gpu_nodes
    )

    return info


def add_edge_netgel(graph, k=3, excluded=None):
    """Select k nonedges using Tong et al.'s K-EDGEADDITION (NetGel).

    :param graph: connected simple graph or strongly connected simple digraph
    :param k: number of edges to add
    :param excluded: unavailable nonedges between operating sites
    :return: a dictionary containing the selected edges under ``'added'``
    """

    info = defaultdict(list)
    # Only current nonedges can occupy positions in the NetGel ranking.
    unavailable = {frozenset((u, v)) for u, v in (excluded or ())
                   if u in graph and v in graph and u != v and not graph.has_edge(u, v)}
    links = get_edge_netgel(graph, k + len(unavailable))
    info['added'] = [edge for edge in links if frozenset(edge) not in unavailable][:k]
    return info


def add_edge_degree(graph, k=3, excluded=None):
    """
    Add k edges to defend based on top edge degree centrality entries :cite:`tong2012gelling`.

    :param graph: an undirected NetworkX graph
    :param k: number of edges to add
    :return: a dictionary of the edges to be 'added'
    """

    info = defaultdict(list)
    info['added'] = get_central_edges(graph, k, method='deg', excluded=excluded)

    return info


def add_edge_rnd(graph, k=3, rng=None, excluded=None):
    """
    Add k random nonedges to the graph.

    :param graph: an undirected NetworkX graph
    :param k: number of edges to add
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'added'
    """

    rng = np.random if rng is None else rng
    info = defaultdict(list)
    available = _nonedges(graph, excluded)

    if k > len(available):
        raise ValueError('k exceeds the number of available nonedges')

    idx = rng.choice(len(available), k, replace=False)
    info['added'] = [available[i] for i in np.atleast_1d(idx)]

    return info


def add_edge_pref(graph, k=3, excluded=None):
    """
    Adds edges between the lowest-degree feasible pairs :cite:`beygelzimer2005improving`.

    :param graph: an undirected NetworkX graph
    :param k: number of edges to add
    :return: a dictionary of the edges to be 'added'
    """

    graph_ = graph.copy()
    info = defaultdict(list)
    order = {n: idx for idx, n in enumerate(graph_.nodes)}

    for _ in range(k):
        available = _nonedges(graph_, excluded)
        if len(available) == 0:
            raise ValueError('k exceeds the number of available nonedges')

        degree = dict(graph_.degree)
        edge = min(available, key=lambda e: (degree[e[0]] + degree[e[1]],
                                             max(degree[e[0]], degree[e[1]]),
                                             order[e[0]], order[e[1]]))
        graph_.add_edge(*edge)
        info['added'].append(edge)

    return info


def get_random_nonedges(graph, k, rng, excluded=None):
    """
    Return k random nonedges, excluding specified unordered node pairs.
    """

    available = _nonedges(graph, excluded)

    if k > len(available):
        raise ValueError('not enough nonedges are available for rewiring')

    idx = rng.choice(len(available), k, replace=False)
    return [available[i] for i in np.atleast_1d(idx)]


def rewire_edge_rnd(graph, k=3, rng=None, excluded=None):
    """
    Removes k random edges and adds k different random nonedges :cite:`beygelzimer2005improving`.

    :param graph: an undirected NetworkX graph
    :param k: number of edges to rewire
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'removed' and edges to be 'added'
    """

    rng = np.random if rng is None else rng
    graph_ = graph.copy()
    info = defaultdict(list)
    edges = list(graph_.edges)

    if k > len(edges):
        raise ValueError('k exceeds the number of available edges')

    idx = rng.choice(len(edges), k, replace=False)
    info['removed'] = [edges[i] for i in np.atleast_1d(idx)]
    graph_.remove_edges_from(info['removed'])

    excluded = set(excluded or ()) | {frozenset(edge) for edge in info['removed']}
    info['added'] = get_random_nonedges(graph_, k, rng, excluded=excluded)

    return info


def rewire_edge_rnd_neighbor(graph, k=3, rng=None, excluded=None):
    """
    Randomly removes a neighbor edge and adds a different random edge :cite:`beygelzimer2005improving`.

    :param graph: an undirected NetworkX graph
    :param k: number of edges to rewire
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'removed' and edges to be 'added'
    """

    rng = np.random if rng is None else rng
    graph_ = graph.copy()
    info = defaultdict(list)
    removed_seen = set(excluded or ())

    for _ in range(k):
        nodes = [u for u in graph_ if graph_.degree(u)]
        if not nodes:
            raise ValueError('not enough distinct neighbor edges are available')

        u = nodes[int(rng.choice(len(nodes)))]
        neighbors = list(graph_[u])
        removed = (u, neighbors[int(rng.choice(len(neighbors)))])
        graph_.remove_edge(*removed)
        removed_seen.add(frozenset(removed))

        added = get_random_nonedges(graph_, 1, rng, excluded=removed_seen)[0]
        graph_.add_edge(*added)

        info['removed'].append(removed)
        info['added'].append(added)

    return info

def rewire_edge_pref(graph, k=3, rng=None, excluded=None):
    """
    Detaches a neighbor of a highest-degree node and reconnects that neighbor elsewhere.

    :param graph: an undirected NetworkX graph
    :param k: number of edges to rewire
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'removed' and edges to be 'added'
    """

    rng = np.random if rng is None else rng
    graph_ = graph.copy()
    info = defaultdict(list)

    for _ in range(k):
        nodes = [n for n in graph_.nodes if graph_.degree(n) > 0]
        if len(nodes) == 0:
            raise ValueError('not enough edges are available for rewiring')

        u = max(nodes, key=dict(graph_.degree).get)
        nbrs = list(graph_.neighbors(u))
        nbr = nbrs[int(rng.choice(len(nbrs)))]
        removed = (u, nbr)

        graph_.remove_edge(*removed)
        unavailable = set(excluded or ()) | {frozenset(removed)}
        candidates = [(nbr, v) for v in graph_.nodes
                      if nbr != v and not graph_.has_edge(nbr, v)
                      and frozenset((nbr, v)) not in unavailable]

        if len(candidates) == 0:
            raise ValueError('not enough nonedges are available for rewiring')

        added = candidates[int(rng.choice(len(candidates)))]
        graph_.add_edge(*added)

        info['removed'].append(removed)
        info['added'].append(added)

    return info


def rewire_edge_pref_rnd(graph, k=3, rng=None, excluded=None):
    """
    Disconnects the higher-degree endpoint and reconnects the other endpoint randomly.

    :param graph: an undirected NetworkX graph
    :param k: number of edges to rewire
    :param rng: optional NumPy random generator
    :return: a dictionary of the edges to be 'removed' and edges to be 'added'
    """

    rng = np.random if rng is None else rng
    graph_ = graph.copy()
    info = defaultdict(list)
    edges = list(graph_.edges)

    if k > len(edges):
        raise ValueError('k exceeds the number of available edges')

    idx = rng.choice(len(edges), k, replace=False)
    selected = [edges[i] for i in np.atleast_1d(idx)]

    for u, v in selected:
        if graph_.degree(u) == graph_.degree(v):
            anchor = (u, v)[int(rng.choice(2))]
        else:
            anchor = v if graph_.degree(u) > graph_.degree(v) else u
        removed = (u, v)
        graph_.remove_edge(*removed)

        unavailable = set(excluded or ()) | {frozenset(removed)}
        candidates = [(anchor, n) for n in graph_.nodes
                      if anchor != n and not graph_.has_edge(anchor, n)
                      and frozenset((anchor, n)) not in unavailable]

        if len(candidates) == 0:
            raise ValueError('not enough nonedges are available for rewiring')

        added = candidates[int(rng.choice(len(candidates)))]
        graph_.add_edge(*added)

        info['removed'].append(removed)
        info['added'].append(added)

    return info

categories = {
    'ns_node': 'node',
    'pr_node': 'node',
    'eig_node': 'node',
    'id_node': 'node',
    'rd_node': 'node',
    'ib_node': 'node',
    'rb_node': 'node',
    'rnd_node': 'node',

    'add_edge_netgel': 'edge',
    'add_edge_pr': 'edge',
    'add_edge_eig': 'edge',
    'add_edge_deg': 'edge',
    'add_edge_random': 'edge',
    'add_edge_preferential': 'edge',
    'rewire_edge_random': 'edge',
    'rewire_edge_random_neighbor': 'edge',
    'rewire_edge_preferential': 'edge',
    'rewire_edge_preferential_random': 'edge'


}

methods = {
    'ns_node': get_node_ns,
    'pr_node': get_node_pr,
    'eig_node': get_node_eig,
    'id_node': get_node_id,
    'rd_node': get_node_rd,
    'ib_node': get_node_ib,
    'rb_node': get_node_rb,
    'rnd_node': get_node_rnd,

    'add_edge_netgel': add_edge_netgel,
    'add_edge_pr': add_edge_pr,
    'add_edge_eig': add_edge_eig,
    'add_edge_deg': add_edge_degree,
    'add_edge_random': add_edge_rnd,
    'add_edge_preferential': add_edge_pref,
    'rewire_edge_random': rewire_edge_rnd,
    'rewire_edge_random_neighbor': rewire_edge_rnd_neighbor,
    'rewire_edge_preferential': rewire_edge_pref,
    'rewire_edge_preferential_random': rewire_edge_pref_rnd
}


class Defense(Simulation):
    """
    Choose edge responses on the surviving graph after the initial disruption.
    Node protection applies before node removal. Failed links remain unavailable.

    :param graph: an undirected NetworkX graph
    :param runs: an integer number of times to run the simulation
    :param steps: an integer number of steps to run a single simulation
    :param attack: a string representing the attack strategy to run
    :param defense: a string representing the defense strategy to run
    :param k_d: an integer number of nodes to defend
    :param backend: cpu, gpu, or auto for supported calculations
    :param kwargs: see parent class Simulation for additional options
    """

    _batch_history = 'last'

    def __init__(self, graph, runs=10, steps=50, attack='id_node', defense=None, k_d=0, **kwargs):
        super().__init__(graph, runs, steps, k_d=k_d, **kwargs)
        self.graph = self.graph_og.copy()

        self.prm.update({
            'attack': attack,
            'attack_approx': None,
            'k_a': 0,

            'k_d': k_d,
            'defense': defense,

            'robust_measure': 'largest_connected_component',
            'backend': 'cpu',
            'min_gpu_nodes': None,
        })

        self.prm.update(kwargs)
        if self.prm['backend'] not in ['auto', 'cpu', 'gpu']:
            raise ValueError("backend must be one of 'auto', 'cpu', or 'gpu'")
        if (self.prm['min_gpu_nodes'] is not None
                and self.prm['min_gpu_nodes'] < 0):
            raise ValueError('min_gpu_nodes must be nonnegative')

        if self.prm['plot_transition'] or self.prm['gif_animation']:
            self.node_pos, self.edge_pos = self.get_graph_coordinates()

        self.save_dir = os.path.join(os.getcwd(), 'plots', self.get_plot_title(steps))
        if kwargs.get('_prepare_plots', True):
            os.makedirs(self.save_dir, exist_ok=True)

        self.attacked = []
        self.protected = defaultdict(list)
        self.connectivity = []

        self.reset_simulation()

    def reset_simulation(self):
        """
        Resets the simulation between each run
        """

        self.begin_reset()

        self.graph_ = self.graph.copy()
        self.attacked = []
        self.protected = []
        self.connectivity = []

        node_protection = get_defense_category(self.prm['defense']) == 'node'
        failed_edges = []
        # Apply the disruption before choosing any edge response.
        if self.prm['attack'] is not None and self.prm['k_a'] > 0:
            self.attacked = run_attack_method(
                self.graph_, self.prm['attack'], self.prm['k_a'],
                approx=self.prm['attack_approx'], seed=self.get_random_seed(),
                backend=self.prm['backend'],
                min_gpu_nodes=self.prm['min_gpu_nodes']
            )

            if get_attack_category(self.prm['attack']) == 'edge':
                failed_edges = self.attacked
                self.graph_.remove_edges_from(failed_edges)
            elif not node_protection:
                self.graph_.remove_nodes_from(self.attacked)

        elif self.prm['attack'] is not None:
            print(self.prm['attack'], "not available or k <= 0")

        # defended nodes or edges
        if self.prm['defense'] is not None and self.prm['k_d'] > 0:
            self.protected = run_defense_method(
                self.graph_, self.prm['defense'], self.prm['k_d'],
                seed=self.get_random_seed(), backend=self.prm['backend'],
                min_gpu_nodes=self.prm['min_gpu_nodes'], excluded=failed_edges
            )

        elif self.prm['defense'] is not None:
            print(self.prm['defense'], "not available or k <= 0")

        if node_protection and get_attack_category(self.prm['attack']) == 'node':
            self.graph_.remove_nodes_from(set(self.attacked) - set(self.protected))

        self.track_simulation(step=0)

    def track_simulation(self, step):
        """
         Keeps track of important simulation information at each step of the simulation

         :param step: current simulation iteration
         """

        measure = run_measure(
            self.graph_, self.prm['robust_measure'],
            backend=self.prm['backend'],
            min_gpu_nodes=self.prm['min_gpu_nodes']
        )

        if not self._record_history:
            self.sim_info[step] = {'measure': measure}
            return

        lcc = max(map(len, nx.connected_components(self.graph_)), default=0)
        self.sim_info[step] = {
            'status': _component_status(self.graph, self.graph_),
            'failed': len(self.graph) - lcc,
            'measure': measure,
            'protected': self.protected,
            'edges_added': self.protected['added'][0:step] if isinstance(self.protected, dict) else [],
            'edges_removed': self.protected['removed'][0:step] if isinstance(self.protected, dict) and 'removed' in self.protected else []
        }

    def run_single_sim(self):
        """
        Run the defense simulation
        """

        for step in range(self.prm['steps']):
            if isinstance(self.protected, dict) and step < len(self.protected['added']):
                _apply_defense_step(self.graph_, self.protected, step)

            self.track_simulation(step + 1)

        results = [self.sim_info[step]['measure'] if self.sim_info[step]['measure'] is not None else 0
                   for step in range(self.prm['steps'] + 1)]
        return results


def main():
    graph = graph_loader(graph_type='ky2', seed=1)

    params = {
        'runs': 1,
        'steps': 30,
        'seed': 1,

        'attack': 'rb_node',
        'k_a': 30,
        'attack_approx': int(0.1*len(graph)),

        'defense': 'add_edge_random',
        'k_d': 30,
        'robust_measure': 'largest_connected_component',

        'plot_transition': True,
        'gif_animation': True,

        'edge_style': None,
        'node_style': 'spectral',
        'fa_iter': 2000,
    }

    cf = Defense(graph, **params)
    results = cf.run_simulation()
    cf.plot_results(results)


if __name__ == '__main__':
    main()
