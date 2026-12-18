import os
import json
import shutil
import tempfile
import urllib.request
import math
from itertools import combinations, permutations
from numbers import Integral, Real
import networkx as nx

from graph_tiger._validation import check_seed
from graph_tiger._direction import largest_component as _largest_component
from graph_tiger._edge_fields import attribute_source, validated_graph


bundled_graph_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/datasets/'
cache_graph_dir = os.path.join(os.path.expanduser('~'), '.graph_tiger', 'datasets') + '/'
# An unrelated package can also create site-packages/datasets.
graph_dir = bundled_graph_dir if os.path.isfile(bundled_graph_dir + 'ky2.txt') else cache_graph_dir
_DIRECTED_DATASETS = {'p2p_gnuetella08', 'cit_hep_th', 'wiki_vote', 'email_eu_all'}


def graph_loader(graph_type, simple=False, largest_component=False, connectivity_kind='weak',
                 remove_self_loops=True, **kwargs):
    """
    Load a dataset, generated graph or toy graph. By default, keep all components and remove self-loops.

    :param graph_type: a key from get_graph_options(), such as 'ER', 'p4' or 'oregon_1'
    :param simple: collapse parallel links, recording their count in multiplicity
    :param largest_component: keep the largest component (weak for directed graphs), breaking ties by node order
    :param connectivity_kind: weak or strong when selecting the largest directed component
    :param remove_self_loops: remove links from a node to itself without dropping any nodes. Set False to retain those links.
    :param kwargs: directed=True retains arcs on directed datasets. Other named inputs for the selected generator, such as n, p and seed for ER
    :return: NetworkX Graph, DiGraph for directed sources, or MultiGraph for parallel bridges unless simple=True
    """
    if not isinstance(largest_component, bool):
        raise ValueError('largest_component must be a boolean')

    if not isinstance(remove_self_loops, bool):
        raise TypeError('remove_self_loops must be a boolean')
    if not largest_component and connectivity_kind != 'weak':
        raise ValueError('connectivity_kind requires largest_component=True')
    if graph_type in datasets or graph_type in custom:
        directed = kwargs.pop('directed', False)
        if not isinstance(directed, bool):
            raise TypeError('directed must be a boolean')
        if directed and graph_type not in _DIRECTED_DATASETS:
            raise ValueError(f'{graph_type} has no directed data')
        if kwargs:
            raise TypeError(f'unknown loader options: {sorted(kwargs)}')

    if graph_type in models.keys():
        graph = models[graph_type](**kwargs)

    elif graph_type in datasets:
        if graph_type in graph_urls:
            download_dataset(graph_type)
        graph = datasets[graph_type](directed=True) if directed else datasets[graph_type]()

    elif graph_type in custom.keys():
        graph = custom[graph_type]()

    else:
        raise ValueError("Graph not supported. Select from one of the following graphs: {}".format(get_graph_options()))

    if remove_self_loops:
        graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    if largest_component:
        graph = graph.subgraph(_largest_component(graph, connectivity_kind)).copy()

    if simple and graph.is_multigraph():
        projected = nx.Graph(graph)
        for u, v in projected.edges:
            projected[u][v]['multiplicity'] = graph.number_of_edges(u, v)
        return projected
    return graph


def download_dataset(dataset):
    """
    Populate the default cache from packaged data when available. An interrupted
    transfer leaves the destination absent so that a later call can retry it.

    :param dataset: a string representing the dataset to download
    :return: None. The file remains in the dataset cache.
    """
    if dataset not in graph_urls:
        raise ValueError("dataset '{}' is bundled and does not require downloading".format(dataset))

    url_path = graph_urls[dataset][0]
    filename = os.path.basename(url_path)
    local_path = os.path.join(graph_dir, filename)

    if os.path.exists(local_path):
        if not os.path.getsize(local_path):
            raise ValueError(f'empty dataset file: {local_path}')
    else:
        os.makedirs(graph_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=graph_dir) as folder:
            partial = os.path.join(folder, filename)
            packaged = os.path.join(os.path.dirname(__file__), 'datasets', filename)
            if graph_dir == cache_graph_dir and os.path.isfile(packaged):
                shutil.copyfile(packaged, partial)
            else:
                urllib.request.urlretrieve(url_path, partial)
            if not os.path.getsize(partial):
                raise ValueError(f'empty download for {dataset}')
            os.replace(partial, local_path)


def get_graph_urls():
    """
    Look up the file locations used by the dataset loaders.

    :return: dictionary containing links to each dataset
    """
    return graph_urls


def get_graph_options():
    """
    List the accepted keys for graph_loader.

    :return: JSON string of graph keys grouped by category
    """

    graph_options = {
        'models': list(models.keys()),
        'datasets': list(datasets.keys()),
        'custom': list(custom.keys())
    }

    return json.dumps(graph_options, indent=1)


"""
Graph Models
"""


def _count(value, name, minimum=0, maximum=None):
    if (not isinstance(value, Integral) or isinstance(value, bool) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ValueError('invalid integer for ' + name)


def _nonnegative(value, name):
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(name + ' must be finite and nonnegative')


def _probability(p):
    _nonnegative(p, 'probability')
    if p > 1:
        raise ValueError('probability exceeds one')


def erdos_reyni(n, p=None, seed=None, directed=False):
    """
    Generate an Erdős–Rényi graph in which each possible edge appears independently with probability p.

    :param n: number of nodes
    :param p: edge probability in [0, 1]. None uses min(1, 1/n + 0.1) for n > 0.
    :param directed: treat each ordered pair as a separate possible arc
    :param seed: fixes the graph generation process
    :return: a NetworkX graph
    """

    seed = check_seed(seed)
    if not isinstance(directed, bool):
        raise TypeError('directed must be a boolean')
    _count(n, 'n')
    if p is None:
        p = min(1., 1.0 / n + 0.1) if n else 0.
    _probability(p)
    return nx.generators.erdos_renyi_graph(n=n, p=p, seed=seed, directed=directed)


def watts_strogatz(n, m=4, p=0.05, seed=None):
    """
    Generate a Watts–Strogatz graph by rewiring edges of a ring.

    :param n: number of nodes
    :param m: ring neighborhood size from 0 through n. Odd sizes round down unless m equals n.
    :param p: rewiring probability in [0, 1]
    :param seed: fixes the graph generation process
    :return: a NetworkX graph
    """

    seed = check_seed(seed)
    _count(n, 'n')
    _count(m, 'm', maximum=n)
    _probability(p)
    if m < 2:
        return nx.empty_graph(n)
    return nx.generators.watts_strogatz_graph(n=n, k=m, p=p, seed=seed)


def barabasi_albert(n, m=3, seed=None):
    """
    Grow a Barabási–Albert graph by preferential attachment.

    :param n: number of nodes
    :param m: links per new vertex, from 1 through n − 1
    :param seed: fixes the graph generation process
    :return: a NetworkX graph
    """

    seed = check_seed(seed)
    _count(n, 'n')
    _count(m, 'm', 1, n - 1)
    return nx.generators.barabasi_albert_graph(n=n, m=m, seed=seed)


def clustered_scale_free(n, m=3, p=0.3, seed=None):
    """
    Grow a preferential attachment graph with triangle formation.

    :param n: number of nodes
    :param m: links per new vertex, from 1 through n − 1
    :param p:  probability in [0, 1] of closing a triangle after a random attachment
    :param seed: fixes the graph generation process
    :return: a NetworkX graph
    """

    seed = check_seed(seed)
    _count(n, 'n')
    _count(m, 'm', 1, n - 1)
    _probability(p)
    return nx.powerlaw_cluster_graph(n=n, m=m, p=p, seed=seed)


def rewired_graph(graph, swaps=1, seed=None, max_tries=100, edge_fields=None, edge_attributes=None):
    """Draw a degree-preserving random comparison graph on the original sites.

    :param graph: simple graph, left unchanged. Directed swaps preserve both in- and out-degree.
    :param swaps: number of random double-edge swaps
    :param seed: random seed
    :param max_tries: attempt limit passed to NetworkX
    :param edge_fields: optional attribute names by role
    :param edge_attributes: dictionary or endpoint callback for new links
    :return: a rewired copy. Connectivity can change and swaps may cancel.
    """

    seed = check_seed(seed)
    _count(swaps, 'swaps')
    _count(max_tries, 'max_tries', swaps)
    if graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('swaps require a simple graph')
    graph, fields = validated_graph(graph, edge_fields)
    result = graph.copy()
    if not swaps:
        return result
    if graph.size() < 2 or (edge_attributes is None and any(data for _, _, data in graph.edges(data=True))):
        raise ValueError('provide at least two links and edge_attributes for attributed graphs')
    if graph.is_directed():
        rng = nx.utils.create_py_random_state(seed)
        edges = list(result.edges)
        for _ in range(max_tries):
            i, j = rng.sample(range(len(edges)), 2)
            (u, v), (x, y) = edges[i], edges[j]
            if len({u, v, x, y}) < 4 or result.has_edge(u, y) or result.has_edge(x, v):
                continue
            result.remove_edges_from([edges[i], edges[j]])
            edges[i], edges[j] = (u, y), (x, v)
            result.add_edges_from([edges[i], edges[j]])
            swaps -= 1
            if not swaps:
                break
        else:
            raise ValueError('could not complete the requested swaps')
    else:
        try:
            nx.double_edge_swap(result, nswap=swaps, max_tries=max_tries, seed=seed)
        except nx.NetworkXException as exc:
            raise ValueError('could not complete the requested swaps') from exc
    resolve = attribute_source(edge_attributes, fields, graph.is_directed())
    if resolve:
        for u, v in result.edges:
            result[u][v].update(graph[u][v] if graph.has_edge(u, v) else resolve(u, v))
    return result


def fixed_edges(n, m, seed=None, directed=False):
    """Draw a uniform simple graph with n vertices and exactly m edges.

    :param n: nonnegative number of vertices
    :param m: exact edge count from 0 through n(n − 1)/2, or n(n − 1) for arcs
    :param directed: treat each ordered pair as a separate possible arc
    :param seed: local seed for the graph draw
    :return: Graph or DiGraph
    """

    seed = check_seed(seed)
    if not isinstance(directed, bool):
        raise TypeError('directed must be a boolean')
    _count(n, 'n')
    _count(m, 'm', maximum=n * (n - 1) // (1 if directed else 2))
    return nx.gnm_random_graph(n, m, seed=seed, directed=directed)


def random_regular(n, d, seed=None):
    """Draw a simple d-regular graph on n vertices.

    :param n: positive number of vertices
    :param d: degree from 0 through n − 1. The product n × d must be even.
    :param seed: local seed for the graph draw
    :return: undirected NetworkX Graph
    """

    _count(n, 'n')
    seed = check_seed(seed)
    _count(d, 'd', maximum=n - 1)
    if n * d % 2:
        raise ValueError('n times d must be even')
    return nx.random_regular_graph(d, n, seed=seed) if d else nx.empty_graph(n)


def expected_degree(weights, seed=None):
    """Generate a loop-free Chung–Lu graph from nonnegative vertex weights.

    :param weights: one nonnegative expected degree weight per node. Excluding loops can reduce the
        realized mean.
    :param seed: local seed for the graph draw
    :return: undirected NetworkX Graph
    """

    seed = check_seed(seed)
    weights = list(weights)
    for value in weights:
        _nonnegative(value, 'weight')
    if not any(weights):
        return nx.empty_graph(len(weights))
    return nx.expected_degree_graph(weights, selfloops=False, seed=seed)


def geometric(n, radius, dim=2, seed=None):
    """Connect uniform points in a unit cube within the given Euclidean radius.

    :param n: nonnegative number of vertices
    :param radius: nonnegative distance cutoff
    :param dim: positive number of coordinates per point
    :param seed: local seed for the graph draw
    :return: undirected NetworkX Graph with node positions in pos
    """

    _count(n, 'n')
    seed = check_seed(seed)
    _count(dim, 'dim', 1)
    _nonnegative(radius, 'radius')
    return nx.random_geometric_graph(n, radius, dim=dim, seed=seed) if n else nx.Graph()


def _validate_blocks(sizes, p, directed):
    if not isinstance(directed, bool):
        raise TypeError('directed must be a boolean')
    for size in sizes:
        _count(size, 'block size', 1)
    if not len(sizes) or len(p) != len(sizes) or any(len(row) != len(sizes) for row in p):
        raise ValueError('supply a square probability matrix matching the blocks')
    for i, row in enumerate(p):
        for j, value in enumerate(row):
            _probability(value)
            if not directed and value != p[j][i]:
                raise ValueError('block probabilities must be symmetric')


def block_model(sizes, p, seed=None, directed=False):
    """Generate blocks of the given sizes with between-block probabilities p.

    :param sizes: positive vertex counts in block order
    :param p: square matrix of probabilities from row block to column block. Symmetric for undirected graphs.
    :param directed: treat each ordered pair as a separate possible arc
    :param seed: local seed for the graph draw
    :return: Graph or DiGraph
    """

    seed = check_seed(seed)
    _validate_blocks(sizes, p, directed)
    return nx.stochastic_block_model(sizes, p, seed=seed, directed=directed)


def degree_corrected_block(sizes, p, theta, seed=None, directed=False):
    """Bernoulli degree correction of the block model of Karrer and Newman (2011).

    Propensities average one per block. Edge probabilities are theta[i] *
    theta[j] * p[block_i][block_j] without clipping or parallel edges.

    :param sizes: positive vertex counts in block order
    :param p: square matrix of probabilities from row block to column block. Symmetric for undirected graphs.
    :param theta: nonnegative propensities in vertex order, averaging one per block. Each adjusted
        probability must be at most one.
    :param directed: treat each ordered pair as a separate possible arc
    :param seed: local seed for the graph draw
    :return: Graph or DiGraph
    """

    seed = check_seed(seed)
    _validate_blocks(sizes, p, directed)
    if len(theta) != sum(sizes):
        raise ValueError('supply one propensity per vertex')
    graph = nx.DiGraph() if directed else nx.Graph()
    start = 0
    for block, size in enumerate(sizes):
        values = theta[start:start + size]
        for value in values:
            _nonnegative(value, 'propensity')
        if not math.isclose(math.fsum(values), size):
            raise ValueError('propensities must average one in every block')
        graph.add_nodes_from(range(start, start + size), block=block)
        start += size

    rng = nx.utils.create_py_random_state(seed)
    pairs = permutations if directed else combinations
    for i, j in pairs(graph, 2):
        b = p[graph.nodes[i]['block']][graph.nodes[j]['block']]
        chance = float(theta[i]) * float(theta[j]) * b
        _probability(chance)
        if rng.random() < chance:
            graph.add_edge(i, j)
    return graph


def enterprise(n, servers=0.03, hubs=9, peers=2, seed=None):
    """Generate a company network in which most connections lead to a few servers.

    A computer connects to the server of rank r with probability 0.9 / (1 + (r / hubs)²) and to
    peers drawn uniformly from all nodes. Ranks start at zero. Self-links and duplicate
    links are discarded. The parameters describe a synthetic network.

    :param n: nonnegative number of computers. The servers come first, in order of popularity.
    :param servers: share of computers that are servers, in [0, 1]
    :param hubs: positive rank at which the server connection probability falls from 0.9 to 0.45
    :param peers: number of distinct peer draws per computer, between zero and n
    :param seed: local seed for the graph draw
    :return: NetworkX DiGraph. An arc from A to B means that A connects to B.
    """

    seed = check_seed(seed)
    _count(n, 'n')
    _probability(servers)
    _count(hubs, 'hubs', 1)
    _count(peers, 'peers', maximum=n)
    rng = nx.utils.create_py_random_state(seed)
    graph = nx.empty_graph(n, create_using=nx.DiGraph)
    chances = [.9 / (1 + (rank / hubs) ** 2) for rank in range(round(servers * n))]
    for u in graph:
        links = [v for v, chance in enumerate(chances) if rng.random() < chance]
        links.extend(rng.sample(range(n), peers))
        graph.add_edges_from((u, v) for v in links if u != v)
    return graph


"""
Specific Graphs
"""


def wdn_ky2():
    """
    Load the KY 2 water distribution network.

    Source: https://uknowledge.uky.edu/wdst/4/

    :return: undirected NetworkX graph
    """

    graph = nx.Graph()

    with open(os.path.join(graph_dir, 'ky2.txt')) as f:
        lines = f.readlines()
        for line in lines:
            if len(line.split('\t')) == 9:
                u, v = line.strip().split('\t')[1:3]
                u = u.strip()
                v = v.strip()
                if 'J' in u and 'J' in v:
                    graph.add_edge(u, v)
            else:
                name, x_pos, y_pos = line.strip().split('\t')
                name = name.strip()
                x_pos = float(x_pos.strip())
                y_pos = float(y_pos.strip())
                if 'J' in name:
                    graph.add_node(name, pos=[x_pos, y_pos])

    return nx.convert_node_labels_to_integers(graph)


def as_733():
    """
    Load the November 8, 1997 AS-733 snapshot.

    Source: https://snap.stanford.edu/data/as-733.html

    :return: undirected NetworkX graph
    """

    graph = nx.read_edgelist(os.path.join(graph_dir, "as19971108.txt"))
    return nx.convert_node_labels_to_integers(graph)


def _read_arcs(filename, directed):
    if not isinstance(directed, bool):
        raise TypeError('directed must be a boolean')
    graph = nx.read_edgelist(os.path.join(graph_dir, filename), create_using=nx.DiGraph())
    return graph if directed else graph.to_undirected()


def p2p_gnuetella08(directed=False):
    """
    Load the Gnutella file-sharing network.

    Source: https://snap.stanford.edu/data/p2p-Gnutella08.html

    :param directed: retain original arc directions
    :return: NetworkX DiGraph if directed, otherwise Graph
    """

    return _read_arcs("p2p-Gnutella08.txt", directed)


def ca_grqc():
    """
    Load the general relativity and quantum cosmology collaboration network.

    Source: https://snap.stanford.edu/data/ca-GrQc.html

    :return: undirected NetworkX graph
    """

    return nx.read_edgelist(os.path.join(graph_dir, "ca-GrQc.txt"))


def cit_hep_th(directed=False):
    """
    Load the high-energy physics theory citation network.

    Source: https://snap.stanford.edu/data/cit-HepTh.html

    :param directed: retain original arc directions
    :return: NetworkX DiGraph if directed, otherwise Graph
    """

    return _read_arcs("cit-HepTh.txt", directed)


def wiki_vote(directed=False):
    """
    Load the Wikipedia voting network.

    Source: https://snap.stanford.edu/data/wiki-Vote.html

    :param directed: retain original arc directions
    :return: NetworkX DiGraph if directed, otherwise Graph
    """

    return _read_arcs("wiki-Vote.txt", directed)


def email_eu_all(directed=False):
    """
    Load the email network of a European research institution.

    Source: https://snap.stanford.edu/data/email-EuAll.html

    :param directed: retain original arc directions
    :return: NetworkX DiGraph if directed, otherwise Graph
    """

    return _read_arcs("email-EuAll.txt", directed)


def dblp():
    """
    Load the DBLP coauthorship network.

    Source: https://snap.stanford.edu/data/com-DBLP.html

    :return: undirected NetworkX graph
    """

    return nx.read_edgelist(os.path.join(graph_dir, "dblp.txt"))


# def gitub():
#     """
#     Returns the graph from: https://snap.stanford.edu/data/ca-GrQc.html,
#     where we preprocess it to only keep the largest connected component
#
#     :return: undirected NetworkX graph
#     """
#
#     graph = nx.read_edgelist(graph_dir + "github.csv", delimiter=',')
#     return graph.subgraph(max(nx.connected_components(graph), key=len)).copy()


def ca_astro_ph():
    """
    Load the astrophysics collaboration network.

    Source: https://snap.stanford.edu/data/ca-AstroPh.html

    :return: undirected NetworkX graph
    """

    return nx.read_edgelist(os.path.join(graph_dir, "ca-AstroPh.txt"))


def ca_hep_th():
    """
    Load the high-energy physics theory collaboration network. Use cit_hep_th for the citation graph.

    Source: https://snap.stanford.edu/data/ca-HepTh.html

    :return: undirected NetworkX graph
    """

    return nx.read_edgelist(os.path.join(graph_dir, "ca-HepTh.txt"))


def enron_email():
    """
    Load the Enron email network.

    Source: https://snap.stanford.edu/data/email-Enron.html

    :return: undirected NetworkX graph
    """

    return nx.read_edgelist(os.path.join(graph_dir, "email-enron.txt"))


def karate():
    """
    Load Zachary’s karate club network from NetworkX. Nodes represent members and
    edges represent friendships. The club attribute records each member’s group after the split.

    Source: https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.karate_club_graph.html

    :return: undirected NetworkX graph
    """

    return nx.karate_club_graph()


def oregeon_1():
    """
    Load the March 31, 2001 Oregon-1 snapshot.

    Source: https://snap.stanford.edu/data/oregon1.html

    :return: undirected NetworkX graph
    """

    return nx.read_edgelist(os.path.join(graph_dir, "as-oregon1.txt"))


def electrical():
    """
    Load the Western US power grid.

    Source: https://konect.unamur.be/networks/opsahl-powergrid/

    :return: undirected NetworkX graph
    """

    return nx.read_gml(os.path.join(graph_dir, "power.gml"), label='id')


# def roadnet_ca():
#     """
#     Returns the graph from: https://snap.stanford.edu/data/roadNet-CA.html,
#     where we preprocess it to only keep the largest connected component
#
#     :return: undirected NetworkX graph
#     """
#
#     graph = nx.read_edgelist(graph_dir + "road-california.txt")
#     return graph.subgraph(max(nx.connected_components(graph), key=len)).copy()


"""
Custom Graphs
"""


def o4_graph():
    """
    Create four isolated vertices labeled 0 through 3.

    :return: undirected NetworkX graph
    """

    G = nx.Graph()
    G.add_nodes_from([0, 1, 2, 3])
    return G


def p4_graph():
    """
    Connect four vertices in the order 0, 1, 2, 3.

    :return: undirected NetworkX graph
    """

    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (2, 3)])
    return G


def s4_graph():
    """
    Create a four-node star centered at vertex 1.

    :return: undirected NetworkX graph
    """

    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (1, 3)])
    return G


def c4_graph():
    """
    Create a cycle in the order 0, 1, 3, 2.

    :return: undirected NetworkX graph
    """

    G = nx.Graph()
    G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
    return G


def k4_1_graph():
    """
    Create a four-node diamond with all links except (1, 2).

    :return: undirected NetworkX graph
    """

    G = nx.Graph()
    G.add_edges_from([(0, 1), (0, 2), (0, 3), (1, 3), (2, 3)])
    return G


def k4_2_graph():
    """
    Create the complete graph on four vertices.

    :return: undirected NetworkX graph
    """

    G = nx.Graph()
    G.add_edges_from([(0, 1), (0, 2), (0, 3), (1, 3), (1, 2), (2, 3)])
    return G


def two_c4_0_bridge():
    """
    Create two disconnected four-node cycles.

    :return: undirected NetworkX graph
    """

    G = nx.Graph()
    G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3),
                      (4, 5), (5, 6), (6, 7), (7, 4)])
    return G


def two_c4_1_bridge():
    """
    Join two four-node cycles with one bridge.

    :return: undirected NetworkX graph
    """

    G = nx.Graph()
    G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3),
                      (4, 5), (5, 6), (6, 7), (7, 4),
                      (2, 4)])
    return G


def two_c4_2_bridge():
    """
    Join two four-node cycles with 2 parallel links.

    :return: undirected NetworkX MultiGraph with multiplicity preserved
    """

    G = nx.MultiGraph()
    G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3),
                      (4, 5), (5, 6), (6, 7), (7, 4),
                      (2, 4), (2, 4)])
    return G


def two_c4_3_bridge():
    """
    Join two four-node cycles with 3 parallel links.

    :return: undirected NetworkX MultiGraph with multiplicity preserved
    """

    G = nx.MultiGraph()
    G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3),
                      (4, 5), (5, 6), (6, 7), (7, 4),
                      (2, 4), (2, 4), (2, 4)])
    return G


graph_urls = {
    'wiki_vote': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/wiki-Vote.txt', 'https://snap.stanford.edu/data/wiki-Vote.txt.gz'),
    'p2p_gnuetella08': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/p2p-Gnutella08.txt', 'https://snap.stanford.edu/data/p2p-Gnutella08.txt.gz'),

    'dblp': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/dblp.txt', 'https://snap.stanford.edu/data/bigdata/communities/com-dblp.ungraph.txt.gz'),
    'ca_hep_th': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/ca-HepTh.txt', 'https://snap.stanford.edu/data/ca-HepTh.txt.gz'),
    'cit_hep_th': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/cit-HepTh.txt', 'https://snap.stanford.edu/data/cit-HepTh.txt.gz'),
    'ca_grqc': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/ca-GrQc.txt', 'https://snap.stanford.edu/data/ca-GrQc.txt.gz'),
    'ca_astro_ph': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/ca-AstroPh.txt', 'https://snap.stanford.edu/data/ca-AstroPh.txt.gz'),

    'email_eu_all': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/email-EuAll.txt', 'https://snap.stanford.edu/data/email-EuAll.txt.gz'),
    'enron_email': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/email-enron.txt', 'https://snap.stanford.edu/data/email-Enron.txt.gz'),

    'ky2': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/ky2.txt', 'http://www.uky.edu/WDST/KYEPAzip/ky2%20EPANET.zip'),
    'as_733': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/as19971108.txt', 'http://snap.stanford.edu/data/as-733.tar.gz'),
    'oregon_1': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/as-oregon1.txt', 'https://snap.stanford.edu/data/oregon1_010331.txt.gz'),
    'electrical': ('https://raw.githubusercontent.com/safreita1/TIGER/master/datasets/power.gml', 'http://konect.uni-koblenz.de/downloads/tsv/opsahl-powergrid.tar.bz2'),
    # 'roadnet_ca': 'https://snap.stanford.edu/data/roadNet-CA.txt.gz'
}

models = {
    'ER': erdos_reyni,
    'WS': watts_strogatz,
    'BA': barabasi_albert,
    'CSF': clustered_scale_free,
    'GNM': fixed_edges,
    'SWAP': rewired_graph,
    'RR': random_regular,
    'CL': expected_degree,
    'RGG': geometric,
    'SBM': block_model,
    'DCSBM': degree_corrected_block,
    'ENT': enterprise
}

datasets = {
    'ky2': wdn_ky2,
    'as_733': as_733,
    'p2p_gnuetella08': p2p_gnuetella08,
    'ca_grqc': ca_grqc,
    'cit_hep_th': cit_hep_th,
    'wiki_vote': wiki_vote,
    'email_eu_all': email_eu_all,
    'dblp': dblp,
    'ca_astro_ph': ca_astro_ph,
    'ca_hep_th': ca_hep_th,
    'enron_email': enron_email,
    'karate': karate,
    'oregon_1': oregeon_1,
    'electrical': electrical,
}

custom = {
    'o4': o4_graph,
    'p4': p4_graph,
    's4': s4_graph,
    'c4': c4_graph,
    'k4-1': k4_1_graph,
    'k4-2': k4_2_graph,
    'c4_no_bridge': two_c4_0_bridge,
    'c4_1_bridge': two_c4_1_bridge,
    'c4_2_bridge': two_c4_2_bridge,
    'c4_3_bridge': two_c4_3_bridge
}
