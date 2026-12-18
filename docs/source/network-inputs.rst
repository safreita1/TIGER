.. _loading-graphs:

.. _loading-networks-and-using-edge-weights:

.. _loading-and-weighting-networks:

Real-world networks
===================

Network analysis helps us understand how the structure of a system
influences its behavior. We represent the entities within a system as
**nodes** and the relationships between them as **edges**.

How these relationships are represented determines what we can measure
and simulate. Preparing a network for analysis involves understanding
the underlying data and ensuring that the resulting graph captures the
properties of the system relevant to our study.

**On this page**

* :ref:`network-inputs-built-in` — Explore the real-world networks available in TIGER.
* :ref:`network-file` — Convert your data into a NetworkX graph.
* :ref:`check-representation-before-analysis` — Configure and validate the network representation for your analysis.

.. _network-inputs-built-in:

.. _built-in-datasets:

.. _built-in:

.. _what-is-supported-out-of-the-box:

.. _built-in-graphs-and-datasets:

Loading a built-in dataset
--------------------------

The :doc:`dataset catalog <catalog>` lists the networks available in TIGER,
what their connections represent, and how the data were prepared.
Pass the dataset’s case-sensitive name to ``graph_loader``.

In Zachary’s karate club network, each node represents a member and
each undirected edge represents a friendship.

.. code-block:: python

   from graph_tiger.graphs import graph_loader

   club = graph_loader("karate")
   print(club.number_of_nodes(), club.number_of_edges())

The club has **34 members and 78 friendships**.

TIGER loads an undirected graph by default. For datasets that record
:ref:`edge direction <graph-direction>`, use ``directed=True`` to preserve it.
For example,
``graph_loader("email_eu_all", directed=True)`` preserves the direction
from sender to recipient. See the :doc:`loader options <api-graphs>`
for details.

.. _network-inputs-your-own:

.. _your-own:

.. _network-file:

.. _load-your-own-network:

.. _load-a-graph-from-a-file:

.. _try-the-file-readers-on-a-small-example:

.. _example-input-files:

.. _reading-graph-files:

.. _network-inputs-other-formats:

.. _other-formats:

.. _read-csv-weighted-edges-graphml-or-gml:

.. _read-csv-files:

.. _network-inputs-edge-list:

.. _edge-list:

.. _read-a-two-column-edge-list:

.. _read-graphml-or-gml:

.. _other-file-formats:

.. _read-unweighted-and-weighted-edges:

.. _network-file-readers:

.. _search-alias-file-input:

Importing your own data
-----------------------

If each row of your data describes a connection, you can use pandas to
read CSV files and NetworkX to turn the rows into a graph.

Save :download:`edges.csv <_samples/edges.csv>` in your working directory.
The ``source`` and ``target`` columns identify the two nodes in each
connection. Reading them as text preserves the leading zeros in node IDs.

.. code-block:: python

   import networkx as nx
   import pandas as pd

   rows = pd.read_csv("edges.csv", dtype={"source": str, "target": str})
   graph = nx.from_pandas_edgelist(rows, source="source", target="target")
   print(list(graph.edges()))

The result is ``[('001', '002'), ('002', '003')]``. To preserve
:ref:`direction from source to target <graph-direction>`, pass
``create_using=nx.DiGraph`` to ``nx.from_pandas_edgelist``. To keep
additional columns as edge attributes, pass ``edge_attr=True``.

.. _network-inputs-representation:

.. _representation:

.. _check-representation-before-analysis:

.. _checking-the-imported-graph:

.. _checking-the-network:

.. _checking-and-preparing-the-network:

.. rst-class:: example-sequence

Preparing the network for analysis
----------------------------------

TIGER supports the widest range of analyses on **simple, undirected
graphs**, which have no self-loops and at most one edge per pair of nodes.

We use an undirected graph for the four records below because we count
interactions between nodes regardless of who initiated them.

.. code-block:: python

   import networkx as nx

   nodes = ["001", "002", "003", "004"]
   edges = [("001", "002"), ("002", "003"), ("002", "001"), ("003", "003")]

   graph = nx.Graph()
   graph.add_nodes_from(nodes)
   graph.add_edges_from(edges)
   print(graph.is_directed())  # False

.. _graph-direction:

Choosing a direction
~~~~~~~~~~~~~~~~~~~~

* **Undirected** (``nx.Graph``) — Each edge works both ways, so every
  path can be followed in reverse.
* **Directed** (``nx.DiGraph``) — Each edge points from source to target.
  In a :doc:`directed graph <graph-support>`, a return path may not exist.

Self-loops
~~~~~~~~~~

A self-loop connects a node to itself. When loading a built-in dataset,
``graph_loader`` removes self-loops and keeps every node. Pass
``remove_self_loops=False`` if those connections matter to your analysis.

NetworkX allows self-loops, so a graph you build yourself may still
contain them. Here we only want interactions between distinct nodes.

.. code-block:: python

   loops = list(nx.selfloop_edges(graph))
   print(loops)  # [('003', '003')]
   graph.remove_edges_from(loops)

Isolated nodes
~~~~~~~~~~~~~~

An isolated node has no connections. To study only nodes with
connections, remove isolated nodes from a copy of the graph.

.. code-block:: python

   isolates = list(nx.isolates(graph))
   print(isolates)  # ['004']

   active = graph.copy()
   active.remove_nodes_from(isolates)

Disconnected components
~~~~~~~~~~~~~~~~~~~~~~~

In an undirected network, a **connected component** is a group of nodes
that can all reach one another but cannot reach any node outside the
group. Use the original ``graph`` to include the isolated node ``004``.

.. code-block:: python

   components = list(nx.connected_components(graph))
   for members in components:
       print(sorted(members))

.. code-block:: console

   ['001', '002', '003']
   ['004']

How you handle these components depends on what you want to measure.

* **Keep all node pairs** — To measure access across the whole network,
  include unreachable pairs in the total. Only **3 of 6 pairs (50%)**
  have a path between them. The other three all involve ``004``.
* **Analyze each component separately** — To study distances within
  each group, calculate its mean shortest-path distance. The three pairs
  in the first group are 1, 1 and 2 edges apart, averaging **1.33 edges**.
  The component containing only ``004`` has no pairs, so its mean is undefined.
* **Focus on the largest component** — To study the largest group that
  remains connected, report how much of the network it contains. Here
  it includes **3 of 4 nodes (75%)**.

``graph_loader`` keeps all components by default. Pass
``largest_component=True`` to load only the largest.

.. _network-inputs-section-1:

.. _section-1:

.. _graph-weights:

.. _which-operations-read-weights:

.. _read-weighted-edges:

.. _search-alias-weighted-edges:

Using edge weights
~~~~~~~~~~~~~~~~~~

An unweighted graph captures which nodes are connected. A weighted graph
can also describe the frequency, duration or intensity of their interactions.

.. _repeated-interactions:

Repeated connections
^^^^^^^^^^^^^^^^^^^^

In an undirected ``nx.Graph``, NetworkX stores ``001–002`` and ``002–001``
as a single edge. Each record represents a separate interaction, so we
store the number of interactions as an edge weight.

Count the original records in ``edges``. The ``graph.has_edge(u, v)`` check
skips the self-loop we removed earlier.

.. code-block:: python

   nx.set_edge_attributes(graph, 0, "interactions")

   for u, v in edges:
       if graph.has_edge(u, v):
           graph[u][v]["interactions"] += 1

   print(list(graph.edges(data=True)))

.. code-block:: console

   [('001', '002', {'interactions': 2}), ('002', '003', {'interactions': 1})]

Nodes ``001`` and ``002`` interacted twice, while ``002`` and ``003``
interacted once.

.. _edge-fields-options:

.. _specifying-edge-weights:

Specifying edge weights with ``edge_fields``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The meaning of an edge weight determines how to use it in a calculation.
A higher interaction count indicates a stronger relationship, while a
longer communication delay indicates a slower connection.

TIGER uses ``edge_fields`` to map each **role** to an **attribute** on
the graph.

.. code-block:: python

   fields = {"strength": "interactions"}

* **Role** — ``strength`` tells TIGER how to use the values.
* **Attribute** — ``interactions`` tells TIGER where to find them.

TIGER supports seven edge weight roles.

.. list-table::
   :name: edge-weight-roles
   :header-rows: 1
   :widths: 21 57 22
   :class: support-table

   * - Role
     - Interpretation
     - Allowed values
   * - ``strength``
     - Intensity or frequency of a relationship
     - Nonnegative
   * - ``distance``
     - Length, travel time or communication delay
     - Positive
   * - ``capacity``
     - Maximum flow an edge can carry
     - Nonnegative
   * - ``probability``
     - Likelihood of an event, such as :ref:`transmission <plan-06>` or edge failure
     - 0 to 1 inclusive
   * - ``conductance``
     - Ease with which electrical current flows through an edge
     - Positive
   * - ``cost``
     - :ref:`Cost of an intervention <costed-actions>` involving an edge
     - Positive integer
   * - ``efficiency``
     - Initial edge efficiency in the :ref:`Crucitti cascading failure model <crucitti-reroute-through-changing-edge-efficiencies>`
     - Positive

Every attribute specified in ``edge_fields`` must have a valid, finite
value on every edge. Use consistent units for each role.

NetworkX commonly stores edge weights under the name ``weight``. If your
graph follows this convention, choose the role that matches your data.

.. code-block:: python

   # For weights that represent interaction strength
   strength_fields = {"strength": "weight"}

   # For weights that represent distance
   distance_fields = {"distance": "weight"}

You can use the existing attribute names without modifying your graph.
The same mapping works across measures, attacks, defenses, simulations,
``evaluate`` and ``optimize``.

.. _comparing-weighted-and-unweighted-measures:

Degree and weighted degree
^^^^^^^^^^^^^^^^^^^^^^^^^^

Two nodes can have the same number of neighbors but interact with them
at different frequencies.

* **Degree** counts distinct neighbors.
* **Weighted degree** (also called **node strength**) sums the weights
  of the edges incident to a node. Here it counts interactions.

Node ``002`` interacted twice with ``001`` and once with ``003``. Its degree
is **2** and its weighted degree is **3**.

Omit ``node`` to get a dictionary of scores for the whole network. The
``strength`` role in ``fields`` tells TIGER which attribute to sum.

.. code-block:: python

   from graph_tiger.measures import run_measure

   degree = run_measure(graph, "degree")
   weighted = run_measure(graph, "weighted_degree", edge_fields=fields)
   for node in graph:
       print(node, degree[node], weighted[node])

.. list-table::
   :header-rows: 1

   * - Node
     - Degree
     - Weighted degree
   * - ``001``
     - 1
     - 2
   * - ``002``
     - 2
     - 3
   * - ``003``
     - 1
     - 1
   * - ``004``
     - 0
     - 0

Nodes ``001`` and ``003`` each have one neighbor. Node ``001`` interacted
with its neighbor twice as often, a difference that degree alone misses.

.. _one-weight-per-edge:

.. _several-weights-per-edge:

Multiple weights per edge
^^^^^^^^^^^^^^^^^^^^^^^^^

A connection can have several measurable properties. Suppose our records
also show how long a message takes to travel between each pair of
neighbors. We’ll use these delays to calculate the **diameter**, the
greatest shortest-path distance between any two nodes.

Messages take four minutes between ``001`` and ``002`` and six minutes
between ``002`` and ``003``. Store these delays on the existing edges.

.. code-block:: python

   graph["001"]["002"]["delay_minutes"] = 4
   graph["002"]["003"]["delay_minutes"] = 6

Each edge now has two attributes.

.. list-table::
   :header-rows: 1

   * - Edge
     - Interactions
     - Communication delay
   * - ``001–002``
     - 2
     - 4 minutes
   * - ``002–003``
     - 1
     - 6 minutes

Map both attributes in a single configuration.

.. code-block:: python

   fields = {
       "strength": "interactions",
       "distance": "delay_minutes"
   }

By default, diameter counts edges along a shortest path. With the
``distance`` role, TIGER adds the delays along each path to find the
fastest route.

Diameter requires a connected graph, so we calculate it separately for
each component we identified earlier. ``graph.subgraph(members)`` selects
the nodes in that component and the edges between them.

.. code-block:: python

   for members in components:
       component = graph.subgraph(members)
       hops = run_measure(component, "diameter")
       minutes = run_measure(component, "diameter", edge_fields=fields)
       print(sorted(members), hops, minutes)

In the first component, nodes ``001`` and ``003`` are **two edges** apart.
A message takes **ten minutes** to travel between them through ``002``.
The component containing only ``004`` has diameter zero in both cases.

Weighted degree depends only on the edges incident to a node, so we can
use the full graph with the same configuration.

.. code-block:: python

   weighted = run_measure(graph, "weighted_degree", node="002", edge_fields=fields)
   print(weighted)  # 3

Diameter uses ``distance`` to add the delays (4 + 6 minutes). Weighted
degree uses ``strength`` to add the interaction counts (2 + 1).

.. rst-class:: practice

   **Practice**  :doc:`Working with weighted networks <tutorial-weights>`
