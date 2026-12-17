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

TIGER supports the widest range of measures, attacks, defenses and
simulations on **simple, undirected graphs** (``nx.Graph``). A simple
graph has at most one edge between each pair of nodes and no self-loops.

The examples in this section use the graph defined below.

.. code-block:: python

   import networkx as nx

   nodes = ["001", "002", "003", "004"]
   edges = [("001", "002"), ("002", "003"), ("002", "001"), ("003", "003")]

   graph = nx.Graph()
   graph.add_nodes_from(nodes)
   graph.add_edges_from(edges)

.. _graph-direction:

Choosing a direction
~~~~~~~~~~~~~~~~~~~~

Choose a graph type based on whether a relationship has the same
meaning in both directions.

* **Undirected** (``nx.Graph``) — A single edge connects two nodes in
  both directions.
* **Directed** (``nx.DiGraph``) — An edge points from a source node to
  a target node. The reverse connection requires a separate edge.

In an undirected network, every path can be followed in reverse. In a
directed network, the return path may follow a different route or may
not exist. See :doc:`which operations support directed graphs <graph-support>`.

We use an undirected graph because we count interactions regardless of
who initiated them. You can check the graph type with
``graph.is_directed()``, which returns ``False`` here.

.. _repeated-interactions:

Repeated connections
~~~~~~~~~~~~~~~~~~~~

In an undirected ``nx.Graph``, NetworkX automatically combines repeated
connections into a single edge. For example, ``001–002`` and ``002–001``
represent the same connection.

If each observation represents a separate interaction, we can preserve
the frequency as an edge weight.

.. code-block:: python

   nx.set_edge_attributes(graph, 0, "interactions")

   for u, v in edges:
       graph[u][v]["interactions"] += 1

Nodes ``001`` and ``002`` are now connected by a single edge with an
interaction count of two.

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

In an undirected network, nodes in the same component can reach one
another. No path connects different components.

For :ref:`measures that require connectivity <components-and-singletons>`,
we can analyze the largest component separately.

.. code-block:: python

   components = list(nx.connected_components(graph))
   print(len(components))  # 2

   largest = max(components, key=len, default=set())
   connected = graph.subgraph(largest).copy()

Nodes ``001``, ``002`` and ``003`` form the largest component.
Node ``004`` forms a component of its own.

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

An unweighted network captures which nodes are connected. A weighted
graph can also describe the frequency, duration or intensity of their
interactions.

When we counted :ref:`repeated connections <repeated-interactions>`, we
stored the number of interactions on each edge of ``graph``. Inspect the
edges and their attributes with NetworkX.

.. code-block:: python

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

Comparing weighted and unweighted measures
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A node’s **degree** counts its neighbors. Its **strength**, also called
weighted degree, sums the weights of its incident edges.

For our interaction network, use NetworkX to count neighbors and
TIGER’s `vertex_score <api-structure.html#graph_tiger.structure.vertex_score>`__
to sum interactions. We use the full graph so the comparison includes
the isolated node.

.. code-block:: python

   from graph_tiger.measures import run_measure

   for node in graph:
       strength = run_measure(graph, "vertex_score", node=node,
                              kind="strength", edge_fields=fields)
       print(node, graph.degree[node], strength)

.. list-table::
   :header-rows: 1

   * - Node
     - Degree
     - Strength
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

The isolated node ``004`` has no path to the other nodes, so we use
``connected``, the largest component we copied earlier. Suppose messages
take four minutes between ``001`` and ``002`` and six minutes between
``002`` and ``003``. Store these delays on the existing edges.

.. code-block:: python

   connected["001"]["002"]["delay_minutes"] = 4
   connected["002"]["003"]["delay_minutes"] = 6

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

.. code-block:: python

   hops = run_measure(connected, "diameter")
   minutes = run_measure(connected, "diameter", edge_fields=fields)
   print(hops, minutes)  # 2 10

The most distant pair, ``001`` and ``003``, is **two edges** apart.
A message takes **ten minutes** to travel between them through ``002``.

Use the same configuration to calculate the strength of node ``002``.

.. code-block:: python

   strength = run_measure(connected, "vertex_score", node="002",
                          kind="strength", edge_fields=fields)
   print(strength)  # 3

Diameter uses ``distance`` to add the delays (4 + 6 minutes). Weighted
degree uses ``strength`` to add the interaction counts (2 + 1).

.. rst-class:: practice

   **Practice**  :doc:`Working with weighted networks <tutorial-weights>`
