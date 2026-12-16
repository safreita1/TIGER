.. _loading-graphs:

.. _loading-networks-and-using-edge-weights:

Loading and weighting networks
==============================

For a two-way connection, use an undirected NetworkX graph with or
without :ref:`edge weights <graph-weights>`. For one-way trips, see
:ref:`choosing a direction <graph-direction>`. If your data is in a file, read it
with NetworkX and pass the graph to TIGER. For built-in datasets and
synthetic graphs, use ``graph_loader``. Check :doc:`graph-support` before
combining a measure, an intervention and a simulation.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _network-inputs-built-in:

.. raw:: html

   <span id="built-in"></span>

.. _what-is-supported-out-of-the-box:

Built-in graphs and datasets
----------------------------

.. raw:: html

   <p>TIGER 0.9.0 includes eleven graph generators, fourteen datasets and ten small graphs. Small graphs are useful for checking a calculation by hand. A generator lets you vary properties such as network size. The names are case-sensitive. Use <code>get_graph_options()</code> to list the names your version accepts.</p><pre><code>from graph_tiger.graphs import graph_loader, get_graph_options

   print(get_graph_options())
   G = graph_loader(&quot;karate&quot;)
   print(G.number_of_nodes(), G.number_of_edges())</code></pre>

The ``karate`` graph has 34 members and 78 friendships. All members
can reach one another through chains of friends, so they form a
single **connected component**. A member without any friends would
form a component of one. By default ``graph_loader`` keeps them all.
For datasets, generators and toy graphs, pass ``largest_component=True``
to keep only the component with the most nodes. If several tie, TIGER
keeps the first one in node order. An empty graph stays empty.

The :doc:`dataset catalog <catalog>` lists sources and preprocessing. See
:doc:`api-graphs` for the arguments each loader accepts.
To construct comparison networks, see :doc:`generating-networks`.

.. _network-inputs-your-own:

.. raw:: html

   <span id="your-own"></span>

.. _network-file:

.. _load-your-own-network:

.. _load-a-graph-from-a-file:

.. _try-the-file-readers-on-a-small-example:

.. _example-input-files:

Reading graph files
-------------------

NetworkX handles file input. Choose the reader for your format and
replace the sample filename with your own. If you already have a
NetworkX graph, :ref:`check the graph <check-representation-before-analysis>`.

To try one example, download the file linked below its heading and run
the code in the same folder. Each file describes **001 — 002 — 003**,
three stations joined by two links.

.. _network-inputs-edge-list:

.. raw:: html

   <span id="edge-list"></span>

Read a two-column edge list
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each row of :download:`network.edgelist <_samples/network.edgelist>`
lists two connected stations. Read the labels as strings to preserve the
leading zeros in ``001`` and ``002``. Use ``data=False`` because there
are no other columns.

.. code-block:: python

   import networkx as nx

   graph = nx.read_edgelist("network.edgelist", nodetype=str, data=False)
   print(list(graph.edges()))

The two links are ``('001', '002')`` and ``('002', '003')``. An isolated
station has no row in an edge list. If you have a separate list of
station IDs, use ``graph.add_nodes_from(station_ids)`` to include those stations.

.. _network-inputs-other-formats:

.. raw:: html

   <span id="other-formats"></span>

.. _read-csv-weighted-edges-graphml-or-gml:

Read CSV files
~~~~~~~~~~~~~~

The columns in :download:`edges.csv <_samples/edges.csv>` are named
``source`` and ``target``. If your file uses different names, change them
in both calls. Reading both columns as text keeps ``001`` distinct from ``1``.

.. code-block:: python

   import networkx as nx
   import pandas as pd

   edges = pd.read_csv("edges.csv", dtype={"source": str, "target": str})
   graph = nx.from_pandas_edgelist(edges, source="source", target="target")
   print(list(graph.edges()))

Read weighted edges
~~~~~~~~~~~~~~~~~~~

In :download:`weighted.edgelist <_samples/weighted.edgelist>`, the third
column is the travel time in minutes. The row ``001 002 4`` represents a
four-minute trip. NetworkX stores this number in the edge attribute
``weight``.

.. code-block:: python

   import networkx as nx

   graph = nx.read_weighted_edgelist("weighted.edgelist", nodetype=str)
   print(list(graph.edges(data="weight")))

The two links take four and six minutes. See :ref:`using edge weights
<graph-weights>` to calculate the total travel time in TIGER.

Read GraphML or GML
~~~~~~~~~~~~~~~~~~~

Both formats can store isolated stations and attributes on nodes and
edges. The examples include the travel time on each link.

For :download:`network.graphml <_samples/network.graphml>`, use the GraphML reader.

.. code-block:: python

   import networkx as nx

   graph = nx.read_graphml("network.graphml")
   print(list(graph.edges(data=True)))

For :download:`network.gml <_samples/network.gml>`, use the GML reader.
It uses each node’s ``label`` as its identifier by default.

.. code-block:: python

   import networkx as nx

   graph = nx.read_gml("network.gml")
   print(list(graph.edges(data=True)))

Both readers can return a directed graph or a graph with parallel edges.
Check which kind of graph your file describes before choosing a measure.

.. _network-inputs-representation:

.. raw:: html

   <span id="representation"></span>

.. _check-representation-before-analysis:

Checking the imported graph
---------------------------

For any of the sample files, ``graph.number_of_nodes()`` should give
three and ``graph.number_of_edges()`` should give two. Check your own
counts against the original file. A missing station may have had no
links, or two records may describe the same pair.

Check ``graph.is_directed()`` for one-way links and
``graph.is_multigraph()`` for a graph that can hold several links
between the same two stations. Both return ``False`` for the samples.
If you combine parallel links, decide how to combine their weights.

For an undirected graph, ``nx.number_connected_components(graph)``
counts separate groups. The sample line has one. Two stations in
different groups have no route between them. See
`how disconnected graphs affect measures <measures.html#disconnected-graphs-and-singletons>`_.

.. _graph-direction:

Choosing a direction
--------------------

In a directed graph (``DiGraph``), each link has a direction.
A link from A to B lets passengers travel to B. They need a separate
link or another route for the return trip. For example, eight requests from A to B and two
from B to A give 80% reachability when only A can reach B.

.. code-block:: python

   import networkx as nx
   from graph_tiger.structure import specified_pair_reachability

   G = nx.DiGraph([("A", "B")])
   trips = [("A", "B", 8), ("B", "A", 2)]
   print(specified_pair_reachability(G, trips))  # 0.8

There is a route for eight of the ten requests. An undirected graph
would let the other two passengers travel back along the same link
and report 100% reachability. When reading a one-way edge list, pass
``create_using=nx.DiGraph`` to ``nx.read_edgelist`` to preserve direction.

Here we counted requested trips. To count all possible journeys
regardless of demand, consider the two directions separately. One
of the two has a route, so the share of reachable pairs is 1/2.
See :doc:`graph-support` for operations that preserve direction
and :ref:`how to share seats between directions <sharing-capacity-by-direction>`.

.. _network-inputs-section-1:

.. raw:: html

   <span id="section-1"></span>

.. _graph-weights:

.. _which-operations-read-weights:

Using edge weights
------------------

A single weight per edge is often enough. What that weight measures
determines how to combine it with other weights. Suppose two consecutive
rail links have weights of 4 and 6.

* If the numbers are **minutes**, the trip takes **10 minutes**. Travel
  times add up.
* If the numbers are **available seats**, only **4 passengers** can make
  the whole trip. Everyone needs a seat on both links.

Both calculations start with the same numbers. Use ``edge_fields`` to give
the weight a :ref:`role <edge-weight-roles>`, such as ``distance`` for
travel time or ``capacity`` for seats. You only specify the roles you need.

One weight per edge
~~~~~~~~~~~~~~~~~~~

Suppose the train takes **4 minutes** from station 001 to 002 and
**6 minutes** from 002 to 003. Each tuple below gives two stations
and the travel time in minutes. NetworkX stores the third number
in an edge attribute called ``weight``.

How far apart are the two most distant stations? To find the
**diameter**, TIGER finds the shortest route for each pair and takes
the largest of those distances. By default it counts links.
In ``{"distance": "weight"}``, the role ``distance`` tells TIGER to
add values along a route and ``weight`` names the attribute to read.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   G = nx.Graph()
   G.add_weighted_edges_from([("001", "002", 4), ("002", "003", 6)])
   hops = run_measure(G, "diameter")
   minutes = run_measure(G, "diameter", edge_fields={"distance": "weight"})
   print(hops, "links,", minutes, "minutes")
   assert hops == 2 and minutes == 10

Stations 001 and 003 are farthest apart in both calculations. The first
call counts two links. The second adds 4 + 6 to get 10 minutes.
If the input times were in seconds, the result would be in seconds too.

Several weights per edge
~~~~~~~~~~~~~~~~~~~~~~~~

Now add a direct train between the ends of the line. Call the stations
A, B and C in order. Eight passengers want to travel from A to C.
The direct train takes 12 minutes and has eight seats. The four-minute
train from A to B has six seats, and the six-minute train from B to C
has four. How many passengers can take the faster route?

Store travel time and seats separately. The ``distance`` role selects the
fastest route. The ``capacity`` role limits how many passengers can take it.
Each entry in ``trips`` gives the origin, destination and passenger count.

.. code-block:: python

   import networkx as nx
   from graph_tiger.service import delivery

   G = nx.Graph()
   G.add_edge("A", "B", minutes=4, seats=6)
   G.add_edge("B", "C", minutes=6, seats=4)
   G.add_edge("A", "C", minutes=12, seats=8)

   fields = {"distance": "minutes", "capacity": "seats"}
   result = delivery(G, trips=[("A", "C", 8)], edge_fields=fields)
   print(result["paths"], result["delivered"])
   assert result["paths"] == [["A", "B", "C"]] and result["delivered"] == 4

``delivery`` chooses the faster route through B, then applies the four-seat
limit on B–C. It routes each request once, so four passengers make the
trip. With only ``{"capacity": "seats"}``, TIGER would choose the route
with the fewest links. All eight passengers would take the direct train.

edge_fields options
~~~~~~~~~~~~~~~~~~~

Choose the role that matches the quantity you recorded. For example,
use ``strength`` for the number of passengers who **use** a link and
``capacity`` for the number it **can carry**.

.. list-table::
   :name: edge-weight-roles
   :header-rows: 1
   :widths: 23 55 22
   :class: support-table

   * - Role
     - How TIGER uses the value
     - Allowed values
   * - ``distance``
     - Adds lengths or travel times along a route to find the shortest path.
     - Positive
   * - ``capacity``
     - Caps the amount that can cross a link, such as the
       :ref:`seats available on a train <plan-10>`.
     - Zero or more
   * - ``strength``
     - Measures the amount of interaction. For example,
       :doc:`weighted degree <centrality>` sums the traffic on all links at a node.
     - Zero or more
   * - ``probability``
     - Sets the chance of a single event, such as
       :ref:`transmission during one contact <plan-06>` or a link failure.
     - 0 to 1 inclusive
   * - ``cost``
     - Charges the :ref:`intervention budget <costed-actions>` for a link
       when ``budget_unit="cost"``.
     - Positive integer
   * - ``conductance``
     - Describes how easily current flows through a link. Doubling
       conductance halves that link’s electrical resistance.
     - Positive
   * - ``efficiency``
     - Sets the initial efficiency in a
       :ref:`Crucitti cascade <crucitti-reroute-through-changing-edge-efficiencies>`.
       The routing distance is one divided by the current efficiency.
     - Positive

The same mapping works across measures, attacks, defenses, simulations,
``evaluate`` and ``optimize``. Each named attribute must have a finite value
on every edge. Keep units consistent within each role.

**Defaults.** TIGER reads ``weight`` only when you map it to a role.
If you omit the ``capacity`` role, delivery and capacity events look for
an attribute named ``capacity``. If that attribute is missing, delivery
treats the link as unlimited.

**New links.** Supply their values with ``edge_attributes`` as a dictionary
or a function of the endpoints that returns a dictionary. To check the
names and values on existing links, inspect ``list(G.edges(data=True))``.
See :ref:`how to compare plans using several weights <weighted-plans>`.

**Closed links.** A link with zero capacity carries no passengers, yet
its stations are still connected. Remove the edge to model a closure.

.. _using-an-empirical-graph:

Preparing the karate club and AS-733 graphs
-------------------------------------------

The rail network has one edge per connection. A social network might
also record how often two people interact, and a network file may contain
links from a node to itself.

Plans require a simple undirected graph without self-loops. The karate
club network has 34 members, all connected, giving 34 × 33 / 2 = 561
reachable pairs. The pair count ignores the number of interactions on
each link, so we can keep those values for later analyses.

To try the same calculation on the AS-733 snapshot, replace ``"karate"``
with ``"as_733"``. That graph contains self-loops. Remove them from a
copy to keep the source intact. The first load needs a cache or network
access.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.graphs import graph_loader

   source = graph_loader("karate")
   graph = source.copy()
   graph.remove_edges_from(list(nx.selfloop_edges(graph)))
   print(evaluate(graph, metrics="reachable_pairs")["scores"])

After checking the imported graph, decide which properties a :doc:`comparison network <generating-networks>` should share.

.. rst-class:: practice

   **Practice**  :doc:`Exploring a network <tutorial-explore>` · :doc:`Working with weighted networks <tutorial-weights>`
