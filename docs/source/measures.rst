.. _robustness-measures:

.. _vulnerability-and-robustness-measures:

Choosing a robustness measure
=============================

.. raw:: html

   <p class="lead">On the line 0–1–2–3, the train between stations 1 and 2 stops running. A replacement bus connects the same stations in 30 minutes instead of eight. Has service recovered?</p>

Start by counting how many pairs of stations have a route between
them. This is one measure of **performance**. Four stations give six
pairs when we count each trip and its reverse once. While the middle
link is closed, only 0–1 and 2–3 remain connected.

* **Robustness** describes how much service remains. For this closure,
  the share of original pairs still connected is 2/6, or one third.
* **Vulnerability** describes how much service the closure costs.
  Four of the six pairs lose their route, a loss of two thirds.
* **Recovery** describes how service returns over time. The bus brings
  the count back to six, but four pairs still face a 22-minute delay.

When a link closes
------------------

Before the bus arrives, how much of the line can passengers use?
A **connected component** is a group of stations that can all reach
one another and have no route to any station outside the group.
The **largest connected component** shrinks from four stations to
two. But that count overlooks the second group, where passengers
can still travel.

**Average inverse distance**, also called **global efficiency**,
includes trips in both groups. Count each link as one hop and
give each pair the reciprocal of its shortest distance. A one-hop
trip contributes 1, a two-hop trip contributes 1/2 and an unreachable
pair contributes zero. Average over all six pairs.

Use ``run_measure`` to calculate each score before and after the
closure. Set ``raw=True`` to see the average before rounding.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   graph = nx.path_graph(4)
   for stage in ("intact", "after closure"):
       print(stage, run_measure(graph, "largest_connected_component"),
             run_measure(graph, "average_inverse_distance", raw=True))
       if stage == "intact":
           graph.remove_edge(1, 2)

To check the efficiency score, count the hops. Before the closure, three pairs
are one hop apart, two are two hops apart and one is three hops apart.
Average the reciprocals of those distances.

.. math::

   \frac{3 + 2/2 + 1/3}{6} \approx 0.72

After the closure, only two one-hop pairs remain. Each unreachable
pair contributes zero, so the average is now 2/6, or about 0.33.

Measuring delays on a weighted graph
-------------------------------------

With the bus running, the trip from 0 to 3 still takes three hops.
How much longer does it take? In a **weighted graph**, each link
carries a number. Here the weight is the travel time in minutes.

Start with the times from :doc:`the station drawing <drawing-networks>`.
By train the trip takes 2 + 8 + 3 = 13 minutes. Replacing the middle
leg with the bus changes that to 2 + 30 + 3 = 35 minutes. Assume no
extra waiting time.

**Average distance** is the sum of the shortest distances divided by
the number of pairs. All pairs must have a route. By default,
``average_distance`` counts hops even when the graph stores travel times. Save each link’s time
in ``minutes`` and map that attribute to the ``distance`` role in
``edge_fields``. TIGER then adds the minutes along each route and uses
the fastest route for each pair.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   train = nx.path_graph(4)
   times = {(0, 1): 2, (1, 2): 8, (2, 3): 3}
   nx.set_edge_attributes(train, times, "minutes")
   bus = train.copy()
   bus[1][2]["minutes"] = 30

   fields = {"distance": "minutes"}
   for service, graph in [("Train", train), ("Bus", bus)]:
       hops = run_measure(graph, "average_distance")
       minutes = run_measure(graph, "average_distance", edge_fields=fields)
       print(service, hops, "hops,", minutes, "minutes")

Both networks average **1.67 hops** per trip. The mean travel time
rises from **7.83 to 22.5 minutes**. Four pairs (0–2, 0–3, 1–2 and 1–3)
use the middle link. Each of those trips takes 22 minutes longer.
Across all six pairs, the mean delay is 4 × 22 / 6, or **14.67 minutes**.

Has service recovered? The answer depends on what passengers need.
Compare the three measures at each stage. For efficiency, keep
counting hops so that only the travel time column reflects delays.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Service
     - Largest group
     - Efficiency in inverse hops
     - Mean travel time
   * - Train
     - 4 stations
     - 0.72
     - 7.83 min
   * - Middle link closed
     - 2 stations
     - 0.33
     - Undefined
   * - Replacement bus
     - 4 stations
     - 0.72
     - 22.5 min

The bus restores access, but trips still take longer. Each pair counts equally here. If the
busiest routes cross the middle link, the average passenger may
lose more time. To count how many people can travel, see :doc:`service`.

Which weight does a measure use?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Why did efficiency return to 0.72? We measured distance in hops.
Map ``minutes`` to ``distance`` for ``average_inverse_distance`` and
the longer bus journey will lower that score too. Component size
depends only on which links exist.

For measures that use weights, the meaning of a larger number matters.
A longer trip makes a route less attractive, so shortest paths favor
smaller ``distance`` values. A higher passenger count can indicate a
stronger connection between stations. In :doc:`adjacency measures
<adjacency>`, that link contributes more when you map the count to
``strength``. In an :doc:`electrical network <laplacian>`, a higher
``conductance`` means current flows more easily.

The :ref:`measure table <measure-conventions-at-a-glance>` lists the
role each measure uses. Check the :ref:`allowed values for each role
<edge-weight-roles>` or see how to :ref:`use travel times, passenger
counts and seats on the same graph <weighted-plans>`.

Comparing networks of different sizes
-------------------------------------

So far all four stations have stayed open. Now close station 0 instead.
The largest group shrinks from four stations to three, yet it still
includes every open station.
To describe the share of open stations in that group, divide its size by
the current number of stations. TIGER does this for you with
``normalized=True``.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   line = nx.path_graph(4)
   original_size = len(line)
   line.remove_node(0)
   name = "largest_connected_component"
   print(run_measure(line, name, normalized=True))  # 1.0
   print(run_measure(line, name) / original_size)   # 0.75

To include the closed station, divide by the original size instead.
The same group now represents three quarters of the original network.
Each measure has its own :ref:`normalization rule <measure-normalization>`.
Some return a fraction, others an average per pair or per site.

Disconnected graphs and singletons
----------------------------------

A singleton is a site with no links. A stop without service still matters to passengers.
An edge list alone cannot record that stop. Add it explicitly with
``add_node``, or add all sites from the station register with ``add_nodes_from``.
Then decide which sites belong in the question.

Consider the three stops A–B–C and an isolated stop D. The **diameter**
is the longest of the shortest trips between pairs. It is two hops
within A–B–C and undefined across all four stops because D has no route.
For a fraction of reachable pairs, should D count in the denominator?
``reachable_pair_fraction`` counts pairs among the observed stops.
``reference_pair_fraction`` divides by all pairs in the original network.

Use ``evaluate`` to compare the three scores and inspect their status
together. By default each measure uses its own disconnected-graph rule.
To ask about travel within the largest remaining group, set
``disconnected='largest_component'``. This changes the population being
measured, leaving the original network intact.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   network = nx.path_graph(["A", "B", "C"])
   network.add_node("D")
   metrics = ["diameter", "reachable_pair_fraction", "reference_pair_fraction"]
   for scope in ["by_measure", "largest_component"]:
       report = evaluate(network, metrics=metrics, disconnected=scope)
       print(scope, report["scores"], report["cases"][0]["status"])
       assert report["scores"]["reference_pair_fraction"] == 0.5
   assert len(network) == 4

On the full graph only A–B, B–C and A–C are reachable. That is three
of six pairs. The diameter is undefined, shown as ``None``. Inside the
largest component the longest trip takes two hops and all three pairs
are reachable. The observed fraction rises to 1. The reference fraction
stays at 0.5 because its denominator still includes the three pairs
involving D. No service was restored by changing the observation.

Use ``disconnected='raise'`` to stop if the graph being scored is empty
or disconnected. This setting controls observation. To restrict which
edits an optimizer may make, choose the :ref:`connectivity rule <evaluation-entry>`.

First decide :doc:`which pairs count <reachability>`. That choice can change the answer even on a four-site graph.

.. rst-class:: practice

   **Practice**  :doc:`Measuring network performance <tutorial-measure>`
