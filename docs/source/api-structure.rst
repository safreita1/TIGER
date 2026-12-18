Structural measures API
=======================

Use a helper directly to inspect a particular site, path or group.
The :doc:`centrality tutorial <tutorial-importance>` compares a station’s
ranking with the number of trips lost when it closes.

.. _score-options:

Structural and reference scores
-------------------------------

Pass each key to ``run_measure``, ``evaluate`` or ``optimize``.
For example, ``run_measure(graph, "node_disjoint_paths", source=0, target=3)``
counts routes from 0 to 3 with no shared intermediate nodes. For
a plan, use ``metrics={"node_disjoint_paths": {"source": 0, "target": 3}}``.
On the line 0–1–2–3, only one route connects the endpoints. Add
the direct link 0–3 and the score rises to two. The original route
and the new one share only their endpoints.

See :ref:`how the choice of population affects a score <structural-scores>`.

.. list-table:: Structural score options
   :name: structural-keys
   :class: support-table
   :header-rows: 1
   :widths: 35 65

   * - Metric
     - Required inputs and conventions
   * - ``binary_connectivity``, ``largest_component_fraction``
     - Use ``connectivity_kind`` for directed components. The first returns one for a nonempty connected graph.
       The second divides the largest component size by the observed order.
       Both return zero on an empty graph.
   * - ``specified_pair_reachability``
     - ``pairs`` of endpoints or triples with nonnegative demand. Zero
       total demand gives an undefined value.
   * - ``disjoint_paths``
     - Supply ``source`` and ``target`` for path count. Use ``kind='vertex'``
       or ``'edge'``.
   * - ``eccentricity``, ``radius``
     - Eccentricity needs a ``node`` that can reach every other vertex.
       Radius takes the minimum over all such vertices. Use ``direction="in"``
       to follow paths ending at the vertex.
   * - ``vertex_score``, ``edge_score``
     - Existing calls take a target and ``kind``. Use the
       :ref:`individual measure names <node-edge-measures>` for new calculations.
   * - ``alternative_betweenness``
     - Choose a node or edge, positive ``k`` and optional ``q``.
       See :ref:`alternative-score-api`.
   * - ``triangle_support``
     - Supply ``edge``. Request ``normalized=True`` to divide common neighbors
       by the number of other nodes. The share requires at least three nodes.
   * - ``weighted_transitivity``
     - Fraction of two-link paths closed into triangles, weighted by
       the mean strength of the two links. See the :ref:`worked example
       <weighted-wedges>`. Omit strength for ordinary transitivity.
   * - ``normalized_laplacian_connectivity``
     - Second eigenvalue of the normalized Laplacian. Uses optional
       conductance and requires at least two nodes.
   * - ``transitivity``, ``modularity``
     - Transitivity needs no arguments. Modularity takes ``communities``
       whose intersections with the observed graph form a partition.
   * - ``boundary_size``, ``conductance``
     - Supply ``group``. Omit it only for minimum conductance, which
       enumerates cuts and defaults to ``limit=16``. Cut conductance uses
       ``strength`` to divide the total weight crossing the cut by the smaller
       side’s volume. The ``conductance`` edge role is for electrical measures.
   * - ``subgraph_size``, ``fault_tolerant_routes``
     - Supply ``kind`` and ``k`` for subgraph order. With ``kind='vertex'``,
       TIGER returns the size of the largest region that stays connected
       after any loss of fewer than ``k`` vertices. It must contain at least
       ``k + 1`` vertices. If none qualifies, the score is zero. Repeated
       minimum cuts for ``k >= 3`` can be costly on large graphs.
       Supply ``hops`` and ``failures`` for the route test, which defaults
       to ``limit=16``.

Paths and subgraphs
~~~~~~~~~~~~~~~~~~~

Two routes can share a junction even if they use different links.
Use ``node_disjoint_paths`` to exclude shared intermediate nodes or
``edge_disjoint_paths`` to exclude only shared edges. Both take ``source``
and ``target`` and return zero for unreachable or missing endpoints.

To measure the size of a cohesive group, supply an integer ``k``.
Each result is a node count between zero and the order of the graph.

* ``k_core_size`` counts nodes remaining after repeatedly removing nodes
  of degree below k. ``k_shell_size`` counts those with core number exactly k.
  Both accept k ≥ 0.
* ``k_truss_size`` counts nodes in the subgraph where every edge belongs
  to at least k − 2 triangles, for k ≥ 2.
* ``k_vertex_connected_size`` and ``k_edge_connected_size`` count nodes in
  the largest region that survives any loss of fewer than k nodes or
  edges, respectively. Both accept k ≥ 1.

The ``disjoint_paths`` and ``subgraph_size`` entries above describe the
original ``kind`` selectors for existing code.

.. _standalone-helpers:
.. _helper-functions:
.. _node-edge-measures:

Node and edge measures
~~~~~~~~~~~~~~~~~~~~~~

A node’s **degree** counts its connections. Its **weighted degree** sums
their strengths. For an edge, the same distinction applies to the other
connections at its two endpoints.

On the line A–B–C, suppose A and B interact twice and B and C interact
three times. B has two neighbors and five interactions. For edge A–B,
only B–C contributes to its edge degree, with three interactions.
Pass the measure name and a ``node`` or ``edge`` to ``run_measure``.

.. code-block:: python
   :class: example-sequence

   import networkx as nx
   from graph_tiger.measures import run_measure

   graph = nx.Graph()
   graph.add_weighted_edges_from([("A", "B", 2), ("B", "C", 3)], weight="interactions")
   fields = {"strength": "interactions"}

   assert run_measure(graph, "degree", node="B", edge_fields=fields) == 2
   assert run_measure(graph, "weighted_degree", node="B", edge_fields=fields) == 5
   assert run_measure(graph, "edge_degree", edge=("A", "B")) == 1
   assert run_measure(graph, "weighted_edge_degree", edge=("A", "B"), edge_fields=fields) == 3

Omit the target to score every node or edge in one call. A dictionary
preserves the graph's node labels or edge orientation. For centralities
such as PageRank, this computes the vector once.

.. code-block:: python
   :class: example-sequence

   assert run_measure(graph, "weighted_degree", edge_fields=fields) == {"A": 2, "B": 5, "C": 3}
   assert run_measure(graph, "edge_degree") == {("A", "B"): 1, ("B", "C"): 1}

Experiments need a single number for each result. Supply one target per
measure in ``evaluate``, ``optimize`` or ``robust_measure``. You can compare
counts and weights with a single :ref:`edge mapping <graph-weights>`.

.. code-block:: python
   :class: example-sequence

   from graph_tiger.evaluation import evaluate

   targets = {"degree": {"node": "B"}, "weighted_degree": {"node": "B"}}
   result = evaluate(graph, metrics=targets, edge_fields=fields)
   assert result["scores"] == {"degree": 2, "weighted_degree": 5}

Degree measures
^^^^^^^^^^^^^^^

The names beginning with ``weighted_`` use the ``strength`` field. Each edge
contributes one if that field is absent. The other degree measures count
edges even when you supply weights. A missing node or edge returns ``None``.

For an edge (u, v), let *a* and *b* be the degrees of u and v, or their
weighted degrees for a weighted measure. Only edge degree excludes
the scored edge. The other four combinations use the full endpoint
degrees, as in `Holme et al. (2002) <https://doi.org/10.1103/PhysRevE.65.056109>`_.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 26 35 39

   * - Unweighted measure
     - Weighted measure
     - Value by default
   * - ``degree``
     - ``weighted_degree``
     - Count or sum at the specified node.
   * - ``edge_degree``
     - ``weighted_edge_degree``
     - Count or sum at both endpoints excluding the specified edge.
   * - ``edge_degree_sum``
     - ``weighted_edge_degree_sum``
     - a + b
   * - ``edge_degree_product``
     - ``weighted_edge_degree_product``
     - a × b
   * - ``edge_degree_min``
     - ``weighted_edge_degree_min``
     - Smaller of a and b.
   * - ``edge_degree_max``
     - ``weighted_edge_degree_max``
     - Larger of a and b.

**Direction.** On a directed graph, ``direction="total"`` counts both
incoming and outgoing arcs. Use ``"in"`` or ``"out"`` to count one direction
at both endpoints. The reverse arc is a separate edge. With total degree
it contributes once at each endpoint.

**Normalization.** Set ``normalized=True`` to divide by the maximum possible
score for a simple graph of the current size. For mapped strengths,
supply a positive ``weight_bound`` at least as large as every strength.
Use the same bound across comparisons. For example, if each pair can
interact up to five times, B’s five interactions out of a possible ten
give a normalized weighted degree of 0.5.

.. code-block:: python
   :class: example-sequence

   assert run_measure(graph, "weighted_degree", node="B", edge_fields=fields,
                      normalized=True, weight_bound=5) == 0.5

Let *D* be the maximum number of connections at a node. It is n − 1
except for directed total degree, where it is 2(n − 1). After dividing
each mapped strength by its bound, the divisors are *D* for a node,
minimum or maximum, 2D for a sum and D² for a product. For edge degree
use 2D − 2, or 2D − 1 when counting only incoming or outgoing arcs.
Normalized scores lie in [0, 1]. A zero divisor gives ``None``, as for
a singleton node or the sole edge in a two-node undirected graph.

Centrality and core number
^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass ``node`` for all measures below except ``edge_betweenness``, which
takes ``edge``. Eigenvector, Katz and PageRank use incoming strengths.
Harmonic centrality uses paths to the node. For these four measures,
``direction="out"`` reverses the arcs. Harmonic and betweenness scores
use ``distance`` for path lengths. Directed betweenness counts
:ref:`ordered pairs <directed-measure-rules>`.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 28 72

   * - Measure
     - Interpretation and scale
   * - ``core_number``
     - Largest k for which the node belongs to a k-core. An integer
       from 0 to n − 1 on an undirected graph. Directed cores use
       total degree, up to 2(n − 1).
   * - ``eigenvector``, ``katz``
     - Influence received from neighbors, with a baseline for Katz.
       Both default to unit Euclidean length. For positive solutions
       each entry lies in [0, 1]. Use ``sum_one=True`` for shares.
       Katz with ``normalized=False`` has no universal upper bound.
   * - ``pagerank``
     - Long-run visit probability. Values lie in [0, 1] and sum to one.
   * - ``harmonic``
     - Sum of reciprocal distances, in [0, n − 1] for unit lengths.
       Unreachable nodes contribute zero. With ``normalized=True``,
       divide by n − 1 for n ≥ 2. Pass ``ideal_efficiency`` as a second
       divisor to compare this mean with an ideal value. Distances
       below one can raise the unscaled sum above n − 1.
   * - ``betweenness``, ``edge_betweenness``
     - Share of shortest paths through the node or edge. Exact default
       scores lie in [0, 1]. With ``normalized=False`` on an undirected
       graph, the node maximum excluding endpoints is (n − 1)(n − 2)/2
       and the edge upper bound is n(n − 1)/2. Sample ``k`` sources
       to estimate either score. Only node scores accept ``endpoints``.

**Existing plans.** ``vertex_score`` and ``edge_score`` still accept ``kind``.
The old ``vertex_score`` with ``kind="degree"`` divides by *D* even for
mapped strengths and gives a singleton one. For raw counts use ``degree``.
For the old ``kind="strength"`` use ``weighted_degree``. Old edge degree
scores use strengths whenever mapped. The named measures let you request
either result explicitly.

Score ranges
^^^^^^^^^^^^

Eccentricity and radius follow outgoing paths by default. Choose
``direction="in"`` to measure distances to the vertex. Radius is the
smallest finite eccentricity, or ``None`` if no vertex qualifies.

A group boundary counts
`arcs crossing in either direction <https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.cuts.cut_size.html>`_
by default. Conductance divides this count by the smaller of the two
sides’ total degrees. With ``"in"`` or ``"out"``, divide the chosen
crossing count by the corresponding degree sum of the selected group.
If a removal leaves either side empty, there is no cut to measure.
Conductance returns ``None`` in that case or when the denominator is
zero. Edge expansion divides the crossing
count by the group size and minimizes over nonempty groups of at most
half the graph. A mapped strength weights each arc in these calculations.

These bounds use a simple, undirected graph with n vertices and unit
edges.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 28 72

   * - Score
     - Returned scale and options
   * - Connectivity and triangles
     - Binary connectivity is 0 or 1. Largest component fraction and
       transitivity are already in [0, 1]. Eccentricity and radius are
       hop counts in [0, n − 1] on connected unweighted graphs.
   * - Boundary and cuts
     - A boundary has between zero and m edges for a graph with m links.
       Conductance divides the crossing strength by the smaller volume.
       Modularity compares internal strength to the degree-based null model.

.. py:module:: graph_tiger.structure

.. tiger-api::

   graph_tiger.structure.specified_pair_reachability
   graph_tiger.structure.disjoint_paths
   graph_tiger.structure.vertex_score
   graph_tiger.structure.edge_score
   graph_tiger.structure.modularity
   graph_tiger.structure.conductance
   graph_tiger.structure.subgraph_size
   graph_tiger.structure.fault_tolerant_routes

.. _structural-scores:
.. _choosing-a-population-and-a-structural-score:
.. _additional-evaluator-keys:
.. _additional-scores-for-evaluate:

Choosing a reference population
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Removing a node changes the denominator for some scores. The
:ref:`four-node example <plan-01>` compares the surviving population
with the original population.

* `Component scores <api-measures.html#api-measures-largest_connected_component>`__
  use the nodes observed after the disruption.
* `Pair counts and fractions <api-structure.html#graph_tiger.structure.specified_pair_reachability>`__
  can use either the current or the original population. The
  `pair service measures <api-service.html#graph_tiger.service.pair_service>`__
  follow only pairs that had a route at the start.
* `Global efficiency <api-measures.html#api-measures-avg_inverse_distance>`__
  can also be compared on the original population. This comparison
  credits new routes between previously disconnected sites.
* The :ref:`exact cut indices <cut-index-definitions>` accept up to 16
  sites by default. If no site survives, each returns ``None`` with
  status ``undefined``. Calling ``cut_indices`` directly requires a
  nonempty graph.

.. _alternative-score-api:

Alternative-path betweenness
----------------------------

A backup route can matter even when it is longer than the shortest
route. Supply a positive integer for ``k`` to limit routes per pair.
The signature uses ``None`` as a placeholder. Omitting ``k`` raises
``ValueError``. Use ``q`` to limit how many pairs to examine.

.. tiger-api::

   graph_tiger.structure.alternative_betweenness

For a scalar objective set ``measure_options={'alternative_betweenness':
{'node': 0, 'k': 3, 'q': 78}}`` or replace ``'node': 0`` with
``'edge': (0, 1)``. Pass ``seed`` at the top level of ``evaluate`` or
``optimize``. The direct function uses its seed as supplied. The plan API
uses the recorded trial seed. Node order determines which pairs the
sample selects. When routes tie at the ``k`` cutoff, neighbor order can
affect which routes receive credit. A graph copy can preserve node
order and change neighbor order. See :ref:`sampled-alternative-betweenness`.

There are ``M = n(n-1)/2`` unordered
pairs. With a positive integer ``q`` below M, TIGER samples that many
distinct pairs uniformly without replacement.
For each pair, divide credit equally among the available routes up to
``k``. A pair incident to the scored vertex contributes zero. An edge can
receive credit anywhere along the path, including the first and last hops.

For a sample, multiply the sum by ``M/q`` to estimate the full sum.
With ``q=None`` or ``q`` at least M, use the sum directly. Normalization
then divides by ``(n-1)(n-2)/2`` for a vertex or M for an edge. An estimate
can exceed one. Scores with no eligible pairs are zero. With
``normalized=False`` the sampling correction still applies. Only sampled
pairs require route searches, and the sampler avoids a quadratic pair list.

On a star with four leaves, six pairs have the hub as an internal
vertex. All six use it. Removing the normalization recovers that count.

.. code-block:: python

   import networkx as nx
   from graph_tiger.structure import alternative_betweenness

   graph = nx.star_graph(4)
   assert alternative_betweenness(graph, node=0, k=1, normalized=False) == 6
   assert alternative_betweenness(graph, node=0, k=1) == 1
