Structural measures API
=======================

Use a helper directly to inspect a particular site, path or group.
The :doc:`centrality tutorial <tutorial-importance>` compares a station’s
ranking with the number of trips lost when it closes.

.. _score-options:

Structural and reference scores
-------------------------------

Pass each key to ``run_measure``, ``evaluate`` or ``optimize``.
For example, ``run_measure(graph, "disjoint_paths", source=0, target=3)``
counts routes from 0 to 3 with no shared intermediate nodes. For
a plan, use ``measure_options={"disjoint_paths": {"source": 0, "target": 3}}``.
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
     - Supply a ``node`` or ``edge`` and ``kind``. See the choices below.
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

.. _standalone-helpers:

Helper functions
~~~~~~~~~~~~~~~~

Call these functions directly to examine a node, edge or group.
For ``vertex_score``, ``edge_score``, ``disjoint_paths`` and ``subgraph_size``,
choose a ``kind`` from the function’s entry below. A missing target
gives ``None`` for vertex and edge scores.

A ranking can depend on whether links enter or leave a node. PageRank
distributes each node's score across its outgoing links. A node with
many incoming links can therefore rank highly even if it has no
outgoing links.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   graph = nx.DiGraph([("A", "C"), ("B", "C")])
   scores = {v: run_measure(graph, "vertex_score", node=v, kind="pagerank") for v in graph}
   assert scores["C"] > scores["A"] == scores["B"]

See :doc:`graph-support` for the directed scores and policies.

Score ranges
^^^^^^^^^^^^

On a line of four stations, an interior station has two neighbors.
It could connect directly to three other stations, so its degree
centrality is 2/3. Check how each score below relates to the count
it starts from.

In a **directed graph**, a node can have up to n − 1 incoming and
n − 1 outgoing links. Degree centrality divides by n − 1 with
``direction="in"`` or ``"out"`` and by 2(n − 1) with the default
``"total"``. A mapped strength replaces each count with a sum of
weights, so weighted degree centrality can exceed one. For a bounded
score use ``kind="strength"``, ``normalized=True`` and a
``weight_bound``. This divides the sum by the corresponding degree
limit times the weight bound. Edge scores use the chosen direction
at both endpoints.

Harmonic centrality uses paths *to* the vertex. Eigenvector, Katz
and PageRank receive contributions through incoming arcs. For these
four scores, ``direction="out"`` computes the score with all arcs
reversed. Betweenness uses :ref:`ordered pairs <directed-measure-rules>`.
Eccentricity and radius follow outgoing paths by default. Choose
``"in"`` to measure distances to the vertex. Radius is the smallest
finite eccentricity, or ``None`` if no vertex qualifies.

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
edges. A missing target gives ``None``. For the centralities below,
``normalized`` is an option of the named algorithm.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 28 72

   * - Score
     - Returned scale and options
   * - Vertex degree, core
     - Degree is already divided by n − 1 and lies in [0, 1] for n ≥ 2.
       A singleton has degree centrality 1. Strength can raise the value
       above one. Core is the integer shell number in [0, n − 1].
   * - Vertex strength
     - ``kind='strength'`` sums incident strengths. With ``normalized=True``,
       divide by (n − 1) times the common ``weight_bound`` for [0, 1].
       Unit strengths use a bound of one. A singleton has no normalized value.
   * - Eigenvector, Katz, PageRank
     - Default eigenvector and Katz scores use unit Euclidean length.
       With the usual positive solution each entry lies in [0, 1].
       Katz with ``normalized=False`` has no universal upper bound.
       Use ``sum_one=True`` for node shares with eigenvector or Katz scores.
       PageRank is a probability distribution with sum one.
   * - Harmonic
     - Sum in [0, n − 1] for unit lengths. With ``normalized=True``,
       divide by n − 1 for n ≥ 2. To compare that mean with an ideal
       mean for this node, pass ``ideal_efficiency`` as a second divisor.
       Distances below one can raise the unscaled sum above n − 1.
   * - Shortest-path betweenness
     - Exact defaults lie in [0, 1]. With ``normalized=False``, the
       endpoint-excluding vertex maximum is (n − 1)(n − 2)/2 and the
       edge upper bound is n(n − 1)/2. Sampling with ``k`` estimates the score.
   * - Edge degree, sum, product, min, max
     - For endpoint degrees a and b, the respective scores are
       a + b − 2, a + b, ab, min(a, b), max(a, b). Their upper bounds are
       2(n − 2), 2(n − 1), (n − 1)², n − 1 and n − 1. With strength,
       subtract twice the shared edge weight in the first formula.
       These scores have no automatic normalization.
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
