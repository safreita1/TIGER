.. _graph-tiger-measures:

Robustness measures API
=======================

``graph_tiger.measures``

Use ``run_measure(graph, "diameter")`` to find the longest shortest path.
For a different score, choose a key under :ref:`measure-functions-table`. To compare several scenarios, see :ref:`evaluation-entry`. The :doc:`measure guide <measures>` explains which population, weights and accuracy settings each score uses.

Map :ref:`edge attributes <edge-weight-roles>` according to the quantity
being measured. Shortest paths use ``distance``, the adjacency matrix uses
``strength`` and the Laplacian uses ``conductance``. The :doc:`spectral
tutorial <tutorial-spectra>` shows how the last two change the result.

Reading a score
---------------

The bounds in each entry apply to an exact calculation on a simple,
undirected, unweighted graph with n nodes. They describe the mathematical
value before rounding. Weighted and approximate cases are stated separately.
Use ``normalized=True`` when a measure offers a second scale. Supply
``weight_bound`` for bounded weights or ``ideal_efficiency`` for an ideal
mean inverse distance. For example,
component size becomes a fraction of the observed population. Effective
resistance becomes a mean per pair, which can exceed one. Each entry
gives the divisor and the range on that scale. Unsupported requests
raise ``ValueError``.

On a four-site path, removing the middle link leaves two sites in
the largest component. The count is two and the fraction is one half.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   graph = nx.path_graph(4)
   graph.remove_edge(1, 2)
   size = run_measure(graph, 'largest_connected_component')
   assert size == 2
   fraction = run_measure(graph, 'largest_connected_component', normalized=True)
   assert fraction == size / len(graph) == 0.5

In ``evaluate`` and ``optimize``, set
``measure_options={'largest_connected_component': {'normalized': True}}``.
The denominator follows the graph being scored. Restricting the
observation to its largest component makes that fraction one whenever
any site survives. To track losses against a fixed population, use
:ref:`a reference score <additional-evaluator-keys>`.

Use ``raw=True`` for full precision. It also propagates timeouts and
NetworkX exceptions that would otherwise give ``None``. An undefined
value, an infinite resistance and a measured zero have different meanings.
When summing path lengths or degrees, TIGER widens fixed-width NumPy
edge values without changing the attributes on the input graph.
See :ref:`divisors for each measure <measure-normalization>` for a
comparison on graphs of different sizes.

.. _directed-measure-rules:

Directed graphs
---------------

For a one-way link, count A to B and B to A separately. On the
one-way cycle A → B → C → A, three trips take one hop and the
three return trips take two. Mean distance is 9/6 = **1.5 hops**.
Ignoring direction would give one hop for every trip.

See :doc:`graph-support` for the direction, weight and connectivity
requirements of individual scores, simulations and plan searches.

On the CPU, directed inputs to ``run_measure`` support ``spectral_radius``,
``diameter``, ``average_distance`` and ``average_inverse_distance``.

The spectral radius is the maximum eigenvalue modulus. Its computation uses the
strong components of the positive-strength graph. The normalized radius
uses the same ceiling as the undirected formula, attained with both
directions present at full strength. Other spectral measures require
an undirected graph.

Mean distance and diameter require all ordered pairs to be reachable.
With a route in both directions between every pair of nodes, the maximum mean hop count on *n* nodes is *n*/2,
attained by a directed cycle. With bounded lengths, multiply this bound
by the shared length ceiling. See
`Digraphs with large maximum Wiener index <https://www.sciencedirect.com/science/article/pii/S0096300316301990>`_.
Inverse distance gives unreachable pairs zero.

.. _measure-functions-table:

Measure functions
-----------------

Use the left column for the key passed to ``run_measure``. Follow the
function link to check the inputs, scale and behavior on disconnected
graphs. For example, ``average_distance`` requires a route between every
pair, while ``average_inverse_distance`` gives unreachable pairs zero.

.. raw:: html

   <span id="module-measures"></span>

.. py:module:: graph_tiger.measures

.. tiger-api::

   measures.run_measure
   measures.get_measures
   measures.node_connectivity
   measures.edge_connectivity
   measures.avg_distance
   measures.avg_inverse_distance
   measures.diameter
   measures.avg_vertex_betweenness
   measures.avg_edge_betweenness
   measures.average_clustering_coefficient
   measures.largest_connected_component
   measures.spectral_radius
   measures.spectral_gap
   measures.natural_connectivity
   measures.odd_subgraph_centrality
   measures.spectral_scaling
   measures.generalized_robustness_index
   measures.algebraic_connectivity
   measures.num_spanning_trees
   measures.effective_resistance

.. _measure-normalization:

Normalization rules
-------------------

Normalization changes the question a score answers. For example,
:doc:`effective resistance <laplacian>` adds the resistance of every
pair. A smaller network can have a lower total even when every
remaining pair is worse off.

Give every link in a complete five-node network a resistance of one
ohm. All ten pairs are equivalent, so the total resistance of 4 ohms
gives 4 / 10 = 0.4 ohms per pair. Remove any node and the total falls
to 3 ohms across six pairs, or 3 / 6 = 0.5 ohms per pair.

Use ``normalized=True`` for this mean. By default, ``optimize`` can
leave the budget unused. Here every removal makes the mean worse.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   graph = nx.complete_graph(5)
   name = "effective_resistance"
   print(run_measure(graph, name, normalized=True, raw=True))  # 0.4

   options = {name: {"normalized": True}}
   report = evaluate(graph, metrics=name, scenarios=[{"remove_nodes": [0]}],
                     measure_options=options)
   print(report["scores"][name])  # 0.5
   plan = optimize(graph, "remove_node", 1, name, "minimize", measure_options=options)
   assert plan["spent"] == 0  # Every removal increases the mean.

By default, ``run_measure`` uses the usual scale and rounds most
results to two decimals. With ``normalized=True``, TIGER divides
before rounding. Use ``raw=True`` to keep the full precision.
Both ``evaluate`` and ``optimize`` use full precision and accept
``normalized`` per metric. Replaying a plan inherits those options.

Here :math:`n` counts nodes **at the observation**, after edits, failures
and any restriction to the largest component. For a fraction of the
original network, divide the size of the largest remaining component by the original
node count. Simulation curves that already use this denominator need
no additional scaling.

To compare two networks, find the score in the first column and
check which quantity supplies its denominator. For component size
that is the number of observed sites. For diameter the denominator
also depends on the longest allowed link.

In the table, :math:`b` is a common upper bound on the relevant edge
weight. It is one for unit weights. Use the same bound for all networks
you compare.

.. list-table:: Divisors for simple undirected graphs without loops
   :header-rows: 1
   :widths: 44 23 33

   * - Measure
     - Divide by
     - Edge role
   * - ``node_connectivity``, ``edge_connectivity``
     - :math:`n-1`
     - Topology only
   * - ``largest_connected_component``
     - :math:`n`
     - Topology only
   * - ``average_vertex_betweenness``
     - :math:`(n-1)(n-2)/2`
     - Optional ``distance``
   * - ``average_edge_betweenness``
     - :math:`n(n-1)/2`
     - Optional ``distance``
   * - ``effective_resistance``
     - :math:`n(n-1)/2`
     - Optional ``conductance``
   * - ``log_spanning_trees``
     - :math:`n`
     - Optional ``conductance``
   * - ``diameter``
     - :math:`(n-1)b`
     - Length bound
   * - ``average_distance``
     - :math:`(n+1)b/3`
     - Length bound
   * - ``spectral_radius``
     - :math:`(n-1)b`
     - Strength bound
   * - ``natural_connectivity``
     - Complete graph at strength :math:`b`
     - Strength bound
   * - ``algebraic_connectivity``
     - :math:`nb`
     - Conductance bound
   * - ``average_inverse_distance``
     - ``ideal_efficiency``
     - Positive ideal mean for the same pairs
   * - ``average_clustering_coefficient``
     - Shared strength bound in each triangle
     - Mapped strengths and ``weight_bound``

Choosing the reference
~~~~~~~~~~~~~~~~~~~~~~

For hop counts and unit spectral weights use :math:`b=1` implicitly.
When the corresponding role is mapped, supply ``weight_bound=b``,
a positive finite ceiling on the intact graph and every scored graph.
Search checks proposed links before screening, including candidates
that never reach the shortlist.
A missing or exceeded bound raises ``ValueError``. A bound on strength
does not apply to travel time. Changing a network's maximum weight can
change candidate rankings if the scale is recalculated after each edit.

Suppose a train takes two minutes per link on a four-station line.
For comparison with other lines, allow up to four minutes per link.
The three links take six minutes in total. The reference trip takes
3 × 4 = 12 minutes, so the normalized diameter is 6 / 12 = 0.5.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   graph = nx.path_graph(4)
   nx.set_edge_attributes(graph, 2, "minutes")
   score = run_measure(graph, "diameter", normalized=True, weight_bound=4,
                       edge_fields={"distance": "minutes"}, raw=True)
   assert score == 0.5  # Six minutes out of a possible twelve.

The path maximizes hop diameter and
`mean hop distance <https://dmtcs.episciences.org/articles/7533/download#page=2>`_.
With an edge length ceiling, use at most that length per hop.
For the adjacency spectrum, express dimensional strengths and their
bound in a **common unit** before calling TIGER. The complete graph
at strength :math:`b` maximizes
`natural connectivity <https://arxiv.org/pdf/0802.2564#page=3>`_:
each factor in a closed-walk product is nonnegative and bounded by :math:`b`.
Its eigenvalues give the divisor
:math:`\log((e^{(n-1)b}+(n-1)e^{-b})/n)`. This applies to the
full spectrum. Finite-rank estimates use the same divisor and can fall
outside the exact range.

The ``average_clustering_coefficient`` default uses each graph's own
maximum for weighted triangles. With a supplied ceiling, normalized
clustering uses the `same geometric mean <https://arxiv.org/abs/cond-mat/0408629>`_
with the fixed scale. For ``average_inverse_distance``, supply
``ideal_efficiency`` as the mean of reciprocal positive ideal lengths
for the same pairs. The `ideal comparison <https://arxiv.org/abs/cond-mat/0204089>`_
is bounded by one only if the supplied lengths are lower bounds.
TIGER cannot infer that condition from an aggregate.

`Mean resistance <https://www.nas.ewi.tudelft.nl/people/Piet/papers/EPJb2014_ImprovingRobustnessviaEffectiveGraphResistance.pdf#page=2>`_
retains resistance units. For ``log_spanning_trees`` through ``evaluate``
or ``optimize``, ``normalized=True`` gives the
`log tree count per node <https://rdlyons.pages.iu.edu/pdf/est-published.pdf#page=2>`_.
Here :math:`\tau_w` is the weighted tree count.
Set ``weight_unit`` to a positive conductance unit :math:`w_0` to obtain
:math:`(\log\tau_w-(n-1)\log w_0)/n`. This can be negative.
The default unit is one. The count ``number_spanning_trees`` never takes
a logarithm and does not accept normalization.

Additional comparisons in evaluate and optimize
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**How fragmented is the network?** Two pieces could mean two
isolated stations or two groups of a hundred stations each. The
normalized component count asks how far a network has moved from
one group to all singletons. Let :math:`c` count the components and
:math:`n` the sites. The score is :math:`(c-1)/(n-1)`. Splitting a
four-site line into two pairs gives (2 − 1) / (4 − 1) = **1/3**.

Set ``normalized=True`` in the metric’s ``measure_options``. For
``component_count`` this gives the score above. For ``vertex_integrity``
and ``articulation_points`` the divisor is :math:`n`. For ``bridges``
it is the edge count, and for ``triangle_support`` of a specified
``edge`` it is :math:`n-2`. A zero divisor leaves these shares undefined.

.. _weighted-wedges:

**Do the strongest links form triangles?** A pair of links meeting
at a site is a **wedge**. It is closed if the other two sites are
also linked. A triangle has three closed wedges, one at each corner.
Attach one more site to a corner and it creates two open wedges.
Ordinary ``transitivity`` is the fraction closed, **3/5**.

Give each triangle link strength one and the new link strength two.
``weighted_transitivity`` weights each wedge by the mean strength
of its two links. The three closed wedges still weigh one each.
The two open wedges now weigh 1.5 each, so the score falls to
**3 / (3 + 2 × 1.5) = 0.5**. Only positive-strength links count
in the weighted calculation. Without an eligible wedge the score is zero.

**How strong is one site relative to its potential?** The corner
where we attached the new link has total strength 1 + 1 + 2 = 4.
With three possible neighbors and strength at most two per link,
the maximum is six. For ``vertex_score``, use ``kind="strength"``,
``normalized=True`` and ``weight_bound=2`` to obtain **4/6**.

Other :doc:`centrality scores <centrality>` use different divisors.
The normalized harmonic score averages reciprocal distances over
other nodes. Supply
``ideal_efficiency`` for the corresponding mean ideal value from that node.
For Katz and eigenvector scores, ``sum_one=True`` divides each entry by
the vector sum. A zero total gives ``None``. Signed Katz inputs can
produce negative shares or shares above one. Uniformly changing strength
units preserves the eigenvector shares. For Katz, account for the change
in units when choosing the attenuation parameter.

**Which spectral scale do you need?** Consider the
:doc:`four-site ring <laplacian>` with unit links. Its adjacency
eigenvalues are 2, 0, 0 and −2. Its Laplacian eigenvalues are
0, 2, 2 and 4. Use the same ring to compare the following scores,
with :math:`b=1` as the upper bound on each link weight.

* ``relative_spectral_gap`` divides the adjacency gap by a positive
  spectral radius. Here the ratio is (2 − 0) / 2 = **1**.
  Its range is zero to two.
* ``normalized_laplacian_connectivity`` uses the second eigenvalue of the
  `normalized Laplacian <https://networkx.org/documentation/stable/reference/generated/networkx.linalg.laplacianmatrix.normalized_laplacian_matrix.html>`_.
  The range is zero to two. Every site on the ring has degree two,
  so dividing the Laplacian by two gives eigenvalues 0, 1, 1 and 2.
  The second is **1**. Calling ``algebraic_connectivity`` with
  ``normalized=True`` divides the ordinary value by :math:`nb`,
  giving **2/4 = 0.5**. This fixed divisor preserves the ranking
  across graphs of the same order and bound.
* ``relative_conductance`` returns :math:`(n-1)/(b K_f)` for connected
  graphs with at least two vertices. Here :math:`K_f` is the total effective
  resistance. Specify ``weight_bound`` for mapped
  conductance. The ring has total resistance five, giving
  **3/5 = 0.6**. At fixed order and bound a larger score means
  lower total resistance.

Service retained after failures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A surviving link can lose most of its capacity. To tell those two
losses apart, consider two links with two and eight seats. If the
eight-seat link closes, **1/2** of the links remain but only **2/10**
of the seats are available.

``operating_edge_fraction`` divides the number of surviving original
links by the original link count. It is undefined if there were no links.
``available_capacity_fraction`` credits at most each link's original
capacity and divides by the positive original total. Use
the :ref:`service history example <service-history-example>` to calculate
availability, recovery time and unmet demand over several intervals.
At a target of one, the full requested amount must be served. Boolean
observations are invalid. Rescale the inputs if the absolute unmet amount
or recovery time exceeds the floating-point range.

Disconnected and very small graphs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check the graph left after each removal. Disconnected graphs retain infinite resistance, negative infinite log
tree count and undefined diameter and mean distance. With fewer than
two nodes, mean resistance is undefined. The empty graph has undefined
log tree count and distances, and its largest component has size zero.
A singleton has log tree count zero and component fraction one.
Connectivity counts, betweenness and adjacency scores with zero
divisors return zero.
