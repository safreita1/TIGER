.. _graph-tiger-measures:

Robustness measures API
=======================

``graph_tiger.measures``

Use ``run_measure`` to calculate a score on one graph. Use the same
name in :ref:`evaluate <evaluation-entry>` to compare scenarios or in
:doc:`optimize <api-plans>` to choose a plan. A score that depends on a
process history, such as peak infections, requires a simulation.

The guide covers :doc:`the four measure families <robustness>` and
:doc:`how approximations affect accuracy <approximation>`.
For :ref:`node and edge measures <node-edge-measures>`, omit the target
to get every score in one call, or select a single target with
``run_measure(graph, "degree", node=0)`` or
``run_measure(graph, "edge_betweenness", edge=(0, 1))``.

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

``run_measure`` rounds scores to two decimals by default. Set ``raw=True``
to keep full precision. By default, rounded calls return ``None`` on a
timeout or NetworkX error and raw calls raise the exception. Select
``errors="raise"`` or ``errors="coerce"`` to control this independently
of rounding. The :doc:`package function <api-shortcuts>` ``tiger.measure``
uses full precision and raises errors by default. An undefined
value, an infinite resistance and a measured zero have different meanings.
When summing path lengths or degrees, TIGER widens fixed-width NumPy
edge values without changing the attributes on the input graph.
Weighted degree scores and rankings add whole strengths as integers.
A link with strength one still breaks a tie between two large totals,
even when the input file stores those strengths as floats.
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

Use ``get_measures(include_options=True, directed=True)`` for the
directed score keys. A directed graph on *n* vertices has *n(n − 1)*
possible ordered pairs. With ``normalized=True``, divide edge
betweenness by that count and vertex betweenness by *(n − 1)(n − 2)*.
A vertex cannot be an endpoint of a trip it mediates.

Component size, count and binary connectivity use weak components by
default. Use ``connectivity_kind="strong"`` to require mutual reachability.
Node and edge connectivity count the fewest removals that break
**strong** connectivity. Both are zero when a return route is already
missing. The directed clustering coefficient uses
`Fagiolo’s directed triangle convention <https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.cluster.clustering.html>`_.

The spectral radius is the maximum eigenvalue modulus. Its computation uses the
strong components of the positive-strength graph. The normalized radius
uses the same ceiling as the undirected formula, attained with both
directions present at full strength.

A directed spanning tree connects one root to every other vertex
along a unique directed path. Pass ``root`` to ``number_spanning_trees``.
The default ``direction="out"`` counts trees growing from the root.
Use ``"in"`` for paths ending at the root. TIGER uses the
`directed matrix-tree theorem <https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.tree.mst.number_of_spanning_trees.html>`_.
Each tree contributes the product of its conductances, or one with
unit weights. With ``log=True`` a zero count gives negative infinity.
Directed counts use the full minor and do not accept a partial spectrum.
The other spectral measures require an undirected graph.

Mean distance and diameter require all ordered pairs to be reachable.
With a route in both directions between every pair of nodes, the maximum mean hop count on *n* nodes is *n*/2,
attained by a directed cycle. With bounded lengths, multiply this bound
by the shared length ceiling. See
`Digraphs with large maximum Wiener index <https://www.sciencedirect.com/science/article/pii/S0096300316301990>`_.
Inverse distance gives unreachable pairs zero.

.. _measure-functions-table:

Measure functions
-----------------

Use ``get_measures(target="node")``, ``"edge"`` or ``"graph"`` to browse by
the object being scored. Use ``target="all"`` to see all three groups.
Pass ``graph=G`` to filter by graph type and ``edge_fields`` to check
mapped capacity and directed eigenvector support. Some measures still
need inputs such as a pair of endpoints, a reference graph or demand.

The table lists the original 17 benchmark keys returned by
``get_measures()``. For the complete list including compatibility
names, use ``get_measures(include_options=True)``.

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

.. _measure-options:

Using a measure across experiments
----------------------------------

Use a name alone for default settings. For custom settings, pass
keywords to ``run_measure`` or map the name to its options in an
experiment. A single mapping can specify several scores for ``evaluate``.
An optimization objective or simulation observation takes one score.

A spanning tree connects every node without a cycle. A four-node
ring has four spanning trees, one for each link we can leave out.
For large networks the count can overflow, so ``log=True`` computes
its natural logarithm directly.

.. code-block:: python

   import math
   import networkx as nx
   from graph_tiger.measures import run_measure
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   graph = nx.cycle_graph(4)
   name = "number_spanning_trees"
   options = {name: {"log": True}}
   initial = run_measure(graph, name, log=True, raw=True)
   assert math.isclose(initial, math.log(4))

   plan = optimize(graph, "add_edge", 1, options, "maximize")
   result = evaluate(graph, plan, metrics=name)
   assert math.isclose(result["scores"][name], math.log(8))

Either diagonal doubles the count. Replay inherits the plan's options.
To record this score after each change in an attack, defense or
overload simulation, pass ``robust_measure=options, raw=True``.
The separate ``measure_options`` argument still works. Supplying the
same name both inline and in that argument raises an error. An inline
entry replaces the saved settings for that name when replaying a plan.
To request both the count and its logarithm, give the second score a label.

.. code-block:: python

   import math
   import networkx as nx
   import graph_tiger as tiger

   metrics = {
       "number_spanning_trees": {},
       "log_count": {"measure": "number_spanning_trees", "log": True},
   }
   scores = tiger.evaluate(nx.cycle_graph(4), metrics=metrics).scores
   assert math.isclose(scores["number_spanning_trees"], 4)
   assert math.isclose(scores["log_count"], math.log(4))

Comparisons such as ``resistance_decrease`` need the original graph.
Use ``run_measure(current, "resistance_decrease", reference=original)``.
Plans and simulations use their starting graph as the reference.
Pass shared settings such as ``edge_fields``, ``backend`` and ``seed``
at the top level. A measure reads only the roles it needs.

For node and edge betweenness and their network averages, omit ``k``
or use ``k=math.inf`` to include every source. A smaller integer
samples sources. In ``alternative_betweenness``, ``k`` instead limits
the routes per pair and must be a positive integer.

``measure``, ``evaluate``, ``simulate`` and ``optimize`` check every
measure option you supply. For example, omit ``k`` for ``reachable_pairs``
because it never samples sources. The older ``run_measure`` interface
still accepts its positional defaults for every measure.

.. _trace-fields:

Trace estimates
~~~~~~~~~~~~~~~

For undirected natural connectivity, effective resistance and log
spanning-tree counts, see :ref:`trace-estimators` for method selection.
A direct call with ``diagnostics=True`` returns the following fields.
Spectral scaling and the generalized robustness index report only
``value``, ``approximation``, ``exact`` and the retained rank ``k``.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Field
     - Meaning
   * - ``value``, ``approximation``
     - Score in the requested units and method selected. Use ``tiger.measure`` or ``raw=True`` to preserve precision.
   * - ``exact``
     - True for a full calculation, including when the requested subspace spans the graph.
   * - ``k``, ``probes``
     - Retained spectral modes and total probe budget used.
   * - ``fallback``
     - Present as ``"electrical"`` when weak links require a full electrical calculation.
   * - ``samples``, ``sketch_rank``
     - Independent residual samples and Hutch++ sketch columns.
   * - ``standard_deviation``, ``standard_error``
     - Sample spread and uncertainty of the mean in score units. One sample gives ``None``. A full-rank fallback has zero sampling error.
   * - ``relative_error_bound``, ``error_target``, ``confidence``
     - Bound on ``value`` or the ``exponential_sum`` before taking logs. Truncation and sampling bounds exclude roundoff. An unavailable bound is ``None``.
   * - ``sampling_error_bound``, ``sampling_confidence``
     - Sampling bound and confidence assuming exact matrix actions. If a Lanczos step limit interrupts the calculation, the main bound and confidence are withheld.
   * - ``lanczos_steps``, ``max_steps_used``, ``step_limit_reached``
     - For Lanczos calculations, the step cap, longest iteration and whether any probe reached the cap with a residual.

Invalid options
~~~~~~~~~~~~~~~

A misspelled keyword, a missing required argument or an incorrect
argument type raises ``TypeError``. An invalid value or an incompatible
combination raises ``ValueError``. For example, ``log=True`` applies to
tree counts, and passing it to ``diameter`` raises ``ValueError``.
These errors propagate even when ``raw=False``. A mathematically
undefined score can still return ``None``.

A partial Laplacian spectrum includes the zero eigenvalue. Setting
``k=1`` for effective resistance or a tree count leaves no nonzero terms.
TIGER issues a ``UserWarning`` for this choice on a connected graph with
more than one node. Omit ``k`` for the full spectrum.

.. _measure-normalization:

Normalization rules
-------------------

Normalization changes the question a score answers. For example,
TIGER computes `effective resistance <laplacian.html#effective-resistance>`__
by summing the resistance between each pair of nodes. The sum can fall
when a node is removed even if resistance rises for every remaining pair.

Give every link in a complete five-node network a resistance of one
ohm. The network's effective resistance is 4 ohms across ten equivalent
pairs, or 4 / 10 = 0.4 ohms per pair. Remove any node and the sum falls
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
   * - ``diameter``
     - :math:`(n-1)b`
     - Length bound
   * - ``average_distance``
     - :math:`(n+1)b/3`
     - Length bound
   * - ``spectral_radius``
     - :math:`(n-1)b`
     - Strength bound
   * - ``spectral_gap``
     - :math:`n/(n-1)` times the spectral radius
     - Optional ``strength``
   * - ``natural_connectivity``
     - Complete graph at strength :math:`b`
     - Strength bound
   * - ``algebraic_connectivity``
     - :math:`nb`
     - Conductance bound
   * - ``number_spanning_trees`` with ``log=True``
     - :math:`n`
     - Optional ``weight_unit`` for mapped conductances
   * - ``average_inverse_distance``
     - ``ideal_efficiency``
     - Positive ideal mean for the same pairs
   * - ``average_clustering_coefficient``
     - Shared strength bound in each triangle
     - Mapped strengths and ``weight_bound``

Normalizing the adjacency gap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A change of strength units can change the raw gap without changing the
network. For a unit-independent comparison, use ``spectral_gap`` with
``normalized=True`` on a simple undirected graph. With the two largest
adjacency eigenvalues in algebraic order, TIGER uses the convention
in Section 11.2, Equation (11.5).

.. math::

   \Delta\lambda_{\mathrm{norm}}
   = \frac{n-1}{n}\left(1-\frac{\lambda_2}{\lambda_1}\right).

Dividing the gap by the positive leading eigenvalue gives the relative
gap. Since the `eigenvalues of a loopless adjacency matrix sum to zero
<https://aeb.win.tue.nl/2WF02/easyspectra.pdf>`_, the relative gap
is at most :math:`n/(n-1)`. Dividing by that maximum gives a score in
[0, 1]. The normalized score is undefined for fewer than two nodes or
no positive-strength edge.

.. code-block:: python

   import networkx as nx

   from graph_tiger.evaluation import evaluate
   from graph_tiger.measures import run_measure

   graph = nx.complete_graph(4)
   print(run_measure(graph, 'spectral_gap'))                   # 4.0
   print(run_measure(graph, 'spectral_gap', normalized=True))  # 1.0
   scores = evaluate(graph, metrics={'spectral_gap': {'relative': True}})['scores']
   print(round(scores['spectral_gap'], 4))                     # 1.3333

At fixed order the normalized and relative gaps rank graphs identically.
The raw gap can favor a different edit because the leading eigenvalue
can change. The normalized Laplacian uses a different matrix.

Choosing the reference
~~~~~~~~~~~~~~~~~~~~~~

For hop counts and unit spectral weights use :math:`b=1` implicitly.
For rows that use a bound and a mapped edge role, supply ``weight_bound=b``,
a positive finite ceiling on the intact graph and every scored graph.
TIGER compares weights to the supplied bound before converting values
for numerical calculations. Integer and fractional bounds retain their
precision during validation.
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
retains resistance units. The `spanning tree entry
<api-measures.html#api-measures-num_spanning_trees>`__ covers the
`log tree count per node <https://rdlyons.pages.iu.edu/pdf/est-published.pdf#page=2>`_
available with ``log=True, normalized=True``.

.. _additional-comparisons-in-evaluate-and-optimize:

Additional comparisons
~~~~~~~~~~~~~~~~~~~~~~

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
the maximum is six. For ``weighted_degree``, use
``normalized=True`` and ``weight_bound=2`` to obtain **4/6**.
Degree rankings use the same incident sums as individual and vector
scores. Two incident strengths of 0.1 and 0.2 contribute the same
amount as one strength of 0.3.

Other `centrality scores <measures.html#node-and-edge-importance>`__ use different divisors.
The normalized harmonic score averages reciprocal distances over
other nodes. Supply
``ideal_efficiency`` for the corresponding mean ideal value from that node.
For Katz and eigenvector scores, ``sum_one=True`` divides each entry by
the vector sum. A zero total gives ``None``. Signed Katz inputs can
produce negative shares or shares above one. Uniformly changing strength
units preserves the eigenvector shares. For Katz, account for the change
in units when choosing the attenuation parameter.

When a node fails, TIGER restricts a complete initial vector (``nstart``)
or Katz input map (``beta``) to the remaining nodes. On a directed
network, eigenvector centrality requires strong connectivity through
positive-strength edges. If a disruption breaks that connectivity,
the score is undefined (``None``) until it returns. A search skips
undefined candidates and records the count in ``metadata["skipped"]``.

Service retained after failures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A surviving link can lose most of its capacity. To tell those two
losses apart, consider two links with two and eight seats. If the
eight-seat link closes, **1/2** of the links remain but only **2/10**
of the seats are available.

``operating_fraction`` is the share of original nodes still present.
It is undefined for an empty reference graph.
``operating_edge_fraction`` divides the number of surviving original
links by the original link count. It is undefined if there were no links.
``available_capacity_fraction`` credits at most each link's original
capacity and divides by the positive original total. The optimizer
checks these shares before rounding. For example, losing one unit of
capacity always violates a floor of one, even if the reported fraction
rounds to one.

Use the :ref:`service history example <service-history-example>` to calculate
availability, recovery time and unmet demand over several intervals.
At a target of one, the full requested amount must be served. Boolean
observations are invalid. Rescale the inputs if the absolute unmet amount
or recovery time exceeds the floating-point range.

.. _disconnected-and-very-small-graphs:
.. _components-and-singletons:

Disconnected graphs and singletons
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In disconnected networks, effective resistance is infinite and the log
spanning tree count is negative infinity. Diameter and mean distance
are undefined. With fewer than two nodes, mean resistance is undefined.
The empty graph has undefined
log tree count and distances, and its largest component has size zero.
A singleton has log tree count zero and component fraction one.
Connectivity counts and betweenness with zero divisors return zero.
The raw adjacency gap is zero for fewer than two nodes. The relative
and normalized gaps return ``None`` whenever the spectral radius is zero.
