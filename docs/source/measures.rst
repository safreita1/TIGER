Robustness measures
===================

.. raw:: html

   <div class="tag">Guide</div><p class="lead">A network can stay connected while trips become much longer. Start with the service you need to preserve. Then choose a score that would change if that service deteriorated.</p>
   <div class="table-scroll"><table><thead><tr><th>Question</th><th>Primary measure</th><th>Caution</th></tr></thead><tbody>
   <tr><td>How much remains mutually reachable?</td><td><code>largest_connected_component</code></td><td>Does not describe distances inside the component.</td></tr>
   <tr><td>Can destinations still be reached efficiently?</td><td><code>average_inverse_distance</code></td><td>Assumes shortest paths represent service.</td></tr>
   <tr><td>How many removals disconnect the graph?</td><td><code>node_connectivity</code> / <code>edge_connectivity</code></td><td>A minimum cut is not typical damage.</td></tr>
   <tr><td>Are there alternative routes?</td><td><code>natural_connectivity</code>, <code>number_spanning_trees</code></td><td>Structural redundancy may not equal operational capacity.</td></tr>
   <tr><td>How much traffic passes through a typical node or edge?</td><td><code>average_vertex_betweenness</code> or <code>average_edge_betweenness</code></td><td>An average can conceal extreme components.</td></tr></tbody></table></div>
   <p>For example, closing the middle link of a four-node path leaves two separate pairs. The largest component now has two nodes. Average inverse distance also accounts for the four pairs that can no longer communicate.</p>

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   graph = nx.path_graph(4)
   for stage in ("intact", "after closure"):
       print(stage, run_measure(graph, "largest_connected_component"),
             run_measure(graph, "average_inverse_distance", raw=True))
       if stage == "intact":
           graph.remove_edge(1, 2)

The largest group shrinks from four nodes to two. To check the second
score, count the six unordered pairs. Before the closure, three pairs
are one hop apart, two are two hops apart and one is three hops apart.
Average the reciprocals of those distances.

.. math::

   \frac{3 + 2/2 + 1/3}{6} \approx 0.72

After the closure, only two one-hop pairs remain. Each unreachable
pair contributes zero, so the average is now 2/6, or about 0.33.
``raw=True`` keeps the unrounded value for comparison.

By default, distance counts hops. For travel times, pass
``edge_fields={'distance': 'minutes'}`` to ``run_measure``. The same graph
can use ``strength`` for adjacency spectra and ``conductance`` for Laplacian
spectra. See :ref:`weights, outages and replay <weighted-plans>` for a
worked comparison.

.. _measure-normalization:

Comparing networks of different sizes
-------------------------------------

Removing one node from a complete five-node network lowers total
effective resistance from 4 to 3. The remaining six pairs each have
resistance 0.5, up from 0.4 for the original ten pairs. To measure
the cost to a typical pair, use ``normalized=True``.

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

The default ``normalized=False`` preserves the usual score. TIGER divides
the full-precision result before rounding to two decimals for display. Use ``raw=True`` to
keep all digits. Both ``evaluate`` and ``optimize`` use full precision and
accept the flag per metric. Replaying a plan inherits its measure options.

Here :math:`n` counts nodes **at the observation**, after edits, failures
and any restriction to the largest component. For a fraction of the
original network, divide the surviving component count by the original
order once. Simulation curves that already use this denominator need
no additional scaling.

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
each term in a closed-walk product is nonnegative and bounded by :math:`b`.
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
Set ``weight_unit`` to a positive conductance unit :math:`w_0` to obtain
:math:`(\log\tau_w-(n-1)\log w_0)/n`. This can be negative.
The default unit is one. The count ``number_spanning_trees`` never takes
a logarithm and does not accept normalization.

Additional comparisons in evaluate and optimize
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``measure_options`` per metric. The ``normalized`` option scales
``component_count`` to :math:`(c-1)/(n-1)`, ``vertex_integrity`` by
:math:`n`, ``bridges`` by the edge count, ``articulation_points`` by
:math:`n` and ``triangle_support`` for a specified ``edge`` by :math:`n-2`.
An empty denominator gives an undefined value for these comparisons.
Use ``weighted_transitivity`` for the closed share of wedge weight
with the arithmetic mean of the two positive incident strengths.
With no positive wedge, both weighted and ordinary transitivity return zero.

For ``vertex_score``, use ``kind="strength"`` with ``normalized=True``
and ``weight_bound`` for the share of maximum strength. The normalized
harmonic score averages reciprocal distances over other nodes. Supply
``ideal_efficiency`` for the corresponding mean ideal value from that node.
For Katz and eigenvector scores, ``sum_one=True`` divides each entry by
the vector sum. A zero total gives ``None``. Signed Katz inputs can
produce negative shares or shares above one. Uniformly changing strength
units preserves the eigenvector shares. For Katz, account for the change
in units when choosing the attenuation parameter.

Three distinct objectives require their own names.

* ``relative_spectral_gap`` divides the adjacency gap by a positive
  spectral radius. Its range is zero to two.
* ``normalized_laplacian_connectivity`` uses the second eigenvalue of the
  `normalized Laplacian <https://networkx.org/documentation/stable/reference/generated/networkx.linalg.laplacianmatrix.normalized_laplacian_matrix.html>`_.
  The range is zero to two. In contrast, ``algebraic_connectivity``
  with ``normalized=True`` divides the ordinary value by :math:`nb`.
  Only the latter always preserves rankings at fixed order and bound.
* ``relative_conductance`` returns :math:`(n-1)/(b K_f)` for connected
  graphs with at least two vertices. Specify ``weight_bound`` for mapped
  conductance. A larger value means lower total resistance at fixed order.

``operating_edge_fraction`` counts surviving original links.
``available_capacity_fraction`` credits at most each link's original
capacity and divides by the positive original total. Use
``graph_tiger.service.service_over_time`` with interval amounts and
a fraction target to compute duration-weighted availability, first
observed recovery, recovery relative to a deadline and the unmet share.
At a target of one, the full requested amount must be served. Boolean
observations are invalid. Rescale the inputs if the absolute unmet amount
or recovery time exceeds the floating-point range.

Disconnected graphs retain infinite resistance, negative infinite log
tree count and undefined diameter and mean distance. With fewer than
two nodes, mean resistance is undefined. The empty graph has undefined
log tree count and distances, and its largest component has size zero.
A singleton has log tree count zero and component fraction one.
Connectivity counts, betweenness and adjacency scores with zero
divisors return zero.

Disconnected graphs and singletons
-----------------------------------

A singleton is a site with no links. A stop without service still matters to passengers.
An edge list alone cannot record that stop. Add it explicitly with
``add_node``, or add all sites from the station register with ``add_nodes_from``.
Then decide which sites belong in the question.

Use ``evaluate`` to compare several measures and inspect their status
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

.. _measures-measure-reference:

.. raw:: html

   <span id="measure-reference"></span>

Measure conventions at a glance
-------------------------------

.. raw:: html

   <p>Use the keys below with <code>run_measure</code>. A component is a group of mutually reachable nodes. A spectral measure uses eigenvalues or eigenvectors of a graph matrix. An exact score uses the full calculation, subject to numerical precision. Where sampling or truncation is supported, <code>k</code> limits the work. <a href="references.html#ref-ellens2013graph">Reference</a></p><div class="table-scroll"><table><thead>
   <tr><th>Measure key</th><th>Default score</th><th>Disconnected graphs</th><th>Weights / approximation</th></tr></thead><tbody>
   <tr><td><code>largest_connected_component</code></td><td>Node count</td><td>Largest remaining component</td><td>Topology only</td></tr>
   <tr><td><code>node_connectivity / edge_connectivity</code></td><td>Minimum removal count</td><td>0 when already disconnected</td><td>Topology only</td></tr>
   <tr><td><code>diameter</code></td><td>Maximum shortest-path distance</td><td>Undefined</td><td>Optional <code>distance</code></td></tr>
   <tr><td><code>average_distance</code></td><td>Mean shortest-path distance</td><td>Undefined</td><td>Optional <code>distance</code></td></tr>
   <tr><td><code>average_inverse_distance</code></td><td>Mean reciprocal distance (global efficiency)</td><td>Unreachable pairs contribute 0</td><td>Optional <code>distance</code></td></tr>
   <tr><td><code>average_vertex_betweenness</code></td><td>Mean unnormalized brokerage over nodes</td><td>Unreachable pairs contribute 0</td><td>Optional <code>distance</code>, k sampled sources</td></tr>
   <tr><td><code>average_edge_betweenness</code></td><td>Mean unnormalized brokerage over edges</td><td>Unreachable pairs contribute 0, including on edgeless graphs</td><td>Optional <code>distance</code>, k sampled sources</td></tr>
   <tr><td><code>average_clustering_coefficient</code></td><td>Mean local clustering, in [0,1]</td><td>Isolated nodes contribute 0</td><td>Optional <code>strength</code></td></tr>
   <tr><td><code>spectral_radius</code></td><td>Largest adjacency eigenvalue</td><td>Defined, but not a connectivity indicator alone</td><td>Optional <code>strength</code></td></tr>
   <tr><td><code>spectral_gap</code></td><td>Largest minus second-largest adjacency eigenvalue</td><td>Can remain positive despite disconnection</td><td>Optional <code>strength</code></td></tr>
   <tr><td><code>natural_connectivity</code></td><td>Log mean exponential adjacency eigenvalue</td><td>Defined</td><td>Optional <code>strength</code>, k retained eigenvalues</td></tr>
   <tr><td><code>spectral_scaling</code></td><td>Log-scale residual</td><td>Requires a connected graph with an odd cycle</td><td>Optional <code>strength</code>, k retained eigenpairs</td></tr>
   <tr><td><code>generalized_robustness_index</code></td><td>Truncated spectral-scaling residual</td><td>Same limitations as spectral scaling</td><td>Optional <code>strength</code>, k=30 by default for direct calls</td></tr>
   <tr><td><code>algebraic_connectivity</code></td><td>Second-smallest Laplacian eigenvalue</td><td>0 for disconnected nonnegative-weight graphs</td><td>Optional <code>conductance</code></td></tr>
   <tr><td><code>number_spanning_trees</code></td><td>Tree count, or weighted tree-product sum</td><td>0 when disconnected</td><td>Optional <code>conductance</code>. Use the full spectrum</td></tr>
   <tr><td><code>effective_resistance</code></td><td>Sum over unordered-pair resistances</td><td>Infinite for multiple components, zero for a singleton</td><td>Optional <code>conductance</code>. A partial spectrum underestimates the sum</td></tr></tbody></table></div><p>The dispatcher supplies its default <code>k=∞</code> even to functions with a different direct-call default. Specify <code>k</code> explicitly when that distinction matters.</p>

.. _measures-definitions:

.. raw:: html

   <span id="definitions"></span>

Three worked measure definitions
--------------------------------

The next three examples look at different effects of adding a link.
It can reroute traffic, change patterns of closed walks or create an
alternative path. Each measure captures a different part of that change.

.. _measures-section-1:

.. raw:: html

   <span id="section-1"></span>

Average vertex betweenness
~~~~~~~~~~~~~~~~~~~~~~~~~~

Imagine sending one unit of traffic between each reachable pair, divided
equally across shortest routes. A node's betweenness counts how much
passes through it, excluding journeys that start or end there.

For an undirected graph with :math:`n` nodes, let :math:`\sigma_{st}` count
the shortest routes between :math:`s` and :math:`t` and let
:math:`\sigma_{st}(u)` count those passing through :math:`u`. Count each
reachable pair once. Unreachable pairs contribute zero.

.. math::

   b(u) = \sum_{s < t,\,s,t \ne u} \frac{\sigma_{st}(u)}{\sigma_{st}},
   \qquad \bar b = \frac{1}{n}\sum_{u \in V} b(u)

By default TIGER averages unnormalized betweenness over nodes. A lower average
can mean shorter routes or lost reachability. The average alone cannot
show whether a few nodes carry most of the traffic.

On this 300-node preferential attachment graph, compare the full score
with an estimate based on 30 sampled starting nodes.

.. code-block:: python

   from graph_tiger.graphs import graph_loader
   from graph_tiger.measures import run_measure

   G = graph_loader("BA", n=300, m=3, seed=17)
   metric = "average_vertex_betweenness"
   exact = run_measure(G, metric, raw=True)
   approximate = run_measure(G, metric, k=30, seed=17, raw=True)
   print(exact, approximate, abs(exact - approximate))

.. _measures-section-2:

.. raw:: html

   <span id="section-2"></span>

Spectral scaling
~~~~~~~~~~~~~~~~

A closed walk follows edges back to its starting node and may revisit
nodes. Spectral scaling asks whether the nodes that participate most
in odd-length closed walks are also the ones the leading adjacency
eigenvector ranks highly.

Think of the adjacency matrix as a table of connections. Multiplying
it by a vector replaces each node's score with a sum over its neighbors.
An eigenvector is a pattern of scores that this operation simply scales.
The scale factor is its eigenvalue.

For each eigenvalue :math:`\lambda_j` of the adjacency matrix, let
:math:`u_j(i)` be the corresponding eigenvector's value at node :math:`i`.
The leading pair has index 1. Odd subgraph centrality weights shorter
odd walks more heavily. The constant :math:`C` sets the predicted scale.

.. math::

   \mathrm{SC}_{\mathrm{odd}}(i) =
   \sum_{j=1}^n u_j(i)^2 \sinh(\lambda_j)

.. math::

   C = \bigl[\sinh(\lambda_1)\bigr]^{-1/2}

The residual :math:`e_i` compares the observed and predicted values on a
logarithmic scale. Spectral scaling :math:`\xi` summarizes those differences
as a root mean square.

.. math::

   e_i = \log_{10}\left(\frac{|u_1(i)|}{C\sqrt{\mathrm{SC}_{\mathrm{odd}}(i)}}\right),
   \qquad \xi = \sqrt{\frac{1}{n}\sum_{i=1}^n e_i^2}

A small residual indicates a close fit to this relationship. Both spectral
scaling and the generalized robustness index require a connected graph
with an odd cycle. Bipartite graphs have no odd closed walks. TIGER returns
``None`` outside this domain or if truncation leaves a logarithm undefined.
Keep such results separate from zero scores.

.. _measures-section-3:

.. raw:: html

   <span id="section-3"></span>

Effective graph resistance
~~~~~~~~~~~~~~~~~~~~~~~~~~

Two parallel routes can carry more current than one. Model each edge as
a unit resistor, or map a positive conductance field. Higher conductance
means easier flow. If your data contain resistance, take the reciprocal
of each positive resistance before mapping it to ``conductance``.
Adding a connection reduces total resistance on a connected graph.

The graph Laplacian is the degree matrix minus the adjacency matrix.
On a connected graph its smallest eigenvalue is zero. Let :math:`\mu_j`
denote its eigenvalues in ascending order. Sum the effective resistances
of all unordered pairs using the remaining eigenvalues.

.. math::

   R = \sum_{i < j} R_{ij} = n \sum_{j=2}^{n} \frac{1}{\mu_j}

Disconnected graphs have infinite total resistance. Because the sum
counts pairs, compare graphs of the same size or state how you normalize
for size.

.. _measures-approximation:

.. raw:: html

   <span id="approximation"></span>

Approximation and runtime
-------------------------

.. raw:: html

   <p>Sampling starting nodes saves path searches. Retaining fewer eigenvalues saves spectral work. Both can change a result, so compare with a full calculation on a smaller graph first. Use the original measure name with <code>k</code>. Names ending in <code>_approx</code> are invalid.</p><div class="table-scroll measure-approximation-table" role="region" aria-label="How k controls each measure approximation" tabindex="0"><table><thead><tr><th scope="col">Measure</th><th scope="col">Role of <code>k</code></th><th scope="col">How to interpret the result</th></tr></thead><tbody><tr><th scope="row">Node and edge betweenness</th><td>Number of sampled source nodes</td><td>Each run estimates betweenness from a sample, so results can vary between samples.</td></tr><tr><th scope="row">Natural connectivity</th><td>Number of retained adjacency eigenvalues</td><td>The truncated exponential sum omits contributions from the remaining eigenvalues.</td></tr><tr><th scope="row">Effective resistance</th><td>Retained Laplacian eigenvalues, including the zero mode</td><td>Omitting positive reciprocal terms underestimates the full sum.</td></tr><tr><th scope="row">Spanning-tree count</th><td>Retained Laplacian eigenvalues, including the zero mode</td><td>A partial spectral product is not the matrix-tree identity and is not generally a reliable estimate.</td></tr></tbody></table></div><p>For vertex betweenness, sample at least two source nodes. For edge betweenness, one is sufficient. A count at least as large as the graph uses all nodes. Set a seed for comparisons. In betweenness attacks the same sampling parameter is called <code>approx</code>.</p><p>For spanning trees and resistance, retain at least two modes on a connected graph with multiple nodes. TIGER 0.9.0 honors a requested rank even when a small graph uses a dense eigensolver.</p><p>The example below evaluates five representative measures and compares each approximation with its exact calculation.</p><div class="study-introduction" data-study="approximation-figure"><p>We generate five clustered scale-free graphs with 300 nodes, m=3, triangle probability 0.3, and seeds 0–4. On each graph, a full calculation provides a separate reference for each measure. The comparison varies k over 10, 30, 60, 100, 200, and 300 without changing that graph.</p><p>The code times each estimate and computes its absolute difference from the full value on the same graph before averaging across graphs. For betweenness, k controls sampled sources; for spectral measures, it controls retained eigenvalues. Each figure pair shows error first and runtime second (side by side on wide screens). Their vertical scales differ between measures, so compare k values within a measure.</p></div><details class="study-code" data-for-figure="approximation-figure"><summary>Run the error and timing comparison — code</summary><pre><code>from time import perf_counter
   import numpy as np
   import networkx as nx
   import matplotlib.pyplot as plt
   from graph_tiger.measures import run_measure

   names = ["average_vertex_betweenness", "average_edge_betweenness",
            "natural_connectivity", "number_spanning_trees",
            "effective_resistance"]
   ks = [10, 30, 60, 100, 200, 300]
   errors = {name: [] for name in names}
   times = {name: [] for name in names}
   for seed in range(5):
       G = nx.powerlaw_cluster_graph(300, 3, 0.3, seed=seed)
       for name in names:
           exact = run_measure(G, name)
           trial_errors, trial_times = [], []
           for k in ks:
               start = perf_counter()
               estimate = run_measure(G, name, k=k, seed=seed)
               trial_times.append(perf_counter() - start)
               trial_errors.append(abs(estimate - exact))
           errors[name].append(trial_errors)
           times[name].append(trial_times)
   fig, axes = plt.subplots(2, len(names), figsize=(18, 7))
   for col, name in enumerate(names):
       axes[0, col].plot(ks, np.mean(errors[name], axis=0))
       axes[1, col].plot(ks, np.mean(times[name], axis=0))
       axes[0, col].set_title(name.replace("_", " "), fontsize=9)
       axes[0, col].set_ylabel("Mean absolute error")
       axes[1, col].set_ylabel("Seconds")
       axes[1, col].set_xlabel("k")
   fig.tight_layout()
   fig.savefig("approximation-study.png", dpi=180)</code></pre></details><figure id="approximation-figure" class="approximation-figure"><h3 id="section-4">Approximation error and computation time</h3><div class="approximation-pair"><img src="approximation-results/average_vertex_betweenness-absolute_error.svg" alt="Node betweenness: mean absolute error versus k"><img src="approximation-results/average_vertex_betweenness-seconds.svg" alt="Node betweenness: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/average_edge_betweenness-absolute_error.svg" alt="Edge betweenness: mean absolute error versus k"><img src="approximation-results/average_edge_betweenness-seconds.svg" alt="Edge betweenness: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/natural_connectivity-absolute_error.svg" alt="Natural connectivity: mean absolute error versus k"><img src="approximation-results/natural_connectivity-seconds.svg" alt="Natural connectivity: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/number_spanning_trees-absolute_error.svg" alt="Spanning trees: mean absolute error versus k"><img src="approximation-results/number_spanning_trees-seconds.svg" alt="Spanning trees: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/effective_resistance-absolute_error.svg" alt="Effective resistance: mean absolute error versus k"><img src="approximation-results/effective_resistance-seconds.svg" alt="Effective resistance: mean runtime in seconds versus k"></div><figcaption>Measured with TIGER 0.8.0 on five clustered scale-free graphs (300 nodes, m = 3, triangle probability 0.3; seeds 0–4). Each point averages five measurements. Errors compare each graph with its full calculation before averaging. Runtime is machine-dependent; k = 300 requests a full calculation.</figcaption><p><a href="approximation-results/approximation-comparison.pdf">Download figure (PDF)</a> · <a href="approximation-results/measurements.csv">Measurements (CSV)</a> · <a href="approximation-results/experiment.json">Experiment settings</a></p></figure><p class="study-interpretation">Seek a useful accuracy–runtime tradeoff rather than the smallest k in isolation. The spanning-tree partial product is not a valid general substitute for the full matrix-tree calculation, and a zero error at returned precision can result from rounding. Runtime describes this measured environment, not a platform-independent speed guarantee.</p><p><strong>Reading the results.</strong> Betweenness error generally falls as more source nodes are sampled, while runtime rises. Spectral runtime is not monotonic: at this graph size the full dense calculation can outperform partial eigensolvers. Spanning-tree error stays extremely large until the full spectrum is used. Natural-connectivity error reaches zero at TIGER’s returned precision; this does not establish equality before rounding.</p><p>Compute absolute error separately on each graph, then average the errors. Taking an absolute difference after averaging estimates can hide cancellation. TIGER rounds several returned measures, so inspect rounding before interpreting very small errors.</p>

To see whether an estimate changes the preferred action, compare
:ref:`full and approximate scores <plan-estimate>` or :ref:`check the
shortlist <plan-07>`. For runtime decisions, check the
:ref:`device table <device-tables>` before choosing a backend.
