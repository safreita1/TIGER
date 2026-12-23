.. _approximating-a-measure:

Approximating robustness measures
=================================

Calculating a robustness measure can require a shortest-path search
from every node or the full spectrum of a large matrix. To estimate
a score, we can compute part of the sum or average that defines it.
To compare network changes, we can often estimate the change in score
directly and reserve the full calculation for the most promising edits.

.. _approximation-techniques:

Approximation methods by measure
--------------------------------

The “Optimizing Measures” chapter of *Network Vulnerability and
Robustness* describes four techniques.

* :ref:`Sampling <plan-estimate>` estimates an average or sum from a
  subset of nodes, pairs, requests or times.
* :ref:`Spectral truncation <partial-spectrum>` keeps the eigenvalues
  that contribute most to a measure. An eigenvalue and its eigenvector
  form a **mode**.
* :ref:`Random probes <random-probes>` estimate a sum by averaging the
  network's response to random inputs.
* :ref:`First-order approximations <first-order-approximations>` use
  the current eigenvectors to predict how an edit changes a measure.

A **score** describes the current network. A **gain** measures the
improvement from adding a link. A **screen** ranks edits and selects
a few to evaluate in full. *Book only* means TIGER has no built-in estimator
for that technique. A dash marks combinations outside this comparison.

.. list-table::
   :name: approximation-methods
   :class: support-table approximation-grid
   :header-rows: 1
   :widths: 28 15 19 18 20

   * - Measure
     - Sampling
     - Spectral truncation
     - Random probes
     - First-order estimate
   * - `Node betweenness <measures.html#average-vertex-betweenness>`_
     - ``k`` sources
     -
     -
     -
   * - `Edge betweenness <measures.html#average-edge-betweenness>`_
     - ``k`` sources
     -
     -
     -
   * - `Alternative-path betweenness <measures.html#alternative-betweenness>`_
     - ``q`` pairs
     -
     -
     -
   * - `Average distance <measures.html#average-distance>`_
     - *Book only*
     -
     -
     -
   * - `Global efficiency <measures.html#average-inverse-distance>`_
     - *Book only*
     -
     -
     -
   * - `Spectral radius <adjacency.html#spectral-radius>`_
     -
     -
     -
     - Screen
   * - `Spectral gap <adjacency.html#spectral-gap>`_
     -
     -
     -
     - Screen
   * - `Natural connectivity <adjacency.html#natural-connectivity>`_
     - *Book only*
     - ``k`` largest
     - Score
     - Screen, MIOBI
   * - `Spectral scaling <adjacency.html#spectral-scaling>`_
     -
     - ``k`` by magnitude
     -
     -
   * - `Generalized robustness index <adjacency.html#generalized-robustness-index>`_
     -
     - ``k`` by magnitude
     -
     -
   * - `Algebraic connectivity <laplacian.html#algebraic-connectivity>`_
     -
     -
     -
     - Screen, swaps
   * - `Effective resistance <laplacian.html#effective-resistance>`_
     - *Book only*
     - ``k`` smallest
     - Score, gains
     - Replacements
   * - `Resistance between two nodes <api-measures.html#api-measures-effective_resistance>`_
     -
     - *Book only*
     - Pair helper only
     -
   * - `Number of spanning trees <laplacian.html#number-spanning-trees>`_
     -
     - Partial product
     - Log count and log gain
     - *Book only*
   * - Reachability within a distance limit
     - *Book only*
     -
     -
     -
   * - `Fraction of demand served <service.html#delivery>`_
     - *Book only*
     -
     -
     -
   * - `Service availability <service.html#service-over-time>`_
     - *Book only*
     -
     -
     -

For ordinary betweenness, ``k`` counts source nodes. For alternative
paths, ``k`` limits routes per pair and ``q`` counts sampled pairs.
For spectral truncation, ``k`` counts modes.

Pass these options directly to ``run_measure``. In ``evaluate``,
``optimize`` and simulation observations, put them under the measure's
name in :ref:`measure_options <measure-options>`. See
:ref:`trace-estimators` for the four methods available for graph scores.
Screening candidate edits uses separate search settings.

.. _plan-estimate:

Sampling
--------

The cost of a path calculation depends on how many trips we trace.
For ordinary betweenness, a shortest-path search from one source
covers all its destinations. Sampling sources saves entire searches.
For alternative-path betweenness, each pair needs a separate route
search, so TIGER samples pairs instead.

.. _comparing-an-approximation-with-a-full-calculation:

Approximate and exact betweenness
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Average node betweenness <measures.html#average-vertex-betweenness>`_
counts how many trips pass through a typical site. On an undirected graph, assume one trip
per unordered pair, split equally across routes that tie for shortest.
On a directed graph, sample sources and follow outgoing arcs. Count
the return trip separately when it exists.

For an average, use ``average_vertex_betweenness`` or
``average_edge_betweenness``. For one node or edge, use
``betweenness`` with ``node`` or ``edge_betweenness`` with ``edge``.
Sample at least two sources
for nodes and one for edges. Omit ``k`` or set it to the number of
nodes to use every source.

To check the average by hand, use a wheel with a hub and a ring of seven
outer sites.

Of the 28 pairs, 14 connect directly by the seven spokes and seven
outer links. Each of the other 14 pairs needs two hops, so each trip
gives one unit of credit in total to intermediate sites. The exact
average is **14/8 = 1.75**.

Sampling three starting sites (``k=3``) reduces the number of paths to
trace. Every trip starting from the hub is direct, so including it in the
sample can change the estimate. Keep the wheel fixed and vary the sample
with ``seed``. The **absolute error** is the size of the difference
between the estimate and 1.75. Use ``raw=True`` to avoid rounding before
subtraction.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   wheel = nx.wheel_graph(8)
   metric = 'average_vertex_betweenness'
   exact = run_measure(wheel, metric, raw=True)
   for seed in [17, 18, 19]:
       estimate = run_measure(wheel, metric, k=3, seed=seed, raw=True)
       print(seed, estimate, abs(estimate - exact))
   assert abs(exact - 1.75) < 1e-10

For example, an estimate of 1.823 misses the exact average by
about **0.073**. The last column reports this error for each sample.
On a larger network, repeat the comparison at several sample sizes
before deciding how many starting sites to use.

.. _mixed-measure-options:

.. _does-sampling-one-measure-affect-the-others:

Combining estimates with exact scores
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A sample can change the estimated number of trips through a site even
when the network stays connected. To check both quantities on the same
wheel, ask ``evaluate`` for betweenness and the number of reachable
pairs. In ``measure_options``, set ``k`` only for betweenness.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   wheel = nx.wheel_graph(8)
   metric = "average_vertex_betweenness"
   for options in [{}, {metric: {"k": 3}}]:
       report = evaluate(wheel, metrics=[metric, "reachable_pairs"],
                         measure_options=options, seed=17)
       print(report["scores"])
       assert report["scores"]["reachable_pairs"] == 28

The full calculation gives **1.75** and the three-source estimate gives
**1.68**. Both calls count all **28** reachable pairs.

The first example gives **1.82** because ``run_measure`` samples
directly with seed 17. Here ``evaluate`` uses 17 to generate a seed
for each trial. To repeat the sample in ``run_measure``, pass ``k=3``
and ``seed=report["cases"][0]["seed"]``.

Sampling in attacks, defenses and cascades
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A change in a betweenness ranking can change which nodes or edges
a policy selects. The sampling parameter depends on the operation.

* In :doc:`betweenness attacks <attacks>` (``ib_node``, ``rb_node``,
  ``ib_edge`` and ``rb_edge``), ``run_attack_method`` uses ``approx``
  for sources and ``k`` for targets. Simulations use ``attack_approx``
  for the attack's source count.
* The defense functions ``get_node_ib`` and ``get_node_rb`` in
  :doc:`graph_tiger.defenses <api-defenses>` also take ``approx`` for
  sources. Pass it to the functions directly.
* In :doc:`Motter–Lai and Crucitti cascades <cascades>`, ``c`` sets
  the number of sources for betweenness load. Sampling can change
  which nodes overload. Use all sources when supplying explicit trips.

.. _sampled-alternative-betweenness:

Sampling pairs for alternative-path betweenness
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Alternative-path betweenness** gives credit to routes that could carry
traffic if a shortest route were lost. For each pair, it splits one unit
of credit equally among up to ``k`` shortest routes without repeated
sites.

In a triangle with links 0–1, 1–2 and 0–2, ordinary betweenness gives site
1 no credit for the direct trip from 0 to 2. With ``k=2`` the direct route
and the detour 0–1–2 get half each. Site 1 earns **1/2** for the only pair
that can pass through it. Each link earns the share of every route that
uses it.

.. code-block:: python

   import networkx as nx
   from graph_tiger.structure import alternative_betweenness

   triangle = nx.cycle_graph(3)
   assert alternative_betweenness(triangle, node=1, k=1) == 0
   assert alternative_betweenness(triangle, node=1, k=2) == .5

On a 40-site graph there are 40 × 39 / 2 = 780 pairs. Suppose we
want to consider up to three routes per pair but have time to
examine only 10% of the pairs. Set ``k=3`` and ``q=78``. TIGER scales
the sampled credit by 780/78 = 10. For a normalized vertex score it
then divides by the 39 × 38 / 2 = 741 pairs that exclude that vertex.

To test whether the sample identifies the ten busiest sites, score
every site on the same graph twice. Omitting ``q`` uses all pairs and
keeps the three-route limit.

.. code-block:: python

   import networkx as nx
   from graph_tiger.structure import alternative_betweenness

   graph = nx.powerlaw_cluster_graph(40, 2, 0.18, seed=2021)
   sample = alternative_betweenness(graph, k=3, q=78, seed=7)
   full = alternative_betweenness(graph, k=3)

   def top_ten(scores):
       return set(sorted(scores, key=scores.get, reverse=True)[:10])

   print(sample[0], full[0])
   print(len(top_ten(sample) & top_ten(full)))
   assert round(sample[0], 3) == .531 and round(full[0], 3) == .514
   assert top_ten(sample) == top_ten(full)

Site 0 scores about **0.531** in the sample and **0.514** on all
pairs. The same ten sites appear in both lists. Across 30 samples
(seeds 2021 through 2050), the median overlap was nine.

When routes tie for the last place among the three, TIGER visits
neighbors in node order. Keep the graph and its node order fixed and
vary the seed to isolate the effect of sampling. See
:ref:`alternative-score-api` for scoring one site or link.

Other sampling methods in the book
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the remaining sampling methods, the unit to draw depends on the
quantity being estimated.

* **Node pairs.** Average their distances for mean distance or their
  reciprocal distances for global efficiency. For reachability within
  a distance limit, count the fraction within the limit. For effective
  resistance, multiply the average pair resistance by the number of pairs.
* **Nodes.** For natural connectivity, average the sampled nodes'
  subgraph centralities (diagonal entries of the matrix exponential of
  the adjacency matrix), then take the logarithm.
* **Requests.** Allocate capacity with all competing demand present.
  Sample requests in proportion to their size and average the fraction
  of each sampled request served. Removing requests before allocation
  would change which trips compete for capacity.
* **Times.** Sample times uniformly and count the fraction at which
  service meets its target.

.. _partial-spectrum:

Spectral truncation
-------------------

A partial spectrum keeps only ``k`` eigenvalues. Which ones matter
depends on how the measure uses them.

* **Natural connectivity** sums exponentials, so the largest adjacency
  eigenvalues carry the most weight. TIGER keeps the original node count
  as the divisor. The truncated score is a lower bound. Use
  `natural_bounds <api-plans.html#graph_tiger.indices.natural_bounds>`_
  for both ends of the interval.
* **Spectral scaling** and the **generalized robustness index** use
  adjacency eigenpairs with the largest absolute eigenvalues. Positive
  and negative terms can cancel. The estimate may move in either
  direction or return ``None`` if a logarithm is undefined. When the cutoff
  splits a tie in magnitude, TIGER drops the tied group. This keeps the
  result independent of the solver's choice of eigenvectors. Use
  ``diagnostics=True`` to see how many modes contributed.
* **Effective resistance** across all pairs (the Kirchhoff index)
  weights small positive Laplacian eigenvalues most heavily. The first
  ``k`` include zero, so use at least two on a connected graph with
  multiple nodes. For a single pair, ``run_measure`` requires both
  ``source`` and ``target`` and rejects a finite ``k``.
* **Spanning trees.** On a connected graph, divide the product of all
  nonzero Laplacian eigenvalues by the number of nodes to get the tree
  count. TIGER's partial product keeps the first ``k`` modes, including zero,
  and omits zero from the product. It can miss the count by orders of
  magnitude. For a large count use ``log=True`` without ``k`` to compute
  its logarithm directly. The book also estimates a change from a
  known count using truncation or a first-order calculation. TIGER
  has no built-in version of those two edit estimates.

Named measures use the full spectrum by default in ``tiger.measure``,
``run_measure``, evaluation and optimization. The historical direct function
``generalized_robustness_index(graph)`` retains its default of ``k=30``.
Pass the same ``k`` to compare these interfaces. A dense solver may
compute every mode even when the score uses only a few.

To calculate effective resistance, multiply the sum of the reciprocals
of the positive Laplacian eigenvalues by the number of nodes. On a
four-node ring with unit conductance on each link, the eigenvalues are
0, 2, 2 and 4. With ``k=3`` we keep 0, 2 and 2. The estimate is :math:`4(1/2+1/2)=4` ohms. Omitting
:math:`4 \times 1/4` costs one ohm out of five, a **20% underestimate**.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   ring = nx.cycle_graph(4)
   exact = run_measure(ring, 'effective_resistance')
   estimate = run_measure(ring, 'effective_resistance', k=3)
   assert exact == 5 and estimate == 4

.. _bounding-omitted-spectral-contributions:

Bounding the error
~~~~~~~~~~~~~~~~~~

The missing eigenvalues limit what we can conclude from a partial sum.
On the ring the first three modes contribute four ohms. Using the sum
of the missing eigenvalues and the largest retained eigenvalue,
`resistance_bounds <api-plans.html#graph_tiger.indices.resistance_bounds>`_
narrows the possible score to **five to six ohms**.

.. code-block:: python

   import networkx as nx
   from graph_tiger.indices import resistance_bounds

   ring = nx.cycle_graph(4)
   lower, upper = resistance_bounds(ring, k=3)
   assert round(lower, 2) == 5 and round(upper, 2) == 6

If another design has a lower bound of seven ohms, the ring has lower
resistance. If the intervals overlap, increase ``k`` or set ``rtol=0.01``
to double the number of modes until the interval width is at most 1% of
its lower endpoint.

.. _resistance-probes:

.. _random-probes:

Random probes
-------------

.. _trace-estimators:

Choosing a trace estimator
~~~~~~~~~~~~~~~~~~~~~~~~~~

A matrix **trace** is the sum of its diagonal entries, or equivalently
the sum of its eigenvalues. For a symmetric matrix :math:`M`, give each
entry of a vector :math:`z` an independent random sign. In the average
of :math:`z^T M z`, off-diagonal terms cancel in expectation. The
diagonal terms remain because each squared sign is one.

When a few modes dominate the trace, computing their contribution
separately can reduce the variation between probes. The four methods
differ in how they find those modes and how they handle the rest.

.. list-table::
   :header-rows: 1
   :widths: 23 40 37

   * - Method
     - Contribution computed directly
     - Remaining contribution
   * - ``spectral``
     - First ``k`` modes in the measure's ordering
     - Omitted. Check the tail bound where available.
   * - ``hutchinson``
     - None
     - Estimate the entire trace with random signs.
   * - ``deflation``
     - Explicit eigenpairs
     - Probe the space perpendicular to those eigenvectors.
   * - ``hutch++``
     - Project onto a subspace found with random probes.
     - Use fresh, independent probes on the remaining space.

All four apply to **undirected** graph scores. The matrix behind each
score determines how to interpret the estimate.

.. list-table::
   :header-rows: 1
   :widths: 30 38 32

   * - Score
     - Calculation
     - Accuracy target
   * - Natural connectivity
     - Trace of the adjacency matrix exponential, divided by the node count, then logged
     - Exponential sum before taking the logarithm
   * - Effective resistance
     - Trace of the Laplacian pseudoinverse times the node count
     - Graph score, including its normalized form
   * - Spanning trees with ``log=True``
     - Sum of the logs of positive Laplacian eigenvalues minus the log of the node count
     - Sampling error only. Signed terms can cancel.

Omit the approximation settings for an exact score. A finite ``k`` selects
spectral truncation, ``probes`` alone selects Hutchinson and both together
select deflation. To truncate a log tree count, explicitly set
``approximation="spectral"`` with ``k``. A partial product of eigenvalues
can give a poor estimate of the count. Probes always require ``log=True``
for trees.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   ring = nx.cycle_graph(4)
   name = "effective_resistance"
   exact = tiger.measure(ring, name)
   assert abs(exact - 5) < 1e-10
   for settings in [dict(k=3), dict(probes=32), dict(k=3, probes=32),
                    dict(approximation="hutch++", probes=32)]:
       report = tiger.measure(ring, name, seed=7, diagnostics=True, **settings)
       print(report["approximation"], report["value"], report["standard_error"])

Here ``k=3`` includes the Laplacian zero mode. Two positive modes account
for four of the five ohms. Deflation estimates the remaining one ohm.
The older ``resistance_estimates`` helper counts positive modes directly,
so its equivalent setting is ``modes=2``.

If the requested rank would split a repeated eigenvalue, deflation
leaves all the tied modes for the random probes. This keeps the result
independent of which eigenvectors the solver happens to return. Check
``report["k"]`` for the number actually retained.

Comparing probe budgets
~~~~~~~~~~~~~~~~~~~~~~~

A probe budget counts matrix actions. Hutchinson uses the entire budget
for samples. With 30 probes and more than ten nodes, Hutch++ spends ten
finding a subspace, ten measuring its contribution and ten on residual
samples. In general the sketch uses the smaller of the node count and
one third of the budget rounded down. The minimum budget is three.
Each random method defaults to 30 probes when selected by name.
If the Hutch++ sketch or the requested deflation rank spans all nodes,
TIGER computes the full score directly. In this case ``exact`` is true
and ``probes`` is zero.

Deflation also needs eigenpairs. Hutch++ needs space to store and
orthogonalize its sketch. Compare elapsed time as well as probe counts.
Use a fixed graph and vary the seed to check how often an estimate
changes a decision. The :ref:`resistance comparison <trace-comparison>`
shows how accuracy varies across networks at two budgets.

Accuracy and uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~

For a positive sum, the largest omitted term times the number of
omitted terms bounds the missing contribution. If the retained sum
is :math:`S` and that upper bound is :math:`B`, the relative error
is at most :math:`B/(S+B)`. With ``rtol`` alone TIGER doubles the
spectral rank until it meets this target. This may need the full spectrum.

For probes, the **standard deviation** describes the spread of individual
estimates. The **standard error** divides that spread by the square root
of the number of independent samples. Deflation and Hutch++ use the
residual samples. For natural connectivity, both values use a first-order
conversion to the logarithmic score. A single sample gives no estimate
of the spread.

A probability bound answers a different question. For a positive
semidefinite matrix with positive trace, a sufficient number of
independent sign probes for relative tolerance :math:`\epsilon` and
failure probability :math:`\delta` is
:math:`\lceil 6\log(2/\delta)/\epsilon^2 \rceil`.
This conservative bound also applies to a positive semidefinite
residual conditional on the captured subspace.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(8)
   report = tiger.measure(graph, "effective_resistance", approximation="hutchinson",
                          rtol=.05, confidence=.95, seed=7, diagnostics=True)
   assert report["probes"] == 8854
   assert report["relative_error_bound"] <= .05

Use either ``probes`` or ``rtol`` for a random method. Both ``rtol`` and
``confidence`` lie strictly between zero and one. Confidence defaults to
0.95. If a fixed budget is too small for a bound below one, the
estimate is still available and the bound is ``None``. With automatic
budgeting, Hutch++ adds two matrix actions per
sketch column to the required residual sample count. The sketch width
is the square root of that count rounded up, capped at the graph order.

The bound covers sampling under exact matrix operations. The logarithm
of a trace estimate can be biased. A trace bound does not carry over
to the relative error of its logarithm, a ratio of estimates or the
winner of a search.

Numerical accuracy
~~~~~~~~~~~~~~~~~~

Spectral bounds describe the contribution of omitted modes. They assume
accurate eigenvalues. In particular, a small error in a tiny positive
Laplacian eigenvalue can cause a large error in its reciprocal.

When connectivity depends on very weak links, TIGER switches to a full
electrical calculation for resistance and spanning trees. Each edge of
a tree contributes its resistance once for every pair separated by that
edge. On graphs with cycles, TIGER eliminates nodes by combining positive
conductances. This can require dense storage. A trace report with
``fallback="electrical"`` and ``probes=0`` identifies the switch. A zero
truncation bound means all contributions were included. Floating-point
roundoff can still affect the result. If the first positive mode cannot
be distinguished from zero, TIGER raises ``ArithmeticError`` before
inverting it.

For ordinary resistance probes, TIGER solves a grounded Laplacian system
and checks the residual. For natural connectivity and log tree counts, **Lanczos
quadrature** approximates each matrix action using a small symmetric
matrix built from repeated matrix-vector products. For trees, the solver
removes the constant mode and accounts for the conductance scale separately.

The default limit is 30 Lanczos steps per vector. If
``step_limit_reached`` is true, repeat with a larger ``lanczos_steps`` and
the same seed. Increasing the number of probes reduces sampling noise
but cannot correct an inaccurate matrix action. Neither the standard
error nor the probability bound includes numerical error.

The :ref:`diagnostics <trace-fields>` separate these two sources of
error. For example, with just one Lanczos step, a probe can give a
poor estimate even if the sampling budget is large.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.complete_graph(10)
   for steps in (1, 10):
       report = tiger.measure(graph, "natural_connectivity", probes=100,
                              lanczos_steps=steps, seed=7, diagnostics=True)
       print(steps, report["step_limit_reached"], report["relative_error_bound"])

With one step the solver stops early. TIGER keeps the conditional
``sampling_error_bound`` but withholds ``relative_error_bound``.
With ten steps the solver finishes and the bound applies to the
exponential sum. A small sampling error alone cannot establish that
the numerical calculation has converged.

Using estimates in experiments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Experiments need a scalar score, so use ``diagnostics=True`` only on a
direct measure call. Set the seed on the experiment. With
``trial_seed=7``, a single observation uses the same random stream as
a direct call with ``seed=7``. For an attack, defense or cascade,
pass the same settings under ``measure_options`` and select the score
with ``robust_measure``. For a timeline, pass the mapping in ``metrics``.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(8)
   name = "effective_resistance"
   options = {name: {"approximation": "hutch++", "probes": 12}}
   plan = tiger.optimize(graph, "add_edge", 1, minimize=options, seed=7, spend="exact")
   replay = tiger.evaluate(graph, plan, metrics=name)
   assert abs(replay.scores[name] - plan["after"]) < 1e-9
   exact = tiger.evaluate(graph, plan, metrics={name: {}})
   print(plan["after"], exact.scores[name])

Each trial lists the scores it estimated in ``estimated``. A full-rank
calculation is exact even if you requested an approximation. An exhaustive
search can report ``optimal=True`` when all objective and constraint
calculations were exact and every eligible candidate was checked.

With fixed node order and seed, adding a link keeps the same random
signs on the nodes. This helps isolate the effect of the edit. A change
in node order can assign those signs to different nodes. The paired
``resistance_estimates`` helper below and earlier saved plans retain
their original random streams.

.. _verify-estimates:

Checking a shortlist with the full measure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Recomputing the winning score only checks one decision. To let the full
measure choose between several promising edits, set ``verify="exact"``.
Here the path has 21 missing links. The search estimates the score of
each addition and checks the best three with the full measure.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(8)
   name = "effective_resistance"
   plan = tiger.optimize(graph, "add_edge", 1, minimize={name: {"probes": 12}},
                         method="joint", spend="exact", seed=7,
                         numerics={"verify": "exact", "keep": 3})
   info = plan["metadata"]
   assert info["verified"] == 3 and info["screened_out"] == 18
   assert not info["optimal"]
   assert abs(tiger.evaluate(graph, plan).scores[name] - plan["after"]) < 1e-9

Both the original and selected networks now have full scores. Any of
the other 18 additions could still be better. Set ``keep=21`` to check
all of them. See :doc:`search-methods` for how the shortlist changes
with the search method.

Estimating several link gains
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Direct pair resistance and directed rooted trees use exact solvers.
To estimate resistance for many pairs on one undirected graph,
``resistance_estimates`` shares the work across the candidate links.

On the four-node ring, ``modes=2`` keeps the two lowest **nonzero** modes.
That covers the same four ohms as ``k=3`` above. Use 32 probes for the
remainder. Passing ``[(0, 2)]`` also estimates the effect of adding a
diagonal between opposite nodes.

.. code-block:: python

   import networkx as nx
   from graph_tiger.indices import resistance_estimates

   ring = nx.cycle_graph(4)
   estimate = resistance_estimates(ring, [(0, 2)], modes=2, probes=32, seed=7)
   print(estimate["total"], estimate["resistance"][0])
   print(estimate["decrease"][0], estimate["log_tree_gain"][0])

The estimated graph score is **5.19 ohms**, compared with five exactly.
The diagonal's endpoints have an estimated resistance of **1.06 ohms**.
Adding the diagonal would lower the graph score by an estimated **0.85
ohms**. The actual decrease is one ohm, from five to four.

`resistance_estimates <api-plans.html#graph_tiger.indices.resistance_estimates>`_
requires a connected simple undirected graph with at least two nodes.
Use ``modes=0`` for probes alone. Deflation affects only the graph score.
The pair estimates and link gains use the full response. Vary ``seed``
to check the spread of the estimates. A sample can fall outside the
spectral bounds.

The same probes give ``log_tree_gain``, the estimated increase in the
logarithm of the spanning-tree count. For a unit link the gain is
:math:`\log(1 + R)`, where :math:`R` is the resistance between the
endpoints before addition. Here the estimate is **0.724**. The
diagonal doubles the tree count from four to eight, so the exact
log gain is :math:`\log 2`, about **0.693**.

In a greedy search for **edge additions**, ``optimize`` can rank links
by the estimated resistance decrease or log tree gain. Set
``numerics={"screen": {"method": "probes", "probes": 32, "keep": 5}}``
to score up to five finalists on the CPU without scenarios. See the
:ref:`comparison with exact rankings <approx-quality>`.

The sampling bound follows
`Roosta-Khorasani and Ascher (2015) <https://arxiv.org/abs/1308.2475>`_.
For the randomized subspace construction see
`Meyer et al. (2021) <https://arxiv.org/abs/2010.09649>`_.
The matrix function estimates use
`Ubaru, Chen and Saad (2017) <https://doi.org/10.1137/16M1104974>`_.

.. _first-order-approximations:

First-order approximations
--------------------------

Adding a link changes both the eigenvalues and the eigenvectors of a
network. A **first-order approximation** holds the eigenvectors fixed
and uses the edited matrix entries to predict the change in eigenvalues.
This lets us compare many links using one calculation on the original
network.

Consider adding the same diagonal to the four-node ring. Its **spectral
radius** is the largest adjacency eigenvalue. The corresponding
unit-length eigenvector has four equal entries of 0.5. The new link
adds one entry in each direction, so the predicted increase is
:math:`2 \times 0.5 \times 0.5 = 0.5`.

.. code-block:: python

   import networkx as nx
   from graph_tiger.edge_manipulation import get_edge_spectral_scores
   from graph_tiger.measures import run_measure

   ring = nx.cycle_graph(4)
   predicted = get_edge_spectral_scores(ring, [(0, 2)])[(0, 2)]
   before = run_measure(ring, "spectral_radius", raw=True)
   ring.add_edge(0, 2)
   after = run_measure(ring, "spectral_radius", raw=True)
   print(round(predicted, 3), round(after - before, 3))

The actual increase is **0.562**. The diagonal gives its endpoints more
weight in the new eigenvector. Predictions can be unreliable when the
eigenvectors change substantially or neighboring eigenvalues are close.

:doc:`NetMelt and NetGel <research-netmelt>` use this prediction to
rank link removals and additions. :doc:`NetShield <research-netshield>`
estimates the drop in spectral radius for a set of node removals.

In ``optimize``, use ``method="greedy"`` with
``numerics={"screen": {"method": "first_order", "keep": 5}}``
to shortlist up to five edits per step. This screen supports additions,
removals and rewiring for spectral radius, spectral gap, natural
connectivity and algebraic connectivity with the ordinary Laplacian.
When eigenvalues are too close to separate, TIGER may score the whole
candidate set. This screen supports graphs of up to 2,000 nodes
without scenarios. The :ref:`search table <search-combinations>`
lists the options for each method.

* For natural connectivity, ``method="miobi"`` predicts shifts in all
  adjacency eigenvalues for each addition or removal. For algebraic
  connectivity, ``method="edgerewire"`` ranks degree-preserving swaps.
  See :doc:`Accelerating optimization <acceleration>`.
* For a replacement that adds one link and removes another,
  `spectral_candidates <api-plans.html#graph_tiger.edge_manipulation.spectral_candidates>`_
  combines low Laplacian modes with first-order estimates. Its
  ``estimates`` give the predicted change in algebraic connectivity and
  effective resistance for each replacement. A negative resistance
  change means an improvement.

.. _measures-approximation:

.. raw:: html

   <span id="approximation"></span>

.. _approximation-and-runtime:

Accuracy and runtime
--------------------

For **score accuracy**, compare each estimate with the full calculation
on the same graph. For **ranking accuracy**, compare the top candidates.
A small error can reverse the order of two nearly tied scores. Check
whether the shortlist includes the best edit before relying on a screen.

.. raw:: html

   <div class="study-introduction" data-study="approximation-figure"><p>We generate five clustered scale-free graphs with 300 nodes, m=3, triangle probability 0.3, and seeds 0–4. On each graph, a full calculation provides a separate reference for each measure. The comparison varies k over 10, 30, 60, 100, 200, and 300 without changing that graph.</p><p>The code times each estimate and computes its absolute difference from the full value on the same graph before averaging across graphs. To match the published comparison, the code uses the default precision. For smaller differences, add <code>raw=True</code> to both calls to <code>run_measure</code>. The saved image puts errors above runtimes. The figures below pair them side by side on wide screens. Their vertical scales differ between measures, so compare k values within a measure.</p></div><details class="study-code" data-for-figure="approximation-figure"><summary>Run the error and timing comparison — code</summary><pre><code>from time import perf_counter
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
   fig.savefig("approximation-study.png", dpi=180)</code></pre></details><figure id="approximation-figure" class="approximation-figure"><h3 id="section-4">Error and runtime as k increases</h3><div class="approximation-pair"><img src="approximation-results/average_vertex_betweenness-absolute_error.svg" alt="Node betweenness: mean absolute error versus k"><img src="approximation-results/average_vertex_betweenness-seconds.svg" alt="Node betweenness: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/average_edge_betweenness-absolute_error.svg" alt="Edge betweenness: mean absolute error versus k"><img src="approximation-results/average_edge_betweenness-seconds.svg" alt="Edge betweenness: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/natural_connectivity-absolute_error.svg" alt="Natural connectivity: mean absolute error versus k"><img src="approximation-results/natural_connectivity-seconds.svg" alt="Natural connectivity: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/number_spanning_trees-absolute_error.svg" alt="Spanning trees: mean absolute error versus k"><img src="approximation-results/number_spanning_trees-seconds.svg" alt="Spanning trees: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/effective_resistance-absolute_error.svg" alt="Effective resistance: mean absolute error versus k"><img src="approximation-results/effective_resistance-seconds.svg" alt="Effective resistance: mean runtime in seconds versus k"></div><figcaption>Measured with TIGER 0.9.0 on five clustered scale-free graphs (300 nodes, m = 3, triangle probability 0.3; seeds 0–4). Each point averages five measurements. Errors compare each graph with its full calculation before averaging. Runtime is machine-dependent; k = 300 requests a full calculation.</figcaption><p><a href="approximation-results/approximation-comparison.pdf">Download figure (PDF)</a> · <a href="approximation-results/measurements.csv">Measurements (CSV)</a> · <a href="approximation-results/experiment.json">Experiment settings</a></p></figure><p class="study-interpretation">For betweenness, increasing the sample generally reduces error and takes more time. On these 300-node graphs the full dense eigensolver sometimes finishes sooner than a partial solver. Check timings on your own hardware.</p><p>The spanning-tree error stays large until the full spectrum is included. For natural connectivity, zero error at the displayed precision can hide a small difference. Compare the unrounded values before concluding that two results agree.</p>

To check whether an estimate changes the preferred action,
:ref:`rescore the shortlist <plan-07>` with the full calculation. For runtime decisions, check the
:ref:`device table <device-tables>` before choosing a backend.

.. rst-class:: practice

   **Practice**  :doc:`Identifying critical components <tutorial-importance>` · :doc:`Calculating spectral measures <tutorial-spectra>` · :doc:`Accelerating calculations <tutorial-estimates>`
