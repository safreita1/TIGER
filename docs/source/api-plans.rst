Optimization and evaluation API
===============================

Start with a graph and a metric. ``evaluate`` reports what happens under
a given plan. ``optimize`` chooses a plan to maximize or minimize one
objective. Both can use the same scenarios, so you can compare the
selected actions with a baseline. Try the `rail example <plans.html#choosing-two-rail-links>`_
for a complete search, or :doc:`combinations` for timed decisions.

Pass ``n_jobs`` at the top level for :ref:`parallel-experiments`. Each call
chooses its own worker count. Replaying a parallel search defaults to one
worker. Use ``backend='cpu'`` for multiple workers and keep ``n_jobs=1``
for ``'auto'`` or ``'gpu'``.

.. _evaluation-entry:

Evaluation
----------

Score an unchanged graph first. To measure the effect of an intervention, replay its actions on the same graph with the same disruptions.

.. autofunction:: graph_tiger.evaluation.evaluate

An empty plan evaluates the baseline. A plan dictionary contains an ordered
``actions`` list. Use ``removed_nodes`` for node labels, ``removed`` and ``added`` for edge pairs, or ``protected_nodes`` and ``protected_edges`` to block attempted removals.
Each entry is committed atomically. Use ``connectivity='preserve'`` to keep
previously connected survivors connected or ``'require'`` for one component.
The default ``'allow'`` permits splits. At measurement time use
``disconnected='by_measure'`` for the full graph, ``'raise'`` for a connected
input, or ``'largest_component'`` to restrict the observation.
Replay inherits the plan's connectivity rule, observation scope and backend.
Pass any of these options explicitly to compare a different setting.
For example, a diameter measured on the largest component can be finite
while the diameter of the full disconnected graph is undefined.

A scenario can give ``remove_nodes`` and ``remove_edges`` after the decision,
or a ``timeline`` of ordered single-operation dictionaries. Use ``decision``
for one named slot, ``attack`` and ``defense`` for policy names with optional
``budget``, ``start`` for one supported model with its options, and ``advance``
for a nonnegative number of rounds. A positive ``weight`` applies to a
scenario in a mean. Supply the same scenarios for selection and replay.

The result includes ``scores`` and individual ``cases``. Each case records
the observed and reference populations, child seed, status per metric and
optional trace. An undefined value or timeout prevents aggregation of that
metric. The service metrics ``reachable_pair_retention`` and
``retained_efficiency`` divide by the reference graph's reachable pairs and
inverse-distance sum respectively. A zero denominator yields an undefined
score. Other outcomes include ``operating_fraction``, ``component_count``
and ``reachable_pairs``.

When no sites survive, node and edge connectivity are undefined. The
evaluator reports ``None`` for those scores and still returns the other
metrics. Supply ``seed`` and ``backend`` once at the top level. Per-measure
options accept settings such as ``k`` and ``timeout``. The evaluator always
uses full precision. Choose a new name for each custom reducer so it
cannot replace a built-in metric or process outcome.

Timeline outcomes
-----------------

Order simultaneous events in the timeline. Use one start event and any
number of advances. Plans and named policies see the current topology.
Use ``trials`` to average independent trials before reducing across cases.
With repeated trials each case includes ``trials`` and the standard error of
each finite mean. Set the same seed when comparing strategies. A new seed
provides a separate evaluation.

Finite iterators in timelines, outages, infection seeds and trip tables are
read once per call. All trials and candidate plans use the same inputs.
For a separate replay call, keep the original data in lists or supply fresh
iterators. The returned plan and trace retain their own input containers.

* ``motter_lai`` fixes capacities at start with parameter ``r``.
  ``crucitti`` also reports ``network_efficiency`` for weighted routes.
* ``local_load_sharing`` accepts ``initial_load``, ``capacities``,
  ``allocation``, ``beta`` and ``overload_tolerance``. The last defaults to
  zero. A positive value multiplies the larger of one and capacity in
  the overload comparison. Report ``served_load``, ``pending_load``
  and ``lost_load``. An equal split uses degree allocation with zero beta.
  A failed site transfers once over its remaining links to functioning
  neighbors. Link changes before the failure affect that transfer. An
  independent link outage can also cut a pending route before the next
  ``advance``. Without an eligible neighbor the pending load becomes lost.
* ``SIS`` and ``SIR`` accept ``infected`` or starting fraction ``c``,
  transmission probability ``b`` and recovery probability ``d``. For
  contact-specific risks, omit ``b`` from the start event and pass
  ``edge_fields={'probability': 'risk'}`` to the evaluator or optimizer.
  Outcomes include ``prevalence`` on current nodes, ``infected_count``,
  ``peak_infected`` and ``recovered_count``. Use ``d=0`` for SI.
* ``independent_cascade``, ``linear_threshold``, ``voter`` and
  ``competitive_cascade`` accept the corresponding settings from
  :doc:`api-influence`. Report ``active_count`` for the tracked state.
  When probabilities come from an edge field, supply that field on every
  added link. For example, use ``{'added': [(0, 3)], 'attributes': [{'p': 0.4}]}``
  with ``edge_fields={'probability': 'p'}``. A competing message priority must list each message
  exactly once.

Timed epidemic and influence steps run on the CPU. Node and edge protection
block explicit removals. They do not change transmission or overload capacity.
Replaying a plan fixes its actions. When a timeline contains a named policy,
the policy makes a new selection on the state it encounters.
NetMelt and NetGel require a connected graph at selection time. A preceding
cascade can split an initially connected graph. Check the trace through
that round before choosing the next policy.
NetGel skips links that failed independently. A link to a site that has
since gone offline no longer occupies a candidate position.

.. _score-options:

Structural and reference scores
-------------------------------

Request any key below in ``evaluate`` or as an ``optimize`` objective.
The structural registry uses simple graphs. Pass arguments under the
metric name in ``measure_options``. See :ref:`structural-scores` for the
difference between surviving and original populations.

.. list-table:: Structural score options
   :name: structural-keys
   :class: support-table
   :header-rows: 1
   :widths: 35 65

   * - Metric
     - Required inputs and conventions
   * - ``binary_connectivity``, ``largest_component_fraction``
     - No arguments. The first returns one for a nonempty connected graph.
       The second divides the largest component size by the observed order.
       Both return zero on an empty graph.
   * - ``specified_pair_reachability``
     - ``pairs`` of endpoints or triples with nonnegative demand. Zero
       total demand gives an undefined value.
   * - ``disjoint_paths``, ``eccentricity``
     - Supply ``source`` and ``target`` for path count. Use ``kind='vertex'``
       or ``'edge'``. Eccentricity takes ``node`` and requires connectivity.
   * - ``vertex_score``, ``edge_score``
     - Supply a ``node`` or ``edge`` and ``kind``. See the choices below.
   * - ``alternative_betweenness``
     - Choose a node or edge, positive ``k`` and optional ``q``.
       See :ref:`alternative-score-api`.
   * - ``triangle_support``
     - Supply ``edge``. Request ``normalized=True`` to divide common neighbors
       by the number of other nodes. The share requires at least three nodes.
   * - ``weighted_transitivity``
     - Use positive-strength wedges and weight each by its mean incident
       strength. Without a strength mapping this uses ordinary transitivity.
   * - ``normalized_laplacian_connectivity``
     - Second eigenvalue of the normalized Laplacian. Uses optional
       conductance and requires at least two nodes.
   * - ``transitivity``, ``modularity``
     - Transitivity needs no arguments. Modularity takes ``communities``
       whose intersections with the observed graph form a partition.
   * - ``boundary_size``, ``conductance``
     - Supply ``group``. Omit it only for minimum conductance, which
       enumerates cuts and defaults to ``limit=16``.
   * - ``subgraph_size``, ``fault_tolerant_routes``
     - Supply ``kind`` and ``k`` for subgraph order. With ``kind='vertex'``,
       TIGER returns the size of the largest region that stays connected
       after any loss of fewer than ``k`` vertices. It must contain at least
       ``k + 1`` vertices. If none qualifies, the score is zero. Repeated
       minimum cuts for ``k >= 3`` can be costly on large graphs.
       Supply ``hops`` and ``failures`` for the route test, which defaults
       to ``limit=16``.

Standalone helpers
~~~~~~~~~~~~~~~~~~

The following functions can also be called directly. For a missing target,
vertex and edge scores return ``None``. Use ``degree``, ``eigenvector``,
``katz``, ``pagerank``, ``harmonic``, ``betweenness`` or ``core`` for a
vertex. For an edge use ``degree`` (the other incident links at both endpoints,
counted or summed by strength), ``product``,
``sum``, ``min``, ``max`` or ``betweenness``. For subgraphs choose ``core``,
``shell``, ``truss``, ``vertex`` or ``edge``.

.. autofunction:: graph_tiger.structure.specified_pair_reachability
.. autofunction:: graph_tiger.structure.disjoint_paths
.. autofunction:: graph_tiger.structure.vertex_score
.. autofunction:: graph_tiger.structure.edge_score
.. autofunction:: graph_tiger.structure.modularity
.. autofunction:: graph_tiger.structure.conductance
.. autofunction:: graph_tiger.structure.subgraph_size
.. autofunction:: graph_tiger.structure.fault_tolerant_routes

Additional evaluator keys
~~~~~~~~~~~~~~~~~~~~~~~~~

Removing a node changes the denominator for some scores. Use :ref:`the four-node example <plan-01>` to decide which population should count.

* ``reachable_pair_fraction`` counts connected pairs among observed sites.
  ``reference_pair_fraction`` counts original pairs still connected out of
  all original pairs. ``reachable_pair_retention`` uses only pairs connected
  initially as its denominator.
* ``reference_efficiency_ratio`` uses reciprocal shortest distances between
  original sites, allowing routes through new relays. It is undefined
  when the original efficiency sum is zero.
* ``radius`` is the minimum eccentricity on a connected graph.
  ``articulation_points`` and ``bridges`` return counts. The five
  :ref:`exact cut indices <index-options>` accept up to 16 sites in
  ``evaluate``. If no site survives, each returns ``None`` with status
  ``undefined``. Calling ``cut_indices`` directly requires a nonempty graph.

.. _alternative-score-api:

Alternative-path betweenness
----------------------------

A backup route can matter even when it is longer than the shortest route. Use ``k`` to cap the routes considered per endpoint pair and ``q`` to sample pairs.

.. autofunction:: graph_tiger.structure.alternative_betweenness

For a scalar objective set ``measure_options={'alternative_betweenness':
{'node': 0, 'k': 3, 'q': 78}}`` or replace ``'node': 0`` with
``'edge': (0, 1)``. Pass ``seed`` at the top level of ``evaluate`` or
``optimize``. The direct function uses its seed as supplied. The plan API
uses the recorded trial seed. Keep the graph and its node order fixed when
repeating a sample. See :ref:`sampled-alternative-betweenness`.

Both limits must be positive integers when supplied. The function samples
``q`` distinct unordered pairs uniformly without replacement from all
``M = n(n-1)/2`` pairs. A budget at least M gives the exact result.
For each pair, divide credit equally among the available routes up to
``k``. A pair incident to the scored vertex contributes zero. An edge can
receive credit anywhere along the path, including the first and last hops.

Multiply the sampled sum by ``M/q`` to estimate the full sum. Normalization
then divides by ``(n-1)(n-2)/2`` for a vertex or M for an edge. An estimate
can exceed one. Scores with no eligible pairs are zero. With
``normalized=False`` the sampling correction still applies. Only sampled
pairs require route searches, and the sampler avoids a quadratic pair list.

.. _failure-options:

Failure samples
---------------

Model uncertainty about which sites or links fail by drawing scenarios first. Reuse the list across policies so the outages are comparable.

.. autofunction:: graph_tiger.failures.nearby_groups

.. autofunction:: graph_tiger.failures.sample_failures

Use the same generated list for matched comparisons. A group budget counts
groups. Overlapping members fail once. The number of scenarios drawn by
``sample_failures`` is independent of the number of process trials per case.

.. _optimization-entry:

Optimization
------------

When the intervention is unknown, supply the allowed type of action, a budget and a score to improve. See :ref:`the three-edge comparison <plan-02>` for the difference between a ranking and a joint search.

.. autofunction:: graph_tiger.optimization.optimize

Use the registered metric names in :doc:`api-measures`, a :ref:`service metric <costed-actions>` or a callback accepting a graph and returning a scalar. Metric and
observation callbacks receive private copies of the graph attributes.
Use the function name for a score or floor, including the wrapped function
name for a partial. A callable instance defaults to its class name. Output
fields are ``actions``, ``before``, ``after``, ``spent``, ``remaining``,
``stop_reason`` and ``metadata``. The metadata distinguishes evaluations,
candidate proposals, restricted pools and completed exhaustive searches.
The default bound is 100,000 evaluations. Lower the bound or supply an
explicit candidate list to manage time and memory.

Supply nodes for removal or protection, pairs for edge operations, and
dictionaries containing ``removed`` and ``added`` lists for rewires.
Use ``budget_unit='swaps'`` only for ``mode='degree_preserving'``.
:ref:`Example 7 <plan-07>` shows the optional numerical screen.

Spectral edge selection
-----------------------

Estimate how a proposed link affects a graph eigenvalue before spending time on a full evaluation. NetGel considers missing edges and NetMelt considers existing ones. See :ref:`the screening example <plan-12>` for how to verify the finalists.

.. autofunction:: graph_tiger.edge_manipulation.leading_eigenpair
.. autofunction:: graph_tiger.edge_manipulation.get_edge_spectral_scores
.. autofunction:: graph_tiger.edge_manipulation.get_edge_netgel
.. autofunction:: graph_tiger.edge_manipulation.get_edge_netmelt
.. autofunction:: graph_tiger.edge_manipulation.spectral_candidates

.. _costed-actions:

Costed actions and service
--------------------------

When interventions have different prices, compare the demand they deliver for a fixed budget. The :ref:`portfolio tutorial <plan-10>` combines capacity upgrades with a bypass.

Use ``action='portfolio'`` with a fixed list of dictionaries. One dictionary
is an atomic action. A positive integer ``cost`` defaults to one. Ranked and
greedy searches compare absolute objective changes among affordable moves.
Joint enumeration evaluates sets in the supplied pool. A beam bounds the
number of retained partial sets with ``beam_width`` and never certifies
optimality. Joint ``floors`` are lower bounds on each case's trial mean.
Check ``after`` and ``stop_reason`` before replaying an infeasible result.

* ``relays`` names new sites. Supply incident ``added`` links in the same
  action before starting a process. Reference populations exclude relays.
* ``attributes`` is a list of dictionaries in the order of ``added``.
  ``capacity`` holds triples of endpoints and a positive increment to
  an existing link capacity. ``repaired`` restores a previously failed
  edge and its attributes if both endpoints survive.
  ``repaired_nodes`` restores failed sites and their surviving incident links.
  A running built-in process can restore its original sites. Independently failed links require their own
  repair. The ``degrade`` event takes triples of endpoints and the
  retained capacity fraction in [0, 1].
* ``monitors`` records first infection or activation at a monitored site.
  Set ``measure_options={'detection_delay': {'miss': 6}}`` to charge six
  time units for a miss. ``blocked_nodes`` and ``blocked_edges`` suppress
  transmission without deleting physical links. Protection blocks explicit
  attempts. Attack events default to counting attempts. Use
  ``budget_rule='successes'`` to continue down the returned ranking.
* An ``observe`` callback receives a graph copy. A subsequent ``policy``
  receives only that callback's return value and must return actions
  within its event's ``budget``. The observation is consumed once.
  Keep future information out of callback closures. A timeline ``actions``
  event replays committed moves without using the search decision slot.
* Each named ``reducers`` function maps a trial's event history to a scalar.
  Request the name as a metric. Trials are reduced before scenarios.
  ``termination`` distinguishes the horizon, extinction, stability and a
  detected cycle. Repetition of deterministic cascade states is reported
  at the observation time. Further scheduled events still run.

Use ``edge_fields={'distance': 'minutes'}`` for travel times. Add roles in
the same mapping to study several quantities together. For example,
``conductance`` supplies the Laplacian and ``strength`` supplies the
adjacency matrix. See :ref:`weighted-plans` for all roles, validation
and replay rules. Pass ``edge_attributes`` for generated additions.
For a cost budget supply a cost field and ``budget_unit='cost'``.

Pass triples in ``measure_options={'delivered': {'trips': trips}}``.
The same options apply to ``delivery_fraction``, ``lost_demand`` and
``reachable_demand`` unless a metric has its own options. Distances enter
``detour_fraction`` through the
``stretch`` option. A disconnected original pair never enters a retention
denominator. Service may improve above one for efficiency.

.. autofunction:: graph_tiger.service.delivery
.. autofunction:: graph_tiger.service.alternative_paths
.. autofunction:: graph_tiger.service.pair_service
.. autofunction:: graph_tiger.service.service_over_time

.. _index-options:

Reference indices and screening
--------------------------------

Use exact values on small graphs to check whether a cheaper estimate would lead to the same decision. The :ref:`approximation study <approx-quality>` shows how to measure the loss from screening.

Use ``pair_resistance`` with ``source`` and ``target`` in its measure
options. ``log_spanning_trees`` uses a grounded determinant and is negative
infinity for a disconnected graph. Set
``measure_options={"log_spanning_trees": {"normalized": True}}`` for the
log count per node. See :ref:`measure-normalization` for the weighted
definition and all supported measures. ``bridges`` and ``articulation_points``
return counts. The exact cut metrics are ``edge_expansion``, ``toughness``,
``scattering_number``, ``vertex_integrity`` and ``vertex_tenacity``.
For additions, ``numerics={'screen': {'method': 'probes', 'probes': 30,
'keep': 5}}`` uses common signs to rank candidates. Direct verification
or a verified low-rank update scores the shortlist. A good edge may
have been left out. To compare all eligible additions for effective
resistance, omit the screen and use ``numerics={'update': 'low_rank'}``.
This checks the winning score directly at each greedy step.

A short spectrum can also miss much of the total resistance. On a
connected graph with unit or positive conductances, use
``resistance_bounds(graph, k=16, rtol=0.01)`` from ``graph_tiger.indices``
for an interval whose width is at most 1% of its lower endpoint.
The starting rank includes zero and must fit the graph. Omit ``rtol``
to keep the rank fixed. Requesting a tolerance can require a full
dense solve. For natural connectivity, use ``natural_bounds(graph, k)``.
When two candidates' intervals overlap, increase the rank or compare
their full scores before ruling either one out.

Maximize ``resistance_decrease`` to compare the total resistance before
and after a small set of link changes. The baseline score is zero. A
positive result is a reduction in the Kirchhoff index. The signed update
uses a sparse grounded factorization and one dense column per changed
link. This CPU metric supports up to 128 signed edge changes on a fixed set
of sites. It is undefined if either graph is disconnected or the set of
sites changes. See :ref:`example 12 <plan-12>` for a comparison on selected replacements.

.. autofunction:: graph_tiger.indices.cut_indices
.. autofunction:: graph_tiger.indices.natural_bounds
.. autofunction:: graph_tiger.indices.resistance_bounds
.. autofunction:: graph_tiger.indices.resistance_estimates
