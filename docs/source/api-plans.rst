Optimization and evaluation API
===============================

``evaluate`` scores a plan under one or more scenarios. ``optimize`` searches
for the plan that maximizes or minimizes a score. Both accept the same
scenarios, so you can compare the selected plan with the original graph.
The `rail example <optimize-measures.html#choosing-two-rail-links>`_ compares six
possible plans. See :doc:`combinations` for changes during a simulation.

Use the same graph measure keys as ``run_measure``. For example,
``metrics={"degree": {"node": 0}, "reachable_pairs": {}}`` requests two
scores. An empty dictionary uses the defaults. To maximize the first
score, use ``maximize={"degree": {"node": 0}}``. The equivalent
``objective={"degree": {"node": 0}}`` and ``direction="maximize"``
remain available. Use distinct :doc:`labels <api-shortcuts>` to compare
two settings of one measure. See :ref:`measure-options` for more examples.
The starting graph supplies the reference for comparison scores.
For :ref:`delivery measures <trip-service-options>`, supply the trips
once on any one score. For example,
``metrics={"lost_demand": {"trips": trips}, "delivered": {}}``
uses the same requests for both scores.

Supply outages and candidate pools as collections. For example,
``{"remove_nodes": ["AB"]}`` removes one site named AB.
Use ``{"remove_edges": [("A", "B")]}`` for a link between two sites.
Bare strings and dictionaries in place of these collections raise an error.

Pass ``n_jobs`` at the top level to :ref:`parallelize a search or replay <parallel-experiments>`. Each call
chooses its own worker count. Replaying a parallel search defaults to one
worker. Use ``backend='cpu'`` for multiple workers and keep ``n_jobs=1``
for ``'auto'`` or ``'gpu'``.

Jump to :ref:`evaluation-entry`, :ref:`timeline-results`,
:ref:`optimization-entry`, :ref:`spectral-edits`, :ref:`costed-actions` or :ref:`index-options`.

.. _evaluation-entry:

Evaluation
----------

Score an unchanged graph first. To measure the effect of an intervention, replay its actions on the same graph with the same disruptions.

.. py:module:: graph_tiger.evaluation

.. tiger-api::

   graph_tiger.evaluation.evaluate

Omit ``plan`` or pass ``None`` for the baseline. A plan dictionary contains an
ordered ``actions`` list. Each entry is applied as a unit. Use
``removed_nodes`` for node labels, ``removed`` and ``added`` for edge
pairs, or ``protected_nodes`` and ``protected_edges`` to block removals.

Two settings determine what happens when a change splits the graph.

* ``connectivity`` constrains edits. The default ``'allow'`` permits
  splits. Use ``'preserve'`` to keep previously connected survivors
  connected or ``'require'`` to require one component. This check applies
  at the decision in each trial. A later outage can disconnect the graph.
  A trial's ``decision_feasible`` records whether the decision met the
  connectivity rule, including when the plan made no edits.
* ``disconnected`` controls measurement. The default ``'by_measure'``
  applies each measure’s rule to the full graph. Use ``'raise'`` to
  reject a disconnected observation or ``'largest_component'`` to
  restrict it. For example, the largest component can have a finite
  diameter even when the full graph’s diameter is undefined.

Replay the plan on the same reference graph with the same node and
edge order. A seeded attack can select a different link if the links
were loaded in a different order. Replay checks node labels, traversal
order and the attributes used by the plan, including node capacities
and thresholds. For example, ``probability={1: "red", 2: "blue"}`` in a
competitive cascade makes replay check both ``red`` and ``blue`` on every edge.

New plans accept equivalent numeric attributes, including ``1`` and
``np.int64(1)``, or ``0.5`` and ``Fraction(1, 2)``. Older plans use the
reference checks recorded when they were created. If a saved plan used
a former name for a measure variant, replay applies the corresponding
options and keeps the original result label.

To test the same edits on changed inputs,
pass ``{"actions": plan["actions"]}`` and supply the new experiment settings.
TIGER cannot infer the attributes read by a custom callback.

Both ``graph_tiger.evaluation.evaluate(graph, plan)`` and
:ref:`tiger.evaluate(graph, plan) <package-replay>` reuse the objective,
scenarios, reducers and settings saved by ``optimize``. Supply ``metrics`` to
change the score. Pass ``scenarios=None`` to apply only the plan's edits,
or supply a new timeline to replace the saved events. For example,
``evaluate(graph, plan, metrics="largest_connected_component", scenarios=None)``
measures the largest component before any additional outages.

The plan saves a copy of the attributes on each selected link, including
nested lists and mappings. Editing the original values after the search
leaves those links unchanged. If a later timeline event
adds another link, replay uses the original ``edge_attributes`` mapping
or callback. Keep callbacks deterministic. For a directed graph the
arguments are source and target, in that order. Pass ``edge_attributes``
again to change the assumptions for links created by the timeline.

Only additions and rewiring need ``edge_attributes``. A later defense
or a policy callback can add links even if an earlier event only removes
nodes. For compatibility, ``evaluate`` and ``optimize`` warn when a shared
configuration supplies unused attributes. Standalone simulations reject
them when no operation can add links.

For a timeline, ``metrics="process"`` selects the model's
:ref:`default score <simulation-names>`. Use ``maximize="process"`` or
``minimize="process"`` to optimize that score. The plan stores its
resolved name. Each scenario must supply the same score. In joint
search, ``floors={"process": 1}`` requires that score to be at least
one in every scenario.

Use ``seed`` to repeat all trials or ``trial_seed`` to
:ref:`replay one trial <trial-replay>` of one scenario. A trial seed
overrides the plan's saved seed and trial count. Omit ``seed`` and
leave ``trials`` unset or set it to one.

Without an explicit selection or saved objective, the usual score is the largest component,
using weak connectivity on a directed graph. Set ``connectivity_kind="strong"``
to use mutually reachable groups for component scores, ``connectivity``
constraints and ``disconnected`` observations. A plan retains that choice
on replay. Individual scores can override it in ``measure_options``.

For a directional score, put ``direction`` under its name in
``measure_options``. The optimizer uses its own ``direction`` to choose
between maximization and minimization. See :ref:`direction-options`.

When all scenarios on a digraph run lateral movement, the default is ``reached``. For mixed
scenarios choose a common metric such as ``reachable_pairs``. See
:doc:`graph-support` for supported policies and connectivity requirements.

For one sequence of events, pass ``timeline=events`` to either function.
Pass a single mapping to ``scenarios`` for one case or a sequence of
mappings for several cases.
A scenario can give ``remove_nodes`` and ``remove_edges`` after the decision,
or a ``timeline`` of ordered events. Each event specifies one operation.
A sampled outage can include both removal keys in the same event.
TIGER applies node removals first, then edge removals at the same time.
Use ``decision``
for one named slot, ``attack`` and ``defense`` for policy names with optional
``budget`` and ``recalculate``, ``start`` for one supported model with its options, and ``advance``
for a nonnegative number of rounds. A positive ``weight`` applies to a
scenario in a mean. Reuse the selection scenarios to check the search
result, or supply new ones to test the same plan under other conditions.

With ``tiger.evaluate``, read ``result.scores`` for the aggregate,
``result.case(i).scores`` for one scenario and
``result.trial(case=i, trial=j).scores`` for one trial. These accessors
work for any number of trials. The underlying dictionary has these fields.

* ``scores`` maps each metric to its aggregate. ``edge_fields`` records the
  mapping used in the run.
* ``cases[i]`` contains the scenario's ``scores`` and ``weight``. For repeated
  runs, ``standard_error`` contains the uncertainty of each finite mean and
  ``trials[j]`` contains one realization.
* A single realization stores ``scores``, ``status``, ``observed_nodes``,
  ``reference_nodes``, ``seed``, ``termination``, ``period`` and ``trace``. With
  one trial these fields live directly on the case. The trace is empty
  unless requested. Use ``trace=True`` for events and process outcomes,
  ``trace="metrics"`` for the :ref:`scores at each event <metric-history>`,
  or ``trace="graph"`` to keep an independent graph at each event.
  Use ``trace="both"`` for scores and graph snapshots together.

An undefined value or timeout prevents aggregation of that
metric. A mean that includes both positive and negative infinity is
undefined (``None``). Only finite trial means have a standard error.
The service metrics ``reachable_pair_retention`` and
``retained_efficiency`` divide by the reference graph's reachable pairs and
inverse-distance sum respectively. A zero denominator yields an undefined
score. Other outcomes include ``operating_fraction``, ``component_count``
and ``reachable_pairs``.

When no sites survive, node and edge connectivity give ``None`` on the
default scale and zero with ``normalized=True``.
Supply ``seed`` and ``backend`` once at the top level. Per-measure
options accept settings such as ``k`` and ``timeout``. The evaluator always
uses full precision. Choose a new name for each custom reducer so it
cannot replace a built-in metric or process outcome.

.. _timeline-results:

Timeline outcomes
-----------------

Order simultaneous events in the timeline. Use one start event and any
number of advances. Plans and named policies see the current topology.
Use ``trials`` to average independent trials before reducing across cases.
With repeated trials each case includes ``trials`` and the standard error of
each finite mean. Set the same seed when comparing strategies. A new seed
provides a separate evaluation.

A plan saves the outages, trips and routes used to select its actions.
You can edit the original lists, mappings, NumPy arrays or network views
without changing what the plan replays.

Finite iterators in timelines, outages, infection seeds, trips and routes are
read once per call. All trials and candidate plans use the same inputs.
If the selection scenarios contain an iterator, ``optimize`` saves the
materialized scenarios in ``plan['scenarios']``. Omit ``scenarios`` on replay
to reuse these inputs. An empty iterator during replay raises
an error because a consumed outage list could otherwise look like an
intact network. Use ``[]`` for a deliberately empty list of failures.

A process starts on the network that exists at the ``start`` event.
An unknown seed is an input error. If an earlier decision removes a
required infection or influence seed, ``evaluate`` rejects that decision.
``optimize`` skips it and continues with the remaining candidates.

The same rule applies when a decision leaves too few targets for a
later attack or defense, or breaks a policy's connectivity requirement.
For example, removing an interior node from a four-node path leaves one
edge. Removing an endpoint leaves two. If a later attack needs two edges,
only the endpoints are feasible removals.

An edit can also make a later policy possible. A four-node path has
three edges. If an attack after the decision requires four edges,
adding one supplies the fourth target. In this case ``optimize`` reports
``before=None`` and scores the feasible additions. If the attack comes
first, the decision cannot help and the call raises ``ValueError``.
Unknown method names and malformed budgets are input errors.

For ``initial_state``, ``threshold``, ``initial_load`` and ``capacities``,
you can supply a mapping for all original nodes or just the operating
nodes. Every operating node needs a value. A voter model also needs
at least one node in the tracked state when it starts.

Choose a score that measures the outcome of interest. For example, two
outages can remove the same number of sites yet lose different amounts
of work. In that case, follow ``lost_load``.

* ``motter_lai`` fixes each capacity at (1 + ``r``) times its starting load.
  In ``crucitti``, ``network_efficiency`` averages over current nodes.
  ``original_pair_efficiency`` uses the :ref:`original endpoints <original-pair-efficiency>`.
* ``local_load_sharing`` accepts ``initial_load``, ``capacities``,
  ``allocation``, ``beta`` and ``overload_tolerance``. The last defaults to
  zero. A positive value multiplies the larger of one and capacity in
  the overload comparison. TIGER adds simultaneous transfers before
  comparing the load with capacity. Transfers of 0.1 and 0.2 exactly
  fill a capacity of 0.3 at a previously idle site. Report ``served_load``, ``pending_load``
  and ``lost_load``. Only degree allocation accepts ``beta``.
  The default exponent of zero gives an equal split.
  A failed site transfers once over its remaining links to functioning
  neighbors. Link changes before the failure affect that transfer. An
  independent link outage can also cut a pending route before the next
  ``advance``. Without an eligible neighbor the pending load becomes lost.
* ``SIS`` and ``SIR`` accept ``infected`` or starting fraction ``c``,
  transmission probability ``b`` per infectious contact and recovery
  probability ``d`` per infected site per round. For
  contact-specific risks, omit ``b`` from the start event and pass
  ``edge_fields={'probability': 'risk'}`` to the evaluator or optimizer.
  Request ``infected_count``, ``peak_infected``, ``recovered_count``,
  ``infected_fraction`` (also called ``prevalence``) or ``recovered_fraction``.
  Use ``d=0`` for SI.
* ``independent_cascade``, ``linear_threshold``, ``voter`` and
  ``competitive_cascade`` accept the corresponding settings from
  :doc:`api-influence`. Report ``active_count`` or ``active_fraction`` for the tracked state.
  Both epidemic and influence fractions use the current node count and
  return ``None`` when no nodes remain.
  When probabilities come from an edge field, supply that field on every
  added link. For example, use ``{'added': [(0, 3)], 'attributes': [{'p': 0.4}]}``
  with ``edge_fields={'probability': 'p'}``. For competing messages, supply
  ``priority`` only with ``tie_break="priority"`` and list each message once.
* ``lateral_movement`` accepts ``source``, ``targets``, ``credentials``,
  ``hygiene``, ``method``, ``steal`` and ``detection`` from :doc:`api-lateral`.
  Each trial reports ``reached`` and ``caught`` as zero or one.
  ``compromised_count`` counts all visits, including the source and
  previously visited sites that have since failed. All three are valid
  objectives. Pass ``seed`` and ``trials`` to the evaluator or optimizer.

  The initial layout, source, targets and ranking use the reference
  graph so a plan cannot silently change them. A missing source at
  startup gives zero visits and termination ``unavailable``. A missing
  target cannot be reached while offline. Repairs restore connectivity
  and preserve prior visits. Each step considers links from operating
  sites only. If all eligible sites had zero original degree,
  ``id_node`` gives them equal weight. The first terminal outcome
  (``reached``, ``caught`` or ``stuck``) persists. An unfinished trial
  reports ``horizon``. See the :ref:`worked example <lateral-timeline>`.
* ``coupled`` checks support requirements across networks. Use
  ``dependencies`` to name each target, its providers and the delay
  before failure. See :doc:`dependencies` for the update order.

Timed epidemic and influence steps run on the CPU. Node and edge protection
block explicit removals. They do not change transmission or overload capacity.

Replaying a plan fixes its actions. When a timeline contains a named policy,
the policy makes a new selection on the state it encounters.

For NetMelt and NetGel, positive-strength links must connect all nodes
at selection time. Digraphs require strong connectivity, including for
directed eigenvector rankings. A preceding cascade can split an initially connected graph. Check the trace through
that round before choosing the next policy.
NetGel skips links that failed independently. A link to a site that has
since gone offline no longer occupies a candidate position.

.. _optimization-entry:

Optimization
------------

Supply ``maximize``, ``minimize`` or the pair ``objective`` and
``direction``. Combining these forms raises an error. When the unchanged
graph is feasible and :ref:`edge-monotonicity` rules out an improvement, the default
``spend="up_to"`` returns ``stop_reason="no_improvement"`` with
``plan["metadata"]["optimal"]`` set to true. The warning text is
available in ``plan["metadata"]["explanation"]``. Use ``spend="exact"``
to search for the best feasible full-budget plan.

Both objective formats use a weighted mean across scenarios by default.
Each explicit timeline must contain one ``decision`` event, even if the
budget is zero or no candidates are available. Set ``at`` to require a
particular name. See :doc:`timelines` for an example.

TIGER generates candidates from the network at the decision. Earlier
events may have added a relay, opened a link or taken a site offline.
One fixed plan must work in every scenario and trial. For example, a
link must exist in every trial for the plan to protect it. An addition
needs a pair available for a new link in every trial.

Here a new link connects two components before the decision. Protecting
it keeps all six pairs of nodes connected through the scheduled outage.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.Graph([(0, 1), (2, 3)])
   events = [{"actions": [{"added": [(1, 2)]}]}, tiger.decision(),
             {"remove_edges": [(1, 2)]}]
   plan = tiger.optimize(graph, "protect_edge", 1, maximize="reachable_pairs", timeline=events)
   assert plan["actions"][0]["protected_edges"] == [(1, 2)]
   assert plan["after"] == 6

Supply ``candidates`` to restrict the search. TIGER checks the form of
each supplied action even with a zero budget. For node and edge edits,
the candidate limit applies after checking availability at the decision.
For example, if an earlier event already added two of four proposed
links, only the other two count toward the limit. If the available pool
exceeds ``max_evaluations``, TIGER raises an error. The same setting
also limits how many plans the search can score.

List each asset once per action field. On an undirected graph, reversing
an edge repeats the same edge. A plan cannot pay twice to protect an
asset, install a monitor at the same node or block transmission on the
same asset. Separate capacity increments can add to the same link.

A rewiring candidate accepts ``removed``, ``added`` and optional
``attributes``. Use a portfolio for mixed actions or explicit costs.
Greedy rewiring without a fixed candidate list updates the choices
after each edit. A link removed in one step can be added back later.
With ``spend="exact"``, both edits count even if they cancel. A link
lost to an outage needs an explicit repair.

All three rewiring modes accept directed graphs. A replacement
exchanges one arc for another. A fixed-endpoint edit preserves the
source or the target in the same position. A degree-preserving swap
exchanges the targets of two arcs with four distinct endpoints. This
preserves both degree sequences. The separate EdgeRewire and MIOBI
solvers, spectral screens and low-rank updates require undirected graphs.

When the intervention is unknown, supply the allowed type of action, a budget and a score to improve. See :ref:`the three-edge comparison <plan-02>` for the difference between a ranking and a joint search.

On a four-site path the two endpoints are three hops apart. Connecting
them closes a ring, where no pair needs more than two hops. The second
call checks the selected action against the original graph.

.. code-block:: python

   import networkx as nx
   from graph_tiger.optimization import optimize
   from graph_tiger.evaluation import evaluate

   graph = nx.path_graph(4)
   plan = optimize(graph, 'add_edge', 1, 'diameter', 'minimize',
                   candidates=[(0, 3)], seed=17)
   report = evaluate(graph, plan, metrics='diameter')
   assert (plan['before'], plan['after']) == (3, 2)
   assert report['scores']['diameter'] == 2

.. py:module:: graph_tiger.optimization

.. tiger-api::

   graph_tiger.optimization.optimize

Use the registered metric names in :doc:`api-measures`, a :ref:`service metric <trip-service-options>` or a callback accepting a graph and returning a scalar. Metric and
observation callbacks receive private copies of the graph attributes.
Use the function name for a score or floor, including the wrapped function
name for a partial. A callable instance defaults to its class name.

* ``actions`` gives the selected edits in replay order. ``spent`` and
  ``remaining`` are in the requested budget units.
* ``feasible=True`` means the returned plan satisfies the constraints,
  including any exact spending requirement. ``feasible=False`` and
  ``stop_reason="infeasible"`` mean a bound or exhaustive search ruled
  out every plan. ``feasible=None`` and ``stop_reason="incomplete"`` mean
  feasibility remains unknown, for example after a heuristic falls
  short of an exact budget. These results apply to the supplied candidates,
  scenarios and trials.
* ``before`` is the baseline score. It can be undefined if the original
  network fails the connectivity requirement. ``after`` is the selected
  score, or ``None`` without a feasible result. A partial sequence of edits
  can still be present after an incomplete search. Replay rejects a plan
  with ``feasible=False`` or ``feasible=None``. To inspect partial actions,
  pass ``{"actions": plan["actions"]}`` with the desired evaluation settings.
* ``metadata`` records the search method, seed, restrictions, number of
  evaluations and numerical options. Interpret ``optimal`` only within
  the candidate pool and constraints actually searched.

TIGER compares counts, service shares and their means before rounding.
For example, scenario weights of ``0.3``, ``0.1`` and ``0.2`` give the
first scenario as much weight as the other two combined. Using ``3``,
``1`` and ``2`` preserves that tie. Two different scores can also look
equal in the report when rounding hides a small difference.

For floating-point scores, differences within a relative tolerance of
``1e-12`` count as ties. Log spanning tree scores also allow for rounding
near zero. Ties retain candidate order.

For unrestricted unit-cost edits with ``connectivity="require"``, joining
:math:`c` undirected or weakly connected components needs at least :math:`c-1` new
links. A connected undirected graph with :math:`n` nodes and :math:`m` edges can lose
at most :math:`m-n+1` edges. Removing links or protecting assets cannot join
separate components. For strong connectivity, each source component
needs an incoming arc and each sink component needs an outgoing arc.

When connectivity fixes the objective, TIGER can construct a plan
directly and verify its score. The new links retain their supplied attributes.
This applies to component counts, largest
component size and binary connectivity with matching connectivity rules.
It also applies to reachable pairs when every pair can communicate.
Weak connectivity alone does not guarantee directed reachability.
A timeline containing only the decision gives the same search as
the original graph. Explicit numerical defaults such as
``numerics={"update": "auto"}`` also leave this choice unchanged.
Outages, process events, priced budgets and performance floors
require the regular search.

Two offers can share a finite iterator over the sites to protect.
TIGER reads its contents once and reuses them for both offers.
The candidate pool itself can still be generated on demand.

The default bound is 100,000 evaluations. Lower the bound or supply an
explicit candidate list to manage time and memory.

Supply nodes for removal or protection, pairs for edge operations, and
dictionaries containing ``removed`` and ``added`` lists for rewires.
Use ``budget_unit='swaps'`` only for ``mode='degree_preserving'``.
:ref:`The shortlist example <plan-07>` shows the optional numerical screen.

.. _spectral-edits:

Spectral edge selection
-----------------------

Estimate how a proposed link affects a graph eigenvalue before spending time on a full evaluation. NetGel considers missing edges and NetMelt considers existing ones. See :ref:`the screening example <plan-12>` for how to verify the finalists.

With a mapped ``strength``, the positive-strength links must connect all
nodes, strongly for a directed graph. Multiply the unit-link score by
the existing link’s strength for :ref:`NetMelt <netmelt-spectral-edge-deletion>`
or the proposed strength for :ref:`NetGel <netgel-spectral-edge-addition>`.

.. py:module:: graph_tiger.edge_manipulation

.. tiger-api::

   graph_tiger.edge_manipulation.leading_eigenpair
   graph_tiger.edge_manipulation.get_edge_spectral_scores
   graph_tiger.edge_manipulation.get_edge_netgel
   graph_tiger.edge_manipulation.get_edge_netmelt
   graph_tiger.edge_manipulation.spectral_candidates

.. _costed-actions:

.. _costed-actions-and-service:

Action costs and service limits
-------------------------------

When interventions have different prices, compare the demand they deliver for a fixed budget. The :ref:`portfolio tutorial <plan-10>` combines capacity upgrades with a bypass.

Use ``action='portfolio'`` with a fixed list of dictionaries. One dictionary
is an atomic action. Each entry can be selected once. To offer two
identical capacity upgrades, include the increment twice. Each upgrade
has its own positive integer ``cost``, which defaults to one.

Ranked and greedy searches compare absolute objective changes among affordable moves.
Joint enumeration evaluates sets in the supplied pool. Beam search keeps
up to ``beam_width`` partial sets per step. Only ``method="joint"`` with
``solver="beam"`` accepts this setting. Its default is 10. Pruning these
sets can miss a feasible plan. Joint ``floors`` are lower bounds on each case's trial mean.
Equality satisfies the floor. For example, when one of three nodes
is infected, a prevalence floor of ``1 / 3`` or ``Fraction(1, 3)``
gives the same decision. TIGER keeps count ratios exact during search.
A floor of one requires full service even if a small shortfall would
round away in the report. Check ``plan["feasible"]`` before replaying
the selected edits.

You can supply ``floors``, ``measure_options`` and ``numerics`` as
dictionaries or other Python mappings, including read-only mappings.

Building and repairing links
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A new bypass needs endpoints and attributes. A repair restores an
asset that existed before the outage. Choose the action fields according
to which change you intend.

* ``relays`` names new sites. Supply incident ``added`` links in the same
  action before starting a process. Reference populations exclude relays.
* ``attributes`` is a list of dictionaries in the order of ``added``.
  ``capacity`` holds triples of endpoints and a positive increment to
  an existing link capacity. Both the original and updated capacity
  must be finite, nonnegative numbers. TIGER retains fractional increments
  even when the existing capacity is large. A graph snapshot can contain
  a ``Fraction`` when a float cannot represent the updated capacity exactly.
  ``repaired`` restores a previously failed
  edge and its attributes if both endpoints survive.
  ``repaired_nodes`` restores failed sites and their surviving incident links.
  A running built-in process can restore its original sites. Independently failed links require their own
  repair. The ``degrade`` event takes triples of endpoints and the
  retained capacity fraction in [0, 1].

Use ``edge_fields={'distance': 'minutes'}`` for travel times. Add roles in
the same mapping to study several quantities together. For example,
``conductance`` supplies the Laplacian and ``strength`` supplies the
adjacency matrix. See the :ref:`edge_fields options <edge-weight-roles>` and
:ref:`how to replay a weighted plan <weighted-plans>`. Pass ``edge_attributes`` for generated additions.
For a cost budget supply a cost field and ``budget_unit='cost'``.
Protection and removal use the link's cost at the decision. If it
varies across scenarios or trials, specify a fixed cost for the
action in a portfolio.

Monitoring and responding
~~~~~~~~~~~~~~~~~~~~~~~~~

An observation can trigger a decision during a run. A summary of the
completed run can only score the decisions already made.

* ``monitors`` records first observed infection, activation or compromise
  at a monitored site. Monitoring alone does not stop a process.
  Set ``measure_options={'detection_delay': {'miss': 6}}`` to charge six
  time units for a miss. ``blocked_nodes`` and ``blocked_edges`` suppress
  transmission without deleting physical links. Protection blocks explicit
  attempts. Attack events default to counting attempts. Use
  ``budget_rule='successes'`` to continue down the returned ranking.
* An ``observe`` callback receives a graph copy. A subsequent ``policy``
  receives only that callback's return value and must return actions
  within its event's ``budget``. The observation is consumed once.
  A policy can return a list of actions or a feasible plan. Returning
  an infeasible or incomplete plan raises the same error as direct
  replay. To use partial edits intentionally, return ``plan["actions"]``.
  Keep future information out of callback closures. A timeline ``actions``
  event replays committed moves without using the search decision slot.
* Each named ``reducers`` function maps a trial's event history to a scalar.
  Request the name as a metric. Trials are reduced before scenarios.
  ``termination`` distinguishes the horizon, extinction, stability and a
  detected cycle. Repetition of deterministic cascade states is reported
  at the observation time. Reading the network with ``observe`` or passing
  an empty decision preserves the last detected period. After a change to
  the network, advance the process again to check for stability.

Reading elapsed time
^^^^^^^^^^^^^^^^^^^^

Each trace row records the simulation clock in ``time``. One call to
``advance(3)`` produces three rows, at times 1, 2 and 3 if the clock
started at zero. Each row retains the same request in ``event``.
Summing those requests would count the three rounds three times.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   def elapsed(rows):
       return rows[-1]["time"] if rows else 0

   events = [tiger.start("SIR", infected=[0], transmission=1, recovery=0),
             tiger.advance(3)]
   result = tiger.evaluate(nx.path_graph(4), timeline=events, metrics="elapsed",
                           reducers={"elapsed": elapsed}, trace=True)
   assert [row["time"] for row in result.history()] == [0, 1, 2, 3]
   assert result.scores["elapsed"] == 3

Use :doc:`api-service` for trip inputs and :doc:`api-structure` for
individual sites or groups. See :doc:`api-failures` for generating
outages before replay.

.. _index-options:

Reference indices and screening
--------------------------------

For spectral objectives, the `effective resistance entry
<api-measures.html#api-measures-effective_resistance>`__ covers individual
pairs and changes in the network's score. The `spanning tree entry
<api-measures.html#api-measures-num_spanning_trees>`__ covers the tree count
and its logarithm.

Checking proposed links
~~~~~~~~~~~~~~~~~~~~~~~~

For a large pool of possible additions, first decide whether you can
afford to score every link. If you shortlist candidates, check how much
gain you lose on a smaller pool where you can score them all.
The :ref:`approximation study <approx-quality>` shows how to measure
this loss.

For additions, ``numerics={'screen': {'method': 'probes', 'probes': 30,
'keep': 5}}`` uses common signs to rank candidates. Direct verification
or a verified low-rank update scores the shortlist. A good edge may
have been left out. To compare all eligible additions for effective
resistance, omit the screen and use ``numerics={'update': 'low_rank'}``.
This checks the winning score directly at each greedy step.

To optimize an estimated score directly, use the same
:ref:`trace estimator settings <trace-estimators>` as in ``evaluate``.
A probe screen only chooses the shortlist for exact scoring. A sampled
objective uses the estimator to compare the candidates themselves.

With the default ``verify="direct"``, an exhaustive search reports
``estimated_optimal`` and leaves ``optimal`` false if any objective or floor
used an estimate. A full spectrum, a full-rank sketch or a sample covering
the entire population counts as exact. Each trial lists its estimated
score names in ``estimated``.

For a spectral or probe objective, set
``numerics={"verify": "exact", "keep": 5}`` to :ref:`check finalists
<verify-estimates>`. Five is the default shortlist size. The baseline,
``after`` and replay use the full score. The original settings are in
``metadata["estimate_options"]``. Counts of ``verified`` and ``screened_out``
exclude the baseline. Candidates already scored exactly remain eligible
without using a verification slot. Each second evaluation counts toward
``max_evaluations``. Use exact floors on other measures. Do not combine
this option with another screen or a low-rank update.

Using too few eigenvalues can underestimate effective resistance. On a
connected graph with unit or positive conductances, use
``resistance_bounds(graph, k=16, rtol=0.01)`` from ``graph_tiger.indices``
for an interval whose width is at most 1% of its lower endpoint.
The starting rank includes zero and must fit the graph. Omit ``rtol``
to keep the rank fixed. Requesting a tolerance can require a full
dense solve. For natural connectivity, use ``natural_bounds(graph, k)``.
When two candidates' intervals overlap, increase the rank or compare
their full scores before ruling either one out.

See :ref:`how to score replacements <plan-12>` for a comparison
using the change in effective resistance.

.. _cut-index-definitions:

Measuring the damage from a cut
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A cut that strands one site and a cut that divides the network in
half can cost the same. Use the component count if the number of
pieces matters, or include the largest remaining size if a large
connected group can continue serving customers.

To count single points of failure, use ``bridges`` for links and
``articulation_points`` for sites. To compare larger cuts, consider
both the cost of the removal and the pieces it leaves behind.

For the five cut scores, let s be the number of removed vertices, c
the number of remaining components and L the largest remaining order.
These are exact scores on a nonempty graph of order n.

* ``edge_expansion`` minimizes boundary size divided by the smaller
  vertex count. It lies in [0, n − 1] with unit links and n ≥ 2.
  Strength replaces the boundary count. A singleton gives infinity.
* ``vertex_integrity`` minimizes s + L over all removals and lies in [1, n].
* For c ≥ 2, ``toughness`` minimizes s/c, ``scattering_number`` maximizes
  c − s and ``vertex_tenacity`` minimizes (s + L)/c. The first and last
  are nonnegative and at most n/2 on these cuts. Scattering can be
  negative and lies between −n and n.
* Without a separating cut, these last three values are respectively
  positive infinity, negative infinity and n − 1.

The direct ``cut_indices`` call returns the five unscaled values. In
``evaluate`` and ``optimize``, set
``measure_options={'vertex_integrity': {'normalized': True}}``
to divide vertex integrity by n. The scaled value lies in [1/n, 1].

Cut scores and spectral bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``cut_indices`` for exact cut scores on small graphs. For spectral
objectives, the bounds below give an interval for the full score.
The probe estimates let you compare candidate additions.

.. py:module:: graph_tiger.indices

.. tiger-api::

   graph_tiger.indices.cut_indices
   graph_tiger.indices.natural_bounds
   graph_tiger.indices.resistance_bounds
   graph_tiger.indices.resistance_estimates
