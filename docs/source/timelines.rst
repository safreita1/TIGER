.. _events-and-observations:

Simulation timelines
====================

In a **timeline**, TIGER applies each event to the state left by the
previous one. Protection can prevent a removal only if it takes effect
before the removal attempt.

On the line 0–1–2, closing the middle station separates the other two.
Compare two timelines. The first protects station 1 before the attempted
closure. The second leaves it unprotected.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   closure = {'remove_nodes': [1]}
   guard = {'actions': [{'protected_nodes': [1]}]}
   for events in [[guard, closure], [closure]]:
       report = evaluate(nx.path_graph(3), metrics='reachable_pairs',
                         scenarios={'timeline': events}, trace=True)
       print(report['scores'], report['cases'][0]['trace'][-1]['blocked'])

Protecting the center blocks the removal and leaves all three pairs. Without protection there are no connected pairs. Neither sequence advances the clock.

.. _event-guide:

.. _timing-failures-and-responses:

Scheduling failures and repairs
-------------------------------

Use a fixed scenario for an outage that follows a plan. TIGER applies
the plan, then ``remove_nodes``, then ``remove_edges``. Use a timeline
to change that order, add repairs or let a process run between events.
Only ``advance`` moves the clock.

Each scenario can have a positive ``weight`` to represent its relative
likelihood. Choose either fixed outage keys or a ``timeline`` for each
scenario.

.. _process-start:

.. _what-changes-when-a-process-starts:

Changes during a simulation
---------------------------

Return to the :doc:`three-person chain <simulations>`. Start the infection
at person 0. This time, remove the contact between 1 and 2 after the
first round. Every contact transmits (``b=1``) and nobody recovers
(``d=0``). The ``start`` event initializes the infection, and each
``advance`` updates it using the contacts available at that time.
Restore the contact after round two with a ``repaired`` action.
Can person 2 catch the infection immediately when the link returns?

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   events = [{'start': 'SIS', 'infected': [0], 'b': 1, 'd': 0},
             {'advance': 1}, {'remove_edges': [(1, 2)]}, {'advance': 1},
             {'actions': [{'repaired': [(1, 2)]}]}, {'advance': 1}]
   report = evaluate(nx.path_graph(3), scenarios={'timeline': events},
                     metrics='infected_count', trace=True)
   counts = [row['outcomes']['infected_count'] for row in report['cases'][0]['trace']]
   print(counts)
   assert counts == [1, 2, 2, 2, 2, 3]

Six observations cover just three rounds. At the start there is
one infection. Round one infects person 1. Removing the link,
advancing through round two and repairing the link each leave the
count at two. Only round three transmits to person 2.

Choosing events and outcomes
----------------------------

The repair above was fixed in advance. We knew which link to
restore and when, so we put the repair directly in ``actions``.
To compare several plans at the same point in time, use a named
``decision`` event there. This marks when to apply the plan supplied
to ``evaluate`` or tested by ``optimize``.

For example, suppose we can protect one station before the middle
station closes. The plan must take effect before the closure.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(3)
   events = [tiger.decision("protect"), {"remove_nodes": [1]}]
   plan = tiger.optimize(graph, "protect_node", 1, maximize="reachable_pairs",
                         timeline=events)
   assert plan["before"] == 0
   assert tiger.evaluate(graph, plan).scores["reachable_pairs"] == 3

When the location of a failure is unknown, use ``observe`` to report the
damage and ``policy`` to choose a repair based on that report. The
:ref:`repair exercise <plan-11>` shows how the two functions work
together. The table shows what each event accepts and how it affects the
simulation.

.. list-table:: Timeline event reference
   :name: timeline-events
   :class: support-table
   :header-rows: 1
   :widths: 28 72

   * - Event key
     - Inputs and effects
   * - ``decision``
     - Mark when to apply the plan. Optimization and plan replay require
       one slot per timeline, even if no edit is selected. Match ``at``
       if supplied. A timeline without a plan can omit the slot.
   * - ``actions``
     - Apply a list of fixed edits here. Use several such events for a
       prescribed sequence before or after the search decision.
   * - ``remove_nodes``, ``remove_edges``
     - Supply node labels or endpoint pairs. Protection can block a
       scheduled outage as well as a named attack. Check the trace for
       ``failed`` and ``blocked`` before attributing a later failure to
       loss of support. Retiring an asset in a plan is a separate operation.
   * - ``attack``, ``defense``
     - Choose an :doc:`attack <api-attacks>` or :doc:`defense <api-defenses>`
       by name and set an optional ``budget``
       (default one). For betweenness attacks, ``attack_samples`` sets
       the number of sampled sources. An attack counts attempts by default. Set
       ``budget_rule='successes'`` to continue past protected targets where
       the ranking permits. With ``recalculate=True``, protected targets
       still contribute to rankings but cannot be tried twice in one event.
       Named attacks and defenses record ``requested_budget``, ``attempts``,
       ``blocked_count`` and ``applied_budget``. For attacks, ``blocked``
       lists protected targets and ``failed`` lists successful removals.
       Use ``failed_nodes`` and ``failed_edges`` to distinguish the two
       kinds of loss.
       Each node defense selects additional nodes. Earlier protections
       still count toward network rankings. Rewiring can only replace
       unprotected links. A budget that exceeds the available targets
       makes that sequence of events infeasible.
   * - ``start``
     - Initialize at most one process on the graph at this point. For a
       cascade, start before the trigger to keep pre-failure capacities.
       Add relays before starting a built-in process. Restore its original
       sites with ``repaired_nodes``. See :ref:`support-loss` for dependencies.
   * - ``advance``
     - Supply a nonnegative integer number of rounds after initialization.
       A stable or extinct state does not cancel later scheduled events.
   * - ``set_nodes``, ``set_edges``
     - Update operating, unprotected sites or links. Supply ``(v, attributes)``
       pairs or ``(u, v, attributes)`` triples with attribute dictionaries.
       Mapped fields must stay valid.
   * - ``degrade_nodes``
     - Supply ``(site, retained_fraction)`` pairs to reduce unprotected
       operating site capacities in a running cascade. Overloads are checked
       on the next advance.
   * - ``degrade``
     - Supply ``(u, v, retained_fraction)`` triples. Multiply existing
       capacities by fractions between zero and one. Protected edges
       retain capacity.
   * - ``observe``, ``policy``
     - An observation function receives a private graph copy. A subsequent
       policy gets only that observation and must return actions within an
       explicit ``budget``. The observation is consumed. Record the returned
       actions to replay the same response.

Use node labels from the input graph or relays already added to the
network. Outages, attribute changes and capacity reductions reject
unknown labels and edges with identical endpoints. An update to a
known asset that is offline or protected leaves it unchanged.

For outages drawn at random, :doc:`sample the cases <failures>` once
and reuse them when comparing plans. With ``asset="both"``, a single
draw can include nodes and edges. Insert the draw directly into the
timeline. TIGER processes node removals first and edge removals second,
recording both at the same time.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(5)
   outages = tiger.sample_failures(graph, asset="both", count=2, trials=4, seed=42)
   cases = [{"timeline": [tiger.decision(), outage]} for outage in outages]
   plan = tiger.optimize(graph, "protect_node", 1, maximize="reachable_pairs",
                         scenarios=cases)
   result = tiger.evaluate(graph, plan)
   assert result.scores["reachable_pairs"] == plan["after"]
   print(result.case(0).scores)

The plan protects the same node in all four scenarios. The overall
score averages the four results. The last line shows the score for
the first outage alone.

A decision before ``start`` can affect which initial conditions are
possible. In an independent cascade, the seed must still be present
when the process begins. The search below keeps node 0 as the seed
and removes node 1 to stop transmission beyond it.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(5)
   events = [tiger.decision(), tiger.start("independent_cascade", seeds=[0], probability=1),
             tiger.advance(4)]
   plan = tiger.optimize(graph, "remove_node", 1, minimize="process", timeline=events)
   assert plan["actions"][0]["removed_nodes"] == [1]
   assert tiger.evaluate(graph, plan).scores["active_count"] == 1

A timeline can change both the network and the state of a process.
Use ``metrics=["process", "reachable_pairs"]`` to track both. For SIS,
``process`` selects ``infected_count``. For SIR, it selects
``recovered_count``. See the :ref:`model scores <simulation-names>`
for the full list.

With ``trace="metrics"`` or ``trace="both"``, graph measures such as
``reachable_pairs`` start at the first event. The ``process`` score
begins at ``start``, including when you replay a plan. This distinction
matters for a cascade whose default score is itself a graph measure.
Request ``largest_connected_component`` by name to track it before the
cascade starts.

To track a different outcome, request it by name. For instance, in
local load sharing use ``lost_load`` to measure the demand that failed
sites could not transfer.

.. list-table:: Timeline models and useful outcomes
   :name: timeline-models
   :class: support-table
   :header-rows: 1
   :widths: 26 39 35

   * - ``start`` value
     - Initialization or update
     - Metrics to request
   * - ``SIS``, ``SIR``
     - Supply ``infected`` or a fraction ``c``, transmission ``b`` and
       recovery ``d``. One advance round is synchronous.
     - ``infected_count``, ``infected_fraction``, ``peak_infected``,
       ``recovered_count``, ``recovered_fraction``
   * - ``independent_cascade``, ``linear_threshold``
     - Supply ``seeds`` and probabilities or weights and thresholds.
       Keep required edge fields on newly added links.
     - ``active_count`` or ``active_fraction`` for the tracked state
   * - ``competitive_cascade``, ``voter``
     - Supply ``message_seeds`` or ``initial_state`` respectively.
       A voter step is one asynchronous update.
     - ``active_count`` or ``active_fraction`` for ``tracked_state``
   * - ``lateral_movement``
     - Specify a source, targets and access sets or use the :ref:`defaults <lateral-timeline>`.
       Each step visits at most one new site on the current graph.
     - ``reached``, ``compromised_count``, ``caught``
   * - ``motter_lai``
     - A nonnegative margin ``r`` fixes capacities. Subsequent node
       failures remove overloaded sites.
     - ``largest_connected_component``, ``operating_fraction``,
       ``reachable_pair_retention``
   * - ``crucitti``
     - Use ``r > 0``. Overloads change edge efficiencies and route costs.
     - ``network_efficiency`` for current sites,
       ``original_pair_efficiency`` for the starting population
   * - ``local_load_sharing``
     - Set ``initial_load``, ``capacities`` or a margin, and the allocation
       rule. Trigger with an outage event. Each failed site transfers once.
     - ``served_load``, ``pending_load``, ``lost_load``
   * - ``coupled``
     - Supply ``dependencies`` or a ``solver``. Both options can also
       accompany a built-in process on CPU.
     - Structural measures and named ``solver_`` outputs

These fractions use the nodes operating at the observation time.
If no nodes remain, the fraction is undefined (``None``).
``prevalence`` is another name for ``infected_fraction``.

.. _metric-history:

Recording measures over time
----------------------------

A final score tells you how much service remains. To see when it changed,
set ``trace="metrics"``. TIGER records the requested measures after each
event and each step of an advance. Include a decision event at the start
to record the intact graph before a failure. To inspect the graph
alongside each score, use ``trace="both"``.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(5)
   events = [tiger.decision(), {"remove_edges": [(1, 2)]}, {"remove_nodes": [0]}]
   result = tiger.evaluate(graph, timeline=events, metrics="reachable_pairs", trace="both")
   pairs = [frame["scores"]["reachable_pairs"] for frame in result.history()]
   assert pairs == [10, 4, 3]
   assert not result.graph(step=1).has_edge(1, 2)

The first failure splits the path into groups of two and three, leaving
one pair in the smaller group and three in the larger. Removing node 0
eliminates the remaining pair in the smaller group. The events occur in
order at the same time because no process steps elapse between them.

Use ``result.plot("reachable_pairs")`` to plot the scores. All trace
formats use event order on the horizontal axis when every event occurs
at the same time. Otherwise the axis shows process time.

Use ``result.plot("process")`` for the :ref:`model score <simulation-names>`.
With ``metrics="process"``, any trace format records the model's default
score. For example, Motter–Lai tracks the size of the largest component.
With ``trace=True`` or ``trace="graph"``, TIGER computes any other graph
measures you request only at the end.
Reducers run once on the complete history.

Detection and history
---------------------

A ``monitors`` action records the first observed infection, activation
or compromise. An observation is separate from the random event
that ends a lateral movement trial with ``caught``.
Request ``detected_at``, or ``detection_delay`` with a nonnegative ``miss``
penalty in ``measure_options``. Transmission blocks apply to epidemics,
influence and lateral movement. Cascade advances reject them. For a custom outcome
use ``reducers={'name': callable}`` and request ``'name'`` as a metric.
The reducer receives a trial history even when ``trace=False``.

**Comparing timelines with direct simulations.** A timeline gives you
control over event order. When matching it to a simulation class,
check what that class does at the start of a run.

* ``Attack`` applies edge defenses before ranking targets. Protected
  nodes stay in the ranking and can block a removal attempt.
  ``Defense`` protects nodes before removing targets, but selects edge changes
  after the attack and applies one per step.
* In ``Cascading`` a node defense doubles the selected capacities and
  leaves the trigger in place. For Crucitti and local load sharing, use
  a node attack if you choose an attack selector. Local load sharing
  also accepts ``initial_failures``. Only the direct class accepts
  ``legacy_redistribution``.
* ``LateralMovement`` returns the same arrival indicator as ``reached``.
  To reproduce a trial directly, pass its recorded seed to the class.
  Use timeline ``attack`` and ``defense`` events for interventions.
  The movement rule in ``method`` controls visits within the process.
* ``Diffusion`` returns infected counts for SIS and recovered counts for
  SIR. Use ``infected_count`` in both timelines to compare infections.
* To replay an uninterrupted influence process, pass the trial's recorded
  ``seed`` to ``Influence`` and call ``run_single_sim()`` on the same graph
  with the same initial conditions. Compare the curve with ``active_count``
  at each round. For the voter and competitive models, use the same
  ``tracked_state`` in both runs.

**Missing measurements.** A disrupted network can have no route between
two stations. Its diameter is then undefined. Suppose we measure
length in minutes with ``edge_fields={'distance': 'minutes'}``. If a
later repair opens a 3.5-minute route between the only two surviving stations, the two readings
are ``[None, 3.5]``. Direct attack, defense and cascade runs preserve this
gap. The mean at a step is ``None`` if any run lacks a value at that step.
Use ``average_inverse_distance`` when unreachable pairs should contribute zero.

A final overload can remove the last site. With the default
``disconnected='by_measure'``, request ``lost_load``, ``reachable_pairs``
and ``toughness`` together in a local load-sharing timeline. After all
pending load has been distributed, the lost load equals the initial total,
zero pairs remain and toughness is undefined. Check each entry in
``result['cases'][0]['status']`` before comparing scenarios. A disconnected
case with positive weight makes the mean effective resistance infinite
even when disconnection is very rare.

The :doc:`combined experiment <combinations>` schedules protection before
an outage and repair after an inspection. When protection blocks an
attack, the number of attempts can exceed the number of failures. That
difference affects :doc:`how we compare disruptions <disruptions>`.

.. rst-class:: practice

   **Practice**  :doc:`Scheduling interventions <tutorial-response>`
