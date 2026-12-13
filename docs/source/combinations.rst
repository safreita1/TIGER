Combining measures, policies and simulations
============================================

Use ``evaluate`` to score a fixed choice, ``optimize`` to select a choice
and a **timeline** to say when the choice takes effect. Search and replay
use the same evaluator. Use a simulation class directly when you want a
mean trajectory with its built-in attack or defense schedule.

.. list-table:: Starting points
   :class: support-table
   :header-rows: 1
   :widths: 32 36 32

   * - Question
     - Call
     - Result
   * - How connected is the current graph?
     - ``run_measure`` for one classic measure, ``evaluate`` for several
       metrics or additional objectives
     - One value, or a report with ``scores`` and ``cases``
   * - Which assets would a named policy select?
     - ``run_attack_method`` or ``run_defense_method``
     - Node or edge selections. An edge defense returns an edit dictionary.
   * - Which edits best meet a goal under a budget?
     - ``optimize`` with one scalar objective and a direction
     - A plan with actions, costs, before and after scores and search metadata
   * - How does a process respond to events?
     - ``evaluate`` with a timeline and ``trace=True``
     - Per-trial event histories, outcomes and stopping information
   * - How does a state change at every step?
     - ``run_single_sim`` or ``run_simulation`` on a configured simulation
     - One trajectory or a mean trajectory including step zero

A complete example
------------------

A **scenario** describes one sequence of events. A **trial** repeats that sequence with a fresh random draw. The two scenarios below each run three times. Search uses the mean across those six trials to choose one common plan.

A defender can protect one site after two epidemic rounds. A degree-based
attack then targets two sites. Choose protection for pair connectivity,
then report the infection peak as a second outcome. The two delays below
change when the attack occurs relative to protection.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   graph = nx.barbell_graph(4, 2)
   cases = []
   for delay in (0, 2):
       events = [{'start': 'SIS', 'infected': [0], 'b': 0.4, 'd': 0.2},
                 {'advance': 2}, {'decision': 'harden'}, {'advance': delay},
                 {'attack': 'id_node', 'budget': 2}, {'advance': 4 - delay}]
       cases.append({'timeline': events})

   settings = dict(scenarios=cases, aggregate='mean', trials=3, seed=29, n_jobs=2)
   plan = optimize(graph, 'protect_node', 1, 'reachable_pairs', 'maximize',
                   at='harden', method='joint', spend='exact', **settings)
   report = evaluate(graph, plan, metrics=['reachable_pairs', 'peak_infected'],
                     trace=True, **settings)
   assert report['scores']['reachable_pairs'] == plan['after']
   trial = report['cases'][0]['trials'][0]
   attack = next(row for row in trial['trace'] if 'attack' in row['event'])
   print(plan['actions'], report['scores'], attack['failed'], attack['blocked'])

Protection prevents explicit removal. A protected site can still become
infected. To interrupt transmission use ``blocked_nodes`` or ``blocked_edges``.
For a new assessment keep the plan fixed and supply fresh scenarios or seeds.
See :ref:`worker-settings` for how the two calls divide work.

.. _event-guide:

Timing, failures and responses
------------------------------

The example needs a timeline because the same action can have a different effect before and after an attack. Use a fixed scenario when only the final graph matters.

A fixed case applies the plan **before** ``remove_nodes`` and then
``remove_edges``. A timeline uses list order. Events at the same time
execute in that order. Only ``advance`` moves the clock. A case accepts
a positive ``weight`` in either form. Do not mix fixed outage keys and
``timeline`` in one case.

.. list-table:: Timeline event reference
   :name: timeline-events
   :class: support-table
   :header-rows: 1
   :widths: 28 72

   * - Event key
     - Inputs and effects
   * - ``decision``
     - Name the slot for the selected plan. Each case with a nonempty
       plan needs one slot. Match ``at`` if supplied. Use at most one slot
       per timeline.
   * - ``actions``
     - Apply a list of fixed edits here. Use several such events for a
       prescribed sequence before or after the search decision.
   * - ``remove_nodes``, ``remove_edges``
     - Supply node labels or endpoint pairs. The trace separates failed
       and blocked attempts. Retiring an asset in a plan is a different
       operation from failing it in an outage.
   * - ``attack``, ``defense``
     - Use a `named policy <parallelism.html#policy-devices>`_ and optional ``budget``
       (default one). An attack counts attempts by default. Set
       ``budget_rule='successes'`` to continue past protected targets where
       the ranking permits. A node defense protects future targets.
       An edge defense edits the current graph.
   * - ``start``
     - Initialize at most one process on the graph at this point. For a
       cascade, start before the trigger to keep pre-failure capacities.
       Add relays and restore sites before starting any process.
   * - ``advance``
     - Supply a nonnegative integer number of rounds after initialization.
       A stable or extinct state does not cancel later scheduled events.
   * - ``degrade``
     - Supply ``(u, v, retained_fraction)`` triples. Multiply existing
       capacities by fractions between zero and one. Protected edges
       retain capacity.
   * - ``observe``, ``policy``
     - An observation function receives a private graph copy. A subsequent
       policy gets only that observation and must return actions within an
       explicit ``budget``. The observation is consumed. Record the returned
       actions to replay the same response.

Use ``sample_failures`` for fixed counts, independent probabilities,
shared regimes or spatial footprints. Choose one sampling model. Groups
can encode common causes for nonspatial samples. A group budget counts
groups, and an overlapping failed asset appears once. Pass the resulting
list to both calls. Ten sampled cases and five trials per case mean fifty
realizations per evaluated plan.

.. _process-start:

What changes when a process starts
----------------------------------

The start event creates the state that later rounds will update. An epidemic tracks infection, an influence model tracks adoption, and a cascade tracks load. Choose an outcome that the selected process records.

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
     - ``infected_count``, ``peak_infected``, ``recovered_count``,
       ``prevalence``
   * - ``independent_cascade``, ``linear_threshold``
     - Supply ``seeds`` and probabilities or weights and thresholds.
       Keep required edge fields on newly added links.
     - ``active_count`` for the tracked state
   * - ``competitive_cascade``, ``voter``
     - Supply ``message_seeds`` or ``initial_state`` respectively.
       A voter step is one asynchronous update.
     - ``active_count`` for ``tracked_state``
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

A ``monitors`` action records the first observed infection or activation.
Request ``detected_at``, or ``detection_delay`` with a nonnegative ``miss``
penalty in ``measure_options``. Transmission blocks apply to epidemics and
influence, and are invalid during cascade advances. For a custom outcome
use ``reducers={'name': callable}`` and request ``'name'`` as a metric.
The reducer receives a trial history even when ``trace=False``.

**Direct simulation conventions.** ``Attack`` chooses any defense before
ranking targets. ``Defense`` applies the attack before an edge response and
applies edge changes one per step. Its node protection removes only
unprotected targets. A node defense in ``Cascading`` doubles selected
capacities and leaves the trigger in place. The direct Crucitti and local
models require a node attack when using an attack selector. Explicit
``initial_failures`` are available for direct local load sharing.
``legacy_redistribution`` is a direct cascade option only. Direct ``Diffusion``
returns infected counts for SIS and recovered counts for SIR. Use the
timeline metrics above to compare both models on the same outcome.

.. _search-numerics:

Choosing the search and its numerical options
---------------------------------------------

Once you can score a fixed plan, decide how much of the candidate pool to search. A method chooses actions, a screen narrows the pool, and an update reuses work from the previous graph.

Use a simple undirected graph without self-loops. Supply ``remove_node``,
``remove_edge``, ``add_edge``, ``rewire_edge``, ``protect_node``,
``protect_edge`` or ``portfolio``. A portfolio accepts explicit, costed
candidate dictionaries. See :ref:`costed-actions` for the action fields.

.. list-table:: Search combinations
   :name: search-combinations
   :class: support-table
   :header-rows: 1
   :widths: 26 38 36

   * - Method or option
     - Use with
     - Limits and interpretation
   * - ``ranked``, ``greedy``
     - Direct scoring on fixed graphs, cases or timelines, including
       custom scalar objectives and portfolios
     - Ranked orders the initial pool once. Greedy scores again after
       each accepted edit. Neither certifies the best set.
   * - ``joint``
     - Enumerate simultaneous sets or use ``solver='beam'``. Optional
       ``floors`` constrain each case's trial mean.
     - Only a completed exhaustive search can certify the best set in
       the supplied pool. Check ``metadata['optimal']``. Beam width
       limits partial sets.
   * - ``miobi``
     - Add or remove edges for ``natural_connectivity`` on up to 2,000
       nodes. No scenarios, metric options or additional screen.
     - The full-spectrum refresh and verification of up to five
       finalists follow the :ref:`documented variant <miobi-reproduction>`.
   * - ``edgerewire``
     - Connected graph, ``rewire_edge``, ``mode='degree_preserving'``,
       maximize ``algebraic_connectivity`` on the CPU
     - Uses its own proposals, connectivity check and verification.
       No custom pool, cases, reducers, metric options or largest-component
       projection.
   * - ``first_order`` screen
     - Greedy edge additions, removals or rewires for spectral radius,
       spectral gap, natural connectivity or algebraic connectivity
     - Up to 2,000 nodes. Set positive ``keep``. Ambiguous eigenspaces
       can lead to a full candidate scan.
   * - ``probes`` screen
     - Greedy edge additions on a connected CPU graph for effective
       resistance, spanning trees or log spanning trees
     - Use positive ``probes`` and ``keep``. The shortlist can miss the
       best candidate. Verify on a small exhaustive reference.
   * - ``low_rank`` update
     - Greedy CPU additions, removals or rewires for the same three
       resistance and tree objectives. Can follow probe screening.
     - Requires ``disconnected='by_measure'``. Check ``updates`` and
       ``fallbacks`` in the metadata. A direct check verifies the winner.

The last three options belong inside ``numerics`` and require unit graphs,
no scenarios and no per-measure options. For a first-order screen use
``numerics={'screen': {'method': 'first_order', 'keep': 5}}``.
To combine probes with a low-rank update use
``numerics={'screen': {'method': 'probes', 'probes': 32, 'keep': 5},
'update': 'low_rank'}``. To study a screened plan under outages, select it
on the original graph and pass the cases to a separate ``evaluate`` call.

A finite ``k`` under ``measure_options`` changes the objective itself for
supported measures. A screen changes which proposals receive a full score.
An update changes how a score is computed. For betweenness, ``k`` samples
source nodes, while the attack selector uses ``approx`` for sources and
``k`` for the number of targets. The alternative-path score uses ``k``
for routes and ``q`` for pairs. See `spectral truncation <measures.html#approximation-and-runtime>`_.

For a rewire choose ``replacement``, ``fixed_endpoint`` or
``degree_preserving``. One degree-preserving swap replaces two edges and
costs two by default. Use ``budget_unit='swaps'`` to count it once.
``spend='exact'`` requires the full budget. Check ``spent``, ``remaining``,
``after`` and ``stop_reason`` before interpreting a result. The default
``max_evaluations`` is 100,000. Restrict ``candidates`` before raising it.

.. _weighted-plans:

Weights, outages and replay
---------------------------

A larger edge value can mean a longer trip or a stronger connection. Specify the meaning before searching, then keep it fixed for the comparison. The table applies to explicit edge weights in the plan API.

.. list-table:: Interpreting a positive edge field with ``weight_kind``
   :class: support-table
   :header-rows: 1
   :widths: 24 76

   * - Interpretation
     - Supported examples
   * - ``distance``
     - ``diameter``, ``radius``, ``average_distance``, ``retained_efficiency``,
       ``detour_fraction`` and trip delivery
   * - ``strength``
     - ``spectral_radius``, ``spectral_gap``, ``natural_connectivity``
   * - ``conductance``
     - ``algebraic_connectivity``, ``pair_resistance``, ``effective_resistance``,
       ``number_spanning_trees``, ``log_spanning_trees``

Pass ``weight='minutes'`` or the actual field name. All edges need positive
finite values. Include one ``attributes`` dictionary per addition in a
portfolio or explicit rewire. Use direct search and the CPU. Named policy
events and process starts require a separate unit graph. Counts such as
``reachable_pairs`` still measure topology. A capacity field controls
flow or delivery and does not by itself specify route length.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.path_graph(4)
   nx.set_edge_attributes(graph, 2, 'minutes')
   moves = [{'added': [(0, 3)], 'attributes': [{'minutes': 1}]}]
   options = dict(metrics='diameter', weight='minutes', weight_kind='distance')
   assert evaluate(graph, **options)['scores']['diameter'] == 6
   assert evaluate(graph, {'actions': moves}, **options)['scores']['diameter'] == 3

* ``connectivity`` constrains each completed edit. ``preserve`` keeps
  previously connected survivors together and ``require`` demands one
  connected component. A later outage can still disconnect the network.
* ``disconnected`` controls observation. ``by_measure`` preserves each
  definition, ``raise`` rejects empty or disconnected states, and
  ``largest_component`` changes the observed population. Compare
  ``observed_nodes`` and ``reference_nodes`` in each trial.
* More than one case needs ``aggregate='mean'``, ``'min'`` or ``'max'``.
  Only the mean uses case weights. An undefined trial prevents aggregation
  for that metric. Search requires a finite baseline and skips candidates
  with undefined or nonfinite objectives. Inspect ``status`` and
  ``metadata['skipped']``.
* Replay on the original graph with the same node order. Pass scenarios,
  metrics and reducers again. Reuse the same seed for matched comparisons.
  A selected plan fixes its edits. Named policies are recalculated.
  Override ``measure_options`` explicitly when rescoring an approximate
  plan exactly. A new worker count changes execution only.

See :ref:`the first of thirteen downloadable studies <plan-01>` and :doc:`api-plans`
for signatures, action dictionaries and metric options.
