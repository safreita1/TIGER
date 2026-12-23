Package functions
=================

Use ``import graph_tiger as tiger`` to load a network, calculate a score,
choose a plan and evaluate the result. The package functions use the same
graphs, measures and models as the individual modules. Existing imports
continue to work.

Networks and measures
---------------------

* ``tiger.load_graph(graph_type, **options)`` returns a NetworkX graph.
  Use ``tiger.get_datasets()`` and ``tiger.get_generators()`` for lists of
  accepted names. See :doc:`api-graphs` for each generator’s arguments.
* ``tiger.get_measures(graph)``, ``tiger.get_attacks(graph)`` and
  ``tiger.get_defenses(graph)`` list names supported by a graph. Omit the
  graph for the default undirected list. Use ``target="node"`` or
  ``target="edge"`` to narrow the results.
* All six :doc:`discovery functions <capability-discovery>` accept
  ``details=True``. The result maps names to descriptions. ``directed``
  indicates support for directed graphs. ``required`` lists the arguments
  you need to supply. ``parameters`` also includes optional inputs.
  For attacks and defenses, ``parameter_locations`` maps each option
  to the functions that accept it. Measures and policies give the selected ``target``,
  all supported ``targets`` and ``edge_roles``. For policies, ``recalculate`` indicates
  whether you can update the ranking after each removal. Pass the same
  ``edge_fields`` you will use in the calculation. For instance, with
  conductances mapped, ``relative_conductance`` requires a common
  ``weight_bound`` for all links. For spectral measures,
  ``approximations`` lists supported :ref:`methods <trace-estimators>`.
  ``sampling_error`` and ``relative_error_bound`` indicate whether
  the measure supports these diagnostics.
* ``tiger.measure(graph, name, **options)`` returns a full-precision
  score. A node or edge measure returns a dictionary unless you specify
  a single ``node`` or ``edge``. By default, computation errors propagate.
  Use ``errors="coerce"`` to return ``None`` on timeouts and NetworkX
  errors. Invalid arguments still raise an error. See :doc:`api-measures`.

Counts and limits can be Python integers or NumPy integer scalars.
TIGER widens fixed-width numbers before arithmetic and comparisons,
including budgets, thresholds and minimum scores. This preserves the
value supplied. It cannot restore digits already lost when a value
was stored in a low-precision array. Numeric node identifiers remain
labels.

To compare two settings of one measure, give each result a distinct
label in ``metrics``. Here node 1 receives two edges and sends one.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.DiGraph([(0, 1), (2, 1), (1, 0)])
   assert tiger.measure(graph, "degree", node=1, direction="in") == 2
   metrics = {
       "incoming": {"measure": "degree", "node": 1, "direction": "in"},
       "outgoing": {"measure": "degree", "node": 1, "direction": "out"},
   }
   assert tiger.evaluate(graph, metrics=metrics).scores == {"incoming": 2, "outgoing": 1}

You can reuse one labeled measure for a calculation, a simulation
or an optimization objective. The label identifies the result. The
underlying measure determines which algorithms apply.

.. code-block:: python

   import math
   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(5)
   metric = {"resistance": {"measure": "effective_resistance"}}
   initial = tiger.measure(graph, metric)
   plan = tiger.optimize(graph, "add_edge", 1, minimize=metric,
                         numerics={"update": "low_rank"})
   result = tiger.evaluate(graph, plan)
   assert math.isclose(initial, 20)
   assert math.isclose(result.scores["resistance"], 10)

   simulation = tiger.simulate(graph, "attack", attack="degree",
                               attack_budget=1, trials=1, metric=metric)
   assert math.isclose(simulation.history()[0], initial)

Closing the path into a cycle halves its effective resistance. The
attack starts from the original path because optimization leaves the
input graph unchanged. Choose labels distinct from registered measures,
process outcomes, reducers and the reserved ``solver_`` prefix.

.. _package-replay:

Plans and scenarios
-------------------

``tiger.optimize(graph, action, budget, ...)`` returns a plan dictionary.
Choose one objective with ``maximize=`` or ``minimize=``. Both accept a
score name, a mapping from one name to its options, or a graph function
that returns a scalar. The existing ``objective`` and ``direction`` pair
works too. See :ref:`edge-monotonicity` for when TIGER issues a
``tiger.OptimizationWarning`` and leaves the budget unspent.

``tiger.evaluate(graph, plan)`` applies the actions to a copy of the graph,
then reports scores under the conditions used to select the plan.
Omit the plan to evaluate the original network. Pass ``metrics`` to
change the scores or ``scenarios`` to change the conditions. For random
outages, ``tiger.sample_failures(graph, count=1, trials=10, seed=7)``
returns ten :doc:`failure scenarios <api-failures>`.

For example, removing node 1 from a four-node path leaves one connected
pair. A new edge can connect all three surviving nodes, giving three pairs.
Setting ``scenarios=None`` evaluates the same plan with all four nodes present.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   path = nx.path_graph(4)
   plan = tiger.optimize(path, "add_edge", 1, maximize="reachable_pairs",
                         scenarios={"remove_nodes": [1]})
   assert plan["before"] == 1
   assert tiger.evaluate(path, plan).scores["reachable_pairs"] == plan["after"] == 3
   assert tiger.evaluate(path, plan, scenarios=None).scores["reachable_pairs"] == 6

Both objective formats default to the weighted mean across scenarios.
Pass ``aggregate="min"`` or ``aggregate="max"`` to select
an extreme. See :ref:`optimization-entry` for all search options.

Check ``plan["feasible"]`` before replay. A value of ``False`` means
TIGER ruled out every admissible plan. A value of ``None`` means the
search was inconclusive. Both cause ``evaluate`` to raise ``ValueError``.
To examine just the partial edits, pass ``{"actions": plan["actions"]}``
and supply the metrics and scenarios explicitly.

Replay uses the saved objective, scenarios, seed, trials and measurement
settings. Preserve node and edge order when reloading a graph. Supply a
seed to repeat random draws. A callback in a plan must remain available
in Python. The :ref:`module function <evaluation-entry>` uses the same
replay settings and returns a dictionary. The package function adds
helpers such as ``result.history()``.

.. _simulation-names:

Simulations and timelines
-------------------------

``tiger.simulate(graph, model, **options)`` runs one model and returns
the mean curve, including step zero. Use ``tiger.get_simulations(graph)``
for standalone models and ``tiger.get_simulations(graph, timeline=True)``
for processes accepted by ``tiger.start``. Omit the graph to list all names.
With ``details=True``, ``standalone`` and ``timeline`` give both options for each model.
``edge_roles`` describes the dynamics. Attacks, defenses and the recorded
measure can read additional weights. For ``coupled``, supply at least
one of the arguments in ``one_of`` (``dependencies`` or ``solver``).
Other timeline processes accept the same inputs optionally.
For ``linear_threshold``, pass ``threshold`` if the nodes lack that attribute.
For lateral movement on a single node, specify ``source``.

The table shows the score each model records by default in ``simulate``.
On a timeline, request that score with ``metrics="process"`` in ``evaluate``.
The result uses the name in the table, available as ``default_output`` in
discovery. For other built-in process scores, check ``outcomes``.

.. simulation-table::

In ``get_simulations(details=True)``, ``parameters`` lists the model inputs
and any standalone intervention options. With ``timeline=True`` it lists
the inputs to ``start``. Shared settings such as ``trials`` belong to
the experiment. Where present, ``aliases`` maps original model option
names to their preferred names.
For example, ``threshold`` controls linear threshold activation. Passing
it to ``independent_cascade`` raises ``ValueError`` even if you supply
the class default.

Use either spelling below. Supplying both for one option raises an error.
Use integers for counts and seeds, numbers for probabilities, and
``True`` or ``False`` for flags.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Original name
     - Meaning
   * - ``trials``
     - ``runs``
     - Number of independent simulation runs.
   * - ``transmission``
     - ``b``
     - Probability of transmission per infectious contact in SIS or SIR.
   * - ``recovery``
     - ``d``
     - Probability of recovery per step in SIS or SIR.
   * - ``initial_fraction``
     - ``c``
     - Fraction infected at the start of SIS or SIR.
   * - ``attack_budget``
     - ``steps`` or ``k_a``
     - Attack steps in Attack, or initial attack size in Defense and Cascading.
   * - ``defense_budget``
     - ``k_d``
     - Defense budget in Attack, Defense and Cascading.
   * - ``metric``
     - ``robust_measure``
     - Score recorded at each step in Attack, Defense and Cascading.
   * - ``attack_samples``
     - ``attack_approx``
     - Sample size for attack rankings that support sampling.

When you omit ``attack_budget``, a standalone attack attempts up to 50
removals and a cascade starts with up to 10. The limit is the number
of nodes for node attacks or the number of edges for edge attacks.
For example, a five-node path has four edges, so the default edge attack
attempts four removals. Asking for five explicitly raises an error.
Use ``attack_budget=1`` to trigger a single failure. A standalone defense
starts with zero attacks and zero defenses. Set both ``defense`` and
``defense_budget`` to protect nodes or change links. A positive budget
requires a method. The default attack method ranks nodes by degree.

For standalone attacks and defenses, ``requested_budget`` is the target
for the named intervention. Of the ``attempts``, ``blocked_count`` had
no effect and ``applied_budget`` took effect. A defense applies node
protection immediately and edge edits one per step. TIGER warns if
``steps`` is too short to finish the edits.

The result reports means across trials. Use ``keep_trials=True`` for
individual counts. Here both policies rank nodes by degree, so the
first two targets are protected and only the third is removed.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   result = tiger.simulate(nx.path_graph(6), "attack", attack="degree", attack_budget=3,
                           defense="degree", defense_budget=2, trials=2, keep_trials=True)
   assert result["attempts"] == 3 and result["applied_budget"] == 1
   assert result.trial(0)["blocked_count"] == 2

A zero budget gives a baseline with that intervention disabled. TIGER
checks policy names and betweenness sample counts even at zero, and warns
when you explicitly select a disabled policy. Use ``attack=None`` or
``defense=None`` to disable a policy without selecting a method.
For a standalone epidemic, set ``diffusion`` to ``"min"`` or ``"max"``
before specifying the :doc:`intervention method and budget <api-diffusion>`.

In SIS and SIR, use ``infected`` to supply the starting nodes instead of
``initial_fraction``. Each trial starts from the same nodes.

Pass ``timeline=events`` to ``tiger.evaluate`` or ``tiger.optimize`` when an
intervention or observation must happen at a particular time. Each helper returns
one event dictionary. List events in execution order.

* ``tiger.attack(method, budget=1, **options)`` and
  ``tiger.defend(method, budget=1, **options)`` apply a named policy.
  Use ``attack_samples`` for sampled node or edge betweenness attacks.
  Pass ``budget_rule`` to ``tiger.attack``. For weighted additions and
  rewiring, supply ``edge_attributes`` to ``evaluate`` or ``optimize``.
* ``tiger.decision(name="initial")`` marks where to apply a plan.
  Include exactly one slot when optimizing, even with a zero budget.
  A timeline evaluated without a plan can omit the slot.
* ``tiger.start(model, **options)`` initializes a process.
  ``tiger.advance(steps)`` moves the process forward by that many steps.

On a path, an infection starting at one end reaches one new node per
step when transmission is certain and no one recovers.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(4)
   events = [tiger.start("SIS", infected=[0], transmission=1, recovery=0),
             tiger.advance(2)]
   result = tiger.evaluate(graph, timeline=events, metrics=["process", "reachable_pairs"],
                           trace="graph")
   assert result.scores == {"infected_count": 3, "reachable_pairs": 6}
   assert result.history()[-1]["time"] == 2
   assert len(result.graph()) == 4

Here the infection spreads while all six node pairs remain connected.
Omitting ``metrics`` reports the largest connected component for this
timeline. Directed lateral movement defaults to ``reached``. Evaluating
a saved plan uses its objective.

You can also use ``maximize="process"`` or ``minimize="process"`` with a
decision on the timeline. All scenarios must have the same model score.
For different scores or a ``coupled`` process, choose a common metric
explicitly. An existing measure label or reducer named ``process``
retains its meaning.

For several timelines, pass ``scenarios=[{"timeline": events}, ...]``
in place of ``timeline``. See :ref:`timeline-results` for available
outcomes and how to record them.

Reading results
---------------

``tiger.evaluate`` and ``tiger.simulate`` return a ``tiger.Result``.
It behaves like a dictionary. ``result.scores`` and ``result["scores"]``
give the same final scores. For SIS the simulation curve counts infected
nodes, while for SIR it counts recovered nodes. With ``normalized=True``
the corresponding keys are ``infected_fraction`` and ``recovered_fraction``.
Influence models use ``active_count`` or ``active_fraction`` for the
active or tracked state. For attack, defense and cascade simulations,
the selected measure keeps full precision unless you request ``raw=False``.
Crucitti always reports network efficiency.

* ``result.case(i).scores`` gives the mean scores for scenario ``i``.
  ``result.trial(case=i, trial=j).scores`` gives the scores for one
  realization. Both work with a single trial and with repeated trials.
  The original dictionary keys remain available.
* ``result.history()`` returns the mean simulation curve. For evaluations,
  request ``trace=True`` and use ``result.history(case=0, trial=0)`` to
  read the first trial of the first scenario. Indices start at zero.
  You can omit an index when there is only one choice.
* ``result.graph(step=-1)`` returns the last graph saved with
  ``trace="graph"`` or ``trace="both"``. Use ``step`` for an index into the recorded frames
  and ``case`` and ``trial`` to select a run.
* ``result.standard_error`` gives the standard errors across trials for a
  single scenario, or an empty dictionary if unavailable. For multiple
  scenarios, read ``result.case(i).standard_error`` for each
  repeated experiment.
* ``result.plot()`` returns Matplotlib axes for the mean curve or the
  number of nodes in an evaluation trace. Use ``result.plot("process")``
  for the model score, or select a recorded outcome by name. To plot other
  measures, request :ref:`trace="metrics" <metric-history>` or ``trace="both"``.
  If you label a score ``nodes``, ``plot("nodes")`` selects that score
  and ``plot()`` still counts nodes. Supply ``case`` and ``trial`` as for
  history, and ``ax`` to reuse axes.

.. _trial-replay:

Repeating a trial
-----------------

An average can hide large differences between runs. With ``keep_trials=True``,
``simulate`` retains each curve and its seed. The default keeps only the
mean curve and summary statistics. For a finite final mean from at least
two trials, ``standard_error`` estimates the uncertainty in that mean.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(8)
   settings = dict(infected=[0], transmission=.6, recovery=.1, steps=12)
   result = tiger.simulate(graph, "SIR", trials=10, seed=7, keep_trials=True, **settings)
   print(result.scores, result.standard_error)

   run = result.trial(2)
   replay = tiger.simulate(graph, "SIR", trial_seed=run.seed, **settings)
   assert replay.history() == run.history()

Use ``seed`` to repeat the experiment. Use ``trial_seed`` alone to repeat
one trial with the same graph and settings. Seeds are integers from
0 through 4,294,967,295. Trial order is independent of worker count.

In a sampled cascade, all trials share the same initial loads and
capacities. The trial seed controls what happens after initialization.
Passing ``run.seed`` restores both draws. If you export the trial as
plain numbers, keep ``load_seed`` as well as ``seed``.

Here ``c=2`` estimates the initial loads from two source nodes. The
replay uses the same sources as the original run.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(8)
   settings = dict(c=2, attack="degree", attack_budget=1, steps=4)
   result = tiger.simulate(graph, "motter_lai", trials=3, seed=2, keep_trials=True, **settings)
   run = result.trial(1)
   replay = tiger.simulate(graph, "motter_lai", trial_seed=run["seed"],
                           load_seed=run["load_seed"], **settings)
   assert replay.history() == run.history()

``evaluate`` records each trial seed automatically. Replaying the entire
timeline repeats the random events leading up to the final score.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(8)
   model = dict(infected=[0], transmission=.6, recovery=.1)
   events = [tiger.start("SIR", **model), tiger.advance(12)]
   settings = dict(timeline=events, metrics="process", trace="metrics")
   result = tiger.evaluate(graph, trials=10, seed=7, **settings)
   run = result.trial(2)
   replay = tiger.evaluate(graph, trial_seed=run.seed, **settings)
   assert replay.scores == run.scores
   assert replay.history() == run.history()

   direct = tiger.simulate(graph, "SIR", seed=run.seed, steps=12, trials=1, **model)
   assert direct.scores == run.scores

A timeline trial includes every event. Its seed initializes the process,
which then draws its own simulation seed. For a timeline with just
``start`` and ``advance``, the last two lines compare the process with
a single standalone run using the same initial conditions. Use
``trial_seed`` to replay a trial through the function that recorded it.

For multiple scenarios, select the original scenario with ``scenarios=cases[i]``
and its seed with ``result.trial(j, case=i).seed``. To reproduce a sampled
measure on the same graph, pass the trial seed as ``seed`` to ``tiger.measure``.
