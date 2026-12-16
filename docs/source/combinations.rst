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

The graph has two four-node groups joined by a path through two more
sites. Infection starts at node 0. In each round an infected node can
infect a neighbor with probability ``b=0.4`` and recover with probability
``d=0.2``. Protection starts at round two. With zero delay the attack
follows immediately. With a delay of two it occurs at round four.
Advancing another ``4 - delay`` rounds brings both cases to round six.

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

Read the printed actions and scores first. The scores average three
trials for each of the two cases. The last two lists describe just
the first attack in the first trial. They separate removals that
succeeded from attempts that protection blocked.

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
     - Supply node labels or endpoint pairs. Protection can block a
       scheduled outage as well as a named attack. Check the trace for
       ``failed`` and ``blocked`` before attributing a later failure to
       loss of support. Retiring an asset in a plan is a separate operation.
   * - ``attack``, ``defense``
     - Use a `named policy <parallelism.html#policy-devices>`_ and optional ``budget``
       (default one). An attack counts attempts by default. Set
       ``budget_rule='successes'`` to continue past protected targets where
       the ranking permits. A node defense protects future targets.
       An edge defense edits the current graph.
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
   * - ``coupled``
     - Supply ``dependencies`` or a ``solver``. Both options can also
       accompany a built-in process on CPU.
     - Structural measures and named ``solver_`` outputs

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
returns infected counts for SIS and recovered counts for SIR by default.
See :doc:`simulation scales <api-simulations>` for population fractions,
weighted scores and the reference for Crucitti efficiency. Use the
timeline metrics above to compare both models on the same outcome.

**Missing measurements.** A disrupted network can have no route between
two stations. Its diameter is then undefined. If a later repair opens a
3.5-minute route between the only two surviving stations, the two readings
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

Screening and low-rank updates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single link change affects a small part of the network matrix. A
low-rank update reuses the calculation on the current graph to score
that change. A screen can save more time by discarding proposals early,
at the risk of excluding the best one. See :ref:`plan-07` for an example
where this happens and :ref:`plan-12` for a verified shortlist.

The two screens and the update in the table belong inside ``numerics``
and require a search without scenarios. For normalized natural connectivity,
MIOBI accepts ``weight_bound`` with mapped strengths. For normalized
``log_spanning_trees``, probe screening and low-rank updates accept
``weight_unit`` with mapped conductances. Use a common reference
for the intact graph and all candidates, including discarded proposals.
For :ref:`supported measures <measure-normalization>`, the divisor stays
fixed across edge edits of the same order. Low-rank updates scale the
change and verify the winner in the requested units.
For a first-order screen use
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

.. _weights-outages-and-replay:

Edge weights with edge_fields
------------------------------

A short rail link can carry heavy traffic yet have few seats left. Store
all three values on the link. Use ``edge_fields`` to say which quantity a
calculation should read. The keys are TIGER roles and the values are the
attribute names in your graph. One role works the same way as several. For runnable scripts see
:ref:`travel time and seats <plan-10>`, :ref:`per-contact transmission <plan-06>`
and :ref:`repairing a timed link <plan-11>`.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.measures import run_measure
   from graph_tiger.optimization import optimize

   graph = nx.Graph()
   graph.add_edge("A", "B", minutes=2, traffic=8, seats=3)
   graph.add_edge("B", "C", minutes=3, traffic=4, seats=5)
   fields = {"distance": "minutes", "strength": "traffic", "capacity": "seats"}
   assert run_measure(graph, "diameter", edge_fields={"distance": "minutes"}) == 5

   options = {"delivered": {"trips": [("A", "C", 6)]}}
   metrics = ["diameter", "delivered", "spectral_radius"]
   result = evaluate(graph, edge_fields=fields, metrics=metrics, measure_options=options)
   assert result["scores"]["delivered"] == 3

   plan = optimize(graph, "add_edge", 1, "delivered", "maximize",
                   edge_fields=fields, measure_options=options,
                   edge_attributes={"minutes": 1, "traffic": 6, "seats": 5})
   replay = evaluate(graph, plan, metrics=metrics, measure_options=options)
   assert replay["scores"]["delivered"] == plan["after"] == 5
   print("Before the bypass", result["scores"])
   print("After the bypass", replay["scores"])

Before the addition, the trip takes five minutes and the first link
limits delivery to three passengers. A faster direct link carries five.
Diameter measures the longest shortest trip over **all** pairs.
It falls from five minutes to three, even though A to C now takes
one minute. The spectral radius uses traffic on both graphs. A larger
value there reflects stronger interactions across the network.

If you get a missing-field error, inspect ``list(graph.edges(data=True))``.
A role on the left, such as ``distance``, must point to a stored name
on the right, such as ``minutes``. Check new links too. The optimizer
uses ``edge_attributes`` for candidate links and saves the chosen values
for replay. A hand-written addition needs its own ``attributes`` list.
For example, the new link above would be
``{'added': [('A', 'C')], 'attributes': [{'minutes': 1, 'traffic': 6, 'seats': 5}]}``.

.. list-table:: Which quantity does a method use?
   :header-rows: 1
   :class: support-table

   * - Role
     - Allowed values
     - Where it enters the calculation
   * - ``distance``
     - Positive
     - Shortest routes, distance statistics, harmonic centrality, betweenness
       including sampled alternatives, Motter–Lai load and pair service.
   * - ``strength``
     - Nonnegative
     - Adjacency spectra, degree sums, PageRank, eigenvectors, Katz, weighted
       clustering, boundary size, expansion, modularity, cut conductance,
       NetShield, NetMelt, NetGel and preferential policies. In
       :ref:`local load sharing <local-redistribution>`, incident strength
       replaces degree for the default initial load and the degree-based
       redistribution rule.
   * - ``conductance``
     - Positive
     - Laplacian spectra, electrical resistance, algebraic connectivity,
       weighted spanning trees, their bounds, estimates and signed updates.
   * - ``capacity``
     - Nonnegative
     - Delivery bottlenecks, upgrades, degradation and per-round limits on
       local load transfers. Node capacities remain a separate input.
   * - ``probability``
     - From zero to one
     - Per-contact SIS/SIR transmission, independent or competing cascades,
       and independent edge outages.
   * - ``efficiency``
     - Positive
     - Initial Crucitti efficiencies. Travel distance is the reciprocal of
       current efficiency. An overloaded endpoint reduces the initial value.
   * - ``cost``
     - Positive integer
     - With ``budget_unit='cost'``, pay for the new edges in an addition
       or rewire and the existing edges in a removal or protection.
       A portfolio uses its own explicit action costs.

Use the same mapping with ``run_attack_method``, ``run_defense_method``,
simulation constructors, ``evaluate`` and ``optimize``. Omit a role for its
usual model default. A literal attribute called ``weight`` is inert unless
mapped. Delivery and capacity events retain the conventional ``capacity``
attribute when no capacity role is supplied. A missing conventional
capacity leaves delivery unlimited on that link. Every explicitly named
field must be present on every edge, including new ones. Its value must
be finite and within the range of a Python float.

**Units and precision.** Use one unit per role across the original graph
and proposed links. TIGER widens fixed-width NumPy edge scalars before
summing paths or degrees. The input graph keeps its original attributes.
Use ``raw=True`` with ``run_measure`` when comparing small differences.
For example, doubling all conductances doubles algebraic connectivity
and halves effective resistance. Multiplying all strengths can change
natural connectivity nonlinearly. A truncated spectrum still omits modes
even when the retained eigenvalues are accurate.

**Topology.** Connected components, reachability, bridges, articulation
points, cardinality cuts, core numbers, transitivity, disjoint paths,
line-graph rankings and uniform random policies keep their graph definitions.
A zero-strength edge is still present. Remove it to disconnect its endpoints.
Weighted clustering is zero when all strengths vanish. For eigenvector
centrality, zero-strength edges transmit no influence. When power iteration
is slow, the default undirected calculation uses the leading eigenvectors
of the positive-strength components, retaining ties at the largest eigenvalue.
NetMelt and NetGel require the positive-strength links to connect every
vertex, with strong connectivity for a directed graph. Weighted tree totals sum products of conductances.
Cut conductance instead divides a strength boundary by the smaller volume.

**Processes.** Strength supplies linear-threshold contributions and relative
voter sampling weights. Local redistribution uses intact strengths in place
of degrees when supplied. The link limit caps each assigned transfer.
An undeliverable share becomes lost load. Use a scalar ``b`` or a mapped
probability for epidemics, and a scalar ``probability`` or a mapped probability
for influence. Message-specific competitive rates can be supplied as a
dictionary. Recovery ``d``, node thresholds and scenario ``weight`` retain
their own meanings. For individual edge outages, ``sample_failures`` reads
probabilities for independent draws or strengths for fixed-count sampling.

**Search and replay.** Supply ``edge_attributes`` as a constant dictionary
or a deterministic function ``(u, v) -> dict``. Explicit actions can instead
include one dictionary per added link in ``attributes``. TIGER saves selected
values in the plan. The evaluation result includes the resolved
``edge_fields`` mapping. Omit ``edge_fields`` during replay to inherit its mapping.
Changing that mapping, an active input value, or the node order invalidates
the plan. Reuse the same scenarios, callbacks and attribute function for
additional timeline defenses. Repairs restore the failed link's data,
including upgrades made before the outage. A NetGel defense requests
attributes only for eligible additions. A link awaiting repair is excluded.

Heterogeneous NetGel scores and weighted EdgeRewire swaps may require
enumerating the candidate pool. Restrict large searches or use a smaller
graph first. A screen can miss the best candidate even when the selected
score is checked directly. For device support see :doc:`parallelism`.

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


Where a shared shock lands
--------------------------

A short flooded section can close an entire road even if the midpoint
stays dry. Use ``edge_location='route'`` to measure the shortest distance
to the segment. To follow bends, pass ``routes`` keyed by endpoint pairs,
with complete coordinate sequences including both endpoints. Omitted
routes then use straight segments. Use a common Cartesian coordinate
system and the same length units throughout.

.. code-block:: python

   import networkx as nx
   from graph_tiger.failures import sample_failures, nearby_groups

   graph = nx.path_graph(3)
   positions = {0: (0, 0), 1: (10, 0), 2: (10, 5)}
   flood = sample_failures(graph, 'both', positions=positions, centers=[(1, 0)],
                           radius=.5, edge_location='route')
   assert flood == [{'remove_nodes': [], 'remove_edges': [(0, 1)]}]

   common = [('node', 0), ('edge', (1, 2))]
   groups = [[('node', v)] for v in graph] + [common]
   cases = sample_failures(graph, 'both', groups=groups, probability=[.1, .1, .1, .3],
                           trials=100, seed=19)
   print(nearby_groups(graph, size=2), cases[:2])

Each singleton represents a local fault. A hit to the last group removes
a site and a link together. Overlapping groups count each failed asset once.
For local groups, ``nearby_groups`` chooses the nearest unassigned sites
by hop count, staying within each connected component.

For an irregular footprint use ``polygon`` with ordered vertices of a
simple planar polygon in place of ``centers`` and ``radius``. Touching the
boundary counts. For a gradual hazard, replace ``radius`` with a function
of distance. The example assumes exposure decreases away from one center.
Fragility converts the exposure to a failure probability in [0, 1].

.. code-block:: python

   import math
   import networkx as nx
   from graph_tiger.failures import sample_failures

   graph = nx.path_graph(3)
   cases = sample_failures(graph, 'both', trials=50, seed=19,
                           positions={v: (v, 0) for v in graph}, centers=[(0, 0), (2, 0)],
                           edge_location='route', hazard=lambda d: math.exp(-d),
                           fragility=lambda asset, x: x if asset[0] == 'node' else .5*x)
   print(cases[:2])

.. _support-loss:

When one service depends on another
-----------------------------------

A pumping station can keep operating on backup power for one round.
A neighborhood needs the pump to remain online. Label sites by layer
when identifiers overlap. Keep support rules separate from travel links
so a power connection never becomes a shortcut for water.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   power, pump, district = ('power', 1), ('water', 1), ('water', 2)
   graph = nx.Graph([(pump, district)])
   graph.add_node(power)
   rules = [dict(target=pump, providers=[power], delay=1),
            dict(target=district, providers=[pump])]
   events = [dict(start='coupled', dependencies=rules),
             dict(remove_nodes=[power]), dict(advance=3)]
   report = evaluate(graph, metrics='reachable_pairs', scenarios=dict(timeline=events), trace=True)
   assert [e['failed'] for e in report['cases'][0]['trace']] == [[], [power], [], [pump], [district]]

All rules read the operating sites at the beginning of a round. Failures
take effect together at its end. A rule needs one live provider by default.
Set ``minimum`` to the required count, or pass a provider-to-supply dictionary
and a minimum total. Every rule on the same target must hold. A full round
with enough supply resets the delay. Restoration requires a repair action.
Protection blocks explicit outages. It does not supply missing inputs.

For a domain calculation, pass ``solver=solve`` on the start event. TIGER
calls ``solve(graph_copy, round_number)`` before each advance, starting at
round one. Return a dictionary with optional ``failed_nodes``, ``failed_edges``
and finite scalar ``outcomes``. The latest result is available with a
``solver_`` prefix. A solver sees the pre-round graph, while the trace
stores the post-round graph. Advance once more to recalculate after a repair.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   def solve(graph, step):
       value = nx.maximum_flow_value(graph, 0, 2, capacity='lanes')
       return {'outcomes': {'flow': value}}

   graph = nx.cycle_graph(4)
   nx.set_edge_attributes(graph, 3, 'lanes')
   events = [dict(start='coupled', solver=solve), dict(advance=1),
             dict(remove_edges=[(0, 1)]), dict(advance=1)]
   report = evaluate(graph, metrics='solver_flow', scenarios=dict(timeline=events))
   assert report['scores']['solver_flow'] == 3

This checks a flow bound. For pressure or electrical redispatch, connect
a domain solver with the appropriate physical equations and units.
Keep callbacks deterministic for replay. Use a fixed horizon for coupled
runs because support delays can change the next outcome on an unchanged graph.

Partial service and repair
--------------------------

A bridge can remain usable by cars while trucks take a detour.
To evaluate a single class, pass ``blocked_nodes`` and ``blocked_edges``
in the delivery options. Each call allocates capacity among its own trips.
Separate calls do not coordinate competition between classes.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.cycle_graph(4)
   nx.set_edge_attributes(graph, 1, 'minutes')
   nx.set_node_attributes(graph, 10, 'berths')
   events = [dict(set_edges=[(0, 1, {'minutes': 8})]),
             dict(set_nodes=[(3, {'berths': 4})])]
   trucks = dict(trips=[(0, 2, 6)], blocked_edges=[(1, 2)], node_capacity='berths')
   report = evaluate(graph, metrics=['reachable_demand', 'delivered'],
                     measure_options={'delivered': trucks}, edge_fields={'distance': 'minutes'},
                     scenarios=dict(timeline=events))
   assert report['scores'] == {'reachable_demand': 6, 'delivered': 4}

Site capacity applies to endpoints and intermediate stops. The bottleneck
limits each trip's proportional share. To reduce a cascade's internal
capacity use ``degrade_nodes``. Editing a site attribute alone leaves that
internal capacity unchanged. Repairing a site restores surviving links.
Independently failed links need their own repair. Transferred work stays
with its recipients. Recovered SIR sites retain immunity on return.
Other restored epidemic sites return susceptible. An influence site
keeps its state and misses propagation rounds while offline.
