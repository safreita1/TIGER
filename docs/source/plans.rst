.. _choosing-and-evaluating-plans:

Tutorials for choosing and evaluating plans
============================================

A **plan** describes changes to a graph, such as new links or protected
nodes. If you already know which changes to make, ``evaluate`` scores them.
If you have a budget but need to choose the changes, ``optimize`` searches
for a plan. You can then pass that plan to ``evaluate`` to see how it
performs under a different failure or on another measure.

These examples require TIGER 0.9.0 or later. Follow :doc:`installation`
to use the same environment for installation and execution. All 13
scripts run offline on a CPU. They use simple undirected graphs, leave
the input unchanged and assume unit weights unless a field is mapped.

* **From a checkout**, run ``python examples/01_evaluate.py`` from the
  directory containing ``setup.py``.
* **With an installed package**, `download all 13 tutorials (ZIP) <tiger-tutorials.zip>`_,
  extract the files, open a terminal in the extracted folder and run
  ``python 01_evaluate.py``. Each tutorial also has its own download.
  If your browser displays a script as text, use **Save link as** and
  keep the ``.py`` extension.

Start with the rail example. Then use :ref:`tutorials 1–3 <plan-01>` to
compare scores and budgets, :ref:`4–6 <plan-04>` to vary timing and
:ref:`7–9 <plan-07>` to check a decision. For capacity limits, repairs,
large searches or detection, jump to :ref:`10–13 <plan-10>`.
Run each file independently. A line beginning with ``assert`` checks
the expected answer and stays silent when it passes.
The :doc:`api-plans` lists the inputs and return fields.

Choosing two rail links
-----------------------

Seven stations lie on a single line, **A – B – C – D – E – F – G**.
You can build two of four proposed links before a closure. Suppose B, D
or F closes, each equally likely. Which two links keep the most pairs of
stations connected on average?

Each **scenario** removes one station. The **objective** counts unordered
pairs of stations that can still reach each other. Joint search compares
all pairs of proposed links, and the mean gives each closure equal weight.

.. code-block:: python

   import networkx as nx
   from graph_tiger.optimization import optimize

   line = nx.path_graph(list('ABCDEFG'))
   links = [('A', 'C'), ('A', 'E'), ('C', 'E'), ('E', 'G')]
   closures = [{'remove_nodes': [station]} for station in 'BDF']

   plan = optimize(line, action='add_edge', budget=2, candidates=links,
                   objective='reachable_pairs', direction='maximize',
                   scenarios=closures, aggregate='mean',
                   method='joint', spend='exact')

   print(plan['actions'][0]['added'])
   print(f"Mean connected pairs rose from {plan['before']:.2f} to {plan['after']:.2f}")
   assert plan['after'] == 15

With no new links, closing B leaves a lone station and a group of five,
so 10 pairs can communicate. Closing D leaves two groups of three,
giving 3 + 3 = 6 pairs. Closing F gives another 10. The baseline mean
is therefore (10 + 6 + 10) / 3. Six open stations can serve at most
6 × 5 / 2 = 15 pairs.

TIGER checks all six ways to choose two links. **A–E and E–G** raise the
average from **8.67 to 15 connected pairs**. A–E bypasses either B or D,
and E–G bypasses F. In every case, all six open stations can reach one
another. A joint plan stores both links in one action. The first print
reads its ``added`` list, and the second compares the same closures
before and after construction.

The three search methods
------------------------

The rail example compares complete sets of links. When the number of sets grows, you can trade certainty about the best set for fewer evaluations.

* ``ranked`` scores individual actions once, then checks each commitment.
* ``greedy`` scores the remaining choices again after every accepted step.
* ``joint`` compares feasible simultaneous sets within a bounded pool.
  A completed enumeration certifies the best set for that pool and objective.
  For simulated cases this claim applies only to the supplied realizations.

Use ``spend='exact'`` to require the full budget, even if gains plateau.
The default ``up_to`` permits an early stop. Check ``spent``, ``remaining`` and
``stop_reason`` before comparing results. Infeasible or incomplete spending
can change a comparison. Supply ``candidates`` to bound large searches.

Using an empirical graph
------------------------

The rail line already has one edge per connection. Real datasets can also record interaction counts and self-loops. Decide whether those details belong in the question before searching for a plan.

Plans require a simple undirected graph without self-loops. AS-733 includes
self-loops and the karate club data includes interaction counts. If the study
only asks whether a link exists, make a binary copy and keep the source data.
This example counts the 561 reachable pairs of club members. With AS-733,
the same projection drops the self-loops. The first AS-733 load needs a cache
or network access. Keep meaningful distances or conductances and specify
:ref:`edge_fields <weighted-plans>` to assign their roles.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.graphs import graph_loader

   source = graph_loader("karate")
   graph = source.copy()
   graph.remove_edges_from(list(nx.selfloop_edges(graph)))
   nx.set_edge_attributes(graph, 1.0, "weight")
   print(evaluate(graph, metrics="reachable_pairs")["scores"])

.. _plan-01:

.. _measure-the-same-population:

1. Count reachable pairs after a closure
----------------------------------------

When a station closes, should it still count in the denominator? Remove site 1 from the four-site path. Of three surviving pairs, only one is reachable. Of six original pairs, one remains reachable. Here the sole reachable pair is one hop apart, so mean inverse distance over survivors is 1/3. Retention uses the original population and is 1/6. If you close endpoint 0 instead, all three surviving pairs can communicate.
One trip takes two hops, so mean inverse distance becomes (1 + 1 + ½) / 3
and retention becomes 3 / 6. Change the expected values along with the closure.

.. literalinclude:: ../../examples/01_evaluate.py
   :language: python

:download:`Download 01_evaluate.py <../../examples/01_evaluate.py>`

.. _plan-02:

2. Choose a set of three edges
------------------------------

Two plans can keep the same pairs connected yet leave different bottlenecks.
Give each search the same six-node tree and a budget of three links.
The ten missing links yield 120 possible triples. The objective
is algebraic connectivity, the second-smallest eigenvalue of the graph
Laplacian (the diagonal degree matrix minus the adjacency matrix).
A narrow cut between two groups tends to keep this score small.
The second score, mean inverse distance, checks route lengths after selection.
It does not affect which links the search buys.
Ranking and greedy search both reach 1, while choosing the three edges
together reaches 2. The figure shows the links each method selects.

.. literalinclude:: ../../examples/02_choose.py
   :language: python

:download:`Download 02_choose.py <../../examples/02_choose.py>`

.. image:: _extra/plan-results/selection.svg
   :alt: Initial tree and dashed additions. Ranked and greedy reach 1 while joint enumeration reaches 2.

:download:`Comparison data <_extra/plan-results/selection.csv>`.
To regenerate the comparison, run
``python -m tests.experiments.optimization.plan_figures`` from the
checkout root. It writes ``selection.csv`` and ``selection.svg`` in
``docs/source/_extra/plan-results/``. The downloaded tutorial works
without the checkout.

.. _plan-03:

.. _pay-for-complete-rewires:

3. Compare edge rewiring rules
------------------------------

Suppose every new link must replace an old one. A **replacement** removes
one link and adds a previously missing link. A **fixed-endpoint**
replacement keeps one endpoint, such as moving link A–B to A–C.
A **degree-preserving** swap reconnects two links with four distinct
endpoints. For example, A–B and C–D can become A–C and B–D if both new
links are available. Each site keeps its original number of links.
Two replacement units buy two single edits or one complete swap.

Predict the last score before running the script. The eight-site path
has two ends of degree one and six internal sites of degree two.
Keeping these degrees and requiring connectivity leaves only another
path. The site order can change, but algebraic connectivity stays the
same. Here ``spend='exact'`` requires the swap even without a gain.
For a network where a swap can help, see :ref:`plan-09`.

.. literalinclude:: ../../examples/03_rewire.py
   :language: python

:download:`Download 03_rewire.py <../../examples/03_rewire.py>`

.. _plan-04:

4. Observe blocked decisions
----------------------------

Changing a network can also mean protecting a site without changing any
links. A **timeline** lists the events in execution order. On this star,
node 0 has four neighbors and every leaf has one. Both policies use
``id_node``, which ranks by initial degree, so both choose the node with the most neighbors. The first event protects 0. The second tries to remove it. The attempt is recorded and the protected node remains active. With ``trace=True``, inspect the two entries in the first case.
The second entry has ``blocked=[0]`` and no failure. All ten original
pairs remain connected.

.. literalinclude:: ../../examples/04_policies.py
   :language: python

:download:`Download 04_policies.py <../../examples/04_policies.py>`

.. _plan-05:

5. Time an intervention
-----------------------

Protection in tutorial 4 acts before damage. Can a new link still help
after a failure? Traffic between S and T normally uses either A or B.
Losing A sends more shortest routes through B, which may then overload.
A direct S–T link can relieve that pressure. In this Motter–Lai cascade, initialize capacities at 120% of the original shortest-path load. Remove A and compare one new link at three different times with no intervention. Out of fifteen original pairs, none remain reachable without the link. Adding it immediately saves 10 pairs, after one round saves 6, and after two rounds saves 1. The value ``None`` skips construction. A delay of zero builds immediately
after A fails. Only ``advance`` moves time, so the final advance uses the
rounds left out of five. The investment cannot bring back sites that
already failed. Read the four printed counts in delay order.

.. literalinclude:: ../../examples/05_timing.py
   :language: python

:download:`Download 05_timing.py <../../examples/05_timing.py>`

.. _plan-06:

6. Run an epidemic comparison
-----------------------------

A closure is permanent in the last example. In an epidemic, a site can
change state more than once. Here 72 people begin on a ring with four
contacts each. Rewiring with probability 0.12 introduces longer-range
contacts. The graph seed fixes this network, and the simulation seed
controls the random events on it. The first comparison runs
two epidemic models on one graph. In SIS, recovery restores susceptibility.
In SIR, recovery gives immunity. Both trajectories include step zero
and 25 updates, but the direct simulation reports **infected** people
for SIS and **recovered** people for SIR. Each final value is a mean count over ten runs. The parameter ``c``
sets the starting fraction infected, ``b`` the transmission probability
per infectious contact and ``d`` the recovery probability per round.
The two printed counts answer different questions.

The second experiment assigns a transmission probability to each contact.
People in the same group of 12 have a 12% chance of transmission per step.
Across groups the chance is 4%. Map the ``risk`` attribute to ``probability``
and omit the global ``b``. The integer quotient ``u // 12`` assigns
person ``u`` to a group. This experiment starts with person 0 infected.
After five SIS rounds, compare the unchanged graph with one new
contact between low-degree sites. TIGER calls this link-building policy
a ``defense``. Its effect on infection is an empirical question. The
new contact has a 4% transmission probability. Both cases continue for
20 rounds, using the same starting graph, trial count and seed.

Compare ``prevalence`` across the two printed rows. It is the mean
fraction infected at round 25. For ``peak_infected``, find the highest
infected count in each trial and then average those ten peaks. The
standard error for each mean is the trial sample standard deviation
divided by the square root of ten. A lower mean in ten trials alone
does not establish a protective effect. Repeat with more trials and
fresh seeds before drawing a conclusion.

.. literalinclude:: ../../examples/06_process.py
   :language: python

:download:`Download 06_process.py <../../examples/06_process.py>`

.. _plan-07:

7. Check what screening misses
------------------------------

Now return to the tree from tutorial 2 and buy just one link.
A **screen** uses a cheap estimate to decide which candidates deserve a full calculation. Here a first-order estimate of the change in algebraic connectivity keeps three of the ten proposed edges. Direct verification recomputes the true score for each finalist. The best measured single edge is absent, and the verified winner loses about 0.236 in algebraic connectivity. To test all ten, set ``keep`` to 10 and update the two assertions to expect equal scores and ten evaluations. When the required eigenvalue is repeated, the screen falls back to the full pool.

.. literalinclude:: ../../examples/07_screen.py
   :language: python

:download:`Download 07_screen.py <../../examples/07_screen.py>`

.. _plan-08:

8. Protect against alternative outages
--------------------------------------

A good choice for one outage can perform poorly in another. Select one edge to protect before the failed link is known. With the middle edge protected, the worse of the two cases retains half of the six original pairs. If the last link fails, three sites remain together and one is isolated,
leaving three pairs. Protecting the last link instead would expose the
middle link and leave just two connected pairs in the worst case.
The second call tests the chosen protection against 50 new single-link
failures. Its mean describes typical service under that sampling rule.
It can exceed the design minimum without any change to the plan.

.. literalinclude:: ../../examples/08_protect.py
   :language: python

:download:`Download 08_protect.py <../../examples/08_protect.py>`

.. _plan-09:

.. _verify-a-spectral-change:

9. Verify a degree-preserving swap with EdgeRewire
--------------------------------------------------

Tutorial 3 counted a swap as two replacements. Here ``budget_unit='swaps'``
pays for both replacements together. EdgeRewire searches for a pair of edges to swap while keeping every degree fixed. It looks for links between weakly connected groups. Its proposal order uses the Fiedler vector, an eigenvector associated with algebraic connectivity. The improved selector follows the coupled ordering in Chan and Akoglu. For each ranked group it checks complete reconnections in stable order, accepting the first connected improvement above 1e-10. It refreshes the Fiedler vector after acceptance. Inspect estimated and measured gains in the returned metadata. The estimate orders proposals. The verified gain is the actual change
after both edges move. Stopping at the first improvement can miss
a better swap.

.. literalinclude:: ../../examples/09_verified_swaps.py
   :language: python

:download:`Download 09_verified_swaps.py <../../examples/09_verified_swaps.py>`

.. _plan-10:

.. _buy-upgrades-under-a-cost-limit:

10. Balance travel time and capacity on a budget
------------------------------------------------

Which change serves the most passengers for three credits? Give each
link two weights. The ``distance`` role reads ``minutes`` to choose routes.
The ``capacity`` role reads ``seats`` to limit the passengers who can travel.
The trips request four seats from 0 to 2 and four from 1 to 3.
Both shortest paths use link 1–2, which has just two seats. The baseline
therefore serves only two passengers. Each candidate has a cost.
A capacity action adds seats to an existing link, while the bypass
creates a new route. The floor requires service for at least four passengers.

Start with exact enumeration, which checks all affordable combinations.
Then try beam search, which saves work by retaining only two partial
plans at each stage. Here both methods choose the bypass.
A one-minute bypass takes passengers off the shared link and raises
delivery from two to six of eight. Four passengers travel directly
from 0 to 2, and the two seats on link 1–2 now all go to passengers
headed for 3. A five-minute bypass with the same
seats attracts nobody because the existing route takes four minutes.
Now close link 2–3. The four passengers on the bypass can still reach
2, while nobody can reach 3. Only enumeration certifies the best feasible set in this pool. The script replays the last plan, selected by beam search.

.. literalinclude:: ../../examples/10_portfolio.py
   :language: python

:download:`Download 10_portfolio.py <../../examples/10_portfolio.py>`

.. _plan-11:

11. Repair an observed failure
------------------------------

The investment above was fixed before the outage. Here the repair depends
on which link failed. First compare the surviving graph with the original
line. Pass the missing links to a policy that can repair one. The policy receives
only the observation. Restoring a failed link also restores its travel
time. A reducer summarizes the history. Here it reports the lowest number of links during each trial. The final
diameter returns to eight minutes and retained efficiency to one.
Only the reducer reveals the temporary drop from four links to three.
The minimum across cases is taken separately for each result.

.. literalinclude:: ../../examples/11_observed_response.py
   :language: python

:download:`Download 11_observed_response.py <../../examples/11_observed_response.py>`

.. _plan-12:

12. Screen a large candidate pool
---------------------------------

When the list of possible repairs or additions is large, scoring every
option can dominate the cost of the study. Here we compare three questions.
Which replacement raises algebraic connectivity? Which reduces total
resistance? How well can a small sample estimate the gain from an addition?

To reduce the number of links to consider, use eigenvectors of the graph Laplacian to find sites on opposite sides of a weak connection. For each of three nonconstant modes, pair sites among the four
extremes at each end. For each proposed new link, consider retiring
up to three links along an existing shortest path. The new link closes
a loop so removing one link on that path preserves connectivity. Use the first-order estimate to rank the replacements, then measure the best gain among the five finalists. For additions,
use the same random test vectors (probes) to estimate the change in effective resistance for every link, then verify the winner.
The reported gain refers to a tested finalist. Other links can be better.
For the resistance comparison, ``resistance_decrease`` computes just the
change from the initial graph. It avoids two full eigendecompositions.

In a separate test on 19 graphs with 200 candidates each, the best edge
reached the five finalists on 7 graphs with 30 probes and 11 with 100.
The mean loss relative to the best available gain fell from 3.46% to
1.65%. On the 30,000-site small-world graph the 100-probe shortlist
missed 13.63% of the gain. These are single-seed results. Repeat with
several seeds or enlarge the shortlist when a missed winner is costly.
See :download:`the measured scores <_extra/plan-results/probe-quality.csv>`.

.. literalinclude:: ../../examples/12_spectral_shortlist.py
   :language: python

:download:`Download 12_spectral_shortlist.py <../../examples/12_spectral_shortlist.py>`

.. _plan-13:

.. _detect-or-interrupt-spread:

13. Reduce detection delay or interrupt spread
----------------------------------------------

Detecting an infection and stopping it are different objectives. One monitor can see an infection at its own site. An infection starts at either end of a five-site line. Install the monitor
before learning which end. With ``b=1`` and ``d=0`` the infection travels
one link per round. Score a missed detection as six rounds, longer than
the entire four-round observation window. Minimize the larger delay over
the two possible sources. The middle site detects either source within two rounds. A separate transmission block leaves
structural reachability unchanged. Starting from 0, blocking transmission
between 1 and 2 confines infection to two sites. All ten station pairs
can still use the physical links.

.. literalinclude:: ../../examples/13_monitoring.py
   :language: python

:download:`Download 13_monitoring.py <../../examples/13_monitoring.py>`

.. _plan-estimate:

Comparing an approximation with a full calculation
--------------------------------------------------

Screening reduces the number of actions scored. A different way to save work is to estimate the score itself. Compare the estimate with a full calculation before relying on it.

Use the same plan, outage and random seed for both reports. In this
wheel graph, site 0 connects to every other site. The degree attack
tries to remove that hub, but protection blocks the attempt. All
eight sites remain connected, so all 8 × 7 / 2 = 28 pairs can still
communicate. An infection then spreads for two rounds. The three-source
estimate applies only to vertex betweenness. All other scores use their
defaults. Passing an empty options dictionary explicitly resets the settings
inherited from a plan.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.wheel_graph(8)
   plan = {"actions": [{"protected_nodes": [0]}]}
   case = {"timeline": [{"decision": "before"}, {"attack": "id_node"},
                        {"start": "SIR", "infected": [1], "b": 1, "d": 1},
                        {"advance": 2}]}
   metric = "average_vertex_betweenness"
   for options in [{metric: {"k": 3}}, {}]:
       report = evaluate(graph, plan, metrics=[metric, "infected_count", "reachable_pairs"],
                         scenarios=case, measure_options=options, seed=17, trace=True)
       assert report["cases"][0]["trace"][1]["blocked"] == [0]
       assert report["scores"]["reachable_pairs"] == 28
       print("Sampled" if options else "Full", report["scores"])

Compare the two betweenness values first. Sampling only three starting
sites can change that estimate. The other two scores should agree because
the attack and the infection followed the same sequence both times.

.. _structural-scores:

Choosing a population and a structural score
--------------------------------------------

The first tutorial used a connected graph. On a disconnected graph the surviving, original and initially reachable populations can all differ.

Suppose a network starts with two separate links and one vertex then fails.
One of the three surviving pairs can communicate. Only one of the six original
pairs can communicate, and one of the two initially reachable pairs still can.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.Graph([(0, 1), (2, 3)])
   names = ['reachable_pair_fraction', 'reference_pair_fraction',
            'reachable_pair_retention', 'specified_pair_reachability']
   options = {'specified_pair_reachability': {'pairs': [(0, 1, 2), (2, 3, 1)]}}
   result = evaluate(graph, metrics=names, scenarios={'remove_nodes': [3]},
                     measure_options=options)
   assert list(result['scores'].values()) == [1/3, 1/6, 1/2, 2/3]

Use ``reference_efficiency_ratio`` to sum reciprocal distances over original
pairs, including newly reachable pairs, and divide by the original sum.
Added relays may carry paths but do not become reference endpoints.
The ratio can exceed one. A zero baseline is undefined. The existing
``retained_efficiency`` and ``reachable_pair_retention`` track initially
reachable pairs. Choose ``disconnected='by_measure'`` to keep all components.

Additional scalar objectives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To evaluate a particular site, route or community, choose one of the following scores. The :ref:`option table <score-options>` lists each key and the fields it expects.

Use these names with ``evaluate`` or ``optimize`` on simple undirected graphs
on CPU. Supply options under the metric name in ``measure_options``.
The classic ``get_measures()`` registry still lists the 17 standalone measures.

* ``binary_connectivity``, ``largest_component_fraction``, ``reachable_pair_fraction``
  and ``reference_pair_fraction`` return zero when the denominator is empty.
  A singleton is connected. Supply pairs or triples with nonnegative demand
  for ``specified_pair_reachability``. Missing endpoints contribute no service.
* ``disjoint_paths`` takes ``source``, ``target`` and ``kind`` of ``vertex`` or ``edge``.
  ``eccentricity`` takes a ``node`` and is undefined on a disconnected graph.
  For ``alternative_betweenness``, choose a ``node`` or ``edge`` and a route
  limit ``k``. See :ref:`sampled-alternative-betweenness` for the optional
  pair budget ``q``.
* ``vertex_score`` takes ``node`` and a ``kind`` of degree, eigenvector, katz,
  pagerank, harmonic, betweenness or core. Extra options go to NetworkX.
  ``edge_score`` takes an ``edge`` tuple and a ``kind`` of degree (endpoint
  sum minus two), product, sum, min, max or betweenness. A missing scored
  vertex or edge gives an undefined result.
* ``transitivity`` takes no options. For ``modularity``, supply ``communities``
  covering surviving vertices exactly once. For ``boundary_size`` or
  ``conductance``, supply a ``group``. Conductance divides by the smaller
  volume and is undefined if that volume is zero. Omit the group to
  minimize over all cuts with positive volumes.
* ``subgraph_size`` counts vertices. Supply ``k`` and a ``kind`` of core, shell,
  truss, vertex or edge. The last two give the largest nontrivial k-connected
  region. ``fault_tolerant_routes`` checks a ``hops`` diameter bound after up
  to ``failures`` vertex losses. A disconnected or empty remainder fails.
  Exhaustive conductance and route tests default to ``limit=16``.

For total effective resistance (the Kirchhoff index), low-frequency modes
capture broad bottlenecks. Random probes estimate the remaining contribution.
For a hybrid estimate, call
``graph_tiger.indices.resistance_estimates(graph, [], probes=32, modes=4, seed=7)``
on a connected graph with at least five vertices. The total combines
four computed nonconstant Laplacian modes with the residual trace estimate.
The edge scores still use the full projected solves. The default of zero
modes preserves the pure probe estimator. Use :ref:`approx-quality` to
compare approximate rankings with direct scores.

.. _sampled-alternative-betweenness:

Sampling pairs for alternative-path betweenness
-----------------------------------------------

Shortest-path betweenness gives no credit for a longer backup route. Alternative-path betweenness also counts participation in a chosen number of short, loopless routes. Sampling endpoint pairs can make this comparison practical on a larger network.

Use ``k`` to limit the number of shortest simple routes for each pair.
Use ``q`` to limit the number of pairs examined. Omitting ``q`` visits all
pairs. To rank every vertex in one pass, call the function directly. For
a single vertex or edge, pass its label and options through ``evaluate``
or ``optimize``.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.structure import alternative_betweenness

   graph = nx.powerlaw_cluster_graph(40, 2, 0.18, seed=2021)
   metric = 'alternative_betweenness'
   options = {metric: {'node': 0, 'k': 3, 'q': 78}}
   result = evaluate(graph, metrics=metric, measure_options=options, seed=7)

   # Reuse the trial seed to score all vertices on the same 78 pairs.
   trial_seed = result['cases'][0]['seed']
   scores = alternative_betweenness(graph, k=3, q=78, seed=trial_seed)
   print(sorted(scores, key=scores.get, reverse=True)[:10])
   print(result['scores'][metric], alternative_betweenness(graph, node=0, k=3))

With 40 vertices there are 780 unordered pairs. Sampling 78 uses 10% of
them. In 30 runs on this graph using direct seeds 2021 through 2050, the
median sampled top ten shared nine vertices with the full ranking. Other
graphs and route limits can give different results. Repeat across seeds
and rescore a selected plan with ``q`` omitted by explicitly passing
``measure_options={metric: {'node': 0, 'k': 3}}`` at replay. Otherwise
the plan retains its sampled settings. See :ref:`alternative-score-api`
for the estimator and edge convention.

.. _parallel-experiments:

Parallel experiments
--------------------

Once a small run gives the expected result, independent scenarios and candidate scores can run concurrently.

See :doc:`parallelism` for a per-operation CPU and GPU guide and
:doc:`combinations` for matching objectives, policies and simulations.

Start with ``n_jobs=1``, the default. For longer CPU experiments try two or
four workers. Use ``n_jobs=-1`` to use all CPUs available to the process.
This example checks that serial and parallel replay produce the same
case records and aggregate score.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   graph = nx.path_graph(12)
   cases = [{'remove_nodes': [v]} for v in (2, 5, 9)]
   settings = dict(scenarios=cases, aggregate='mean', seed=29)
   plan = optimize(graph, action='add_edge', budget=2, direction='maximize',
                   objective='reachable_pairs', n_jobs=2, **settings)
   report = evaluate(graph, plan, metrics='reachable_pairs', n_jobs=2, **settings)
   assert report == evaluate(graph, plan, metrics='reachable_pairs', **settings)
   print(plan['actions'], report['scores'])

Choose the level of work that fits the experiment.

* ``optimize`` scores independent candidates within a ranking or greedy
  step, a joint search or a beam layer. This includes MIOBI finalists.
  Dependent decisions, low-rank updates and EdgeRewire's ordered
  first-improvement checks stay sequential.
* ``evaluate`` distributes scenario and trial combinations. Within each
  combination, timeline events run in order. With one case and one trial,
  alternative-path betweenness can distribute pairs instead.
* ``simulation.run_simulation(n_jobs=4)`` distributes independent runs of
  attack, defense, cascade, diffusion and influence models. A constructor
  setting such as ``Diffusion(graph, runs=20, n_jobs=4)`` applies to later
  calls unless overridden. The caller renders the first run when requested.
  See :ref:`the epidemic example <plan-06>` for repeated stochastic trials.
* ``alternative_betweenness(graph, k=3, q=40, seed=7, n_jobs=2)`` distributes
  the selected pairs. Omitting ``q`` distributes all pairs.

Set ``n_jobs`` on each top-level call. Keep the same graph order, software
environment and seed for comparisons. Workers receive the same seeds and
the caller reduces results in submission order. Use a single BLAS thread
for numerical reference runs. Floating-point libraries can differ slightly
across environments.

Use ``backend='cpu'`` for parallel runs. See :ref:`native-threads` for how
TIGER limits numerical threads and how to configure your own dataset sweep.
Each worker needs memory for a graph and its computation.
Small tasks can take longer in parallel because the inputs must be copied.
Use serial execution for callbacks that depend on shared mutable state or
objects that cannot be serialized.

Accuracy and historical comparisons
-----------------------------------

The last examples checked a proposed edit by scoring it again. When comparing with published work, check the proposal rule, input graph and score definition as well.

To optimize natural connectivity by adding or removing edges, the ``miobi`` method uses a variant of the
`MIOBI study <https://www.andrew.cmu.edu/user/lakoglu/pubs/14-sdm-miobi.pdf>`_.
For one edge addition or retirement it estimates shifted eigenvalues,
ranks by their log-sum-exp, checks up to five finalists directly and
refreshes all modes at each decision. Use the separate experiment scripts
to compare the historical retained-mode statistic. The full score in
TIGER uses the graph order in its normalization. See
:ref:`miobi-reproduction` for the differences from the released code
and the unresolved discrepancy in Table 3.

The verified ``edgerewire`` search adapts
`Chan and Akoglu's ordering <https://www.andrew.cmu.edu/user/lakoglu/pubs/16-DAMI-PKDD-rewiring.pdf>`_.
Use the generic searches for other objectives and rewire modes. The
ranking merges ordered pairs with a heap and skips equivalent sibling
leaves. It can still examine quadratically many pairs. Sparse factorization
memory depends on graph structure. The initial graph needs a
simple Fiedler eigenvalue to rank proposals. If a verified improvement
produces a repeated Fiedler eigenvalue, TIGER keeps the swap. With budget
remaining, it stops with ``repeated_fiedler``. Use direct greedy search
when a unique ranking is unavailable.
Dense screening and the MIOBI variant support up to 2,000 sites.

For direct greedy resistance or spanning-tree comparisons, set
``numerics={'update': 'low_rank'}``. TIGER solves for the columns of the
complete signed edit on a grounded Laplacian, then verifies the leading
candidate directly. If the factorization fails, the residual is invalid or
the verified score disagrees with the estimate, TIGER scores the candidates
directly. Check ``metadata['updates']`` and ``metadata['fallbacks']`` to see
which path the search used.

.. _oregon-study:

Oregon verification
-------------------

To see how the modified EdgeRewire search affects a published comparison, start with two Oregon networks.

On the supplied Oregon-A and Oregon-B matrices, fresh selection reproduced
all 80 decisions from the earlier verified pilot. Algebraic connectivity
increased by 148.84% and 105.14% after 40 swaps. The corresponding printed
values in the paper were 95.90% and 61.09%. These comparisons use the
modified selector and do not establish an advantage on other graphs.

With the supplied archive available, run the following from the project
root. Choose a new output file. The runner verifies the input digest,
recomputes each score independently and checks every degree after each swap.

.. code-block:: console

   python -m tests.reproduction.edgerewire.oregon_swaps "MIOBI Codes.zip" fresh-swaps.csv --scores scores.csv

:download:`Download the 80 verified step scores <_extra/plan-results/oregon-verified.csv>`.

The archive is optional. All 13 introductory scripts use public synthetic graphs.

.. _campaign-study:

Fourteen-graph comparison
-------------------------

The next comparison extends the same degree and connectivity checks to fourteen networks.

The extended run selected 200 complete swaps per graph. Every swap
preserved degrees and required an increase in algebraic connectivity.
The independent replay rebuilt the inputs and checked all 2,800 moves.
Across the 2,814 initial and edited states, the largest absolute
score difference in the fresh replay was below 1.8 × 10⁻¹¹.

.. image:: _extra/plan-results/campaign.svg
   :alt: Across 14 graphs, verified gains at 40 swaps range from 35.6 to 486.8 percent.

The median gain at 40 swaps was 129.86%, compared with 65.46% for the
printed rows of Table 3. These are descriptive results for one modified
selector. The comparison uses largest components and binary undirected
links. The Airport input has 17,214 undirected links in its largest
component. Counting adjacency entries in the full graph gives different
totals. The historical solver, inputs and tie choices can affect gains.
The final scores in Table 5 use 200 swaps and are absolute values.

:download:`Download all checkpoints <_extra/plan-results/campaign.csv>`.
The public table gives graph sizes, the baseline, step 40, steps 99 and
100, steps 199 and 200 and elapsed seconds for selection with checks.
Run ``python -m tests.reproduction.edgerewire.campaign_report`` to regenerate
the figure from the table. See ``tests/reproduction/edgerewire/verified_campaign.py``
and ``tests/reproduction/edgerewire/replay_campaign.py`` for fresh selection and
independent verification on separately supplied inputs.

Migration and compatibility
---------------------------

If you already use the simulation classes, you can keep those workflows and adopt the planner only where you need a budgeted search.

Existing selection calls ``run_attack_method`` and ``run_defense_method``
still return their established lists and dictionaries. In ``Attack`` an
advance edge defense is completed before ranking. In ``Defense`` an edge
response is selected after disruption. A node defense blocks attempts.
Corrected sampling and ordering can change seeded histories. Use
``run_measure(..., raw=True)`` when comparing values close to a display
rounding threshold. Older figure conventions remain in :doc:`historical-figures`.
