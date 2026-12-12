Choosing and evaluating plans
=============================

These examples require TIGER 0.9.0 or later. Install the package using
:doc:`installation` and download the scripts below. From a source checkout,
run ``python -m pip install -e .`` and then ``python examples/02_choose.py``.
All 13 scripts run offline on a CPU. The examples use simple undirected
graphs and leave the input unchanged. Unit weights are the default.

Use ``evaluate`` to report several outcomes for a fixed plan, a policy timeline
or the unchanged graph. Use ``optimize`` to select a plan for one scalar target.
The returned dictionary can be passed directly to ``evaluate``. The
:doc:`api-plans` page describes the inputs and result fields.

Using an empirical graph
------------------------

Plans require a simple undirected graph without self-loops. AS-733 includes
self-loops and the karate club data includes interaction counts. If the study
only asks whether a link exists, make a binary copy and keep the source data.
This example counts the 561 reachable pairs of club members. With AS-733,
the same projection drops the self-loops. The first AS-733 load needs a cache
or network access. Keep meaningful distances or conductances and specify
``weight`` and ``weight_kind`` for the supported weighted studies.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.graphs import graph_loader

   source = graph_loader("karate")
   graph = source.copy()
   graph.remove_edges_from(list(nx.selfloop_edges(graph)))
   nx.set_edge_attributes(graph, 1.0, "weight")
   print(evaluate(graph, metrics="reachable_pairs")["scores"])

The three search methods
------------------------

* ``ranked`` scores individual actions once, then checks each commitment.
* ``greedy`` scores the remaining choices again after every accepted step.
* ``joint`` compares feasible simultaneous sets within a bounded pool.
  A completed enumeration certifies the best set for that pool and objective.
  For simulated cases this claim applies only to the supplied realizations.

Use ``spend='exact'`` to require the full budget, even if gains plateau.
The default ``up_to`` permits an early stop. Check ``spent``, ``remaining`` and
``stop_reason`` before comparing results. Infeasible or incomplete spending
can change a comparison. Supply ``candidates`` to bound large searches.

Comparing an approximation with a full calculation
--------------------------------------------------

Use the same plan, outage and random seed for both reports. Here a protected
site faces a named attack before two rounds of spread. The three-source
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
       print(report["scores"])

.. image:: _extra/plan-results/selection.svg
   :alt: Initial tree and dashed additions. Ranked and greedy reach 1 while joint enumeration reaches 2.

:download:`Comparison data <_extra/plan-results/selection.csv>`.
Regenerate both files with ``python -m tests.experiments.optimization.plan_figures``.

1. Measure the same population
------------------------------

Remove site 1 from the four-site path. Of three surviving pairs, only one is reachable. Of six original pairs, one remains reachable. The two scores answer different questions. Try removing an endpoint instead.

.. literalinclude:: ../../examples/01_evaluate.py
   :language: python

:download:`Download 01_evaluate.py <../../examples/01_evaluate.py>`

2. Choose a set of three edges
------------------------------

Compare equal costs on one tree. Static ranking and greedy search each reach 1. Joint enumeration reaches 2. Change the budget to one and compare the methods again.

.. literalinclude:: ../../examples/02_choose.py
   :language: python

:download:`Download 02_choose.py <../../examples/02_choose.py>`

3. Pay for complete rewires
---------------------------

A replacement removes one edge and adds a nonedge. A fixed-endpoint replacement keeps a shared anchor. A degree-preserving swap reconnects two disjoint edges and costs two replacements. Two units buy two single edits or one swap. Try a budget of five with the default upper bound.

.. literalinclude:: ../../examples/03_rewire.py
   :language: python

:download:`Download 03_rewire.py <../../examples/03_rewire.py>`

4. Observe blocked decisions
----------------------------

Protect the highest-degree node before a named policy acts. The attempt is recorded and the protected node remains active. Reverse the operations to see the effect of timing.

.. literalinclude:: ../../examples/04_policies.py
   :language: python

:download:`Download 04_policies.py <../../examples/04_policies.py>`

5. Time an intervention
-----------------------

Initialize capacities at 120% of the original shortest-path load. Remove A and compare one new link at three different times with no intervention. Out of fifteen original pairs, the final reachable counts are 0, 10, 6 and 1. Only an advance operation moves time. Move initialization after the investment to study recalibrated capacities.

.. literalinclude:: ../../examples/05_timing.py
   :language: python

:download:`Download 05_timing.py <../../examples/05_timing.py>`

6. Run an epidemic comparison
-----------------------------

Use the existing process classes to compare SIS with SIR on the same seeded graph. The result contains the initial observation and 25 subsequent steps. Change the recovery probability and compare the final values. Then examine peak infection and final prevalence with a timed decision and ten trials. Compare the standard errors with a larger trial count.

.. literalinclude:: ../../examples/06_process.py
   :language: python

:download:`Download 06_process.py <../../examples/06_process.py>`

7. Check what screening misses
------------------------------

A first-order shortlist keeps three of the ten proposed edges. The best measured single edge is absent, and the verified winner loses about 0.236 in algebraic connectivity. Increase the shortlist size to ten. When the required eigenvalue is repeated, the screen falls back to the full pool.

.. literalinclude:: ../../examples/07_screen.py
   :language: python

:download:`Download 07_screen.py <../../examples/07_screen.py>`

8. Protect against alternative outages
--------------------------------------

Select one edge before the failed link is known. With the middle edge protected, the worse of the two cases retains half of the six original pairs. Compare the minimum with a probability-weighted mean. Use a fresh sample of failures to assess the selected plan.

.. literalinclude:: ../../examples/08_protect.py
   :language: python

:download:`Download 08_protect.py <../../examples/08_protect.py>`

9. Verify a spectral change
---------------------------

The improved selector follows the coupled ordering in Chan and Akoglu. For each ranked group it checks complete reconnections in stable order, accepting the first connected improvement above 1e-10. It refreshes the Fiedler vector after acceptance. Inspect estimated and measured gains in the returned metadata. This is a heuristic for increasing algebraic connectivity.

.. literalinclude:: ../../examples/09_verified_swaps.py
   :language: python

:download:`Download 09_verified_swaps.py <../../examples/09_verified_swaps.py>`

10. Buy upgrades under a cost limit
-----------------------------------

Which change delivers the most service for three credits? Compare exact
enumeration with a beam of two partial plans. A separate evaluation outage
tests whether the chosen investment still works. Each demand takes the
smallest capacity share on its path. This example has eight units of demand.

.. literalinclude:: ../../examples/10_portfolio.py
   :language: python

:download:`Download 10_portfolio.py <../../examples/10_portfolio.py>`

11. Repair an observed failure
------------------------------

List disruptions and decisions in execution order. The policy receives
only the observation. Restoring a failed link also restores its travel
time. The reducer reports the lowest number of links during each trial.

.. literalinclude:: ../../examples/11_observed_response.py
   :language: python

:download:`Download 11_observed_response.py <../../examples/11_observed_response.py>`

12. Screen a large candidate pool
---------------------------------

Pair sites at opposite ends of low Laplacian modes. Retire an edge on
the old path to keep the replacement connected. Compare the increase in
algebraic connectivity with the first-order estimate. For additions,
use shared random probes to filter the pool, then verify the winner.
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

13. Detect or interrupt spread
-------------------------------

One monitor can see an infection at its own site. The two possible sources
are unknown at installation time. A separate transmission block leaves
structural reachability unchanged.

.. literalinclude:: ../../examples/13_monitoring.py
   :language: python

:download:`Download 13_monitoring.py <../../examples/13_monitoring.py>`

Accuracy and historical comparisons
-----------------------------------

The ``miobi`` search is a verified variant of the
`MIOBI study <https://www.andrew.cmu.edu/user/lakoglu/pubs/14-sdm-miobi.pdf>`_.
For one edge addition or retirement it estimates shifted eigenvalues,
ranks by their log-sum-exp, checks up to five finalists directly and
refreshes all modes at each decision. Use the separate experiment scripts
to compare the historical retained-mode statistic. The full score in
TIGER uses the graph order in its normalization.

The verified ``edgerewire`` search adapts
`Chan and Akoglu's ordering <https://www.andrew.cmu.edu/user/lakoglu/pubs/16-DAMI-PKDD-rewiring.pdf>`_.
Use the generic searches for other objectives and rewire modes. The
ranking merges ordered pairs with a heap and skips equivalent sibling
leaves. It can still examine quadratically many pairs. Sparse factorization
memory depends on graph structure. Repeated Fiedler modes require a direct
search or a different proposal method.
Dense screening and the MIOBI variant support up to 2,000 sites.

For direct greedy resistance or spanning-tree comparisons, set
``numerics={'update': 'low_rank'}``. TIGER solves for the columns of the
complete signed edit on a grounded Laplacian, then verifies the leading
candidate directly. An unreliable or singular update triggers direct
rescoring. See ``metadata['updates']`` and ``metadata['fallbacks']``.

Migration and compatibility
---------------------------

Existing selection calls ``run_attack_method`` and ``run_defense_method``
still return their established lists and dictionaries. In ``Attack`` an
advance edge defense is completed before ranking. In ``Defense`` an edge
response is selected after disruption. A node defense blocks attempts.
Corrected sampling and ordering can change seeded histories. Use
``run_measure(..., raw=True)`` when comparing values close to a display
rounding threshold. Older figure conventions remain in :doc:`historical-figures`.

Oregon verification
-------------------

On the supplied Oregon-A and Oregon-B matrices, fresh selection reproduced
all 80 decisions from the earlier verified pilot. Algebraic connectivity
increased by 148.84% and 105.14% after 40 swaps. The corresponding printed
values in the paper were 95.90% and 61.09%. These comparisons use the
modified selector and do not establish an advantage on other graphs.

With the supplied archive available, run the following from the project
root. Choose a new output file. The runner verifies the input digest,
recomputes each score independently and checks every degree after each swap.

.. code-block:: console

   python -m tests.experiments.optimization.oregon_swaps "MIOBI Codes.zip" fresh-swaps.csv --scores scores.csv

:download:`Download the 80 verified step scores <_extra/plan-results/oregon-verified.csv>`.

The archive is optional. All 13 introductory scripts use public synthetic graphs.

Fourteen-graph comparison
-------------------------

The extended run selected 200 complete swaps per graph. Every swap
preserved degrees and required an increase in algebraic connectivity.
The independent replay rebuilt the inputs and checked all 2,800 moves.
The largest absolute score difference was below 3 × 10⁻¹⁴.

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
Run ``python -m tests.experiments.optimization.campaign_report`` to regenerate
the figure from the table. See ``tests/experiments/optimization/verified_campaign.py``
and ``tests/experiments/optimization/replay_campaign.py`` for fresh selection and
independent verification on separately supplied inputs.
