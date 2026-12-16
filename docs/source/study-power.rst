Electrical networks
===================

When a site fails, the **load sharing rule** determines how much extra
work each neighbor receives. Equal shares can overload small neighbors.
Routing more load to large neighbors can concentrate the next failure.
Compare both rules under three reserve margins.

**Can a different sharing rule prevent an overload?**

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

Comparison
----------

Use the full 4,941-site Western US grid. Assign one unit of initial
load per connection at each site. A reserve of 20% gives a site
with five connections capacity for six units. Test reserves of 20%,
50% and 100%.

Fail site 2553, the highest-degree site, and run local load sharing
for 60 rounds. The exponent ``beta`` controls each functioning
neighbor’s share of the failed site’s load. At each reserve, try 0
(equal shares), 1 (proportional to original degree) and 2
(proportional to original degree squared). Count the initial
failure in the total.

Results
-------

At **20% reserve**, equal sharing and degree weighting both lose
all 4,941 sites. Squaring degree leaves 140 sites working. At
**50% reserve**, the choice reverses. Equal sharing loses two sites,
degree weighting loses just the original site, and squared degree
loses thirteen. At **100% reserve**, all three rules prevent further
failures.

.. figure:: _extra/study-results/power.svg
   :alt: At 20% reserve, 4,801 to 4,941 sites fail. At 50% reserve the three failure counts are 2, 1 and 13. At 100% only the initiating site fails in all three runs.
   :align: center

   Each line spans three redistribution rules. The dot averages across those rules.

The range at each margin covers three different rules. It measures sensitivity to the rule. One initiating event cannot determine risk across the grid. This model redistributes graph load without solving electrical flow equations.

Can one round of delay change the outcome?
------------------------------------------

Now keep the reserve fixed and change the cascade model. Compare
equal local sharing (``beta=0``) with two routing models, Motter–Lai and Crucitti,
on the same 45 sites within two links of 2553.
The smaller network lets us recompute shortest paths after every
update. Its boundary excludes all connections to the rest of the grid.

Set reserve to 20%, remove 2553 and repair it either immediately
or after one update. With immediate repair all 45 sites remain in
service. The table follows the delayed repair. Counts at round one
include the repair itself.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Sites operating
     - Round 1
     - Round 6
     - Round 12
   * - Local sharing
     - 32
     - 0
     - 0
   * - Motter–Lai
     - 41
     - 41
     - 41
   * - Crucitti
     - 45
     - 45
     - 45

Under local sharing the repair arrives after load has already moved
and the losses continue. Motter–Lai has already removed four other
sites. Crucitti keeps overloaded sites online, so count alone could
miss a routing penalty. Here the mean inverse route length over
surviving pairs is 0.4022 under either schedule. The later routing
experiment divides this score by its intact value. All six traces report a stable state by round twelve.
Check the termination label and the period before assuming a flat
site count means stable service. The longer routing experiment below
illustrates variation in efficiency.

.. raw:: html

   <span id="earlier-experiments"></span>

How long does the cascade last?
-------------------------------

A rule that delays overloads can look effective at an early cutoff.
The first comparison allowed 60 rounds. To see how much the stopping
time matters, compare the same load sharing rules after 20 and 200
rounds. Then examine what changes when load follows routes across
the grid.

.. _cascades-beta-study:

.. raw:: html

   <span id="beta-study"></span>

.. _compare-beta-on-a-power-network:

How beta affects load sharing on a power grid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At a junction with several neighbors, ``beta=0`` shares load equally.
A positive ``beta`` gives more to neighbors with more connections.
Compare the number of failed sites with the amount of lost load.
A rule that saves more sites can still leave more work unserved.

.. raw:: html

   <div class="study-introduction" data-study="local-cascade-results"><p>The electrical-network dataset contains 4,941 nodes and 6,594 edges. We treat it as a topology: initial load is degree, not measured power demand, and capacity is 1.2 times initial load. The highest-degree node fails first. Only the redistribution preference β changes between the three runs.</p><p>The code follows 20 redistribution rounds and reads cumulative failed nodes and lost load separately. The three runs compare equal shares, weighting by degree and weighting by degree squared. Here, load is lost when a failed site has no functioning neighbor. The fields <code>shed_load</code> and <code>lost_load</code> record the same quantity.</p></div><details class="study-code" data-for-figure="local-cascade-results"><summary>Run the local-sharing comparison — code</summary><pre><code>import matplotlib.pyplot as plt
   from graph_tiger.graphs import graph_loader
   from graph_tiger.cascading import Cascading

   G = graph_loader("electrical")
   fig, axes = plt.subplots(2, 1, figsize=(8, 8))
   for beta in [0, 1, 2]:
       sim = Cascading(G, model="local_load_sharing", beta=beta, r=0.2,
                       attack="id_node", k_a=1, runs=1, steps=20, seed=7)
       sim.run_single_sim()
       for ax, field in zip(axes, ["failed", "shed_load"]):
           ax.plot([sim.sim_info[t][field] for t in range(21)], label=f"beta={beta}")
           ax.set_ylabel(field)
           ax.set_xlabel("Redistribution rounds")
           ax.legend()
   fig.tight_layout()
   fig.savefig("local-cascade.png", dpi=180)
   print("Saved local-cascade.png")</code></pre></details><figure class="study-figure" id="local-cascade-results"><a href="guide-results/cascades-local-failed.svg" target="_blank"><img src="guide-results/cascades-local-failed.svg" alt="Cumulative failed power-network nodes under equal and degree-weighted local sharing" loading="lazy"></a><a href="guide-results/cascades-local-shed.svg" target="_blank"><img src="guide-results/cascades-local-shed.svg" alt="Load that cannot be redistributed to functioning neighbors" loading="lazy"></a><figcaption>One high-degree node fails on the electrical network. The runs use a 20% reserve margin, exponents of 0, 1 and 2, and seed 7. Initial load equals intact degree, not measured electrical demand. Failed nodes and shed load are distinct outcomes. Shifting load toward hubs need not reduce either outcome. <a href="guide-results/cascades-local.csv">Run data (CSV)</a> · <a href="guide-results/cascades-local.json">Parameters and versions</a> · <a href="guide-results/run-guide-studies.py">Core study script</a> · <a href="reproducibility.html#core-rerun">Run instructions</a>. Select a plot to open it at full size.</figcaption></figure><p class="study-interpretation">By round 20, the number of failed nodes is 3,516 for β = 0, 3,714 for β = 1 and 3,459 for β = 2. The last setting looks best at this deadline, but all three curves are still rising. Does the ranking hold <a href="#completed-local">when the cascades finish</a>?</p><p>Each failed node passes on its load once. The weights use the degrees in the intact graph throughout the run. See <a href="references.html#ref-wei2012analysis">Wei et al. (2012)</a> for the degree-based rule.</p>

.. _cascades-completed-local:

.. raw:: html

   <span id="completed-local"></span>

.. _continue-to-completed-cascade-outcomes:

Cascade size after 20 and 200 rounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <div class="study-introduction" data-study="completed-local-results"><p>At round 20, some sites may still have load to redistribute. Run the same cases for up to 200 rounds to see how many more sites fail.</p><p>The code retains both failed-node and lost-load histories and checks whether any failed node remains to be processed. Completion requires an empty pending-failure queue and stable totals. The plots show the active portion of the runs; the downloadable CSV also retains their flat tails.</p></div><details class="study-code" data-for-figure="completed-local-results"><summary>Run the cascades to completion — code</summary><pre><code>from graph_tiger import graphs
   from graph_tiger.cascading import Cascading

   G = graphs.graph_loader(&quot;electrical&quot;)
   results = {}
   for beta in [0, 1, 2]:
       sim = Cascading(G, model=&quot;local_load_sharing&quot;, beta=beta, r=0.2,
                       attack=&quot;id_node&quot;, k_a=1, runs=1, steps=200, seed=7)
       sim.run_single_sim()
       results[beta] = {
           &quot;failed&quot;: [sim.sim_info[t][&quot;failed&quot;] for t in range(201)],
           &quot;lost_load&quot;: [sim.sim_info[t][&quot;lost_load&quot;] for t in range(201)],
           &quot;pending&quot;: len(sim.failed - sim.processed),
       }
       print(beta, "failed", results[beta]["failed"][-1], "lost load", sim.lost_load,
             "waiting to transfer", results[beta]["pending"])</code></pre></details><figure class="study-figure" id="completed-local-results"><a href="guide-results/local-complete-failed.svg" target="_blank"><img src="guide-results/local-complete-failed.svg" alt="Cumulative failures until all three local cascade runs stabilize" loading="lazy"></a><a href="guide-results/local-complete-shed_load.svg" target="_blank"><img src="guide-results/local-complete-shed_load.svg" alt="Lost load through completed local cascades" loading="lazy"></a><figcaption>Same electrical graph, initial degree attack, r=0.2 and seed 7 as the short run. Curves are displayed through stabilization; flat tails are retained in the CSV. <a href="guide-results/local-complete.csv">Data (CSV)</a> · <a href="guide-results/local-complete.json">Parameters</a> · <a href="reproducibility.html#extended-rerun">Rerun this study</a>.</figcaption></figure><p class="study-interpretation">Use the eventual totals to compare completed damage and the approach to those totals to compare timing. Two rules can produce different early trajectories yet fail the same number of nodes in the end.</p><p>The setting β = 2 still produces the fewest failures (4,801), leaving 140 nodes functioning. The apparent advantage of equal sharing over β = 1 disappears. Both eventually lose all 4,941 nodes. The last changes occur in rounds 34, 33 and 36 for β = 0, 1 and 2, respectively.</p>

.. _cascades-power-routing-study:

.. raw:: html

   <span id="power-routing-study"></span>

.. _compare-routing-models-on-a-power-grid-subnetwork:

Routing on a section of the power grid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p>Local sharing redistributes work to immediate neighbors. Rerouting can overload sites farther away. To compare routing rules on the 45 sites from the delayed repair study, leave the initial site down and vary the reserve margin.</p><p>Use the two-hop neighborhood of the highest-degree node in TIGER’s electrical-network dataset. This fixed selection gives 45 nodes and 71 connections. The smaller graph makes it feasible to recompute all shortest paths at each round. It excludes connections to the rest of the grid, so these results apply only to the 45 selected sites.</p><p>Nodes represent grid components and edges represent connections in the source topology. The dataset supplies neither operating demand nor line limits. Loads are shortest-path betweenness, all initial edge weights are one, and the spring layout is not a geographic map. The larger local-sharing studies on this page use the full 4,941-node network.</p><figure id="power-routing-network"><img loading="lazy" src="guide-results/power-routing-network.svg" alt="45-node empirical power-grid subnetwork; pink marks the initial attack" style="width:100%;height:auto"><figcaption>The same subnetwork and initial high-degree attack are used in all six runs. The initial failure is at site 2553, the center of the neighborhood.</figcaption></figure><div class="study-introduction" data-study="global-cascade-results"><p>Give each node a reserve of 20%, 50% or 100% above its original betweenness load. Compare the three margins within each model. Motter–Lai removes overloaded nodes; report the largest component divided by the original 45 nodes. Crucitti–Latora–Marchiori retains overloaded nodes but changes edge efficiencies; report weighted efficiency divided by its intact value.</p><p>The code applies the same initial attack and 200-round horizon to all six runs. It records retained connectivity for Motter–Lai and relative weighted efficiency for Crucitti. TIGER averages the latter over surviving nodes, so its denominator changes after the initial attack.</p></div><details class="study-code" data-for-figure="global-cascade-results"><summary>Run the routing-model comparison — code</summary><pre><code>import numpy as np
   import networkx as nx
   from graph_tiger import graphs
   from graph_tiger.cascading import Cascading

   power = graphs.graph_loader(&quot;electrical&quot;)
   center = max(power, key=power.degree)
   G = nx.ego_graph(power, center, radius=2)
   nx.set_edge_attributes(G, 1.0, &quot;weight&quot;)
   results = {}
   for model in [&quot;motter_lai&quot;, &quot;crucitti&quot;]:
       for r in [0.2, 0.5, 1.0]:
           sim = Cascading(G, model=model, r=r, attack=&quot;id_node&quot;, k_a=1,
                           runs=1, steps=200, seed=7)
           raw = np.asarray(sim.run_single_sim())
           baseline = sim.get_efficiency(G) if model == &quot;crucitti&quot; else len(G)
           results[model, r] = raw / baseline
           print(model, "reserve", r, "final fraction of baseline", results[model, r][-1])</code></pre></details><figure id="global-cascade-results"><img loading="lazy" src="guide-results/power-routing-motter_lai.svg" alt="Retained connectivity over 200 rounds for three Motter–Lai capacities" style="width:100%;height:auto"><img loading="lazy" src="guide-results/power-routing-crucitti.svg" alt="Relative weighted efficiency over 200 rounds for three Crucitti capacities" style="width:100%;height:auto"><figcaption>Exact routing calculations, one initial high-degree removal, 200 rounds, seed 7. These deterministic parameter comparisons have no uncertainty band. Step zero is already attacked.</figcaption></figure><p class="study-interpretation">At round 200, Motter–Lai retains 22.2%, 22.2%, 24.4% of original-node connectivity for r=0.2, 0.5, and 1. The corresponding Crucitti efficiency ratios are 24.0%, 25.0%, 26.5%. Compare capacities within a model, not percentages between these two different outcomes.</p><p>The last 20 Crucitti rounds span efficiency-ratio ranges of 0.0067, 0.0040, 0.0000. A nonzero range indicates continuing variation: a plotted endpoint is not automatically a steady state. More capacity does not by itself guarantee a better finite-time routing outcome.</p><p><a href="guide-results/power-routing.csv">Download all trajectories</a>, <a href="guide-results/power-routing.json">network selection and settings</a>, or the <a href="guide-results/run-cascade-guide-networks.py">complete figure runner</a>.</p>

To put a new link into service during a running cascade, follow :ref:`the timed Motter–Lai example <plan-05>`. It keeps capacities fixed and varies the intervention round.

Recreating the comparison
-------------------------

The command below reproduces the 60-round comparison and the delayed
repair study. The longer runs and routing figures have separate scripts
linked below the plots.

Extract the `study bundle <tiger-studies.zip>`_ as described in :doc:`case-studies`. Run the command from the extracted folder.

.. code-block:: console

   python studies.py results --full --study power

`Observations <study-results/power.csv>`_ · `Figure <study-results/power.svg>`_ · `Follow-up data <study-results/routing.csv>`_ · `Follow-up figure <study-results/routing.svg>`_ · `Settings <study-results/settings.json>`_ · `Sources <study-results/sources.txt>`_

**Related tutorials**  :doc:`tutorial-importance` · :doc:`tutorial-exposure` · :doc:`tutorial-cascades` · :doc:`tutorial-choose` · :doc:`tutorial-response`
