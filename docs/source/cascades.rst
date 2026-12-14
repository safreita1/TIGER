Cascading failures
==================

.. raw:: html

   <div class="tag">Guide</div><p class="lead">When a site fails, its work can shift to other sites and overload them in turn. Choose a model by asking where the work goes and whether an overloaded site fails or becomes less efficient. The power-network examples study routing and load sharing. They omit electrical power-flow physics.</p><p>For cascades in which people adopt or pass along messages, see <a href="influence.html">influence models</a>.</p>
   <div class="table-scroll"><table><thead><tr><th>Model</th><th>Load</th><th>Overload</th><th>Outcome</th></tr></thead><tbody>
   <tr><td><a href="references.html#ref-motter">Motter–Lai (2002)</a></td><td>Global shortest-path betweenness</td><td>Node fails</td><td>Retained connectivity</td></tr>
   <tr><td><a href="references.html#ref-crucitti">Crucitti–Latora–Marchiori (2004)</a></td><td>Most-efficient weighted paths</td><td>Incident edge efficiency degrades</td><td>Weighted network efficiency</td></tr>
   <tr><td><a href="references.html#ref-wei">Local load sharing: Wei et al. (2012)</a></td><td>Failed-node load moves to functioning neighbors</td><td>Overloaded recipients fail after the round’s transfers</td><td>Connectivity, failed nodes, and lost service</td></tr></tbody></table></div>

.. _cascades-local-rule:

.. raw:: html

   <span id="local-rule"></span>

.. _local-redistribution:

Local load sharing after a failure
----------------------------------

Start with the simplest case. In ``local_load_sharing`` a failed site can hand work only to its immediate neighbors. The other two models reroute traffic through the wider network.

**Initial load and capacity.** By default, node :math:`i` starts with one
unit of load per neighbor. Its original degree :math:`k_i` sets its initial
load, and the reserve margin :math:`r` determines its capacity. With the
default 20% margin, a node with five neighbors can carry six units.

.. math::

   L_i(0) = k_i, \qquad C_i = (1 + r)\,L_i(0)

For a weighted network, ``edge_fields={'strength': 'traffic'}`` replaces
degree with the sum of incident traffic in the initial load and sharing
rule. An explicit ``initial_load`` overrides the default loads.

**Sharing the load.** When node :math:`i` fails, it passes its current
load :math:`L_i` to its functioning neighbors :math:`N_i^+`. The default
``degree`` policy uses a nonnegative exponent :math:`\beta` (``beta`` in
Python) to control how much each neighbor's original degree matters.

Each neighbor :math:`j` receives a fraction of the load based on its degree
relative to the other functioning neighbors.

.. math::

   \Delta L_{i \to j} = L_i\,\frac{k_j^{\beta}}{\displaystyle\sum_{u \in N_i^+} k_u^{\beta}}

**How β changes the split.** The default value of zero gives every neighbor
an equal share. Increasing β favors higher-degree neighbors. Suppose two
neighbors with degrees 1 and 3 share eight units of load.

.. list-table::
   :class: support-table load-split
   :header-rows: 1
   :widths: 40 30 30

   * - Exponent :math:`\beta`
     - Load at degree 1
     - Load at degree 3
   * - 0 (equal shares)
     - 4
     - 4
   * - 1 (degree)
     - 2
     - 6
   * - 2 (degree squared)
     - 0.8
     - 7.2

If the degree-3 neighbor has six units of spare capacity, it can handle
the first two splits. The third overloads it by 1.2 units.

.. _cascades-local-allocation-policies:

.. raw:: html

   <span id="local-allocation-policies"></span>

Choose a local allocation policy
--------------------------------

Set ``allocation`` to choose how the model distributes the load. TIGER
adds up all transfers in a round before checking for overloads. A failed
node with no functioning neighbor loses its entire load. With a mapped
link ``capacity``, each transfer is capped and any excess also counts as
``lost_load``. These link limits differ from the receiving nodes’ capacities.
See :ref:`edge roles <weighted-plans>`.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 24 76

   * - Policy
     - How it divides the load
   * - ``degree``
     - Weight neighbors by their original degrees using :math:`\beta`.
       This is the only policy that uses ``beta``.
   * - ``greedy``
     - Fill the largest spare capacities first for each failed node.
       Split any remainder equally among its functioning neighbors.
   * - ``proportional``
     - Divide the load in proportion to spare capacity. Split it equally
       if no neighbor has spare capacity.
   * - ``max_flow``
     - Coordinate all failed nodes to fit as much load as possible within
       shared spare capacity. Split each node's remainder equally among
       its functioning neighbors.

.. _cascades-section-1:

.. raw:: html

   <span id="section-1"></span>

What spare capacity means
~~~~~~~~~~~~~~~~~~~~~~~~~

A recipient's spare capacity is the difference between its capacity
:math:`C_j` and its load :math:`L_j` at the start of the round, with a
minimum of zero. For a failed node :math:`i`, sum the spare capacity of its
functioning neighbors to get :math:`S`.

.. math::

   s_j = \max(0, C_j - L_j), \qquad S = \sum_{j \in N_i^+} s_j

**Proportional allocation** divides a failed node's load :math:`d` among
its :math:`q` functioning neighbors. Each neighbor receives the same
fraction of the load as its share of the total spare capacity. If that
total is zero, each receives an equal share.

.. math::

   x_j = \begin{cases}
     d\,s_j / S & \text{if } S > 0, \\
     d / q & \text{if } S = 0.
   \end{cases}

**Greedy allocation** fills each neighbor up to its spare capacity or
until no work remains. Ties follow the order in which nodes were added to
the graph. Each failed node sees the same pre-round loads, so two sources
can both count on the same spare capacity.

.. _cascades-section-2:

.. raw:: html

   <span id="section-2"></span>

Coordinating a whole round with maximum flow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each failed node :math:`i` supplies its load :math:`d_i` to a flow
network. The arc into that node and each arc from it to an eligible
neighbor have capacity :math:`d_i`. Each recipient has one arc to the
sink with capacity :math:`s_j`. This shared limit prevents two failed
nodes from using the same spare capacity twice.

Let :math:`f_{ij}` be the flow assigned in the first pass. The model
splits the remaining load :math:`u_i` equally among the :math:`q_i`
eligible neighbors. The total transfer includes both passes.

.. math::

   u_i = d_i - \sum_j f_{ij}, \qquad
   \Delta L_{i \to j} = f_{ij} + \frac{u_i}{q_i}

Overflow can still cause a failure. Maximum flow maximizes the load that
fits in the first pass, and tied solutions can lead to different later
cascades. TIGER uses NetworkX's Edmonds–Karp solver and inserts nodes and
transfer arcs in the original graph's node order. Record that order and
the NetworkX version to reproduce ties.

.. _cascades-section-3:

.. raw:: html

   <span id="section-3"></span>

Supply application loads and capacities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p><code>initial_load</code> and <code>capacities</code> are complete node-to-value dictionaries of finite nonnegative numbers. If you omit loads, TIGER uses the original degrees or the sum of incident strengths when mapped. If you omit capacities, TIGER applies the reserve margin to the initial loads. Explicit capacities bypass this margin. Inputs are copied and restored on reset. Existing node-defense options can still increase those capacities.</p><p><code>initial_failures</code> supplies an exact initiating set instead of attack selection; an empty list means no initiating failures. This option and the supplied load/capacity mappings apply to <code>local_load_sharing</code> only. The field <code>last_transfers[(i, j)]</code> reports the completed transfers of the latest redistribution round. <code>lost_load</code> is cumulative unserved work; <code>shed_load</code> remains a backward-compatible alias, including in older CSVs and figures. Neither is a deliberate shedding control.</p>

.. _cascades-allocation-single-example:

.. raw:: html

   <span id="allocation-single-example"></span>

One failed source: headroom and overflow
----------------------------------------

.. raw:: html

   <p>A failed node F hands work to recipients a, b, and c, initially carrying zero work and having capacities 3, 5, and 7. Run the same four policies with 12 and then 18 units displaced. The degree policy uses equal shares here. Dashed marks show spare capacity. A bar above its mark indicates an overload.</p><details class="study-code"><summary>Run the single-source comparison — code</summary><pre><code>import networkx as nx
   from graph_tiger.cascading import Cascading

   G = nx.Graph([(&quot;F&quot;, &quot;a&quot;), (&quot;F&quot;, &quot;b&quot;), (&quot;F&quot;, &quot;c&quot;)])
   policies = [&quot;degree&quot;, &quot;greedy&quot;, &quot;proportional&quot;, &quot;max_flow&quot;]
   allocations = {}
   for demand in [12, 18]:
       for policy in policies:
           sim = Cascading(G.copy(), model=&quot;local_load_sharing&quot;, allocation=policy,
                           initial_load={&quot;F&quot;: demand, &quot;a&quot;: 0, &quot;b&quot;: 0, &quot;c&quot;: 0},
                           capacities={&quot;F&quot;: demand, &quot;a&quot;: 3, &quot;b&quot;: 5, &quot;c&quot;: 7},
                           initial_failures=[&quot;F&quot;], beta=0, runs=1, steps=1)
           sim.run_single_sim()
           allocations[demand, policy] = [sim.last_transfers[&quot;F&quot;, n] for n in &quot;abc&quot;]
           print(demand, policy, "to a, b and c", allocations[demand, policy])</code></pre></details><div class="vis-grid"><figure><a href="guide-results/local-allocation-single-12.svg"><img src="guide-results/local-allocation-single-12.svg" alt="12 units: enough total headroom, but equal sharing overloads a" loading="lazy"></a><figcaption>12 units: enough total headroom, but equal sharing overloads a · <a href="guide-results/local-allocation-single-12.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/local-allocation-single-18.svg"><img src="guide-results/local-allocation-single-18.svg" alt="18 units: all policies assign the full load, despite insufficient headroom" loading="lazy"></a><figcaption>18 units: all policies assign the full load, despite insufficient headroom · <a href="guide-results/local-allocation-single-18.pdf">PDF</a></figcaption></figure></div><p>With 12 units, greedy gives (0,5,7) and proportional gives (2.4,4,5.6); both fit. Equal sharing gives (4,4,4), overloading a despite sufficient total headroom. The fixed-order maximum-flow solution gives (3,5,4); it is another feasible allocation, not the uniquely best one. With 18 units, greedy and maximum flow give (4,6,8), while proportional gives (3.6,6,8.4). All recipients overload for those three policies. Equal sharing gives (6,6,6), initially overloading only a and b—showing that maximizing the first-pass fit does not necessarily minimize failures.</p>

.. _cascades-allocation-shared-example:

.. raw:: html

   <span id="allocation-shared-example"></span>

Two failed sources: why coordination matters
--------------------------------------------

.. raw:: html

   <p>A has 5 units and can use U or V. B has 7 units and can use only U. The recipients start empty, with capacities 7 and 5. Arrows show permitted handoffs; their labels are the work actually transferred in one round. Gray nodes failed initially, orange indicates a new overload, and teal means functioning. All panels use the same positions, capacities, and initial failures.</p><details class="study-code"><summary>Run the shared-recipient comparison — code</summary><pre><code>import networkx as nx
   from graph_tiger.cascading import Cascading

   G = nx.Graph([(&quot;A&quot;, &quot;U&quot;), (&quot;A&quot;, &quot;V&quot;), (&quot;B&quot;, &quot;U&quot;)])
   policies = [&quot;degree&quot;, &quot;greedy&quot;, &quot;proportional&quot;, &quot;max_flow&quot;]
   trials = {}
   for policy in policies:
       sim = Cascading(G.copy(), model=&quot;local_load_sharing&quot;, allocation=policy,
                       initial_load={&quot;A&quot;: 5, &quot;B&quot;: 7, &quot;U&quot;: 0, &quot;V&quot;: 0},
                       capacities={&quot;A&quot;: 5, &quot;B&quot;: 7, &quot;U&quot;: 7, &quot;V&quot;: 5},
                       initial_failures=[&quot;A&quot;, &quot;B&quot;], beta=0, runs=1, steps=1)
       sim.run_single_sim()
       trials[policy] = {&quot;transfers&quot;: sim.last_transfers.copy(),
                         &quot;failed&quot;: sim.failed.copy(), &quot;load&quot;: sim.load.copy(),
                         &quot;lost_load&quot;: sim.sim_info[1][&quot;lost_load&quot;]}
       print(policy, "lost after one round", trials[policy]["lost_load"], "failed", sorted(sim.failed))</code></pre></details><div class="vis-grid"><figure><a href="guide-results/local-allocation-shared-degree.svg"><img src="guide-results/local-allocation-shared-degree.svg" alt="Equal sharing" loading="lazy"></a><figcaption>Equal sharing · <a href="guide-results/local-allocation-shared-degree.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/local-allocation-shared-greedy.svg"><img src="guide-results/local-allocation-shared-greedy.svg" alt="Greedy headroom allocation" loading="lazy"></a><figcaption>Greedy headroom allocation · <a href="guide-results/local-allocation-shared-greedy.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/local-allocation-shared-proportional.svg"><img src="guide-results/local-allocation-shared-proportional.svg" alt="Proportional headroom allocation" loading="lazy"></a><figcaption>Proportional headroom allocation · <a href="guide-results/local-allocation-shared-proportional.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/local-allocation-shared-max_flow.svg"><img src="guide-results/local-allocation-shared-max_flow.svg" alt="Coordinated maximum flow" loading="lazy"></a><figcaption>Coordinated maximum flow · <a href="guide-results/local-allocation-shared-max_flow.pdf">PDF</a></figcaption></figure></div><p>Greedy sends A’s 5 units to U, then B also sends its 7 units to U: U receives 12 against capacity 7 and fails. Proportional and equal sharing also overload U here. Maximum flow instead sends A’s 5 units to V and B’s 7 units to U, so neither recipient fails. No policy loses or discards work during this round. If B instead carries 9 units, even maximum flow must send U two units beyond its headroom; U then fails.</p><p>Download the <a href="guide-results/run-local-allocation-study.py">complete runner</a>, <a href="guide-results/local-allocation.csv">transfer data</a>, and <a href="guide-results/local-allocation.json">settings and figure hashes</a>. These small examples isolate allocation mechanics; they do not establish which policy is best for every application.</p>

.. _cascades-cascade-snapshots:

.. raw:: html

   <span id="cascade-snapshots"></span>

Watch failures propagate
------------------------

The allocation examples cover one round. The next example follows a failed node’s load as it causes further failures down a chain.

.. raw:: html

   <div class="study-introduction" data-study="cascade-state-results"><p>This four-node chain isolates a single mechanism: a failed node hands its entire workload to its functioning neighbor. It is an invented example with arbitrary work units, not measured grid demand. F fails initially. A and B cannot absorb the incoming work; C has enough capacity to stop the cascade.</p><p>The initial loads are (6, 2, 2, 1) and capacities are (6, 5, 8, 12) for F, A, B, C. Each snapshot follows one redistribution round. Pink nodes stay failed; their remaining workload is transferred in the next round. Lines show the original connections, not functioning service.</p></div><details class="study-code" data-for-figure="cascade-state-results"><summary>Run the chain example — code</summary><pre><code>import networkx as nx
   from graph_tiger.cascading import Cascading

   G = nx.path_graph([&quot;F&quot;, &quot;A&quot;, &quot;B&quot;, &quot;C&quot;])
   loads = dict(F=6, A=2, B=2, C=1)
   capacities = dict(F=6, A=5, B=8, C=12)
   sim = Cascading(G, model=&quot;local_load_sharing&quot;, allocation=&quot;degree&quot;, beta=0,
                   initial_load=loads, capacities=capacities,
                   initial_failures=[&quot;F&quot;], runs=1, steps=3)
   states = []
   for t in range(4):
       states.append(dict(round=t, failed=sorted(sim.failed),
                          load=sim.load.copy(), lost_load=sim.lost_load))
       if t &lt; 3:
           sim.run_local_load_sharing_step()
   for state in states:
       print(state)</code></pre></details><figure id="cascade-state-results"><img loading="lazy" src="guide-results/chain-cascade-0.svg" alt="Four-node chain after round 0 with loads, capacities, and failed nodes" style="width:100%;height:auto"><img loading="lazy" src="guide-results/chain-cascade-1.svg" alt="Four-node chain after round 1 with loads, capacities, and failed nodes" style="width:100%;height:auto"><img loading="lazy" src="guide-results/chain-cascade-2.svg" alt="Four-node chain after round 2 with loads, capacities, and failed nodes" style="width:100%;height:auto"><img loading="lazy" src="guide-results/chain-cascade-3.svg" alt="Four-node chain after round 3 with loads, capacities, and failed nodes" style="width:100%;height:auto"><figcaption>Read downward: F sends 6 to A; A sends 8 to B; B sends 10 to C. C finishes with 11, below capacity 12. All 11 initial units are accounted for, and no workload is lost.</figcaption></figure><p class="study-interpretation">The failed-node counts are 1, 2, 3, and 3. A stable count alone is not a stopping rule: B still has work to transfer after round 2. The cascade is complete after round 3, when every failed workload has been processed and no new overload remains. <a href="guide-results/chain-cascade.json">Download the states.</a></p>

.. _cascades-beta-study:

.. raw:: html

   <span id="beta-study"></span>

Compare beta on a power network
-------------------------------

On a line there was just one way forward. A junction has several
neighbors, so changing ``beta`` can now change which site fails next.
The power-network figures use TIGER 0.6.0. Compare the settings in
each caption before comparing your results with the archived curves.

The chain makes each transfer visible. On a larger network, compare how the same degree preference affects both the number of failures and the amount of unserved work.

.. raw:: html

   <div class="study-introduction" data-study="local-cascade-results"><p>The electrical-network dataset contains 4,941 nodes and 6,594 edges. We treat it as a topology: initial load is degree, not measured power demand, and capacity is 1.2 times initial load. The highest-degree node fails first. Only the redistribution preference β changes between the three runs.</p><p>The code follows 20 redistribution rounds and reads cumulative failed nodes and lost load separately. The three runs compare equal shares, weighting by degree and weighting by degree squared. Lost load is work with no functioning recipient, not another count of failed nodes.</p></div><details class="study-code" data-for-figure="local-cascade-results"><summary>Run the local-sharing comparison — code</summary><pre><code>import matplotlib.pyplot as plt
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

Continue to completed cascade outcomes
--------------------------------------

.. raw:: html

   <div class="study-introduction" data-study="completed-local-results"><p>To isolate the effect of the deadline, raise the limit from 20 to 200 rounds. Keep the graph, initial failure, capacities and β values fixed.</p><p>The code retains both failed-node and lost-load histories and checks whether any failed node remains to be processed. Completion requires an empty pending-failure queue and stable totals. The plots show the active portion of the runs; the downloadable CSV also retains their flat tails.</p></div><details class="study-code" data-for-figure="completed-local-results"><summary>Run the cascades to completion — code</summary><pre><code>from graph_tiger import graphs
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

.. _cascades-section-4:

.. raw:: html

   <span id="section-4"></span>

State and timing
----------------

Before comparing these local results with global rerouting, check which state the simulation records after each update.

.. raw:: html

   <p>Index 0 records the attacked state; indices 1 through <code>steps</code> record transitions. <code>failed</code> counts cumulative failures, <code>status</code> stores node loads in original node order, and <code>lost_load</code> records work that could not be passed to a functioning neighbor. Crucitti also records <code>edge_efficiency</code> and <code>overloaded</code>.</p><p>Use <code>run_single_sim()</code> to inspect that realization’s history immediately. <code>run_simulation()</code> averages output and resets state after every run, including the last.</p>

.. _cascades-motter-lai-equations:

.. raw:: html

   <span id="motter-lai-equations"></span>

Motter–Lai: reroute, then remove overloads
------------------------------------------

The `Motter–Lai model <references.html#ref-motter2002cascade>`_ uses
**betweenness** as a measure of load. On the intact graph :math:`G`, each
reachable pair of nodes contributes one unit of traffic, divided equally
among its shortest paths. A node carries only the traffic passing through
it. Source and destination nodes receive no credit for their own paths.

Let :math:`\sigma_{su}` count the shortest paths between nodes :math:`s`
and :math:`u`, and let :math:`\sigma_{su}(i)` count those passing through
:math:`i`. Sum over reachable, unordered pairs to get the initial load.
The reserve margin :math:`r` sets the fixed capacity.

.. math::

   B_i(G) = \sum_{s < u,\, s,u \ne i} \frac{\sigma_{su}(i)}{\sigma_{su}}

.. math::

   L_i(0) = B_i(G), \qquad C_i = (1 + r)\,L_i(0)

**After the attack**, let :math:`F(t)` contain all nodes that have failed
through round :math:`t`, including the initial failures at round zero.
Recompute loads on the surviving graph :math:`G(t)`. All overloaded nodes
fail together.

.. math::

   L_i(t+1) = B_i(G(t))

.. math::

   F(t+1) = F(t) \cup \{i \notin F(t) \mid L_i(t+1) > C_i\}

A node with zero initial betweenness has zero base capacity, so even a
small amount of rerouted traffic can overload it. The cascade stabilizes
when a round adds no failures.

.. _cascades-crucitti-equations:

.. raw:: html

   <span id="crucitti-equations"></span>

Crucitti: reroute through changing edge efficiencies
----------------------------------------------------

The `Crucitti model <references.html#ref-crucitti2004model>`_ starts
with the same betweenness loads and fixed capacities as Motter–Lai.
Overloaded nodes stay in the graph. Instead, their incident edges become
less efficient, which can divert traffic to other routes.

**Edge efficiency.** Each edge starts with efficiency one. At each round,
the load :math:`L_i(t)` and capacity :math:`C_i` determine a factor for
each endpoint. The smaller factor sets the new efficiency of the edge.

.. math::

   a_i(t) = \begin{cases}
     1 & \text{if } L_i(t) \le C_i, \\
     \dfrac{C_i}{L_i(t)} & \text{otherwise.}
   \end{cases}

.. math::

   e_{ij}(t+1) = \min\bigl(a_i(t), a_j(t)\bigr)

Each update replaces the previous efficiency, so an edge can recover
when the overload subsides. TIGER recomputes betweenness using the
reciprocal of each positive edge efficiency as the routing distance.
Edges with zero efficiency are unavailable for routing.

**Network efficiency.** Let :math:`n(t)` count functioning nodes and
:math:`d_{ij}(t)` be the shortest routing distance between two of them.
Network efficiency is the mean reciprocal distance over ordered pairs.

.. math::

   E(t) = \frac{1}{n(t)\,(n(t)-1)} \sum_{i \ne j} \frac{1}{d_{ij}(t)}

Unreachable pairs contribute zero. With fewer than two functioning nodes,
efficiency is zero. TIGER stops updating when consecutive edge efficiencies
agree within NumPy's default ``isclose`` tolerances (relative :math:`10^{-5}`,
absolute :math:`10^{-8}`) or the step limit is reached. Report the tolerances
and step limit because efficiencies can oscillate.

.. _cascades-power-routing-study:

.. raw:: html

   <span id="power-routing-study"></span>

Compare routing models on a power-grid subnetwork
-------------------------------------------------

.. raw:: html

   <p>Use the two-hop neighborhood of the highest-degree node in TIGER’s electrical-network dataset. This fixed selection gives 45 nodes and 71 connections. We use a small subnetwork so exact repeated routing calculations and its drawing remain easy to inspect. It is an induced topology: connections to the rest of the grid are excluded, so its results do not describe the full grid.</p><p>Nodes represent grid components and edges represent connections in the source topology. The data used here supplies neither operating demand nor line limits. Loads are shortest-path betweenness, all initial edge weights are one, and the spring layout is not a geographic map. The larger local-sharing studies on this page use the full 4,941-node network.</p><figure id="power-routing-network"><img loading="lazy" src="guide-results/power-routing-network.svg" alt="45-node empirical power-grid subnetwork; pink marks the initial attack" style="width:100%;height:auto"><figcaption>The same subnetwork and initial high-degree attack are used in all six runs. Node 2553 is attacked; the neighborhood was selected around node 2553.</figcaption></figure><div class="study-introduction" data-study="global-cascade-results"><p>Give each node a reserve of 20%, 50% or 100% above its original betweenness load. Compare the three margins within each model. Motter–Lai removes overloaded nodes; report the largest component divided by the original 45 nodes. Crucitti–Latora–Marchiori retains overloaded nodes but changes edge efficiencies; report weighted efficiency divided by its intact value.</p><p>The code applies the same initial attack and 200-round horizon to all six runs. It records retained connectivity for Motter–Lai and relative weighted efficiency for Crucitti. TIGER averages the latter over surviving nodes, so its denominator changes after the initial attack.</p></div><details class="study-code" data-for-figure="global-cascade-results"><summary>Run the routing-model comparison — code</summary><pre><code>import numpy as np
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


Routing only the trips that matter
----------------------------------

When demand is concentrated between a few terminals, all-pairs load can
hide a critical transfer station. Pass ``trips`` to Motter–Lai or Crucitti
to define demand by source, destination and amount. Here six units split
evenly between two routes. Losing site 1 sends all six through site 3,
whose capacity is only 3.6.

.. code-block:: python

   import networkx as nx
   from graph_tiger.cascading import Cascading
   from graph_tiger.evaluation import evaluate

   graph = nx.cycle_graph(4)
   trips = [(0, 2, 6)]
   sim = Cascading(graph, attack=None, trips=trips, r=.2)
   assert sim.load == {0: 0, 1: 3, 2: 0, 3: 3}
   events = [dict(start='motter_lai', trips=trips, r=.2),
             dict(remove_nodes=[1]), dict(advance=1)]
   report = evaluate(graph, scenarios=dict(timeline=events), trace=True)
   assert report['cases'][0]['trace'][-1]['failed'] == [3]

Only intermediate sites carry load. Unreachable trips contribute zero.
TIGER counts shortest paths per origin and distributes demand backwards
in proportion to those counts. This uses exact CPU routing. Sampling and
forced GPU execution are unavailable for selected trips. Omit ``trips``
to keep all-pairs routing. For a single chosen route and capacity limits
see :doc:`combinations`.
