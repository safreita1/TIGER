Cascading failures
==================

.. raw:: html

   <p class="lead">When a site fails, other sites may have to carry its load. If the extra work exceeds their capacity, they can fail too. The models below differ in where the load goes and what happens to an overloaded site. The power grid examples use a network model that omits the physics of electrical power flow.</p><p>For cascades in which people adopt or pass along messages, see <a href="influence.html">influence models</a>.</p>
   <p>When a station closes, can passengers reroute across the whole network, or must nearby stations absorb the crowd? For rerouting, choose between permanent site failure and temporary slowdowns. For a transfer to neighbors, start with local load sharing.</p>
   <div class="table-scroll"><table><thead><tr><th>Model</th><th>Load</th><th>Overload</th><th>Outcome</th></tr></thead><tbody>
   <tr><td><a href="references.html#ref-motter">Motter–Lai (2002)</a></td><td>Global shortest-path betweenness</td><td>Node fails</td><td>Retained connectivity</td></tr>
   <tr><td><a href="references.html#ref-crucitti">Crucitti–Latora–Marchiori (2004)</a></td><td>Most-efficient weighted paths</td><td>Incident edge efficiency degrades</td><td>Weighted network efficiency</td></tr>
   <tr><td><a href="references.html#ref-wei">Local load sharing: Wei et al. (2012)</a></td><td>Failed-node load moves to functioning neighbors</td><td>Overloaded recipients fail after the round’s transfers</td><td>Connectivity, failed nodes, and lost service</td></tr></tbody></table></div>

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _cascades-local-rule:

.. raw:: html

   <span id="local-rule"></span>

.. _local-redistribution:

Local load sharing after a failure
----------------------------------

In ``local_load_sharing``, only the immediate neighbors of a failed site
can take its load. The other two models reroute traffic across the network.

**Initial load and capacity.** By default, node :math:`i` starts with one
unit of load per neighbor. Its original degree :math:`k_i` sets its initial
load, and the reserve margin :math:`r` determines its capacity. With the
default 20% margin, a node with five neighbors can carry six units.

.. math::

   L_i(0) = k_i, \qquad C_i = (1 + r)\,L_i(0)

For a weighted network, ``edge_fields={'strength': 'traffic'}`` replaces
degree with the sum of incident traffic in the initial load and sharing
rule. On a directed graph, ``direction`` selects incoming (``"in"``),
outgoing (``"out"``) or all incident links (``"total"``, the default).
Load always moves along outgoing links. An explicit ``initial_load``
overrides the default loads.

How neighbors share load
~~~~~~~~~~~~~~~~~~~~~~~~

An equal split asks every neighbor to do the same work. A site with
many links may have more spare capacity, so it can be useful to give
it a larger share.

When node :math:`i` fails, it passes its current
load :math:`L_i` to its functioning neighbors :math:`N_i^+`. The default
``degree`` policy uses a nonnegative exponent :math:`\beta` (``beta`` in
Python) to control how much each neighbor's original degree matters.

Each neighbor :math:`j` receives a fraction of the load based on its degree
relative to the other functioning neighbors. If every eligible neighbor
has zero mapped strength, TIGER divides the load equally.

Beta and the distribution of load
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

.. _choose-a-local-allocation-policy:

Rules for sharing load
----------------------

The higher-degree neighbor just overloaded even though the other
neighbor might have room. If operators know how much each site can
still take, they can use that information when sharing the work.
Choose a rule with ``allocation``.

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

Whichever rule you choose, TIGER adds up all transfers in a round before
checking for overloads. A failed node with no functioning neighbor loses its entire load. With a mapped
link ``capacity``, each transfer is capped per round and any excess counts as
``lost_load``. These link limits differ from the receiving nodes’ capacities.
See :ref:`edge roles <edge-weight-roles>`.

.. _cascades-section-1:

.. raw:: html

   <span id="section-1"></span>

.. _what-spare-capacity-means:

Spare capacity
~~~~~~~~~~~~~~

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

.. _coordinating-a-whole-round-with-maximum-flow:

Allocating spare capacity with maximum flow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When several sites fail together, their neighbors may have to absorb load
from more than one source. **Maximum flow** finds how much work can fit
across the available neighbors without exceeding their spare capacity.

For example, two failed sites might each try to use the last five spaces
at the same neighbor. A joint allocation can send one site’s work
elsewhere if another eligible neighbor has room.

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

.. _supply-application-loads-and-capacities:

Setting node loads and capacities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p><code>initial_load</code> and <code>capacities</code> are complete node-to-value dictionaries of finite nonnegative numbers. If you omit loads, TIGER uses the original degrees or the sum of incident strengths when mapped. If you omit capacities, TIGER applies the reserve margin to the initial loads. Omit <code>r</code> when you supply capacities. Inputs are copied and restored on reset. Existing node-defense options can still increase those capacities.</p><p><code>initial_failures</code> specifies which nodes fail initially. Omit the attack method and budget when using this option. An empty list starts with no failures. This option and the supplied load/capacity mappings apply to <code>local_load_sharing</code> only. The field <code>last_transfers[(i, j)]</code> reports the completed transfers of the latest redistribution round. <code>lost_load</code> is cumulative unserved work; <code>shed_load</code> remains a backward-compatible alias, including in older CSVs and figures. Neither is a deliberate shedding control.</p>

.. _cascades-allocation-single-example:

.. raw:: html

   <span id="allocation-single-example"></span>

.. _one-failed-source-headroom-and-overflow:

One failure with three neighbors
--------------------------------

.. raw:: html

   <p>When node F fails, its three neighbors a, b and c start with no load and can carry 3, 5 and 7 units. Compare how the four rules divide 12 units of load, then repeat with 18. The degree policy uses equal shares here. Dashed marks show spare capacity. A bar above its mark indicates an overload.</p><details class="study-code"><summary>Run the single-source comparison — code</summary><pre><code>import networkx as nx
   from graph_tiger.cascading import Cascading

   G = nx.Graph([(&quot;F&quot;, &quot;a&quot;), (&quot;F&quot;, &quot;b&quot;), (&quot;F&quot;, &quot;c&quot;)])
   policies = [&quot;degree&quot;, &quot;greedy&quot;, &quot;proportional&quot;, &quot;max_flow&quot;]
   allocations = {}
   for demand in [12, 18]:
       for policy in policies:
           sim = Cascading(G.copy(), model=&quot;local_load_sharing&quot;, allocation=policy,
                           initial_load={&quot;F&quot;: demand, &quot;a&quot;: 0, &quot;b&quot;: 0, &quot;c&quot;: 0},
                           capacities={&quot;F&quot;: demand, &quot;a&quot;: 3, &quot;b&quot;: 5, &quot;c&quot;: 7},
                           initial_failures=[&quot;F&quot;], runs=1, steps=1)
           sim.run_single_sim()
           allocations[demand, policy] = [sim.last_transfers[&quot;F&quot;, n] for n in &quot;abc&quot;]
           print(demand, policy, "to a, b and c", allocations[demand, policy])</code></pre></details><div class="vis-grid"><figure><a href="guide-results/local-allocation-single-12.svg"><img src="guide-results/local-allocation-single-12.svg" alt="12 units: enough total headroom, but equal sharing overloads a" loading="lazy"></a><figcaption>12 units: enough total headroom, but equal sharing overloads a · <a href="guide-results/local-allocation-single-12.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/local-allocation-single-18.svg"><img src="guide-results/local-allocation-single-18.svg" alt="18 units: all policies assign the full load, despite insufficient headroom" loading="lazy"></a><figcaption>18 units: all policies assign the full load, despite insufficient headroom · <a href="guide-results/local-allocation-single-18.pdf">PDF</a></figcaption></figure></div><p>With 12 units, greedy gives (0,5,7) and proportional gives (2.4,4,5.6); both fit. Equal sharing gives (4,4,4), overloading a despite sufficient total headroom. The fixed-order maximum-flow solution gives (3,5,4); it is another feasible allocation, not the uniquely best one. With 18 units, greedy and maximum flow give (4,6,8), while proportional gives (3.6,6,8.4). All recipients overload for those three policies. Equal sharing gives (6,6,6), initially overloading only a and b—showing that maximizing the first-pass fit does not necessarily minimize failures.</p>

.. _cascades-allocation-shared-example:

.. raw:: html

   <span id="allocation-shared-example"></span>

.. _two-failed-sources-why-coordination-matters:

Two failures with a shared neighbor
-----------------------------------

.. raw:: html

   <p>Node A can send its 5 units of load to U or V. Node B can send its 7 units only to U. Both neighbors start empty. U can take 7 units and V can take 5. Each arrow marks a possible transfer. Its label gives the amount transferred in one round. Gray nodes failed initially, orange indicates a new overload, and teal means functioning. All panels use the same positions, capacities, and initial failures.</p><details class="study-code"><summary>Run the shared-recipient comparison — code</summary><pre><code>import networkx as nx
   from graph_tiger.cascading import Cascading

   G = nx.Graph([(&quot;A&quot;, &quot;U&quot;), (&quot;A&quot;, &quot;V&quot;), (&quot;B&quot;, &quot;U&quot;)])
   policies = [&quot;degree&quot;, &quot;greedy&quot;, &quot;proportional&quot;, &quot;max_flow&quot;]
   trials = {}
   for policy in policies:
       sim = Cascading(G.copy(), model=&quot;local_load_sharing&quot;, allocation=policy,
                       initial_load={&quot;A&quot;: 5, &quot;B&quot;: 7, &quot;U&quot;: 0, &quot;V&quot;: 0},
                       capacities={&quot;A&quot;: 5, &quot;B&quot;: 7, &quot;U&quot;: 7, &quot;V&quot;: 5},
                       initial_failures=[&quot;A&quot;, &quot;B&quot;], runs=1, steps=1)
       sim.run_single_sim()
       trials[policy] = {&quot;transfers&quot;: sim.last_transfers.copy(),
                         &quot;failed&quot;: sim.failed.copy(), &quot;load&quot;: sim.load.copy(),
                         &quot;lost_load&quot;: sim.sim_info[1][&quot;lost_load&quot;]}
       print(policy, "lost after one round", trials[policy]["lost_load"], "failed", sorted(sim.failed))</code></pre></details><div class="vis-grid"><figure><a href="guide-results/local-allocation-shared-degree.svg"><img src="guide-results/local-allocation-shared-degree.svg" alt="Equal sharing" loading="lazy"></a><figcaption>Equal sharing · <a href="guide-results/local-allocation-shared-degree.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/local-allocation-shared-greedy.svg"><img src="guide-results/local-allocation-shared-greedy.svg" alt="Greedy headroom allocation" loading="lazy"></a><figcaption>Greedy headroom allocation · <a href="guide-results/local-allocation-shared-greedy.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/local-allocation-shared-proportional.svg"><img src="guide-results/local-allocation-shared-proportional.svg" alt="Proportional headroom allocation" loading="lazy"></a><figcaption>Proportional headroom allocation · <a href="guide-results/local-allocation-shared-proportional.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/local-allocation-shared-max_flow.svg"><img src="guide-results/local-allocation-shared-max_flow.svg" alt="Coordinated maximum flow" loading="lazy"></a><figcaption>Coordinated maximum flow · <a href="guide-results/local-allocation-shared-max_flow.pdf">PDF</a></figcaption></figure></div><p>Under the greedy rule, A and B both see seven spare units at U at the start of the round. They send five and seven units respectively. U receives 12 against a capacity of seven and fails. Proportional and equal sharing also overload U here. Maximum flow instead sends A’s 5 units to V and B’s 7 units to U, so neither recipient fails. No policy loses or discards work during this round. If B instead carries 9 units, even maximum flow must send U two units beyond its headroom; U then fails.</p><p>Download the <a href="guide-results/run-local-allocation-study.py">complete runner</a>, <a href="guide-results/local-allocation.csv">transfer data</a>, and <a href="guide-results/local-allocation.json">settings and figure hashes</a>. These small examples isolate allocation mechanics; they do not establish which policy is best for every application.</p>

.. _cascades-cascade-snapshots:

.. raw:: html

   <span id="cascade-snapshots"></span>

.. _watch-failures-propagate:

Overload along a chain
----------------------

In the previous examples, each failed node passed its load to a neighbor once. On a chain, the same load can pass through several nodes as they fail in turn.

.. raw:: html

   <div class="study-introduction" data-study="cascade-state-results"><p>This four-node chain isolates a single mechanism: a failed node hands its entire workload to its functioning neighbor. It is an invented example with arbitrary work units, not measured grid demand. F fails initially. A and B cannot absorb the incoming work; C has enough capacity to stop the cascade.</p><p>The initial loads are (6, 2, 2, 1) and capacities are (6, 5, 8, 12) for F, A, B, C. The first snapshot shows the initial failure. Each later snapshot follows one redistribution round. Pink nodes stay failed; their remaining workload is transferred in the next round. Lines show the original connections, not functioning service.</p></div><details class="study-code" data-for-figure="cascade-state-results"><summary>Run the chain example — code</summary><pre><code>import networkx as nx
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

.. _cascades-section-4:

.. raw:: html

   <span id="section-4"></span>

.. _state-and-timing:

What TIGER records at each step
-------------------------------

Before comparing these local results with global rerouting, check which state the simulation records after each update.

.. raw:: html

   <p>Index 0 records the attacked state; indices 1 through <code>steps</code> record transitions. <code>failed</code> counts cumulative failures, <code>status</code> stores node loads in original node order, and <code>lost_load</code> records work that could not be passed to a functioning neighbor. Crucitti also records <code>edge_efficiency</code> and <code>overloaded</code>.</p><p>Use <code>run_single_sim()</code> to inspect that realization’s history immediately. <code>run_simulation()</code> averages output and resets state after every run, including the last.</p>

.. _cascades-motter-lai-equations:

.. raw:: html

   <span id="motter-lai-equations"></span>

.. _motterlai-reroute-then-remove-overloads:

Node overloads in the Motter–Lai model
--------------------------------------

A station far from the closure can become the busiest stop on a
detour. To capture that effect, reroute the trips across the whole
network after each failure.

The `Motter–Lai model <references.html#ref-motter2002cascade>`_ uses
**betweenness** as a measure of load. On the intact graph :math:`G`, each
reachable pair of nodes contributes one unit of traffic, divided equally
among its shortest paths. A node carries only the traffic passing through
it. Source and destination nodes receive no credit for their own paths.

By default, the shortest route has the fewest links. With
``edge_fields={"distance": "minutes"}``, traffic follows the fastest paths,
both before the attack and whenever the model reroutes traffic.

Let :math:`\sigma_{su}` count the shortest paths between nodes :math:`s`
and :math:`u`, and let :math:`\sigma_{su}(i)` count those passing through
:math:`i`. For undirected graphs, sum over reachable, unordered pairs to
get the initial load. On a digraph, use all reachable ordered pairs
instead. A path in one direction contributes no load for the return trip.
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

.. _crucitti-reroute-through-changing-edge-efficiencies:

Declining edge efficiency in the Crucitti model
-----------------------------------------------

The `Crucitti model <references.html#ref-crucitti2004model>`_ starts
with the same betweenness loads and fixed capacities as Motter–Lai.
Overloaded nodes stay in the graph. Their incident edges become
less efficient, which can divert traffic to other routes.

Suppose a station can handle 3.6 units but receives six. It can
handle 3.6 / 6 = **60%** of that load. If the neighboring stations
are within their limits, the station’s links operate at 60% of
their original efficiency for the next round. A link with efficiency
one falls to 0.6. Its routing distance rises from one to 1/0.6,
about **1.67**.

**Edge efficiency.** The initial efficiency :math:`e_{ij}(0)` defaults to
one. Map the ``efficiency`` role to supply a value for each link. At each round,
the load :math:`L_i(t)` and capacity :math:`C_i` determine a factor for
each endpoint. The smaller factor sets the new efficiency of the edge.

.. math::

   a_i(t) = \begin{cases}
     1 & \text{if } L_i(t) \le C_i, \\
     \dfrac{C_i}{L_i(t)} & \text{otherwise.}
   \end{cases}

.. math::

   e_{ij}(t+1) = e_{ij}(0)\,\min\bigl(a_i(t), a_j(t)\bigr)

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
efficiency is zero. In ``Cascading.run_single_sim()``, updates stop when
every link's efficiency is unchanged within a relative tolerance of
:math:`10^{-12}` and zero absolute tolerance. The remaining observations
repeat that state. If efficiencies oscillate, the run can reach the step
limit without settling. Report the limit when comparing runs.

.. _routing-only-the-trips-that-matter:

Routing a list of trips
-----------------------

When demand is concentrated between a few terminals, all-pairs load can
hide a critical transfer station. Pass ``trips`` to Motter–Lai or Crucitti
to define demand by source, destination and amount.

On the ring 0–1–2–3–0, send six units from 0 to 2. The routes via 1
and 3 are equally short, so each carries three units. With a 20%
reserve (``r=.2``), each intermediate site can carry 3 × 1.2 = 3.6 units.
Start the model before removing site 1 to fix these capacities. The next
round sends all six units through site 3, overloading it.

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

.. _original-pair-efficiency:

Under Crucitti, site 3 still carries six units against a capacity of 3.6.
It stays open, but traffic slows on its incident links. Links 0–3 and 3–2
each have efficiency 0.6, so the two-link trip has efficiency 0.3. The
mean over the three surviving pairs is (0.6 + 0.6 + 0.3) / 3 = **0.5**.
The three pairs involving site 1 are unreachable. Counting all six
original pairs reduces the mean to **0.25**.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   events = [dict(start='crucitti', trips=[(0, 2, 6)], r=.2),
             dict(remove_nodes=[1]), dict(advance=1)]
   metrics = ['network_efficiency', 'original_pair_efficiency']
   report = evaluate(nx.cycle_graph(4), scenarios=dict(timeline=events), metrics=metrics)
   print(report['scores'])
   assert report['scores']['network_efficiency'] == .5
   assert report['scores']['original_pair_efficiency'] == .25

When a plan adds a relay, ``network_efficiency`` includes trips to and
from that relay. Use ``original_pair_efficiency`` to compare service for
the same population before and after the change. Routes may pass through
a relay, but only pairs of original nodes contribute to the average.
A dead-end relay leaves that score unchanged.

Only intermediate sites carry load. Unreachable trips contribute zero.
TIGER counts shortest paths per origin and distributes demand backwards
in proportion to those counts. This uses exact CPU routing. Sampling and
forced GPU execution are unavailable for selected trips. Omit ``trips``
to keep all-pairs routing. For a single chosen route and capacity limits
see :doc:`combinations`.

The :doc:`electrical study <study-power>` tests how sensitive a result is
to reserve capacity. For loss of an external service, see :doc:`dependencies`.

.. rst-class:: practice

   **Practice**  :doc:`Simulating cascading failures <tutorial-cascades>`
