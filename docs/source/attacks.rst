.. _attack-types:

Node and edge attacks
=====================

.. rst-class:: lead

   An **attack** is a rule for choosing which nodes or edges to remove. A
   targeted attack uses information about the network to select them.
   Comparing it with random removals on the same graph shows how much the
   choice of targets matters.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _attacks-policies:

.. raw:: html

   <span id="policies"></span>

.. _initial-and-recalculated-policies:

Fixed and recalculated rankings
-------------------------------

.. raw:: html

   <p>A fixed ranking uses the original graph for every choice. A recalculated ranking accounts for the changes caused by earlier removals.</p>
   <p>Suppose we close two stations on the line <strong>0–1–2–3–4</strong>, starting with the station with the most neighbors. Stations 1, 2 and 3 tie with two neighbors each. In this graph, node order breaks the tie in favor of 1. Removing station 1 changes the degree of station 2, so the next choice depends on when the ranking is calculated.</p>

* **Initial degree** (``id_node``) keeps the original order. It selects
  1 and then 2. Stations 3 and 4 can still reach each other.
* **Recalculated degree** (``rd_node``) counts neighbors again after
  removing 1. Station 2 now has only one neighbor. Station 3 still
  has two, so it goes next. The three remaining stations are isolated.

Use ``run_attack_method`` to get the order of removal. It leaves the
graph intact, so both rankings start from the same line. Pass the
selected stations to ``evaluate`` to count the remaining trips.

.. code-block:: python

   import networkx as nx
   from graph_tiger.attacks import run_attack_method
   from graph_tiger.evaluation import evaluate

   line = nx.path_graph(5)
   for rule in ['id_node', 'rd_node']:
       targets = run_attack_method(line, rule, k=2)
       report = evaluate(line, metrics='reachable_pairs',
                         scenarios={'remove_nodes': targets})
       print(rule, targets, report['scores']['reachable_pairs'])

The first rule leaves **one pair**, the second **none**. If the
question is which stations carry the most trips, rank by
`betweenness <api-structure.html#graph_tiger.structure.vertex_score>`__ instead. On this line four trips
pass through station 2 and only three through 1. Both initial
(``ib_node``) and recalculated (``rb_node``) betweenness therefore
start at 2. Only the latter updates the ranking after each removal.

.. raw:: html

   <p>To rank links by the connections they share, a line graph treats each edge as a node and joins two nodes when the original links share an endpoint. For example, <code>deg_line_edge</code> counts how many other links touch each link. TIGER builds the line graph in the original graph’s edge order so tied rankings are reproducible across workers. Keep that order when rebuilding a graph for replay.</p>

A junction with only two links might carry most of the traffic. If
every link records its traffic volume in ``traffic`` and travel time
in ``minutes``, set
``edge_fields={'strength': 'traffic', 'distance': 'minutes'}`` to rank
nodes by total traffic for degree attacks and use the fastest routes
for betweenness. Line-graph rankings still depend on which links touch.
See :ref:`edge roles <edge-weight-roles>` for the required values.

.. raw:: html

   <h3 id="section-1">Choosing a target</h3>
   <p>The first part of a method name gives the ranking and the suffix names the target. For example, <code>id_node</code> ranks sites by their initial degree. To choose random sites for comparison, use <code>rnd_node</code>.</p>
   <span id="section-2"></span><p>For link closures, look for methods ending in <code>_edge</code>. Compare <code>ib_edge</code> with <code>rnd_edge</code> to see whether removing links on many shortest paths causes more damage than losing the same number of links at random.</p>
   <h3 id="section-3">Measuring the damage</h3>
   <p>The size of the largest connected group measures how much of the network stays together as members leave. On the 34-member karate club network, compare eight departures in order of initial degree with eight departures in each of 50 random orders.</p>
   <pre><span class="kw">from</span> graph_tiger.attacks <span class="kw">import</span> Attack
   <span class="kw">from</span> graph_tiger.graphs <span class="kw">import</span> karate

   G = karate()

   targeted = Attack(G, runs=1, steps=8, attack=<span class="st">"id_node"</span>,
                     robust_measure=<span class="st">"largest_connected_component"</span>, seed=17)
   random = Attack(G, runs=50, steps=8, attack=<span class="st">"rnd_node"</span>,
                   robust_measure=<span class="st">"largest_connected_component"</span>, seed=17)
   targeted_curve = targeted.run_simulation()
   random_curve = random.run_simulation()
   print("Largest group after eight targeted removals", targeted_curve[-1])
   print("Mean largest group after eight random removals", random_curve[-1])</pre>

Each curve starts with the intact network. The largest connected
component (LCC) is the largest group whose members can all reach one
another. After eight targeted departures the largest group contains
six members. Across the 50 random orders it averages about 24.
This comparison holds the number of departures fixed.

If you add edges as a defense beforehand, ``Attack`` changes the graph before
ranking. A protected node blocks a removal but still consumes an attempt.
The :ref:`protected hub example <plan-04>` shows how to inspect it.

.. _attacks-section-4:

.. raw:: html

   <span id="section-4"></span>

.. _other-selection-policies:

Degree, betweenness and spectral rankings
-----------------------------------------

.. raw:: html

   <p>Degree and betweenness measure local connections and shortest routes. Spectral policies instead estimate the effect on the largest eigenvalue of the adjacency matrix, called the spectral radius.</p><p>For initial degree (ID) and recalculated degree (RD), TIGER scores an edge {u,v} by <code>degree(u) * degree(v)</code>. RD updates this score after each planned deletion. Initial and recalculated betweenness (IB and RB) rank shortest-path traffic, with <code>approx</code> counting sampled source nodes even for edge attacks. <a href="references.html#ref-holme2002attack">Holme et al. (2002)</a></p><p>To disrupt routes, look for links carrying many shortest paths. To slow the growth of a spreading process, consider a spectral ranking. In either case, measure the outcome you care about after the removals. The last column shows where the ranking alone could mislead you.</p><div class="table-scroll"><table><thead><tr><th>Family</th><th>Selection idea</th><th>What it does not establish</th></tr></thead><tbody><tr><td>NetMelt (<code>netmelt_edge</code>)</td><td>Ranks existing edges by a first-order estimate of their effect on adjacency spectral radius. <a href="references.html#ref-tong2012gelling">Tong et al. (2012)</a></td><td>A large estimated drop can leave every site connected.</td></tr><tr><td>NetShield (<code>ns_node</code>)</td><td>Greedily selects a node set using a leading-eigenpair approximation to spectral-radius reduction. <a href="references.html#ref-tong2010vulnerability">Tong et al. (2010)</a></td><td>Check the remaining component size if that is the outcome of interest.</td></tr><tr><td>PageRank / eigenvector</td><td>Ranks nodes by visits or by the scores of their neighbors. <a href="references.html#ref-page1999pagerank">Page et al. (1999)</a></td><td>These scores alone tell us little about exposure to a flood.</td></tr><tr><td>Line-graph edge baselines</td><td>Treat each original edge as a node and rank the resulting line graph.</td><td>Two links can have equally many neighbors and carry different amounts of traffic.</td></tr></tbody></table></div><p><a href="api-attacks.html">Selection functions and parameters</a> · <a href="parallelism.html#policy-devices">All attack keys and device support</a>. In Attack, recalculated attack orders are generated on a working copy before node protection is applied. For an attacker that retargets a defended network, write that decision loop explicitly and state the changed threat model.</p>

With ``strength`` mapped, PageRank gives stronger links more of a node’s
outgoing influence. Eigenvector centrality weights each neighbor’s score
by the link strength. A zero-strength link contributes nothing.

Close eigenvector scores can change the order of selected nodes or edges.
TIGER uses a tolerance of :math:`10^{-8}` for power iteration. If 500 iterations
are insufficient on an undirected graph, TIGER computes the leading
eigenvectors of components connected by positive-strength links, keeping
ties at the largest eigenvalue. The same rule applies to line-graph
attacks and eigenvector-based edge additions.

.. _attacks-netmelt:

.. _netmelt-spectral-edge-deletion:

Edge removal with NetMelt
-------------------------

NetMelt ranks links by the estimated drop in adjacency spectral radius
if each link were removed. The method scores every link once on the intact
graph. The top ``k`` individual scores need not give the best set of
``k`` removals.

The example below treats every link as having strength one.
If each link records a traffic volume, use ``edge_fields={"strength": "traffic"}``.
The positive-strength links must connect all nodes. For a directed graph
they must provide a path in both directions between every pair. The graph
must be simple and have no self-loops.

.. code-block:: python

   import networkx as nx
   from graph_tiger.attacks import run_attack_method
   from graph_tiger.measures import run_measure

   G = nx.barabasi_albert_graph(40, 2, seed=17)
   removed = run_attack_method(G, "netmelt_edge", k=20)
   H = G.copy()
   H.remove_edges_from(removed)
   print("Links before and after NetMelt", G.size(), H.size())
   print("Spectral radius", run_measure(G, "spectral_radius"), run_measure(H, "spectral_radius"))

The graph loses 20 of its 76 links. The spectral radius falls from about
5.49 to 4.03. This checks the effect of the chosen set. To judge how
much the choice mattered, repeat with 20 random links.

**How the score is calculated.** TIGER uses K-EDGEDELETION from
`Tong et al. (2012) <references.html#ref-tong2012gelling>`_. Let :math:`u` and
:math:`v` be the leading left and right eigenvectors of the adjacency
matrix, normalized so :math:`u^T v = 1`. A directed link of strength
:math:`w_{ij}` receives the first-order score :math:`w_{ij} u_i v_j`.
An undirected link changes both matrix entries, giving
:math:`w_{ij}(u_i v_j + u_j v_i)`.

See the :ref:`NetMelt reproduction results <netmelt-paper-reproduction>`
for the study inputs and comparisons.

The :doc:`water study <study-water>` fixes the number of targeted sites.
If the surviving sites take on more load than they can carry, the initial
damage can trigger :doc:`cascading failures <cascades>`.

.. rst-class:: practice

   **Practice**  :doc:`Identifying critical components <tutorial-importance>` · :doc:`Comparing failures and attacks <tutorial-removals>` · :doc:`Comparing attack and defense strategies <tutorial-protection>`
