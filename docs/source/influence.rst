Information diffusion
=====================

.. raw:: html

   <p class="lead">An influence model describes how a node’s neighbors affect its behavior. In independent cascade, one successful contact is enough for adoption. In a linear threshold model, adoption depends on the combined influence of active neighbors.</p>
   <p>An <strong>active</strong> node has adopted a message or behavior. To choose a model, ask whether someone who has adopted can change their mind. Then check how much happens in one step. In a voter model only one person updates at a time.</p>
   <div class="table-scroll"><table><thead><tr><th>Model</th><th>Node change</th><th>Update schedule</th><th>Primary result</th></tr></thead><tbody><tr><th>Independent cascade</th><td>Each newly active node gets one chance to activate each inactive neighbor.</td><td>Synchronous rounds</td><td>Total active nodes</td></tr><tr><th>Linear threshold</th><td>A node activates when accumulated incoming influence reaches its threshold.</td><td>Synchronous rounds</td><td>Total active nodes</td></tr><tr><th>Voter</th><td>One selected node copies one selected neighbor, so either state can replace the other.</td><td>One asynchronous node update per step</td><td>Nodes in the tracked state</td></tr><tr><th>Competitive cascade</th><td>The first message to activate a node is permanent; a declared rule resolves same-round collisions.</td><td>Synchronous rounds</td><td>Nodes holding the tracked message</td></tr></tbody></table></div><p>The four models share the <code>Influence</code> class, but their parameters are not interchangeable. Directed independent, threshold, and competitive cascades move along outgoing edges. On a directed graph a voter copies one of its incoming neighbors, with probabilities proportional to strength when supplied.</p>

Use the :ref:`edge_fields options <edge-weight-roles>` to specify transmission
probabilities for cascades or link strengths for threshold and voter models.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _influence-independent-cascade:

Independent cascade
-------------------

.. raw:: html

   <p>Each newly active node gets one chance to pass the message to each inactive neighbor. All attempts use the states at the start of the round. Neighbors who get the message can pass it on in the next round. A sender cannot try the same neighbor twice. This rule follows <a href="references.html#ref-kempe2003maximizing">Kempe, Kleinberg, and Tardos</a>.</p><p>A is the only sender at first. Use <code>seeds</code> to name the starting senders and <code>seed</code> to repeat the random draws. The message has a one-in-four chance of crossing each link. How many people will it reach on average if it must pass through B to reach C and D?</p><pre><code>import networkx as nx
   from graph_tiger.influence import Influence

   G = nx.DiGraph([("A", "B"), ("B", "C"), ("B", "D")])
   sim = Influence(G, model="independent_cascade", seeds={"A"},
                   probability=0.25, runs=100, steps=10, seed=17)
   mean_active = sim.run_simulation()
   print("Mean final reach, including A", mean_active[-1])</code></pre><p>The starting node A always counts. B activates with probability 0.25. Each of C and D needs two successful transmissions, so each contributes 0.25 × 0.25 to the expected count. The total is 1 + 0.25 + 2 × 0.0625 = 1.375. The average over 100 runs will fluctuate around that value.</p><p>Use <code>probability</code> for a common rate. For link-specific rates, supply <code>edge_fields={"probability": "p"}</code> and set <code>p</code> on every edge. With probability 1 in the figure, B activates in round 1 and only then attempts C and D in round 2. This deliberately deterministic setting exposes the update order; realistic probabilities require repeated runs.</p><figure class="study-figure"><a href="guide-results/influence-independent-cascade.svg" target="_blank"><img src="guide-results/influence-independent-cascade.svg" alt="Three network states showing an independent cascade moving one directed edge per round." loading="lazy"></a><figcaption>Orange nodes are active. Newly active nodes do not transmit until the next round. <a href="guide-results/influence.csv">Data (CSV)</a> · <a href="guide-results/influence.json">Parameters</a> · <a href="reproducibility.html#influence-rerun">Rerun this study</a>.</figcaption></figure>

.. _influence-linear-threshold:

Linear threshold
----------------

.. raw:: html

   <p>If adoption needs reinforcement from several neighbors, accumulate their influence instead of giving each an independent attempt. Each active predecessor contributes its mapped <code>strength</code> once, or one unit by default. The receiving node has its own threshold. An inactive node becomes active when the accumulated incoming weight is at least its threshold, and activation is permanent. This is the weighted threshold convention described by <a href="references.html#ref-kempe2003maximizing">Kempe, Kleinberg, and Tardos</a>.</p><p>Two neighbors can jointly reach a threshold that neither could reach alone. Here A and B start active. Each contributes 0.35 toward C’s threshold of 0.60.</p><pre><code>import networkx as nx
   from graph_tiger.influence import Influence

   G = nx.DiGraph()
   G.add_weighted_edges_from([("A", "C", 0.35),
                              ("B", "C", 0.35),
                              ("C", "D", 1.0)])
   thresholds = {"A": 1.0, "B": 1.0, "C": 0.60, "D": 0.80}
   sim = Influence(G, model="linear_threshold", seeds={"A", "B"},
                   edge_fields={"strength": "weight"}, threshold=thresholds, runs=1, steps=2, seed=17)
   active = sim.run_single_sim()
   print("Active at the start and after each round", active)
   assert list(active) == [2, 3, 4]</code></pre><p>The numbers here are units of influence. The two incoming weights at C sum to 0.70, exceeding its 0.60 threshold; neither 0.35 contribution would activate C alone. C therefore activates in round 1 and its weight of 1.0 activates D in round 2. <code>threshold</code> may be a scalar, a node-to-value mapping, or a node-attribute name. With the mapping above, every edge needs a <code>weight</code> value.</p><figure class="study-figure"><a href="guide-results/influence-linear-threshold.svg" target="_blank"><img src="guide-results/influence-linear-threshold.svg" alt="Three weighted directed network states showing threshold activation by combined influence." loading="lazy"></a><figcaption>Edge labels show influence weights; the annotation below C shows its activation threshold. <a href="guide-results/influence.csv">Data (CSV)</a> · <a href="guide-results/influence.json">Parameters</a> · <a href="reproducibility.html#influence-rerun">Rerun this study</a>.</figcaption></figure>

.. _influence-voter-model:

Voter model
-----------

.. raw:: html

   <p>Choose the voter model when opinions or labels can reverse. At each step, TIGER chooses one node uniformly. By default it chooses a neighbor uniformly. With <code>edge_fields={"strength": "traffic"}</code> each edge must record a nonnegative <code>traffic</code> value. The chance of choosing a neighbor is proportional to that value. A node with no positive-weight neighbors keeps its state. Otherwise, the selected node copies that neighbor’s current state immediately. One step is one node-update event, not a synchronous sweep over the graph. The process follows the local copying model of <a href="references.html#ref-clifford1973model">Clifford and Sudbury</a>.</p><p>Start with ten people on each side of a debate, seated in two groups around a ring. Can an average close to ten hide agreement in individual runs?</p><pre><code>import networkx as nx
   from graph_tiger.influence import Influence

   G = nx.cycle_graph(20)
   initial = {node: int(node &gt;= 10) for node in G}
   sim = Influence(G, model="voter", initial_state=initial,
                   tracked_state=1, runs=40, steps=100, seed=17)
   mean_state_1 = sim.run_simulation()
   print("Mean number holding opinion 1, start and end", mean_state_1[0], mean_state_1[-1])</code></pre><p>The example begins with equal-sized contiguous regions. Individual runs can move toward either consensus state, so the ensemble mean alone is incomplete. Divide each count by 20 to get the fraction shown in the figure. The network panels show one run. The curve reports the mean and 10th–90th percentile interval over 40 independent seeds. Isolated nodes retain their state.</p><figure class="study-figure"><a href="guide-results/influence-voter.svg" target="_blank"><img src="guide-results/influence-voter.svg" alt="Three voter-model network states and an ensemble trajectory for the fraction of nodes in state one." loading="lazy"></a><figcaption>Orange and gray mark the two states. The wide band reflects stochastic local copying, not measurement error. <a href="guide-results/influence.csv">Data (CSV)</a> · <a href="guide-results/influence.json">Parameters</a> · <a href="reproducibility.html#influence-rerun">Rerun this study</a>.</figcaption></figure>

.. _influence-competitive-cascade:

.. raw:: html

   <span id="competitive-cascade"></span>

Competitive cascades
--------------------

.. raw:: html

   <p>The voter model allows a change of mind. In a competitive cascade, the first message a node adopts stays with it.</p><p>Only nodes that just adopted a message get to pass it on in the next round. An inactive node collects every successful proposal in that round. It then adopts one message using either a random tie break or the supplied priority order. Resolving proposals after the round prevents node-iteration order from deciding the winner.</p><p>Use a distinct label for each message. TIGER reserves <code>None</code> for nodes that have yet to adopt one. Random tie breaks use separate draws from transmission attempts. The implementation uses the competitive diffusion setting introduced by <a href="references.html#ref-bharathi2007competitive">Bharathi, Kempe, and Salek</a> with this explicit collision rule.</p><p>A claim and a correction start at opposite ends of a nine-person line. Each travels one link per round, so both reach the middle person in round four. The tie-breaking rule determines which message that person adopts. Here the correction has priority.</p><pre><code>import networkx as nx
   from graph_tiger.influence import Influence

   G = nx.path_graph(9)
   sim = Influence(
       G, model="competitive_cascade",
       message_seeds={"claim": {0}, "correction": {8}},
       probability=1.0, tracked_state="correction",
       tie_break="priority", priority=["correction", "claim"],
       runs=1, steps=4, seed=17)
   correction_reach = sim.run_single_sim()
   print("Nodes holding the correction by round", correction_reach)
   assert correction_reach[-1] == 5</code></pre><p>Both messages advance one edge per round. At round 4 they reach node 4 simultaneously, so the declared priority assigns that node to the correction. A random tie rule samples among the messages that actually reached the node. <code>probability</code> may also map each message to its own scalar or edge-attribute name.</p><figure class="study-figure"><a href="guide-results/influence-competitive-cascade.svg" target="_blank"><img src="guide-results/influence-competitive-cascade.svg" alt="Three path-network states showing two competitive messages meeting at the center." loading="lazy"></a><figcaption>Red is the claim, blue is the correction, and gray is inactive. The correction wins the tie at the center. <a href="guide-results/influence.csv">Data (CSV)</a> · <a href="guide-results/influence.json">Parameters</a> · <a href="reproducibility.html#influence-rerun">Rerun this study</a>.</figcaption></figure>

.. _influence-outputs:

.. raw:: html

   <span id="outputs"></span>

Runs, history, and stopping
---------------------------

.. raw:: html

   <p><code>run_single_sim()</code> returns <code>steps + 1</code> values and leaves that realization in <code>sim_info</code>. Calling it again continues from the last state. Use <code>reset_simulation()</code> first to start an independent realization. <code>run_simulation()</code> averages the same primary trajectory over <code>runs</code>. Independent cascade and linear threshold return active-node counts. Voter and competitive models return the count for <code>tracked_state</code>. Divide by the graph order when a fraction is required.</p><p>For each step, <code>sim_info[t]["status"]</code> follows the graph’s node iteration order, <code>counts</code> reports all states, and <code>changed</code> identifies nodes changed in that update. Progressive and competitive cascades stop changing when there are no newly active nodes to spread a message. The fixed-length return carries the terminal value forward. The voter model stops changing only at an absorbing state, such as consensus within every connected component. A finite step limit can end first, so report both the limit and the final state.</p><p>These simulations evaluate diffusion from user-supplied starting nodes. They do not solve the separate optimization problem of choosing a seed set to maximize expected reach.</p>

Adding a contact after a sender’s one chance to transmit has passed
cannot help that message spread. To compare the same intervention
at different times, :doc:`schedule it on a timeline <timelines>`.

.. rst-class:: practice

   **Practice**  :doc:`Simulating information diffusion <tutorial-messages>`
