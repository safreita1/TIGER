Rewiring a network
==================

**Rewiring** changes which nodes are connected while keeping the number of
edges fixed. The choice of rule determines which endpoints can move and
whether individual nodes can gain or lose neighbors.

Start each proposal from the line **0–1–2–3–4**. Keep four links
and compare what each rule lets us change.

* **Replacement** (``replacement``) can move both endpoints.
  Replace 1–2 with 0–4. Stations 1 and 2 each lose a neighbor,
  and 0 and 4 each gain one.
* **Fixed endpoint** (``fixed_endpoint``) keeps one end of the link.
  Replace 1–2 with 1–4. Station 1 still has two neighbors.
* **Degree-preserving swap** (``degree_preserving``) replaces 0–1
  and 3–4 with 0–3 and 1–4. Each of those four stations loses one
  neighbor and gains one. This costs two replacements, or one
  swap with ``budget_unit='swaps'``.

The :doc:`rewiring exercise <tutorial-swaps>` compares these constraints.
For a targeted improvement, TIGER’s
:doc:`EdgeRewire search <research-edgerewire>` checks algebraic
connectivity after each accepted swap.

For a fixed swap budget, EdgeRewire uses the same search whenever all
existing and proposed links have the same conductance. Descriptive labels
and capacity values stay on the new links without changing the ranking.
Different conductances change the gain from a swap. A cost budget can
also change which swaps are affordable.

Choosing a link to move
-----------------------

Even a random choice depends on how you draw the link. Random-edge
rewiring gives every link the same chance. Random-neighbor rewiring
first picks a nonisolated node uniformly, then one of its neighbors.
On the same line, random-edge rewiring selects 0–1 with probability
1/4. Random-neighbor rewiring can start at 0 and must then pick 1,
or start at 1 and pick 0 half the time. This gives 1/5 + 1/10 = **0.3**.
A link between two interior stations gets just 1/10 + 1/10 = **0.2**.

Preferential rewiring detaches a neighbor of a highest-degree node.
Preferential-random rewiring detaches the higher-degree endpoint of
a sampled link, breaking ties at random. Replay the changes in order
because a later move can remove a link added by an earlier one.

.. _defenses-preventive-defense:

.. raw:: html

   <span id="preventive-defense"></span>

.. _improve-topology-before-damage:

Adding and rewiring links before an attack
------------------------------------------

.. raw:: html

   <div class="study-introduction" data-study="preventive-results"><p>Can moving five links preserve as much connectivity as adding five new ones? Use the 34-member karate club network. First simulate eight removals on a copy, recalculating betweenness after each one. Save that order. Give each defense five additions or rewiring actions before replaying the same eight removals. Unit weights keep the comparison focused on topology.</p><p>The code copies the original graph for every trial, applies additions or sequential removal/addition pairs, and only then deletes the attacked nodes. Sequential rewiring preserves the intended edge budget even when a later edit touches an edge created earlier. The attacker does not observe the intervention or recompute its order. Each point divides the largest connected group by the original 34 members.</p></div><details class="study-code" data-for-figure="preventive-results"><summary>Run the preventive topology experiment — code</summary><pre><code>import numpy as np
   import networkx as nx
   from graph_tiger.attacks import run_attack_method
   from graph_tiger.defenses import run_defense_method
   from graph_tiger.measures import run_measure

   G = nx.karate_club_graph()
   order = run_attack_method(G, &quot;rb_node&quot;, k=8, seed=17)
   policies = [None, &quot;add_edge_random&quot;, &quot;add_edge_preferential&quot;, &quot;rewire_edge_random&quot;]
   results = {}
   for policy in policies:
       trials = []
       for seed in range(20):
           H = G.copy()
           if policy:
               edits = run_defense_method(H, policy, k=5, seed=seed)
               if policy.startswith(&quot;rewire_&quot;):
                   for removed, added in zip(edits[&quot;removed&quot;], edits[&quot;added&quot;]):
                       H.remove_edge(*removed)
                       H.add_edge(*added)
               else:
                   H.add_edges_from(edits[&quot;added&quot;])
           curve = [run_measure(H, &quot;largest_connected_component&quot;) / len(G)]
           for node in order:
               H.remove_node(node)
               curve.append(run_measure(H, &quot;largest_connected_component&quot;) / len(G))
           trials.append(curve)
       results[policy or &quot;none&quot;] = trials
       print(policy or "none", "mean final fraction", sum(curve[-1] for curve in trials) / len(trials))</code></pre></details><figure class="study-figure" id="preventive-results"><a href="guide-results/preventive-defense.svg" target="_blank"><img src="guide-results/preventive-defense.svg" alt="Connectivity under a fixed node attack after preventive edge interventions" loading="lazy"></a><figcaption>Results from 20 seeds per policy. Lines show means and bands span the 10th to 90th percentiles. The baseline has no defense. <a href="guide-results/preventive-defense.csv">Data (CSV)</a> · <a href="guide-results/preventive-defense.json">Parameters</a> · <a href="reproducibility.html#extended-rerun">Rerun this study</a>.</figcaption></figure><p class="study-interpretation">After eight removals, the largest group retained 14.7% of the original members without a defense. It retained 20.4% with random additions, 17.6% with preferential additions and 22.1% with random rewiring.</p><p>The <a href="additions.html#defense-snapshots">five added links</a> give some members more routes, but those routes can disappear as their endpoints fail. Holding the removal order fixed isolates the effect of each defense. To study an attacker who can see the changes, recalculate the targets on each modified network.</p>

For a random control that preserves each degree, use ``graph_loader('SWAP', ...)`` on the original
graph for each draw. Compare the degree dictionaries and check the
same connectivity rule as the designed swap. Record any rejected
draws. See the :doc:`Internet comparison <study-internet>` for why the
measured spectral gain and the service gain can disagree.

After moving the links, :doc:`replay the plan <evaluation>` to see which trips survive an outage.

.. rst-class:: practice

   **Practice**  :doc:`Rewiring networks <tutorial-swaps>`
