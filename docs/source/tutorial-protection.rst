Comparing attack and defense strategies
=======================================

Keep one site open and inspect the trace. If the next attack can choose again, the same protection may save a different number of sites.

.. rst-class:: lesson-start

About 15 minutes · Builds on :doc:`Targeted removals <tutorial-removals>`

.. _plan-04:

.. _observe-blocked-decisions:

Protect a hub from a targeted attack
------------------------------------

The center of a star is an obvious target. It is also the first node
a defender might protect. What happens if both choose it?

A **timeline** lists events in the order they happen. Both the defense
and the attack use ``id_node``, which ranks nodes by their initial degree.
Node 0 has four neighbors. Each other node has one. The defense protects
node 0 first, so the attack on it fails.

With ``trace=True``, the second event records ``blocked=[0]`` and an empty
list of failed nodes. All ten pairs remain connected. The second
call changes the attack budget from attempts to successful removals.
Predict whether the attacker can still remove a leaf.

Run ``python 04_policies.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/04_policies.py
   :language: python

:download:`Download 04_policies.py <../../examples/04_policies.py>`

One leaf fails when the attacker can try again. Four sites remain
connected, giving 4 × 3 / 2 = 6 pairs. The original five sites had
ten pairs, so retention falls from 1 to **6/10 = 0.6**.

What if the crew can build detours instead of guarding a site? The
next example uses a larger network with room for five new links.
Run the drawing code below separately from ``04_policies.py``.

.. _defenses-defense-snapshots:

.. raw:: html

   <span id="defense-snapshots"></span>

.. _see-the-defense-itself:

Five new links in the karate club network
-----------------------------------------

.. raw:: html

   <div class="study-introduction" data-study="defense-network-results"><p>The karate club network has 34 members. We give every link a weight of one and add five links between members who have few connections. The before-and-after views isolate the intervention itself: no attack has occurred yet.</p><p>The code computes one spring layout on the original graph, saves the returned additions, and draws the modified graph at the same positions. Orange dashed lines are new connections; gray lines already existed. The spring layout arranges nodes for readability, so line length is not a construction distance. The <a href="rewiring.html#preventive-results">preventive defense experiment</a> tests whether these changes retain connectivity under its fixed attack.</p></div><details class="study-code" data-for-figure="defense-network-results"><summary>Draw the added connections — code</summary><pre><code>import networkx as nx
   import matplotlib.pyplot as plt
   from matplotlib.lines import Line2D
   from graph_tiger.defenses import run_defense_method

   G = nx.karate_club_graph()
   nx.set_edge_attributes(G, 1.0, "weight")
   pos = nx.spring_layout(G, seed=17, weight=None)
   added = run_defense_method(G, "add_edge_preferential", k=5, seed=17)["added"]
   H = G.copy()
   H.add_edges_from(added)
   for graph, title in [(G, "Before defense"), (H, "Five edges added")]:
       fig, ax = plt.subplots(figsize=(8, 6.5))
       nx.draw(graph, pos, ax=ax, node_color="#157a79", node_size=140,
               edge_color="#b6c3c8", width=1.2, with_labels=False)
       if graph is H:
           nx.draw_networkx_edges(H, pos, ax=ax, edgelist=added,
                                  edge_color="#cf6636", style="dashed", width=3)
           ax.legend(handles=[Line2D([], [], color="#cf6636", linestyle="--",
                                     label="Added edge")])
       ax.set_title(title)
       ax.set_aspect("equal")
       path = "defense-before.png" if graph is G else "defense-after.png"
       fig.savefig(path, dpi=180, bbox_inches="tight")
       print("Saved", path)</code></pre></details><figure class="study-figure" id="defense-network-results"><a href="guide-results/defense-before.svg" target="_blank"><img src="guide-results/defense-before.svg" alt="Karate graph before preventive edge addition" loading="lazy"></a><a href="guide-results/defense-after.svg" target="_blank"><img src="guide-results/defense-after.svg" alt="Karate graph with five added edges highlighted" loading="lazy"></a><figcaption>The <a href="rewiring.html">preventive defense comparison</a> tests these additions under a fixed attack order. <a href="guide-results/preventive-defense.csv">Attack outcomes across runs (CSV)</a> · <a href="guide-results/preventive-defense.json">Study parameters</a> · <a href="reproducibility.html#extended-rerun">Rerun this study</a>.</figcaption></figure><p class="study-interpretation">Follow a dashed link and imagine removing one of its endpoints. That detour disappears too. To compare another set of additions, keep the <a href="visualization.html#plotting-options">node positions</a> fixed.</p>

To try another defense, choose a key from the
`defense column <parallelism.html#policy-devices>`_.
For custom budgets and constraints, compare :ref:`three rewiring rules <plan-03>`
or :ref:`combine different upgrades <plan-10>`.

Checking the result
-------------------

Compare ``blocked`` and ``failed`` in the two star experiments. The hub
appears in ``blocked`` both times. Only the second experiment has a
leaf in ``failed``.

In the second example, count the five dashed links in the updated network.
They create alternative routes. To see whether these routes survive
an attack, compare the two networks after removing the same sites.

**Try it.** In the first timeline, replace the defense event with
``{'actions': [{'protected_nodes': [1]}]}``. Run just the first comparison
and change its expected values. The hub now fails, the blocked list is
empty and the four isolated leaves retain zero of the ten original
pairs.

**In the guide**  :doc:`attacks` · :doc:`decisions` · :doc:`defenses`

**Applications**  :doc:`study-water` · :doc:`study-households`

**Next**  :doc:`Which three links work best together? <tutorial-choose>`
