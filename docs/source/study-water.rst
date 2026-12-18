Water distribution
==================

Protection keeps a selected junction open. A bypass provides another route
if the junction closes. Their relative value depends on which junctions
fail and whether the alternative route survives.

**Protect a junction or build a bypass?**

Compare the two strategies on the 809-site KY-2 water network.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

Comparison
----------

Estimate how often each junction lies on shortest paths from 40
sampled sources. With seed 12, take the eight highest betweenness
scores as the first attack list. Compare three choices on that list.

* Leave the network unchanged.
* Protect one of the eight junctions. If targeted, it stays open
  and the attack gets no replacement target.
* Build one bypass between two unlinked neighbors of the first target.

The intact network has 809 × 808 / 2 = **326,836** pairs of
junctions. **Pair retention** divides the number still connected by
that original total. With eight sites gone, even a fully connected
group of 801 survivors can retain only 801 × 800 / 2 = 320,400
pairs, or **98.03%**. Protecting a target can raise that ceiling.
A bypass can reconnect survivors but cannot bring back an endpoint.

For each investment, choose the project that retains the most
originally connected pairs. Keep those two projects fixed. Draw
twenty new attack lists with seeds 31 through 50 and test all three
choices against each list.

Results
-------

Mean retention rises from **97.31% to 97.54%** with protection. The chosen bypass ties the baseline across the evaluation cases.

.. figure:: _extra/study-results/water.svg
   :alt: Mean retention rises from 97.31% to 97.54% with protection. The chosen bypass ties the baseline across the evaluation cases.
   :align: center

   Dots mark the mean. Lines span observed values within each group.

The ranking changes with the sampled sources. It does not react to the construction. An action counts as one project regardless of price. A connectivity gain cannot establish water pressure or delivery.

Does it pay to wait for the damage report?
------------------------------------------

Keep the two advance plans from the training attack. Test them against
eight losses selected by initial degree, then by exact initial
betweenness. Give the response crew one new link after each outage. If any
endpoints are allowed, joining components of sizes *a* and *b* restores *a
× b* pairs. The two largest components maximize that product. This gives
the response crew an information advantage over the planners who chose
sites before the outage.

The table reports the percentage of original junction pairs that remain
connected. Each row compares advance protection, advance construction and
reconnection after the same attack.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Eight targets
     - Protect first
     - Build first
     - Reconnect after
   * - Degree
     - 97.79%
     - 97.79%
     - 98.03%
   * - Betweenness
     - 98.03%
     - 97.79%
     - 98.03%

With degree targeting, the response saves another 0.24 percentage
points. It ties advance protection under betweenness targeting.
Waiting also gives the crew a wider set of endpoints. Treat the response
as a best case for one unrestricted link. Construction time, cost
and pipe capacity could change the choice.

.. raw:: html

   <span id="earlier-experiments"></span>

Damage and repair after 30 removals
-----------------------------------

The first comparison gave each policy eight targets. A longer attack
can split the network in several places, so a single bypass may no
longer reconnect the survivors. Follow the same network through 30
removals, then compare ways to reconnect the remaining junctions.

.. _attacks-road-snapshots:

.. raw:: html

   <span id="road-snapshots"></span>

.. _follow-damage-on-a-water-network:

Connectivity after each removal
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Divide the size of the largest connected component by the original
809 junctions. A value of 0.8 means 80% of the original sites still
belong to one connected group. Measuring water delivery would also
require a model of flow and pressure.

.. raw:: html

   <div class="study-introduction" data-study="network-results"><p>The first comparison counted reachable pairs. Here we follow the largest connected group as junctions close. Recalculated degree (RD) closes a junction with the most remaining neighbors at each step.</p><p>Compare the intact network with the maps after 10 and 30 closures. Both attacks begin with the same ten closures. Teal marks the largest group, amber marks other surviving groups and red crosses mark removed junctions. Dark links remain in service. Pale links show where connections were lost. Keeping positions fixed lets you follow the same junction across all three views.</p></div><details class="study-code" data-for-figure="network-results"><summary>Draw the water-network snapshots — code</summary><pre><code>import networkx as nx
   import matplotlib.pyplot as plt
   from graph_tiger.graphs import graph_loader
   from graph_tiger.attacks import run_attack_method

   G = graph_loader("ky2")
   pos = nx.get_node_attributes(G, "pos")
   removed = run_attack_method(G, "rd_node", k=30, seed=17)
   for k in [0, 10, 30]:
       H = G.copy()
       H.remove_nodes_from(removed[:k])
       largest = max(nx.connected_components(H), key=len)
       plt.figure(figsize=(8, 8))
       nx.draw_networkx_edges(G, pos, edge_color="#e4e8eb", width=0.6)
       nx.draw_networkx_edges(H, pos, edge_color="#8b9aa2", width=0.9)
       nx.draw_networkx_nodes(H, pos, node_size=15,
           node_color=["#157a79" if n in largest else "#e4a24b" for n in H])
       nx.draw_networkx_nodes(G, pos, nodelist=removed[:k], node_shape="x",
                             node_color="#b83e58", node_size=38)
       plt.title(f"{k} nodes removed; largest component {len(largest)}/{len(G)}")
       plt.axis("equal")
       plt.axis("off")
       plt.savefig(f"ky2-{k}-removed.png", dpi=180)
   print("Saved KY-2 maps for 0, 10 and 30 removals as ky2-*.png")</code></pre></details><figure class="study-figure" id="network-results"><a href="guide-results/network-0.svg" target="_blank"><img src="guide-results/network-0.svg" alt="Intact KY-2 network in dataset coordinates" loading="lazy"></a><a href="guide-results/network-10.svg" target="_blank"><img src="guide-results/network-10.svg" alt="KY-2 after ten recalculated-degree removals" loading="lazy"></a><a href="guide-results/network-30.svg" target="_blank"><img src="guide-results/network-30.svg" alt="KY-2 after thirty recalculated-degree removals" loading="lazy"></a><figcaption>The same network coordinates are used in all three states. Teal denotes the largest surviving component, amber other components, and red crosses removed nodes. Faint edges retain the original network as context. These snapshots use recalculated degree (RD). The repair study uses recalculated betweenness (RB). <a href="guide-results/visualization.csv">Run data (CSV)</a> · <a href="guide-results/visualization.json">Parameters and versions</a> · <a href="guide-results/run-guide-studies.py">Core study script</a> · <a href="reproducibility.html#core-rerun">Run instructions</a>. Select a plot to open it at full size.</figcaption></figure><p class="study-interpretation">After ten removals the largest group contains 797 of the 799 surviving junctions. After thirty, it contains 772 of 779. The amber branches show the two and then seven surviving junctions cut off from that group.</p><p><a href="visualization.html#plotting-options">Shared plotting and export options</a>.</p>

.. _attacks-ky2:

.. raw:: html

   <span id="ky2"></span>

Compare node and edge attacks on KY-2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <div class="study-introduction" data-study="attack-results"><p>The maps follow one removal order. Now compare several orders under a common budget. Both panels start from the same 809-node KY-2 water-distribution graph. Each trial removes up to 30 nodes or 30 edges using random, initial-degree, recalculated-degree, initial-betweenness, or recalculated-betweenness selection. The outcome is the largest surviving component divided by 809: the share of original junctions still connected within one component.</p><p>The code loops over policies and ten seeds, creates a fresh simulation for each trial, and normalizes its component-size history before computing the mean and 10th–90th percentiles. Betweenness is estimated using 80 sampled sources. Read node attacks and edge attacks separately: equal removal counts do not represent equal damage or cost.</p></div><details class="study-code" data-for-figure="attack-results"><summary>Run the attack comparison — code</summary><pre><code>import numpy as np
   import matplotlib.pyplot as plt
   from graph_tiger.graphs import graph_loader
   from graph_tiger.attacks import Attack

   G = graph_loader("ky2")
   methods = {"node": ["rnd_node", "id_node", "rd_node", "ib_node", "rb_node"],
              "edge": ["rnd_edge", "id_edge", "rd_edge", "ib_edge", "rb_edge"]}
   fig, axes = plt.subplots(1, 2, figsize=(12, 4))
   for ax, (kind, names) in zip(axes, methods.items()):
       for name in names:
           samples = min(80, len(G)) if name.startswith(("ib_", "rb_")) else None
           trials = []
           for seed in range(10):
               sim = Attack(G, attack=name, steps=30, runs=1, seed=seed,
                            attack_approx=samples,
                            robust_measure="largest_connected_component")
               trials.append(np.asarray(sim.run_simulation()) / len(G))
           values = np.asarray(trials)
           x = np.arange(values.shape[1])
           ax.plot(x, values.mean(axis=0), label=name)
           ax.fill_between(x, *np.quantile(values, [0.1, 0.9], axis=0), alpha=0.12)
       ax.set(xlabel=f"{kind.title()}s removed", ylabel="LCC / original nodes", ylim=(0, 1))
       ax.legend()
   fig.tight_layout()
   fig.savefig("ky2-attacks.png", dpi=180)</code></pre></details><figure class="study-figure" id="attack-results"><a href="guide-results/attacks-node.svg" target="_blank"><img src="guide-results/attacks-node.svg" alt="Node removal strategies and retained connectivity on KY-2" loading="lazy"></a><a href="guide-results/attacks-edge.svg" target="_blank"><img src="guide-results/attacks-edge.svg" alt="Edge removal strategies and retained connectivity on KY-2" loading="lazy"></a><figcaption>KY-2, 30 removals, seeds 0–9. Lines are means; shading is the 10th–90th percentile across runs, not a confidence interval. Betweenness uses 80 sampled sources. Compare strategies within a panel: one node removal is not the same intervention as one edge removal. <a href="guide-results/attacks.csv">Run data (CSV)</a> · <a href="guide-results/attacks.json">Parameters and versions</a> · <a href="guide-results/run-guide-studies.py">Core study script</a> · <a href="reproducibility.html#core-rerun">Run instructions</a>. Select a plot to open it at full size.</figcaption></figure><p class="study-interpretation">A steep drop means one removal cut off a large part of the network. Compare the fixed and recalculated curves to see when the sizes of the largest groups first differ. Different targets can leave groups of the same size.</p><p>Recalculated betweenness ends at 31.4% mean retained connectivity for node attacks and 55.6% for edge attacks. These are separate removal budgets, not equal-cost damage.</p><p>For a deterministic ranking the runs can coincide. Sampling sources or removing sites at random introduces variation.</p><p>To see the removals behind a curve, <a href="#road-snapshots">compare the attack snapshots on KY-2</a>.</p>

.. _defenses-ky2:

.. raw:: html

   <span id="ky2-repair"></span>

.. _reconnect-ky-2-after-a-fixed-attack:

Reconnecting the KY-2 water network
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Once the attack has taken place, the choice changes. Which links
would reconnect the surviving sites? The vertical axis is the size of the
largest connected component (LCC) divided by the original node count.
Keep the damaged starting graph fixed so that each policy gets the
same repair problem.

.. raw:: html

   <div class="study-introduction" data-study="edge-defense-results"><p>First remove 30 KY-2 junctions using one recalculated-betweenness attack order (seed 17). Every repair trial starts from that same damaged graph. The experiment asks whether 30 edge additions or replacements can reconnect the surviving junctions, without restoring the removed ones.</p><p>The code separates the common attack from the defense loop, runs ten seeds per repair policy, and divides each largest-component count by the original 809 nodes. Additions increase edge count; rewiring replaces one edge at a time. The dashed no-repair baseline makes the gain over the damaged state visible.</p></div><details class="study-code" data-for-figure="edge-defense-results"><summary>Run the post-attack repair comparison — code</summary><pre><code>import numpy as np
   import matplotlib.pyplot as plt
   from graph_tiger.graphs import graph_loader
   from graph_tiger.attacks import run_attack_method
   from graph_tiger.defenses import Defense

   G = graph_loader("ky2")
   removed = run_attack_method(G, "rb_node", k=30, approx=80, seed=17)
   damaged = G.copy()
   damaged.remove_nodes_from(removed)
   policies = ["rewire_edge_random", "rewire_edge_random_neighbor",
               "rewire_edge_preferential_random", "add_edge_random",
               "add_edge_preferential"]
   for policy in policies:
       trials = []
       for seed in range(10):
           sim = Defense(damaged, attack=None, defense=policy, k_d=30,
                         runs=1, steps=30, seed=seed,
                         robust_measure="largest_connected_component")
           trials.append(np.asarray(sim.run_single_sim()) / len(G))
       values = np.asarray(trials)
       x = np.arange(values.shape[1])
       plt.plot(x, values.mean(axis=0), label=policy)
       plt.fill_between(x, *np.quantile(values, [0.1, 0.9], axis=0), alpha=0.12)
   plt.axhline(values[0, 0], color="black", linestyle="--", label="No repair")
   plt.xlabel("Edge interventions")
   plt.ylabel("LCC / original nodes")
   plt.ylim(0, 1)
   plt.legend(fontsize=8)
   plt.tight_layout()
   plt.savefig("ky2-repair.png", dpi=180)
   print("Saved ky2-repair.png")</code></pre></details><figure class="study-figure" id="edge-defense-results"><a href="guide-results/defenses-edge.svg" target="_blank"><img src="guide-results/defenses-edge.svg" alt="Five edge repair policies compared against the unchanged damaged KY-2 network" loading="lazy"></a><figcaption>Every policy starts from the same KY-2 graph after 30 RB node removals (attack seed 17). Ten defense seeds, 0–9; mean and 10th–90th percentile range. The dashed line is no repair. One addition increases edge count; one rewiring replaces an edge. These are action budgets, not equal construction costs. <a href="guide-results/defenses-edge.csv">Run data (CSV)</a> · <a href="guide-results/defenses-edge.json">Parameters and versions</a> · <a href="guide-results/run-guide-studies.py">Core study script</a> · <a href="reproducibility.html#core-rerun">Run instructions</a>. Select a plot to open it at full size.</figcaption></figure><p class="study-interpretation">An upward jump means a new connection has joined previously separate components. A flat segment may still change paths within a component, but that change is invisible to the selected connectivity measure. The plot evaluates topological reconnection, not geographic feasibility or engineering cost.</p><p>The common damaged baseline retains 26.7% of the original nodes. Adding links between low-degree sites brings that share to 96.3% after 30 repairs. That is the maximum possible recovery under this policy. All 779 surviving sites are connected, but the 30 removed sites remain closed. The denominator is still the original 809 sites.</p><p>Random-neighbor rewiring reaches 93.9% on average. Replacing a link can join two groups, but removing the old link can also split one.</p>

Recreating the comparison
-------------------------

The command below reproduces the eight-target comparison and the
timing of the bypass. For the 30-removal experiments, use the
:ref:`scripts and settings for the attack and repair curves <core-rerun>`.

Extract the `study bundle <tiger-studies.zip>`_ as described in :doc:`case-studies`. Run the command from the extracted folder.

.. code-block:: console

   python studies.py results --full --study water

`Observations <study-results/water.csv>`_ · `Figure <study-results/water.svg>`_ · `Follow-up data <study-results/reconnect.csv>`_ · `Follow-up figure <study-results/reconnect.svg>`_ · `Settings <study-results/settings.json>`_ · `Sources <study-results/sources.txt>`_

**Related tutorials**  :doc:`tutorial-measure` · :doc:`tutorial-importance` · :doc:`tutorial-removals` · :doc:`tutorial-protection` · :doc:`tutorial-choose` · :doc:`tutorial-investments`
