.. _defense-measures:

Network defenses
================

.. raw:: html

   <p class="lead">If you can protect three sites, how much does it matter which three you choose? Compare a ranking with a random choice under the same eight attempts to remove sites.</p>
   <p>The comparison depends on what the crew can change. For protection, draw a random set of sites. For construction or rewiring, give both crews the same choice of links and the same budget.</p>
   <div class="table-scroll"><table><thead><tr><th>Intervention</th><th>Question</th><th>Random comparison</th></tr></thead><tbody><tr><td>Protect nodes</td><td>Which nodes should survive an attempted removal?</td><td>Protect the same number of nodes at random.</td></tr><tr><td>Add edges</td><td>Where would a new link provide a detour?</td><td>Choose from the allowed links at random for the same cost.</td></tr><tr><td>Rewire edges</td><td>Which links can you move without adding more?</td><td>Rewire at random under the same rules.</td></tr></tbody></table></div>

.. _defenses-section-1:

.. raw:: html

   <span id="section-1"></span>

Node protection
---------------

.. raw:: html

   <p>If a crew can guard just three sites, which three should it choose? NetShield estimates which group of nodes would cause a large drop in <a href="adjacency.html#what-changes-when-a-link-breaks">spectral radius</a> if removed. It accounts for overlap. Two well-connected neighbors may contribute to many of the same walks, so the second can add less protection than a site farther away. We can test whether guarding those nodes also keeps more people connected.</p><div class="study-introduction" data-study="node-defense-results"><p>On the 34-node karate graph, compare no protection with protection of three randomly selected or NetShield-selected nodes. The budget <code>k_d</code> sets the number of protected nodes. Each run then makes eight recalculated-degree (RD) attack attempts. The curve tracks the size of the largest connected component (LCC) as a fraction of the original 34 nodes. A protected node survives an attempted removal.</p><p>The code uses an Attack simulation because the intervention prevents node deletion during an attack. TIGER computes the order before applying protection, so a protected target is skipped rather than replaced with another target. In this example, both rankings give each link unit weight.</p></div><details class="study-code" data-for-figure="node-defense-results"><summary>Run the node-protection comparison — code</summary><pre><code>import numpy as np
   import matplotlib.pyplot as plt
   from graph_tiger.graphs import karate
   from graph_tiger.attacks import Attack

   G = karate()
   for policy in [None, "rnd_node", "ns_node"]:
       trials = []
       for seed in range(20):
           sim = Attack(G, attack="rd_node", steps=8, defense=policy,
                        k_d=0 if policy is None else 3, runs=1, seed=seed)
           trials.append(np.asarray(sim.run_single_sim()) / len(G))
       mean = np.mean(trials, axis=0)
       print(policy or "No protection", "fraction after eight attempts", mean[-1])
       plt.plot(mean, label=policy or "No protection")
   plt.xlabel("Attack attempts")
   plt.ylabel("LCC / original nodes")
   plt.legend()
   plt.savefig("node-protection.png", dpi=180, bbox_inches="tight")
   print("Saved node-protection.png")</code></pre></details><figure class="study-figure" id="node-defense-results"><a href="guide-results/defenses-node.svg" target="_blank"><img src="guide-results/defenses-node.svg" alt="Retained connectivity under eight attack attempts with no, random, or NetShield node protection" loading="lazy"></a><figcaption>Karate club experiment with three protected nodes and seeds 0–19. A protected target survives an attempt, so the horizontal axis counts attempts, not successful removals. TIGER generates the RD attack order before applying protection; it does not retarget the defended graph. <a href="guide-results/defenses-node.csv">Run data (CSV)</a> · <a href="guide-results/defenses-node.json">Parameters and versions</a> · <a href="guide-results/run-guide-studies.py">Core study script</a> · <a href="reproducibility.html#core-rerun">Run instructions</a>. Select a plot to open it at full size.</figcaption></figure><p class="study-interpretation">Read the curves at the same number of attempts. If 29 of the original 34 members remain together, the height is 29/34, or 85.3%. A higher curve can reflect fewer successful removals, less fragmentation among the remaining nodes, or both.</p><p>After eight attempts the mean share in the largest component is 14.7% without protection, 27.9% with random protection and 85.3% with NetShield. Changing the role of edge weights can change the targets on other networks.</p>

What protection does depends on the process. On the line A–B–C,
guarding B against removal keeps both links intact. Infection can still
spread along them. Vaccination changes susceptibility, while blocking
contacts changes who can transmit. Track both pair counts and infections
in :doc:`the same timeline <combinations>` to see the difference.

In a direct cascade simulation, a node defense doubles the selected
capacities. A larger capacity can prevent an overload, but a node chosen
for the initial attack still fails. Use ``Defense`` for new links and rewiring after
an attack. To restore a failed link, use a :doc:`repair action <recovery>`.

If no single site is worth protecting, consider :doc:`adding another route <additions>`.

.. rst-class:: practice

   **Practice**  :doc:`Comparing attack and defense strategies <tutorial-protection>`
