.. _visualizing-processes:

Visualizing simulations
=======================

A **state map** shows how a process is distributed across the network at a
particular step. The total number of affected nodes alone cannot tell you
whether they are clustered or scattered.

Four infected people could be neighbors or belong to four separate
clusters. Compare the map with the count from the **same run** to see
where infection could spread next.

.. _visualization-visualization-transition-comparison:

.. raw:: html

   <span id="visualization-transition-comparison"></span>

.. _selected-transition-snapshots:

Snapshots at selected time steps
--------------------------------

Keep the layout fixed and let color show the change in node state. To capture a few key steps, use the transition selector.

.. raw:: html

   <p><code>plot_transition=True</code> saves selected states from the first run; it does not change the layout or dynamics. In this SIR example, 5 of the 34 people in the karate graph start infected (<code>c=0.15</code>, rounding 34 × 0.15 down). Each round, transmission has a 20% chance per infected–susceptible contact (<code>b=0.2</code>) and each infected person has an 8% chance of recovery (<code>d=0.08</code>).</p><p>With seed 17 and 30 rounds, TIGER selects steps 0, 1, 2 and 30. It also looks for the first count halfway between the initial and final infected counts. Both counts are five here, so that choice repeats step 0 and adds no extra frame.</p><div class="vis-grid"><figure><a href="guide-results/vis-state-0.svg" target="_blank"><img src="guide-results/vis-state-0.svg" alt="Transition snapshot at step 0" loading="lazy"></a><figcaption>Transition snapshot at step 0 · <a href="guide-results/vis-state-0.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-1.svg" target="_blank"><img src="guide-results/vis-state-1.svg" alt="Transition snapshot at step 1" loading="lazy"></a><figcaption>Transition snapshot at step 1 · <a href="guide-results/vis-state-1.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-2.svg" target="_blank"><img src="guide-results/vis-state-2.svg" alt="Transition snapshot at step 2" loading="lazy"></a><figcaption>Transition snapshot at step 2 · <a href="guide-results/vis-state-2.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-30.svg" target="_blank"><img src="guide-results/vis-state-30.svg" alt="Transition snapshot at step 30" loading="lazy"></a><figcaption>Transition snapshot at step 30 · <a href="guide-results/vis-state-30.pdf">PDF</a></figcaption></figure></div><p>Teal is susceptible, orange infected, and purple recovered. Positions stay fixed, while colors track the process. Fewer orange nodes late in the run can reflect recovery rather than a small total outbreak. The images use TIGER’s recorded states and transition selection with a consistent documentation palette.</p><details class="study-code" data-gallery-example="transition"><summary>Save transition snapshots — code</summary><p>One seeded run records the state at each step. Every snapshot uses the same layout.</p><pre><code>from pathlib import Path
   import matplotlib.pyplot as plt
   import networkx as nx
   from graph_tiger.graphs import graph_loader
   from graph_tiger.diffusion import Diffusion

   G = graph_loader(&quot;karate&quot;)
   nx.set_edge_attributes(G, 1.0, &quot;weight&quot;)
   sim = Diffusion(G, model=&quot;SIR&quot;, b=0.2, d=0.08, c=0.15,
                   seed=17, runs=1, steps=30, plot_transition=True)

   sim.save_dir = str(Path(&quot;plots&quot;) / &quot;sir-transitions&quot;)
   Path(sim.save_dir).mkdir(parents=True, exist_ok=True)
   sim.run_simulation()
   plt.close(&quot;all&quot;)
   print(sim.save_dir)</code></pre></details>

Reading a state map
-------------------

In SIR, someone who leaves the infected state can remain visible as
recovered. Read the direct SIR curve as a recovered count. For current
infections, ``sim.sim_info[t]['failed']`` is already a count. The plotting
call above resets the history. To inspect the same run, create the
simulation again with the same seed and replace ``sim.run_simulation()``
with ``sim.run_single_sim()``. At steps 0, 1, 2 and 30 the counts are
5, 9, 14 and 5.

In a voter run, follow the opinion named in the legend because a node can change
its opinion again. In a competition, distinguish the two messages
before interpreting the total for the tracked one.

For local redistribution, inspect load relative to capacity at the same
step. A nearly full site can still be working. Compare the failed set
with the next round before concluding that a transfer caused an outage.

If only one of ten runs infects a particular site, the first map
can show that site as infected or susceptible. A mean curve cannot
identify which site it was. For paired pictures, keep the same run,
positions and state key and mark the intervention time on the curve.

A map describes one realization. :doc:`Compare variation across runs <results-plots>` with a curve.

.. rst-class:: practice

   **Practice**  :doc:`Simulating epidemics <tutorial-epidemic>` · :doc:`Simulating information diffusion <tutorial-messages>` · :doc:`Simulating cascading failures <tutorial-cascades>`
