Epidemiological networks
========================

**Prevalence** is the fraction of people infected at a given time. When
recovery makes reinfection possible, measuring prevalence near the end of
a run helps distinguish a brief outbreak from persistent circulation.
Counting everyone ever infected can obscure that difference.

**Does vaccinating the most connected people reduce persistence?**

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

Comparison
----------

Use the static graph from the South African household contact study.
It has 340 people and 542 distinct contact pairs. In each SIS round, transmission has a 6% chance per
infected–susceptible contact and recovery has a 5% chance per infected
person. Recovery makes a person susceptible again.

Select 3% of the people for initial infection, rounding down to ten.
Compare no vaccination with vaccinating the fifteen people who have
the most contacts or fifteen chosen at random. If a vaccinated person
was among the ten initial infections, remove that infection without
selecting a replacement.

**Prevalence** divides the number currently infected by all 340
people, including those vaccinated. If 17 are infected at round
251, that round contributes 17/340 = **5%**. Average the fractions
for rounds 251 through 300, then average across forty seeds. An
outbreak that ends before round 251 contributes zero to this
measure of late prevalence.

Results
-------

Late prevalence averages **4.31%** without vaccination, **3.64%** with high-degree selection and **3.71%** with random selection.

.. figure:: _extra/study-results/households.svg
   :alt: Late prevalence averages 4.31% without vaccination, 3.64% with high-degree selection and 3.71% with random selection.
   :align: center

   Dots mark the mean. Lines span observed values within each group.

The two selection means differ by about 0.07 percentage points. The ranges overlap substantially. The experiment gives little basis for preferring one placement rule. The static links discard duration and timing. The rates are illustrative and do not provide a calibrated forecast.

Does the same choice minimize peak prevalence?
----------------------------------------------

Calculate the peak within each run before averaging. The three means are
7.99%, 7.33% and 7.27%. The ordering of the two vaccination rules reverses
by a small margin. Check both outcomes across transmission and recovery
settings before choosing a rule. In SIR, measure peak infections from
the infection history because the direct curve counts recoveries.

What changes when contacts are blocked later?
---------------------------------------------

Blocking contacts changes who can transmit. Keep the same fifteen
high-degree sites and block their incident contacts at round zero or
five. Start each trial with ten infected sites. Reuse those starts for
both schedules and for both processes. This is a separate 60-round
experiment with twenty seeds per setting.

Each pair of values gives the mean peak number infected with immediate
blocking and with a five-round delay, in that order. The first row uses
the household study’s original probabilities. The next two rows vary
transmission and recovery separately.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Transmission
     - Recovery
     - SIS peak, early / late
     - SIR peak, early / late
   * - 0.06
     - 0.05
     - 24.10 / 22.90
     - 19.35 / 18.50
   * - 0.09
     - 0.05
     - 29.60 / 26.80
     - 23.35 / 22.20
   * - 0.06
     - 0.10
     - 15.95 / 15.65
     - 13.85 / 13.75

With the original probabilities, delaying the block lowers the sample mean
peak by 1.20 people in SIS and 0.85 in SIR. The peak measures the busiest
round. The final infection count and the number of people ever infected
capture different aspects of the outbreak.

At the first setting SIS ends with 17.45 and 16.00 infections on
average. In SIR, 31.8 and 30.6 people have been infected by round
sixty, including those who recovered. The CSV leaves that cumulative
field empty for SIS because a person can be infected repeatedly.

These sample means happen to be lower for the delayed block. Matched
starts do not force identical later transmissions on different
contact graphs. Inspect the paired runs and repeat on fresh starts
before drawing a conclusion about timing.

.. raw:: html

   <span id="earlier-experiments"></span>

How contacts and immunity affect an outbreak
--------------------------------------------

The household study used one observed contact network. To isolate
the effect of adding contacts, compare the same group before and
after adding links. To study reinfection, distinguish the people
infected at one instant from those infected at any point.

The following comparisons use smaller networks so we can follow
individual contacts. Start with vaccination and new contacts under
SIS, then examine how lasting immunity changes the interpretation
of an SIR outbreak.

.. _epidemics-sis-studies:

.. _sis-studies:

SIS experiments
~~~~~~~~~~~~~~~

The first study removes transmission opportunities through vaccination.
The second adds contacts. In both, the outcome is the fraction currently
infected. To estimate whether an infection can persist when people can
catch it again, see the `effective strength criterion
<references.html#ref-wang2003epidemic>`_.

.. _epidemics-intervention-study:

.. raw:: html

   <span id="intervention-study"></span>

.. _vaccination-and-transmission-sweep:

Node vaccination at different transmission probabilities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p>Compare no vaccination, random vaccination, and NetShield vaccination at the same budget. Vary b while keeping recovery, graph, initial infection fraction, duration, and run count fixed.</p><div class="study-introduction" data-study="epidemic-results"><p>The contact network is one fixed 100-node Barabási–Albert graph (m=3, graph seed 17). We compare no vaccination, five randomly vaccinated nodes, and five NetShield-selected nodes. Transmission probabilities are 0.02, 0.04, and 0.08 per infected–susceptible contact per step; recovery probability is 0.2.</p><p>For each setting, the code runs 20 seeds for 150 steps with an initial infection fraction of 0.1. It reads infected counts from the SIS trajectory and divides by 100. Compare the same transmission color across the three panels. Vaccinated initial infections are removed rather than replaced, so the intervention can change both initial prevalence and later spread.</p></div><details class="study-code" data-for-figure="epidemic-results"><summary>Run the SIS vaccination study — code</summary><pre><code>import numpy as np
   import matplotlib.pyplot as plt
   from graph_tiger.graphs import graph_loader
   from graph_tiger.diffusion import Diffusion

   G = graph_loader("BA", n=100, m=3, seed=17)
   for method in [None, "rnd_node", "ns_node"]:
       plt.figure()
       for b in [0.02, 0.04, 0.08]:
           trials = []
           for seed in range(20):
               sim = Diffusion(G, model="SIS", b=b, d=0.2, c=0.1,
                               runs=1, steps=150, seed=seed,
                               diffusion=None if method is None else "min",
                               method=method, k=0 if method is None else 5)
               trials.append(np.asarray(sim.run_single_sim()) / len(G))
           values = np.asarray(trials)
           x = np.arange(values.shape[1])
           plt.plot(x, values.mean(axis=0), label=f"b={b:.2f}")
           plt.fill_between(x, *np.quantile(values, [0.1, 0.9], axis=0), alpha=0.12)
       plt.title(method or "No vaccination")
       plt.xlabel("Simulation steps")
       plt.ylabel("Infected fraction")
       plt.ylim(0, 1)
       plt.legend()
       path = f"sis-{method or 'baseline'}.png"
       plt.savefig(path, dpi=180, bbox_inches="tight")
       print("Saved", path)</code></pre></details><figure class="study-figure" id="epidemic-results"><a href="guide-results/epidemics-none.svg" target="_blank"><img src="guide-results/epidemics-none.svg" alt="SIS prevalence without vaccination for three transmission probabilities" loading="lazy"></a><a href="guide-results/epidemics-rnd_node.svg" target="_blank"><img src="guide-results/epidemics-rnd_node.svg" alt="SIS prevalence with five randomly vaccinated nodes" loading="lazy"></a><a href="guide-results/epidemics-ns_node.svg" target="_blank"><img src="guide-results/epidemics-ns_node.svg" alt="SIS prevalence with five NetShield vaccinated nodes" loading="lazy"></a><figcaption>Means and 10th–90th percentile ranges across seeds 0–19; b=0.02, 0.04, 0.08, d=0.2, c=0.1. All panels share the same axes. Vaccinated initial infections are removed rather than replaced, so vaccination can change both initial prevalence and subsequent transmission. <a href="guide-results/epidemics.csv">Run data (CSV)</a> · <a href="guide-results/epidemics.json">Parameters and versions</a> · <a href="guide-results/run-guide-studies.py">Core study script</a> · <a href="reproducibility.html#core-rerun">Run instructions</a>. Select a plot to open it at full size.</figcaption></figure><p class="study-interpretation">At b=0.04, mean prevalence at step 150 was 14.25% without vaccination, 10.20% with random vaccination and 0% with NetShield.</p><p>All 20 NetShield runs ended with no infections at this transmission rate. The higher transmission rate tests whether the same protection still prevents persistent infection.</p><details><summary>Optional larger AS-733 benchmark</summary><p>The AS-733 snapshot contains 3,015 autonomous systems. The loader removes 383 self-loops, leaving 5,156 links between distinct systems.</p><p>Every site starts infected before vaccination (<code>c=1</code>). The recovery probability per round is 1% and <code>b</code> varies from 0 to 0.004 per contact. Start with two runs of 100 steps. To run the full experiment, set <code>runs, steps = 10, 5000</code>. That setting takes several minutes and uses more memory. The figures above use the smaller network described there.</p><pre><code>import numpy as np
   import matplotlib.pyplot as plt
   from graph_tiger.graphs import graph_loader
   from graph_tiger.diffusion import Diffusion

   G = graph_loader("as_733")
   assert (len(G), G.size()) == (3015, 5156)
   runs, steps = 2, 100
   fig, axes = plt.subplots(1, 3, figsize=(14, 4))
   for ax, method in zip(axes, [None, "rnd_node", "ns_node"]):
       for b in [0.0, 0.001, 0.002, 0.003, 0.004]:
           sim = Diffusion(G, model="SIS", b=b, d=0.01, c=1,
                           runs=runs, steps=steps, seed=17,
                           diffusion=None if method is None else "min",
                           method=method, k=0 if method is None else 5)
           prevalence = np.asarray(sim.run_simulation()) / len(G)
           ax.plot(prevalence, label=f"b={b:.3f}")
       ax.set(title=method or "No vaccination", xlabel="Steps",
              ylabel="Infected fraction", ylim=(0, 1))
       ax.legend()
   fig.tight_layout()
   fig.savefig("epidemic-interventions.png", dpi=180)</code></pre></details><p>The full optional benchmark uses 5,000 steps on AS-733. The <code>as_733</code> loader selects the AS-733 snapshot, which is distinct from the separately available Oregon-1 dataset. Initially selected infected nodes that are vaccinated are removed from the infected set, so realized initial infection counts can differ between interventions.</p>

.. _epidemics-added-contact-study:

.. raw:: html

   <span id="added-contact-study"></span>

.. _added-contact-comparison:

Five new contacts and their effect on SIS prevalence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <div class="study-introduction" data-study="spread-results"><p>What happens to the fraction of people infected if the 34 members of the karate club make five new contacts? Compare the original network with one that has five extra edges chosen at random. In both cases, set the transmission probability to 0.08, the recovery probability to 0.2 and the initial infected fraction to 0.1.</p><p>The code adds contacts before each simulation and runs both conditions for 150 steps over 20 seeds. It plots the mean infected fraction at each step. The published figure also shades the 10th to 90th percentiles across runs.</p></div><details class="study-code" data-for-figure="spread-results"><summary>Run the added-contact comparison — code</summary><pre><code>import numpy as np
   import matplotlib.pyplot as plt
   from graph_tiger.graphs import karate
   from graph_tiger.diffusion import Diffusion

   G = karate()
   for method in [None, "add_edge_random"]:
       trials = []
       for seed in range(20):
           sim = Diffusion(G, model="SIS", b=0.08, d=0.2, c=0.1,
                           diffusion="max" if method else None,
                           method=method, k=5 if method else 0,
                           runs=1, steps=150, seed=seed)
           trials.append(np.asarray(sim.run_single_sim()) / len(G))
       plt.plot(np.mean(trials, axis=0), label=method or "Unchanged network")
   plt.xlabel("Simulation steps")
   plt.ylabel("Infected fraction")
   plt.legend()
   plt.savefig("sis-contacts.png", dpi=180, bbox_inches="tight")
   print("Saved sis-contacts.png")</code></pre></details><figure class="study-figure" id="spread-results"><a href="guide-results/epidemics-spread.svg" target="_blank"><img src="guide-results/epidemics-spread.svg" alt="SIS prevalence on unchanged karate network and with five extra random edges" loading="lazy"></a><figcaption>Twenty runs, seeds 0–19, b=0.08, d=0.2 and c=0.1. The same parameters are used with and without five added edges. Shading shows run-to-run variability; this small experiment does not establish a universally beneficial intervention. <a href="guide-results/epidemics-spread.csv">Run data (CSV)</a> · <a href="guide-results/epidemics-spread.json">Parameters and versions</a> · <a href="guide-results/run-guide-studies.py">Core study script</a> · <a href="reproducibility.html#core-rerun">Run instructions</a>. Select a plot to open it at full size.</figcaption></figure><p class="study-interpretation">At step 150, mean prevalence was 41.2% on the original network and 27.9% with five extra contacts. This difference is already visible at step 50, when the means were 41.2% and 31.6%.</p><p>Twenty outbreaks on a 34-person network give a noisy estimate at a single step. Compare more seeds and average over several late steps, as in the household study above.</p>

.. _epidemics-sir-studies:

.. _sir-studies:

SIR experiments
~~~~~~~~~~~~~~~

With lasting immunity, the final outbreak size and the peak number infected can tell different stories. Start with a single run, then compare it with a distribution of runs.

.. _epidemics-sir-history:

.. raw:: html

   <span id="sir-history"></span>

.. _one-sir-trajectory:

A single outbreak
~~~~~~~~~~~~~~~~~

.. raw:: html

   <div class="study-introduction" data-study="sir-results"><p>This small example uses the 34-node karate contact graph, three initially infected nodes, transmission probability 0.08, and recovery probability 0.2. There is no vaccination. Simulation seed 17 selects one realization, followed for 150 steps.</p><p>For SIR, the returned trajectory counts recovered nodes rather than currently infected nodes. The code therefore reads both fields from the step history, divides by 34, and obtains the susceptible fraction as one minus infected minus recovered. The three curves describe mutually exclusive states and sum to one.</p></div><details class="study-code" data-for-figure="sir-results"><summary>Run and read one SIR realization — code</summary><pre><code>import numpy as np
   import matplotlib.pyplot as plt
   from graph_tiger.graphs import karate
   from graph_tiger.diffusion import Diffusion

   G = karate()
   sim = Diffusion(G, model="SIR", b=0.08, d=0.2, c=0.1,
                   runs=1, steps=150, seed=17)
   sim.run_single_sim()
   infected = np.array([sim.sim_info[t]["failed"] for t in range(151)]) / len(G)
   recovered = np.array([sim.sim_info[t]["recovered"] for t in range(151)]) / len(G)
   plt.plot(1 - infected - recovered, label="Susceptible")
   plt.plot(infected, label="Infected")
   plt.plot(recovered, label="Recovered")
   plt.xlabel("Simulation steps")
   plt.ylabel("Fraction of original nodes")
   plt.legend()
   plt.savefig("sir-counts.png", dpi=180, bbox_inches="tight")
   print("Saved sir-counts.png")</code></pre></details><figure class="study-figure" id="sir-results"><a href="guide-results/epidemics-sir.svg" target="_blank"><img src="guide-results/epidemics-sir.svg" alt="Susceptible infected and recovered fractions in one karate-club SIR realization" loading="lazy"></a><figcaption>A single realization, seed 17, on the 34-node karate-club graph. b=0.08, d=0.2, c=0.1; no vaccination. Susceptible, infected and recovered fractions sum to one at every step. The recovered curve accumulates past infections; it is not current prevalence. <a href="guide-results/epidemics-sir.csv">Run data (CSV)</a> · <a href="guide-results/epidemics-sir.json">Parameters and versions</a> · <a href="guide-results/run-guide-studies.py">Core study script</a> · <a href="reproducibility.html#core-rerun">Run instructions</a>. Select a plot to open it at full size.</figcaption></figure><p class="study-interpretation">Three people were infected at the start. By step 150, 22 of 34 people had recovered (64.7%) and no one was still infected. How often does an outbreak end with just the first three cases?</p><p>With pre-vaccination, the recovered field includes vaccinated nodes. Subtract the initially vaccinated count when measuring cumulative recoveries caused by the simulated outbreak. If infection remains at the last step, the final recovered fraction is not yet the completed outbreak size.</p>

.. _epidemics-outbreak-distribution:

.. raw:: html

   <span id="outbreak-distribution"></span>

Repeated SIR outbreaks
~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <div class="study-introduction" data-study="sir-ensemble-results"><p>Use the same 34-node karate topology and SIR probabilities as the single-run example, explicitly set all contact weights to one, and run seeds 0–99. Simulations continue for 300 steps so the recorded recovered fraction can be interpreted as completed outbreak size only after infection has disappeared.</p><p>The code collects two different outputs: one final recovered fraction per run for the histogram, and a full infected-fraction trajectory per run for the prevalence plot. Histogram height counts runs; the time-series line is mean current infection and its band is the 10th–90th percentile range. Only the first 80 time steps are displayed, but the CSV includes all 301 recorded states.</p></div><details class="study-code" data-for-figure="sir-ensemble-results"><summary>Run the repeated SIR experiment — code</summary><pre><code>import numpy as np
   import networkx as nx
   from graph_tiger.diffusion import Diffusion

   G = nx.karate_club_graph()
   nx.set_edge_attributes(G, 1.0, &quot;weight&quot;)
   outbreaks, infected_runs = [], []
   for seed in range(100):
       sim = Diffusion(G, model=&quot;SIR&quot;, b=0.08, d=0.2, c=0.1,
                       runs=1, steps=300, seed=seed)
       sim.run_single_sim()
       outbreaks.append(sim.sim_info[300][&quot;recovered&quot;] / len(G))
       infected_runs.append([sim.sim_info[t][&quot;failed&quot;] / len(G) for t in range(301)])
   print("Mean recovered fraction at step 300", np.mean(outbreaks))
   print("Mean of the individual peak infected fractions", np.mean(np.max(infected_runs, axis=1)))
   print("Outbreaks still active at step 300", sum(run[-1] &gt; 0 for run in infected_runs))</code></pre></details><figure class="study-figure" id="sir-ensemble-results"><a href="guide-results/sir-outbreak-distribution.svg" target="_blank"><img src="guide-results/sir-outbreak-distribution.svg" alt="Distribution of final recovered fractions across 100 SIR runs" loading="lazy"></a><a href="guide-results/sir-ensemble-prevalence.svg" target="_blank"><img src="guide-results/sir-ensemble-prevalence.svg" alt="Mean SIR prevalence and run-to-run interval" loading="lazy"></a><figcaption>Seeds 0–99; b=0.08, d=0.2, c=0.1. The prevalence plot shows the first 80 of 300 simulated steps. <a href="guide-results/sir-prevalence.csv">Full prevalence trajectories (CSV)</a> contain all 301 timesteps for each of the 100 seeds, sufficient to reconstruct the mean and percentile band. The data link below contains final outbreak sizes. <a href="guide-results/sir-ensemble.csv">Data (CSV)</a> · <a href="guide-results/sir-ensemble.json">Parameters</a> · <a href="reproducibility.html#extended-rerun">Rerun this study</a>.</figcaption></figure><p class="study-interpretation">Only 2 of 100 outbreaks ended with the first three cases. On average, 56.3% of the club had recovered by step 300. No run had an active infection left.</p><p>The second number printed by the code averages the peak of each run (24.6%). The peaks can occur in different rounds, so reading the highest point on the mean curve answers a different question.</p>

.. _epidemics-epidemic-snapshots:

.. raw:: html

   <span id="epidemic-snapshots"></span>

.. _sir-network-states:

Infections and recoveries by node
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <div class="study-introduction" data-study="epidemic-state-results"><p>A prevalence curve gives the number infected at each step. To see whether the remaining infections cluster around particular contacts, follow the same people across four snapshots.</p><p>This illustration uses a synthetic 60-node Barabási–Albert contact graph, with two links introduced per new node and graph seed 17. Initially six nodes are infected. Each infected–susceptible contact transmits with probability 0.15 per step, and infected nodes recover with probability 0.08. We inspect steps 0, 3, 10, and 30 of simulation seed 17.</p><p>Run the epidemic once and read the saved states at the four selected steps. In each state, <code>status</code> records current infection in graph node order. The <code>protected</code> set records immunity. No one was vaccinated here, so every immune node has recovered. Teal means susceptible, orange infected, and blue recovered. The plotting loop below uses the stored colors without recomputing positions. These are topological contact locations, not geographic locations.</p></div><details class="study-code" data-for-figure="epidemic-state-results"><summary>Generate and draw the SIR states — code</summary><pre><code>import matplotlib.pyplot as plt
   from matplotlib.lines import Line2D
   import networkx as nx
   from graph_tiger.diffusion import Diffusion

   G = nx.barabasi_albert_graph(60, 2, seed=17)
   pos = nx.spring_layout(G, seed=17, weight=None)
   sim = Diffusion(G, model="SIR", b=0.15, d=0.08, c=0.1,
                   runs=1, steps=30, seed=17)
   sim.run_single_sim()
   states = {}
   for t in [0, 3, 10, 30]:
       state = sim.sim_info[t]
       recovered = state["protected"]
       infected = dict(zip(G, state["status"]))
       assert len(recovered) == state["recovered"]
       assert sum(infected.values()) == state["failed"]
       print(t, "infected", state["failed"], "recovered", state["recovered"])
       states[t] = {n: "#5765b0" if n in recovered else
                    "#cf6636" if infected[n] else "#157a79" for n in G}

   legend = [("#157a79", "Susceptible"), ("#cf6636", "Infected"), ("#5765b0", "Recovered")]
   for t, colors in states.items():
       fig, ax = plt.subplots(figsize=(8, 6.5))
       nx.draw(G, pos, ax=ax, node_color=[colors[n] for n in G],
               node_size=140, edge_color="#b6c3c8", width=1.2, with_labels=False)
       ax.set_title(f"State at step {t}")
       ax.set_aspect("equal")
       ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=color,
                                 label=label) for color, label in legend])
       fig.savefig(f"sir-state-{t}.png", dpi=180, bbox_inches="tight")
   print("Saved four snapshots as sir-state-*.png")</code></pre></details><figure class="study-figure" id="epidemic-state-results"><a href="guide-results/sir-state-0.svg" target="_blank"><img src="guide-results/sir-state-0.svg" alt="SIR node states at step 0" loading="lazy"></a><a href="guide-results/sir-state-3.svg" target="_blank"><img src="guide-results/sir-state-3.svg" alt="SIR node states at step 3" loading="lazy"></a><a href="guide-results/sir-state-10.svg" target="_blank"><img src="guide-results/sir-state-10.svg" alt="SIR node states at step 10" loading="lazy"></a><a href="guide-results/sir-state-30.svg" target="_blank"><img src="guide-results/sir-state-30.svg" alt="SIR node states at step 30" loading="lazy"></a><figcaption>Graph seed 17, simulation seed 17; b=0.15, d=0.08, c=0.1. This is a separate illustration, not the karate outbreak-size study. <a href="guide-results/sir-snapshots.csv">Data (CSV)</a> · <a href="guide-results/sir-snapshots.json">Parameters</a> · <a href="reproducibility.html#extended-rerun">Rerun this study</a>.</figcaption></figure><p class="study-interpretation">At steps 0, 3, 10 and 30, the snapshots show 6, 21, 33 and 12 people infected and 0, 1, 22 and 48 recovered.</p><p>At step 30, all 60 people have been infected. Only 12 are still orange because the other 48 have already recovered.</p><p><a href="visualization.html#plotting-options">Shared plotting and export options</a>.</p>

To compare interventions at different times, see :ref:`the timed epidemic example <plan-06>`. For reversible opinions or competing messages, use :doc:`influence`.

Recreating the comparison
-------------------------

The command below reproduces the household vaccination and timing
comparisons. For the smaller networks, use the scripts linked below
each figure.

Extract the `study bundle <tiger-studies.zip>`_ as described in :doc:`case-studies`. Run the command from the extracted folder.

.. code-block:: console

   python studies.py results --full --study households

`Observations <study-results/households.csv>`_ · `Figure <study-results/households.svg>`_ · `Follow-up data <study-results/timing.csv>`_ · `Follow-up figure <study-results/timing.svg>`_ · `Settings <study-results/settings.json>`_ · `Sources <study-results/sources.txt>`_

**Related tutorials**  :doc:`tutorial-weights` · :doc:`tutorial-spectra` · :doc:`tutorial-epidemic` · :doc:`tutorial-protection` · :doc:`tutorial-investments`
