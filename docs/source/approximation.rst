.. _approximating-a-measure:

Approximating robustness measures
=================================

An **approximation** reduces the work needed to calculate a measure. Its
usefulness depends on which conclusions survive the error. An estimate can
be close to the network average yet rank the busiest sites incorrectly.

For a measure based on shortest paths, compare an estimate from a sample
with the full calculation on a smaller graph. Check both the average and
the ranking if you plan to use both.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _plan-estimate:

.. _comparing-an-approximation-with-a-full-calculation:

Approximate and exact betweenness
---------------------------------

`Average vertex betweenness <measures.html#average-vertex-betweenness>`_
counts how many trips pass through a typical site. On an undirected graph, assume one trip
per unordered pair, split equally across routes that tie for shortest.
On a directed graph, sample sources and follow outgoing arcs. Count
the return trip separately when it exists.

To check the average by hand, use a wheel with a hub and a ring of seven
outer sites.

Of the 28 pairs, 14 connect directly by the seven spokes and seven
outer links. Each of the other 14 pairs needs two hops, so each trip
gives one unit of credit in total to intermediate sites. The exact
average is **14/8 = 1.75**.

Sampling three starting sites (``k=3``) reduces the number of paths to
trace. Every trip starting from the hub is direct, so including it in the
sample can change the estimate. Keep the wheel fixed and vary the sample
with ``seed``. The **absolute error** is the size of the difference
between the estimate and 1.75. Use ``raw=True`` to avoid rounding before
subtraction.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   wheel = nx.wheel_graph(8)
   metric = 'average_vertex_betweenness'
   exact = run_measure(wheel, metric, raw=True)
   for seed in [17, 18, 19]:
       estimate = run_measure(wheel, metric, k=3, seed=seed, raw=True)
       print(seed, estimate, abs(estimate - exact))
   assert abs(exact - 1.75) < 1e-10

For example, an estimate of 1.823 misses the exact average by
about **0.073**. The last column reports this error for each sample.
On a larger network, repeat the comparison at several sample sizes
before deciding how many starting sites to use.

.. _mixed-measure-options:

.. _does-sampling-one-measure-affect-the-others:

Combining estimates with exact scores
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A sample can change the estimated number of trips through a site even
when the network stays connected. To check both quantities on the same
wheel, ask ``evaluate`` for betweenness and the number of reachable
pairs. In ``measure_options``, set ``k`` only for betweenness.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   wheel = nx.wheel_graph(8)
   metric = "average_vertex_betweenness"
   for options in [{metric: {"k": 3}}, {}]:
       report = evaluate(wheel, metrics=[metric, "reachable_pairs"],
                         measure_options=options, seed=17)
       print(report["scores"])
       assert report["scores"]["reachable_pairs"] == 28

Only the betweenness estimate changes. With three starting sites it
is about **1.68**. With all eight it is **1.75**. Both calls count all
**28** reachable pairs.

Why did the first example give **1.82** with the same seed?
``run_measure`` samples directly with seed 17. ``evaluate`` uses
17 to generate a seed for each trial. To reproduce its sample in
``run_measure``, pass ``k=3`` and ``seed=report["cases"][0]["seed"]``.

.. _sampled-alternative-betweenness:

Sampling pairs for alternative-path betweenness
-----------------------------------------------

**Alternative-path betweenness** gives credit to routes that could carry
traffic if a shortest route were lost. For each pair, it splits one unit
of credit equally among up to ``k`` shortest routes without repeated
sites.

In a triangle with links 0–1, 1–2 and 0–2, ordinary betweenness gives site
1 no credit for the direct trip from 0 to 2. With ``k=2`` the direct route
and the detour 0–1–2 get half each. Site 1 earns **1/2** for the only pair
that can pass through it. Each link earns the share of every route that
uses it.

.. code-block:: python

   import networkx as nx
   from graph_tiger.structure import alternative_betweenness

   triangle = nx.cycle_graph(3)
   assert alternative_betweenness(triangle, node=1, k=1) == 0
   assert alternative_betweenness(triangle, node=1, k=2) == .5

On a 40-site graph there are 40 × 39 / 2 = 780 pairs. Suppose we
want to consider up to three routes per pair but have time to
examine only 10% of the pairs. Set ``k=3`` and ``q=78``. TIGER scales
the sampled credit by 780/78 = 10. For a normalized vertex score it
then divides by the 39 × 38 / 2 = 741 pairs that exclude that vertex.

Can we still identify the ten busiest sites? Score every site on
the same graph twice. Vary only the number of pairs. Omitting ``q``
uses all pairs and keeps the three-route limit.

.. code-block:: python

   import networkx as nx
   from graph_tiger.structure import alternative_betweenness

   graph = nx.powerlaw_cluster_graph(40, 2, 0.18, seed=2021)
   sample = alternative_betweenness(graph, k=3, q=78, seed=7)
   full = alternative_betweenness(graph, k=3)

   def top_ten(scores):
       return set(sorted(scores, key=scores.get, reverse=True)[:10])

   print(sample[0], full[0])
   print(len(top_ten(sample) & top_ten(full)))

Here site 0 scores about **0.522** in the sample and **0.496** on
all pairs. Nine sites appear in both top tens. Over 30 samples
(seeds 2021 through 2050), the median overlap was also nine.

When routes tie for the last place among the three, the order of
neighbors can decide which one gets credit. Even copying a graph
can change that order. Reuse the same graph and vary the sampling
seed to measure the effect of sampling alone. See
:ref:`alternative-score-api` for scoring one site or link.

.. _measures-approximation:

.. raw:: html

   <span id="approximation"></span>

.. _approximation-and-runtime:

Accuracy and runtime
--------------------

Sampling different routes can move an estimate in either direction.
Leaving out positive terms in a sum always lowers it. Consider
`effective resistance <laplacian.html#effective-resistance>`_ on the four-site ring.
Its Laplacian eigenvalues are 0, 2, 2 and 4. With ``k=3`` we keep
0, 2 and 2. The estimate is :math:`4(1/2+1/2)=4` ohms. Omitting
:math:`4 \times 1/4` costs one ohm out of five, a **20% underestimate**.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   ring = nx.cycle_graph(4)
   exact = run_measure(ring, 'effective_resistance')
   estimate = run_measure(ring, 'effective_resistance', k=3)
   assert exact == 5 and estimate == 4

By default ``run_measure`` uses all sources or the full spectrum.
The direct ``generalized_robustness_index`` function defaults to ``k=30``.

.. raw:: html

   <p>Use the measure’s usual name with <code>k</code>. The table distinguishes a sample of paths from a partial spectrum. For alternative paths, <code>k</code> limits routes per pair and <code>q</code> controls sampling.</p><div class="table-scroll measure-approximation-table" role="region" aria-label="How k controls each measure approximation" tabindex="0"><table><thead><tr><th scope="col">Measure</th><th scope="col">Role of <code>k</code></th><th scope="col">How to interpret the result</th></tr></thead><tbody><tr><th scope="row">Node and edge betweenness</th><td>Number of sampled source nodes</td><td>Each run estimates betweenness from a sample, so results can vary between samples.</td></tr><tr><th scope="row">Natural connectivity</th><td>Number of retained adjacency eigenvalues</td><td>The truncated exponential sum omits contributions from the remaining eigenvalues.</td></tr><tr><th scope="row">Effective resistance</th><td>Retained Laplacian eigenvalues, including the zero mode</td><td>Omitting positive reciprocal terms underestimates the full sum.</td></tr><tr><th scope="row">Spanning-tree count</th><td>Retained Laplacian eigenvalues, including the zero mode</td><td>A partial spectral product is not the matrix-tree identity and is not generally a reliable estimate.</td></tr></tbody></table></div><p>For vertex betweenness, sample at least two source nodes. For edge betweenness, one is sufficient. A count at least as large as the graph uses all nodes. Set a seed for comparisons. In betweenness attacks the same sampling parameter is called <code>approx</code>.</p><p>For spanning trees and resistance, retain at least two modes on a connected graph with multiple nodes. A dense solver may still compute the whole spectrum internally, so requesting fewer modes need not save time.</p><div class="study-introduction" data-study="approximation-figure"><p>We generate five clustered scale-free graphs with 300 nodes, m=3, triangle probability 0.3, and seeds 0–4. On each graph, a full calculation provides a separate reference for each measure. The comparison varies k over 10, 30, 60, 100, 200, and 300 without changing that graph.</p><p>The code times each estimate and computes its absolute difference from the full value on the same graph before averaging across graphs. To match the published comparison, the code uses the default precision. For smaller differences, add <code>raw=True</code> to both calls to <code>run_measure</code>. The saved image puts errors above runtimes. The figures below pair them side by side on wide screens. Their vertical scales differ between measures, so compare k values within a measure.</p></div><details class="study-code" data-for-figure="approximation-figure"><summary>Run the error and timing comparison — code</summary><pre><code>from time import perf_counter
   import numpy as np
   import networkx as nx
   import matplotlib.pyplot as plt
   from graph_tiger.measures import run_measure

   names = ["average_vertex_betweenness", "average_edge_betweenness",
            "natural_connectivity", "number_spanning_trees",
            "effective_resistance"]
   ks = [10, 30, 60, 100, 200, 300]
   errors = {name: [] for name in names}
   times = {name: [] for name in names}
   for seed in range(5):
       G = nx.powerlaw_cluster_graph(300, 3, 0.3, seed=seed)
       for name in names:
           exact = run_measure(G, name)
           trial_errors, trial_times = [], []
           for k in ks:
               start = perf_counter()
               estimate = run_measure(G, name, k=k, seed=seed)
               trial_times.append(perf_counter() - start)
               trial_errors.append(abs(estimate - exact))
           errors[name].append(trial_errors)
           times[name].append(trial_times)
   fig, axes = plt.subplots(2, len(names), figsize=(18, 7))
   for col, name in enumerate(names):
       axes[0, col].plot(ks, np.mean(errors[name], axis=0))
       axes[1, col].plot(ks, np.mean(times[name], axis=0))
       axes[0, col].set_title(name.replace("_", " "), fontsize=9)
       axes[0, col].set_ylabel("Mean absolute error")
       axes[1, col].set_ylabel("Seconds")
       axes[1, col].set_xlabel("k")
   fig.tight_layout()
   fig.savefig("approximation-study.png", dpi=180)</code></pre></details><figure id="approximation-figure" class="approximation-figure"><h3 id="section-4">Error and runtime as k increases</h3><div class="approximation-pair"><img src="approximation-results/average_vertex_betweenness-absolute_error.svg" alt="Node betweenness: mean absolute error versus k"><img src="approximation-results/average_vertex_betweenness-seconds.svg" alt="Node betweenness: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/average_edge_betweenness-absolute_error.svg" alt="Edge betweenness: mean absolute error versus k"><img src="approximation-results/average_edge_betweenness-seconds.svg" alt="Edge betweenness: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/natural_connectivity-absolute_error.svg" alt="Natural connectivity: mean absolute error versus k"><img src="approximation-results/natural_connectivity-seconds.svg" alt="Natural connectivity: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/number_spanning_trees-absolute_error.svg" alt="Spanning trees: mean absolute error versus k"><img src="approximation-results/number_spanning_trees-seconds.svg" alt="Spanning trees: mean runtime in seconds versus k"></div><div class="approximation-pair"><img src="approximation-results/effective_resistance-absolute_error.svg" alt="Effective resistance: mean absolute error versus k"><img src="approximation-results/effective_resistance-seconds.svg" alt="Effective resistance: mean runtime in seconds versus k"></div><figcaption>Measured with TIGER 0.9.0 on five clustered scale-free graphs (300 nodes, m = 3, triangle probability 0.3; seeds 0–4). Each point averages five measurements. Errors compare each graph with its full calculation before averaging. Runtime is machine-dependent; k = 300 requests a full calculation.</figcaption><p><a href="approximation-results/approximation-comparison.pdf">Download figure (PDF)</a> · <a href="approximation-results/measurements.csv">Measurements (CSV)</a> · <a href="approximation-results/experiment.json">Experiment settings</a></p></figure><p class="study-interpretation">For betweenness, increasing the sample generally reduces error and takes more time. On these 300-node graphs the full dense eigensolver sometimes finishes sooner than a partial solver. Check timings on your own hardware.</p><p>The spanning-tree error stays large until the full spectrum is included. For natural connectivity, zero error at the displayed precision can hide a small difference. Compare the unrounded values before concluding that two results agree.</p>

To check whether an estimate changes the preferred action,
:ref:`rescore the shortlist <plan-07>` with the full calculation. For runtime decisions, check the
:ref:`device table <device-tables>` before choosing a backend.

.. _resistance-probes:

Bounding omitted spectral contributions
---------------------------------------

A **bound** limits how far the full score can lie from an estimate. On the
ring, three modes accounted for four ohms. With the same three modes,
``resistance_bounds`` puts the total between five and six ohms. The exact
value, five, is at the lower end. If another plan has a lower bound of
seven ohms, we already know the ring has less resistance. If the intervals
overlap, we may need more modes to decide.

Another option is to estimate the missing contribution. A **probe**
assigns random signs to the sites and measures how the network responds to
that pattern. Averaging the responses estimates how much resistance the
omitted modes contribute. On the ring, the two nonzero modes we kept
account for four ohms. Here we use 32 probes to estimate the missing
contribution.

Set ``k=3`` to include the zero eigenvalue in the bound.
For the estimate, ``modes=2`` counts only the two nonzero modes.
The empty list asks for the total alone.

.. code-block:: python

   import networkx as nx
   from graph_tiger.indices import resistance_bounds, resistance_estimates

   ring = nx.cycle_graph(4)
   lower, upper = resistance_bounds(ring, k=3)
   estimate = resistance_estimates(ring, [], modes=2, probes=32, seed=7)
   print(round(lower, 2), round(upper, 2), round(estimate["total"], 2))
   assert round(lower, 2) == 5 and round(upper, 2) == 6

The estimate is about **5.19 ohms** in this run. The probes added
about 1.19 to the four we knew. Change ``seed`` to see how much the
estimate varies. A random estimate can fall outside the bounds.

Replace the empty list with candidate links to estimate how much each
addition would reduce resistance. The ``modes`` option affects only
the total. See :ref:`approx-quality` for a check of the link rankings.
For a similar interval on natural connectivity, use ``natural_bounds``
from :ref:`graph_tiger.indices <index-options>`.

When using an estimate to :doc:`optimize a network <optimize-measures>`,
check the leading plans with the full measure whenever feasible.

.. rst-class:: practice

   **Practice**  :doc:`Identifying critical components <tutorial-importance>` · :doc:`Calculating spectral measures <tutorial-spectra>` · :doc:`Accelerating calculations <tutorial-estimates>`
