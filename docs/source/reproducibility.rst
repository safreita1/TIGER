Reproduce the results
=====================

.. raw:: html

   <p>A seed identifies one random realization within a specified software environment. It is not a substitute for repeated runs, recorded graph preprocessing, or a declared stopping rule.</p>

.. _reproducibility-section-1:

.. raw:: html

   <span id="section-1"></span>

Run the documented examples
---------------------------

.. raw:: html

   <p>Download <a href="guide-results/run-guide-studies.py">run-guide-studies.py</a>, <a href="guide-results/run-extended-studies.py">run-extended-studies.py</a>, <a href="guide-results/run-influence-guide.py">run-influence-guide.py</a>, and <a href="guide-results/run_guide_bootstrap.py">run_guide_bootstrap.py</a> into the same directory. Then create an environment and install the <a href="guide-results/requirements-lock.txt">recorded dependency versions</a>. The recorded environment used Python 3.12.</p><pre><code>python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements-lock.txt
   .venv\Scripts\python run-guide-studies.py defenses
    .venv\Scripts\python run-extended-studies.py
    .venv\Scripts\python run-influence-guide.py</code></pre><p>On macOS/Linux use <code>.venv/bin/python</code>. Omitting <code>defenses</code> runs the five core guide studies; other choices are <code>attacks</code>, <code>epidemics</code>, <code>cascades</code>, and <code>visualization</code>. The influence runner reproduces its four model figures and shared result files. From a downloaded copy, it writes to <code>site/guide-results</code> relative to the runner; the copy already stored in <code>guide-results</code> writes beside itself. The approximation study has its own <a href="approximation-results/run-approximation.py">runner</a> and <a href="approximation-results/render-approximation.py">renderer</a>; keep both together.</p>

.. _reproducibility-section-2:

.. raw:: html

   <span id="section-2"></span>

What is recorded?
-----------------

.. raw:: html

   <p>Each figure links its observations and parameters. The <a href="guide-results/manifest.json">manifest</a> adds SciPy and other dependency versions, dataset SHA-256 hashes, preprocessing, and experiment-script hashes. Cross-version random streams and spectral calculations can differ. Rebuilt figures use saved observations where available; prose summaries are calculated from those observations during the documentation build.</p>

.. _netmelt-paper-reproduction:

NetMelt and NetGel paper verification
-------------------------------------

The separate MIOBI archive contains nine Oregon matrices with the Table 2
node and link counts. On each graph we tested five deletion budgets with
100 repetitions per budget. Across 45 correlations, the mean absolute
difference from the published correlations was 0.00075 for directed
adjacency entries and 0.01558 for undirected links. Deleting 1,000
entries on Oregon-A gave 0.9271. Deleting 1,000 whole links gave 0.5245.
The published value was 0.924. The deletion unit matters most when a large
fraction of links can disappear. Matching counts alone cannot establish
identical edge lists or random draws.

:download:`Download both comparisons <_extra/netgel-results/miobi-oregon-correlations.csv>`.
Run ``python -m benchmarks.regression.oregon_correlations "MIOBI Codes.zip" correlations.csv``
to repeat them. This tests a perturbation estimate on random deletions.
It cannot establish that a selected set maximizes a service loss.

.. raw:: html

   <p>The <a href="https://github.com/safreita1/TIGER/blob/master/experiments/robustness/netgel_paper_reproduction.py">Table 3 reproduction runner</a> independently recomputes the paper's Pearson correlation between actual post-deletion leading eigenvalues and their first-order estimates. It models each undirected Oregon link as two directed adjacency entries, matching the paper's doubled edge counts. Every run records the deletion budget, repetition count, seed, graph size, representation, observed correlation, published value, and whether the input exactly matches Table 2.</p><p>The paper reports correlations from 0.924 to 1.000, but does not report the random seed or number of repetitions. On the separately published SNAP Oregon-1 2001-03-31 graph (10,670 nodes, 22,002 undirected edges), 100 repetitions produced 0.999997, 0.999713, 0.999850, 0.999279, and 0.998024 for k = 10, 50, 100, 500, and 1,000. These results verify the perturbation behavior on a comparable Oregon AS graph; they are not presented as an exact recreation of Table 3. <a href="netgel-results/oregon1-method-reproduction.csv">Download the observations</a> · <a href="netgel-results/oregon1-method-reproduction.metadata.json">Versions, seed, and input hash</a>.</p><p>The distinction is necessary because the paper's cited University of Michigan URL is offline, and its archived nine consecutive weekly Oregon files do not match the paper's Table 2 node/edge fingerprints. By default, the runner refuses that mismatch. An exact Table 3 rerun requires files named Oregon-A through Oregon-I with the published fingerprints; <code>--allow-other-data</code> opts into a labeled method reproduction instead. This also prevents a plausible but different dataset from being reported as confirmation of the paper's precise numbers.</p>

.. _reproducibility-section-3:

.. raw:: html

   <span id="section-3"></span>

Repeated runs and uncertainty
-----------------------------

.. raw:: html

   <p>A Monte Carlo study samples independent realizations to estimate an outcome’s distribution. Our shaded bands are empirical 10th–90th percentiles, not confidence intervals for the mean. The same integer seed across interventions does not guarantee identical random exposure or transmission draws, because an intervention can consume random numbers or change the graph. Record realized initial infections when pairing comparisons.</p>

.. _reproducibility-section-4:

.. raw:: html

   <span id="section-4"></span>

Outputs and history
-------------------

.. raw:: html

   <div class="table-scroll"><table><thead><tr><th>Call / process</th><th>Returned value</th><th>History</th></tr></thead><tbody><tr><td>run_simulation()</td><td>Mean trajectory, steps+1 entries</td><td>Resets after every realization, including the last.</td></tr><tr><td>run_single_sim()</td><td>One trajectory, steps+1 entries</td><td>Read that realization before resetting; calling again continues current state rather than starting a fresh run.</td></tr><tr><td>Attack / Defense / Motter–Lai / local load sharing</td><td>Chosen measure; raw LCC is a node count</td><td>Normalize by original n when tracking original-network service.</td></tr><tr><td>SIS / SIR</td><td>SIS: infected counts; SIR: recovered counts</td><td>SIR recovered includes pre-vaccinated nodes.</td></tr><tr><td>Influence</td><td>Progressive models: active count. Voter and competition: tracked-state count.</td><td>Per-step status follows graph node order; terminal states are carried through the fixed horizon.</td></tr><tr><td>Crucitti</td><td>Weighted efficiency over surviving pairs</td><td>Report its denominator; it is not a functioning-node fraction.</td></tr></tbody></table></div><p>Mutable set fields such as SIR <code>protected</code> can share a live object with later states. Copy sets when capturing a transition, or rerun the same seed to a fixed horizon and read the current state. Counts and copied status lists are safer for time-series extraction.</p>
    <p>For layouts, plotting options, and export examples, see the <a href="visualization.html">Visualization guide</a>.</p><script>(function(){const anchors=["plotting-options","visualization-layouts","visualization-controls","visualization-export","visualization-compare","visualization-layout-comparison","visualization-edge-comparison","visualization-transition-comparison","visualization-animation-comparison","visualization-gallery-files"];function redirect(){const hash=decodeURIComponent(location.hash.slice(1));if(anchors.includes(hash))location.replace("visualization.html#"+encodeURIComponent(hash));}addEventListener("hashchange",redirect);redirect();})();</script>
