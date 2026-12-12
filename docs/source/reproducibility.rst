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
Run ``python -m tests.reproduction.netmelt_netgel.oregon_correlations "MIOBI Codes.zip" correlations.csv``
to repeat them. This tests a perturbation estimate on random deletions.
It cannot establish that a selected set maximizes a service loss.

The :download:`Table 3 reproduction runner <../../tests/reproduction/netmelt_netgel/run.py>` independently recomputes the paper's Pearson correlation between actual post-deletion leading eigenvalues and their first-order estimates. It models each undirected Oregon link as two directed adjacency entries, matching the paper's doubled edge counts. Every run records the deletion budget, repetition count, seed, graph size, representation, observed correlation, published value, and whether the input exactly matches Table 2.

.. raw:: html

   <p>The paper reports correlations from 0.924 to 1.000, but does not report the random seed or number of repetitions. On the separately published SNAP Oregon-1 2001-03-31 graph (10,670 nodes, 22,002 undirected edges), 100 repetitions produced 0.999997, 0.999713, 0.999850, 0.999279, and 0.998024 for k = 10, 50, 100, 500, and 1,000. These results verify the perturbation behavior on a comparable Oregon AS graph; they are not presented as an exact recreation of Table 3. <a href="netgel-results/oregon1-method-reproduction.csv">Download the observations</a> · <a href="netgel-results/oregon1-method-reproduction.metadata.json">Versions, seed, and input hash</a>.</p><p>The distinction is necessary because the paper's cited University of Michigan URL is offline, and its archived nine consecutive weekly Oregon files do not match the paper's Table 2 node/edge fingerprints. By default, the runner refuses that mismatch. An exact Table 3 rerun requires files named Oregon-A through Oregon-I with the published fingerprints; <code>--allow-other-data</code> opts into a labeled method reproduction instead. This also prevents a plausible but different dataset from being reported as confirmation of the paper's precise numbers.</p>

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

How strong is the evidence?
---------------------------

From the repository root, run ``python -m pytest tests/reproduction`` for the
offline references. The tests are grouped by method. Each comparison answers
a different question.

* `NetShield <https://www.cs.cmu.edu/~htong/pdfs/icdm10_tong.pdf>`_.
  Run ``python -m tests.reproduction.netshield.run``. On the 995 connected
  graph-atlas entries of order 2 through 7, 8,943 greedy choices agreed with
  a direct evaluation of the full shield set function, including tied maxima.
  This covers node selection, protection and the line-graph extension.
  On atlas graph 122 a greedy pair leaves spectral radius 1.4142. Exhaustive
  pair enumeration gives 1. The karate-club correlation study uses different
  data from the paper's conference networks.
* `NetMelt and NetGel <https://www.cs.cmu.edu/~htong/pdfs/cikm12_tong.pdf>`_.
  The deletion table is discussed above. As a separate extension, run
  ``python -m tests.reproduction.netmelt_netgel.additions "MIOBI Codes.zip" additions.csv``
  with the MIOBI dependencies. An independent scan of every missing edge
  confirmed all ten selected first-order scores on each Oregon graph.
  The recomputed spectral-radius increases ranged from 0.585 to 0.876 and
  exceeded all 20 uniform random sets on each input. This tests a ranking
  rule and a small set of controls. It does not certify joint optimality.
* :ref:`miobi-reproduction` separates the planner from the historical
  comparison and reports the unresolved Oregon-I node-removal gap.
* `EdgeRewire <https://www.andrew.cmu.edu/user/lakoglu/pubs/16-DAMI-PKDD-rewiring.pdf>`_.
  The :doc:`plan guide <plans>` gives the 14-graph comparison. The new
  selector preserved degree and connectivity for all 2,800 swaps. The two
  published checkpoints were exceeded on these inputs using a modified method.
  The offline tests also compare the swap filter with exhaustive six-vertex
  trials and check the large sparse solver against a cut bound.
* `Motter and Lai <https://arxiv.org/abs/cond-mat/0301086>`_ and
  `Crucitti, Latora and Marchiori <https://arxiv.org/abs/cond-mat/0309141>`_.
  Small graphs allow enumeration of every simple path and exact fractional
  sharing between tied shortest routes. The hard-failure checks compare
  newly failed sets. The soft model checks reciprocal distances, changing
  link efficiencies and both population denominators over three rounds.
  These validate TIGER's synchronous rules. They do not reproduce the
  authors' full network ensembles.
* `Epidemic spread <https://arxiv.org/abs/cond-mat/0010317>`_ and
  `influence diffusion <https://www.cs.cornell.edu/home/kleinber/kdd03-inf.pdf>`_.
  Deterministic path and diamond examples check reinfection, immunity and
  activation frontiers. Two 512-trial checks compare stochastic outcomes
  with analytical expectations. The SIS process is discrete-time. No
  continuous-time threshold or large-network influence result is inferred.

Approximation quality
~~~~~~~~~~~~~~~~~~~~~

Run ``python -m tests.performance.quality quality.csv`` for 60 comparisons on
unweighted karate-club, preferential-attachment and small-world graphs.
For each graph, 32 fixed missing edges are scored individually. The
reference uses all adjacency eigenvalues or a dense Laplacian pseudoinverse.
The CSV records absolute and relative errors, Spearman correlation, overlap
of the top five, elapsed seconds and peak Python allocations. Native solver
memory and device memory are outside that measurement.

Regret is the difference in true improvement between the best candidate in
the pool and the selected one. Across 36 resistance probe runs, the mean
regret was 3.53 for the first predicted edge and 0.27 after verifying the
top five. Some shortlists still missed the best candidate. Use direct
enumeration on bounded pools when the distinction matters. Timing and
allocation columns describe the local run and have no fixed CI threshold.

.. _miobi-reproduction:

MIOBI implementation and reproduction limits
--------------------------------------------

Use ``optimize(..., method='miobi')`` to choose edge edits for natural
connectivity. Use the ``tests.reproduction.miobi`` scripts from a source
checkout to compare with Tables 2–4 of
`Chan, Akoglu and Tong (SDM 2014) <https://www.andrew.cmu.edu/user/lakoglu/pubs/14-sdm-miobi.pdf>`_.
The two calculations serve different purposes.

.. list-table::
   :header-rows: 1
   :widths: 21 39 40

   * - Choice
     - TIGER planner
     - Historical comparison
   * - Allowed edits
     - Add or remove one edge per step on up to 2,000 vertices.
     - Run edge removal, node removal or edge addition at the printed budgets.
       Node removal zeros the incident links and keeps the matrix size fixed.
   * - Selection
     - Estimate first-order eigenvalue shifts for the candidate pool. Recompute
       the full objective for up to five finalists before accepting an edit.
     - Use 50 eigenpairs to rank changes. Reproduce the archived Naive and
       RC@50 update schedules, including the refresh counter.
   * - Spectrum
     - Refresh all modes after each accepted edit. Average exponentials
       over all n eigenvalues as in Equation 3.1.
     - Follow the released code's 25 largest-magnitude eigenvalues and
       divide the exponential sum by 25 before taking its logarithm.

Direct verification checks the finalists. The best edit can still be outside
the shortlist. The planner does not implement the historical node-removal
routine. Report the method, budget, score definition and update schedule
when comparing results.

Table agreement
~~~~~~~~~~~~~~~

The historical port compared 378 published percentages on 14 graphs. In a
fresh run, 68 of 84 MIOBI results matched at two decimal places and 76 were
within 0.10 percentage points. Both variants matched all 14 addition results.
The corresponding counts for 294 baseline entries were 158 and 186.
An earlier run matched 67 and 80 of the 84 MIOBI results under the same
two criteria. Eigenvalue ties at the retention cutoff can change the result.

**Oregon-I remains unresolved.** Table 3 reports a 92.08% reduction for
RC@50 after removing 349 nodes. The historical port measured 94.9194%,
a difference of +2.8394 percentage points. A separate eigensolver setup
gave the same value to four decimals. Across six combinations of refresh
counting and node perturbation, reductions ranged from 94.7638% to
94.9194%. None explained the gap. These observations concern the historical
port and do not measure the error of TIGER's edge planner.

Reproduce the diagnostic with the original archive and the dependencies
in ``tests/reproduction/miobi/requirements.txt``. Use a new output file for
each run.

.. code-block:: text

   python -m tests.reproduction.miobi.sensitivity "MIOBI Codes.zip" oregon-i.csv

Cross ``--counter archive|reset|distinct`` with ``--shift archive|incident``
to check all six cases. The default uses the archive rules. See the
:download:`historical study instructions <../../tests/reproduction/miobi/README.md>`
for the complete protocol, budgets and comparator assumptions.
