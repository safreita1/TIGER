Reproduce the results
=====================

Decide what you want to check. To redraw a published figure, start from
its saved data. To repeat an experiment, match the graph, software,
seeds and stopping rule. To compare with a paper, check the original
method and dataset as well. A matching seed alone cannot guarantee a match.

.. _reproducibility-section-1:

.. raw:: html

   <span id="section-1"></span>

Run the documented examples
---------------------------

For the current API, start with the :ref:`13 offline examples <plan-01>`.
The figures in the guides also include earlier studies. Their settings
files identify the versions that produced each result. Running a study
under a different version tests whether the result carries over.

.. _core-rerun:

Core guide studies
~~~~~~~~~~~~~~~~~~

In an empty directory, save the
`core runner <guide-results/run-guide-studies.py>`_ and
`dependency list <guide-results/requirements-lock.txt>`_ using those
filenames. Check the version in the **individual figure's settings**
first. For example, the defense study records TIGER 0.6.0. The later
bundle's dependency list pins 0.7.0. Running that list unchanged
gives a cross-version comparison. To target the original study, match
the TIGER and dependency versions in its settings in a separate
environment. Use the current 0.9.0 environment for the planning
tutorials, influence figures and visualization gallery. Check the
:doc:`loaded package location <installation>` before running a study.
A version number alone cannot distinguish two editable checkouts.

Start with Python 3.12 and create the study environment.

.. code-block:: console

   python -m venv .venv

Activate it with ``.venv\Scripts\Activate.ps1`` in Windows PowerShell
or ``source .venv/bin/activate`` on Linux or macOS. Install the versions
you selected, then run a study. The example runs both defense comparisons.

.. code-block:: console

   python -m pip install -r requirements-lock.txt
   python run-guide-studies.py defenses

Replace ``defenses`` with ``attacks``, ``epidemics``, ``cascades`` or
``visualization`` to run a different study. Omit the argument to run all
five groups. Look for results under ``site/guide-results`` alongside the
script. Empirical studies may need to fetch their datasets on first use.

.. _extended-rerun:

Extended comparisons and snapshots
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep the `core runner <guide-results/run-guide-studies.py>`_,
`bootstrap helper <guide-results/run_guide_bootstrap.py>`_ and
`extended runner <guide-results/run-extended-studies.py>`_ together.
Run the line for the figure you want, or omit the last argument for all
four studies.

.. code-block:: console

   python run-extended-studies.py preventive_defense
   python run-extended-studies.py sir_ensemble
   python run-extended-studies.py complete_local
   python run-extended-studies.py process_snapshots

The first three reproduce preventive defense, repeated SIR outbreaks and
the long local cascade. The fourth draws the defense and SIR network
snapshots. For the chain and power-routing figures, put the
`cascade runner <guide-results/run-cascade-guide-networks.py>`_ beside the
same core and bootstrap files and run ``python run-cascade-guide-networks.py``.
The `allocation runner <guide-results/run-local-allocation-study.py>`_
runs separately with ``python run-local-allocation-study.py``.

.. _influence-rerun:

Information diffusion figures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download the `influence runner <guide-results/run-influence-guide.py>`_
to generate all four model figures and their shared results in one run.
In a fresh directory it writes to ``site/guide-results``. When launched in
a directory named ``guide-results`` it writes beside the script.

.. code-block:: console

   python run-influence-guide.py

Approximation figures
~~~~~~~~~~~~~~~~~~~~~

Save the `measurement script <approximation-results/run-approximation.py>`_
and `plotting script <approximation-results/render-approximation.py>`_
together. The first command collects timings and draws the figures. The
second redraws them from an existing ``site/approximation-results/measurements.csv``.
To redraw the archived comparison alone, download the
`measurements <approximation-results/measurements.csv>`_ into that
subfolder and run only the second command. Use a different folder
for fresh timings so that the first command cannot overwrite the archive.

.. code-block:: console

   python run-approximation.py
   python render-approximation.py

.. _reproducibility-section-2:

.. raw:: html

   <span id="section-2"></span>

What is recorded?
-----------------

To check a number in a figure, use its linked observations and settings.
The `historical manifest <guide-results/manifest.json>`_ records dependencies,
input hashes and preprocessing for an earlier bundle. Some scripts, files
and line endings have changed since then. The current gallery state table and the
extended study script both differ from their archived fingerprints.

To verify a fresh download, use the `current SHA-256 checksums <checksums.txt>`_
for the tutorial ZIP, study scripts and CSV files. Find the matching
filename and compare the digest before opening or resaving the file.
For example, in the directory containing ``tiger-tutorials.zip``, use
``Get-FileHash tiger-tutorials.zip -Algorithm SHA256`` in PowerShell,
``sha256sum tiger-tutorials.zip`` on Linux or
``shasum -a 256 tiger-tutorials.zip`` on macOS. Ignore differences in
letter case. Changing line endings can change the digest without
changing a single observation.

A matching download confirms which file you have. The numbers from
a new run can still differ when versions change random draws or
numerical calculations. Keep new outputs in a separate directory.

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

Choose what to save before you start the runs. An average curve can hide
how individual outbreaks unfold. If you need to trace one realization,
call ``run_single_sim()`` and save its history before resetting the model.

.. raw:: html

   <div class="table-scroll"><table><thead><tr><th>Call / process</th><th>Returned value</th><th>History</th></tr></thead><tbody><tr><td>run_simulation()</td><td>Mean trajectory, steps+1 entries</td><td>Resets after every realization, including the last.</td></tr><tr><td>run_single_sim()</td><td>One trajectory, steps+1 entries</td><td>Read that realization before resetting; calling again continues current state rather than starting a fresh run.</td></tr><tr><td>Attack / Defense / Motter–Lai / local load sharing</td><td>Chosen measure; raw LCC is a node count</td><td>Normalize by original n when tracking original-network service.</td></tr><tr><td>SIS / SIR</td><td>SIS: infected counts; SIR: recovered counts</td><td>SIR recovered includes pre-vaccinated nodes.</td></tr><tr><td>Influence</td><td>Progressive models: active count. Voter and competition: tracked-state count.</td><td>Per-step status follows graph node order; terminal states are carried through the fixed horizon.</td></tr><tr><td>Crucitti</td><td>Weighted efficiency over surviving pairs</td><td>Report its denominator; it is not a functioning-node fraction.</td></tr></tbody></table></div><p>TIGER 0.9.0 copies the <code>protected</code> set at each step of a direct SIR simulation. Read <code>sim.sim_info[t]["failed"]</code> for current infections and <code>sim.sim_info[t]["recovered"]</code> for all immune nodes. In vaccinated runs subtract the step-zero immune count to isolate new recoveries. Read this history before resetting the simulation.</p>
    <p>For layouts, plotting options, and export examples, see the <a href="visualization.html">Visualization guide</a>.</p><script>(function(){const anchors=["plotting-options","visualization-layouts","visualization-controls","visualization-export","visualization-compare","visualization-layout-comparison","visualization-edge-comparison","visualization-transition-comparison","visualization-animation-comparison","visualization-gallery-files"];function redirect(){const hash=decodeURIComponent(location.hash.slice(1));if(anchors.includes(hash))location.replace("visualization.html#"+encodeURIComponent(hash));}addEventListener("hashchange",redirect);redirect();})();</script>

.. _method-evidence:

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
  See :ref:`the deletion comparison <netmelt-paper-reproduction>`. As a separate extension, run
  ``python -m tests.reproduction.netmelt_netgel.additions "MIOBI Codes.zip" additions.csv``
  with the MIOBI dependencies. An independent scan of every missing edge
  confirmed all ten selected first-order scores on each Oregon graph.
  The recomputed spectral-radius increases ranged from 0.585 to 0.876 and
  exceeded all 20 uniform random sets on each input. This tests a ranking
  rule and a small set of controls. It does not certify joint optimality.
* :ref:`miobi-reproduction` separates the planner from the historical
  comparison and reports the unresolved Oregon-I node-removal gap.
* `EdgeRewire <https://www.andrew.cmu.edu/user/lakoglu/pubs/16-DAMI-PKDD-rewiring.pdf>`_.
  See :ref:`the 14-graph comparison <campaign-study>`. The new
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

.. _approx-quality:

Approximation quality
~~~~~~~~~~~~~~~~~~~~~

A small error in a score can change the best action when two candidates are close. Check both the scores and the decisions.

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

.. _netmelt-paper-reproduction:

NetMelt and NetGel paper verification
-------------------------------------

NetMelt estimates how removing a link changes the largest adjacency
eigenvalue. Compare the estimates with recomputed values before using
them to choose links. The deletion study below uses Pearson correlation
to measure how closely the estimates track those values. The
:ref:`addition study <method-evidence>` checks NetGel separately.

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

.. _miobi-reproduction:

MIOBI implementation and reproduction limits
--------------------------------------------

Use ``optimize(..., method='miobi')`` to choose edge edits for natural
connectivity. Use the ``tests.reproduction.miobi`` scripts from a source
checkout to compare with Tables 2–4 of
`Chan, Akoglu and Tong (SDM 2014) <https://www.andrew.cmu.edu/user/lakoglu/pubs/14-sdm-miobi.pdf>`_.
The historical labels Naive and ``RC@50`` identify two schedules for refreshing the eigenpairs during the search. The table explains which choices can affect agreement.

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
       ``RC@50`` update schedules, including the refresh counter.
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
``RC@50`` after removing 349 nodes. The historical port measured 94.9194%,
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
