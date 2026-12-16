MIOBI
=====

MIOBI ranks network edits by their effect on :doc:`natural connectivity <adjacency>`,
a score that gives more credit to short return walks. TIGER uses it
to add or remove links. The historical experiments also removed nodes.
That distinction matters for Oregon-I, where the published node-removal
result remains unresolved.

Which spectrum is being compared?
---------------------------------

For the current :doc:`edge planner <acceleration>`, the score includes
every adjacency eigenvalue. The historical code keeps a subset.
Even on the same graph the two calculations can disagree before the
first edit. Compare the change from each method’s own starting value.

For example, if natural connectivity falls from 4 to 1, the absolute
drop is 3 and the percentage reduction is 100 × (4 − 1) / 4 = **75%**.
If a second implementation reports 73%, the discrepancy is **two
percentage points**. The Oregon-I comparison below uses this convention.

From a source checkout, run the focused checks with

.. code-block:: console

   python -m pytest tests/reproduction/miobi

.. _miobi-reproduction:

.. _miobi-implementation-and-reproduction-limits:

Differences between TIGER and the original MIOBI implementation
---------------------------------------------------------------

Use ``optimize(..., method='miobi')`` to choose edge edits for natural
connectivity. Use the ``tests.reproduction.miobi`` scripts from a source
checkout to compare with Tables 2–4 of
`Chan, Akoglu and Tong (SDM 2014) <https://www.andrew.cmu.edu/user/lakoglu/pubs/14-sdm-miobi.pdf>`_.
Naive keeps the original eigenvectors during selection. ``RC@50``
recomputes the eigenpairs every 50 edge edits. For a node removal,
the archive counts two matrix entries per incident link and carries
any remainder past 50 into the next interval.

For an addition, both implementations can start from the same graph
and still choose different links. Check which edits were allowed,
how the candidates were ranked and which eigenvalues entered the
reported score before comparing the percentages.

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

.. _table-agreement:

MIOBI results across 14 graphs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We ran the research scripts supplied with TIGER 0.9.0 on the 14
paper graphs. The :download:`378 comparisons <_extra/miobi-results/comparison.csv>`
pair each published percentage with the result of the historical
algorithm or one of its baselines.

Of 84 MIOBI results, 67 matched at two decimal places and 80 were
within 0.10 percentage points. Both variants matched all 14 addition
results. The corresponding counts for 294 baseline entries were 157
and 185. Ties at the eigenvalue cutoff can change these counts.

**Oregon-I remains unresolved.** Table 3 reports a 92.08% reduction for
``RC@50`` after removing 349 nodes. The main run measured 94.8028%,
a gap of 2.7228 percentage points. The independent check uses a
different starting vector and Krylov subspace size. It measured
94.9194% with the archive rules. Across six combinations of refresh
counting and node perturbation, reductions ranged from 94.7638% to
94.9194%. None explained the gap. These observations concern the historical
port and do not measure the error of TIGER's edge planner.

Reproduce the diagnostic with the original archive and the dependencies
in ``tests/reproduction/miobi/requirements.txt``. Use a new output file for
each run.

.. code-block:: text

   python -m tests.reproduction.miobi.sensitivity "MIOBI Codes.zip" oregon-i.csv

The default uses the archive rules. To check all six cases, run the
command once for each combination of a counter (``--counter archive``,
``--counter reset`` or ``--counter distinct``) and a shift
(``--shift archive`` or ``--shift incident``). See the
:download:`historical study instructions <../../tests/reproduction/miobi/README.md>`
for the complete protocol, budgets and comparator assumptions.
