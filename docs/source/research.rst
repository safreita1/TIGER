.. _research-comparisons:

Research validation
===================

A method can choose the expected site on a small graph and still
produce a different number from a published table. For a numerical
reproduction, the input data, preprocessing and stopping rule must
also match. Each comparison below identifies what was tested.
For new applications, see the :doc:`case studies <case-studies>`.

* :doc:`research-netshield` checks the greedy score against enumeration.
  The :doc:`NetMelt and NetGel comparison <research-netmelt>` tests a
  perturbation estimate on recorded inputs.
* :doc:`research-miobi` identifies a remaining Oregon-I discrepancy.
  :doc:`research-edgerewire` reports results for TIGER's modified selector.
* :doc:`research-epidemics`, :doc:`research-influence` and
  :doc:`research-cascades` check the order of updates and the quantities
  recorded at each step.

.. toctree::
   :maxdepth: 1
   :hidden:

   research-netshield
   research-netmelt
   research-miobi
   research-edgerewire
   research-epidemics
   research-influence
   research-cascades

.. _method-evidence:

.. _how-strong-is-the-evidence:

Checks against published results
--------------------------------

From a :doc:`source checkout with test dependencies <testing>`, run
``python -m pytest tests/reproduction`` for the offline checks. Each
subfolder covers one method or model. The individual comparisons
identify any extra inputs needed to reproduce a published table.
See :doc:`reproducibility` for the separate scripts behind guide figures.

.. _approx-quality:

Approximation quality
---------------------

A small error in a score can change the best action when two candidates are close. Check both the scores and the decisions.

Run ``python -m tests.performance.quality quality.csv`` for 60 comparisons on
unweighted karate-club, preferential-attachment and small-world graphs.
For each graph, 32 fixed missing edges are scored individually. The
reference uses all adjacency eigenvalues or a dense Laplacian pseudoinverse.
Three columns answer different questions about the decision.

* **Spearman correlation** compares the two rankings over all 32
  links. A value of one means the rankings agree.
* **Top-five overlap** is the share of the five best links that made
  the shortlist. Four matches give 4/5 = **0.8**. The missing link
  could still be the winner.
* **Regret** in ``quality.csv`` is the improvement missed, in the
  measure’s own units. If the best link saves 20 ohms and the chosen
  one saves 15, regret is **5 ohms**. The
  :ref:`search timing study <running-a-study>` below divides this difference
  by the best available improvement.

The CSV also records absolute and relative errors, elapsed seconds
and peak Python allocations. Native solver memory and device memory
are outside that measurement.

Across 36 resistance probe runs, the mean
regret was 3.53 for the first predicted edge and 0.27 after verifying the
top five. Some shortlists still missed the best candidate. Use direct
enumeration on bounded pools when the distinction matters. Timing and
allocation columns describe the local run and have no fixed CI threshold.

.. _shortlist-accuracy:

How often does the best link reach the shortlist?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A small average loss can hide cases where screening misses a much
better link. The :doc:`screening tutorial <tutorial-estimates>` uses
random test vectors, called **probes**, to estimate how much each new
link would reduce effective resistance. More probes cost more time.
Do they help us choose a better link?

In a separate comparison on 19 graphs, score all 200 candidate links
on each graph to find the largest possible drop in resistance. Then
use the estimates to select five finalists and score those five
exactly. Here the loss is the share of the best available drop that
the chosen link missed.

With 30 probes the best link reached the five finalists on 7 of 19
graphs. With 100 probes it reached them on 11. Mean loss fell from
3.46% to 1.65%. On the 30,000-site small-world graph the 100-probe
shortlist still missed 13.63% of the gain. These are single-seed
results. Repeat with several seeds or enlarge the shortlist when
missing the best link is costly.
See :download:`the measured scores <_extra/plan-results/probe-quality.csv>`.

To repeat all 19 comparisons, run the following command from a TIGER
0.9.0 checkout with the :ref:`study dependencies <core-rerun>`. The
largest sparse solves can take several minutes and substantial memory.
The default runs one graph at a time.

.. code-block:: console

   python -m tests.experiments.scalability.probe_report probe-quality.csv

.. _running-experiments-from-the-command-line:

.. _running-a-study:

Search time and missed improvement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Screening can reduce the number of expensive calculations. To see
whether that saving is worth the missed improvement, compare direct
scoring, a low-rank update and a probe shortlist on the same five
seeded graphs. From a :doc:`source checkout with test dependencies
<testing>`, run the following command with a new output filename.

.. code-block:: console

   python -m tests.performance.search_cost search-cost.csv

Here ``regret`` is the fraction of the best improvement missed. If
resistance starts at 100, the best link lowers it to 80 and the
chosen link lowers it to 85, the search missed 5 of the 20 available
units. The relative loss is **5/20 = 0.25**. The CSV also records the
chosen candidate, score, evaluation count, elapsed time and peak
traced allocation. Compare times on the same hardware.
