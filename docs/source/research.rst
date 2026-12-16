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
  one saves 15, regret is **5 ohms**. The separate
  :ref:`search timing study <running-a-study>` divides this difference
  by the best available improvement.

The CSV also records absolute and relative errors, elapsed seconds
and peak Python allocations. Native solver memory and device memory
are outside that measurement.

Across 36 resistance probe runs, the mean
regret was 3.53 for the first predicted edge and 0.27 after verifying the
top five. Some shortlists still missed the best candidate. Use direct
enumeration on bounded pools when the distinction matters. Timing and
allocation columns describe the local run and have no fixed CI threshold.
