Choosing an experiment
======================

Start with the outcome you want to compare. For example, a network can
keep most of its reachable pairs while a few trips become much longer.
In that case, report both reachability and detour length.

Choose a starting point below. The linked examples define the inputs and
show what to compare. Use :doc:`combinations` to check compatibility and
:doc:`parallelism` when you are ready to run a larger study.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 30 30 40

   * - Question
     - Where to start
     - What to check
   * - How sensitive is a result to graph structure?
     - :doc:`network-inputs`, :doc:`api-graphs` and :doc:`measures`
     - Record the projection, component selection, size and generator seed.
       Repeat across graph realizations.
   * - Can an approximation change a decision?
     - :ref:`Screening loss <plan-07>` and :ref:`large candidate pools <plan-12>`
     - Rescore a shortlist with the exact objective. On a small graph,
       compare the winner with exhaustive search.
   * - How much do changes to several edges help together?
     - :ref:`Edge sets <plan-02>`, :ref:`rewiring <plan-03>` and :ref:`verified swaps <plan-09>`
     - Compare ranked, greedy and joint search on the same candidate pool.
       Specify which endpoints or degrees a rewire must preserve.
   * - Which intervention slows a process?
     - :doc:`epidemics`, :doc:`influence` and :doc:`cascades`
     - Match initial states and seeds. Compare the full trajectory and
       the termination condition. Compare :ref:`cascade timing <plan-05>` and :ref:`epidemic timing <plan-06>`.
   * - What happens when failures are correlated?
     - :ref:`Failure samples <failure-options>` and :ref:`protection under outages <plan-08>`
     - Keep a common set of scenarios. Compare independent failures with
       a shared risk or a spatial outage.
   * - Which defense protects the most service?
     - :ref:`Protection <plan-08>`, :ref:`swaps <plan-09>`, :ref:`investment <plan-10>` and :ref:`repair <plan-11>`
     - Fix the budget and compare an advance decision with a response
       chosen after observing the outage.
   * - How soon can a monitor detect a disruption?
     - :ref:`Detect or interrupt spread <plan-13>`
     - Evaluate each placement against the same trajectories and specify
       how missed detections affect the score.
   * - Do different backends agree?
     - :doc:`api-utils` and :doc:`gpu`
     - Compare unrounded values and selected actions before measuring speed.
       Check approximation error separately against a direct reference.

.. _experiment-tests:

Checking the results
--------------------

Run these commands from the root of a source checkout after following
:ref:`checkout-tests`. The first two commands run offline checks. The last
one prints the options for a full MIOBI run without loading its datasets.

.. code-block:: console

   python -m pytest tests/accuracy tests/experiments tests/performance
   python -m pytest tests/reproduction
   python -m tests.reproduction.miobi.run --help

The accuracy suite uses small constructed graphs and stored dataset values.
The scenario tests check feasible edits and intervention ordering. Performance
tests check the number of exact evaluations for each search strategy.

To check how the pieces work together, run the profile tests. Each network
uses its own names for the seven edge roles. The tests reload it from GraphML,
compare scores with reference calculations and follow an outage through ten
process models. One profile also checks every attack–defense pair.

.. code-block:: console

   python -m pytest tests/experiments/scenarios/test_profiles.py

Running a study
---------------

Use ``tests/experiments/`` for studies and ``tests/reproduction/`` for paper
comparisons. Pytest collects only test files. Run larger studies explicitly.
To repeat the extended policy, planning and worker checks on all twelve
profiles, use the same command as the nightly study.

.. code-block:: console

   python -m tests.experiments.scenarios.profiles

To compare the time taken by three search methods, run the next command on five
seeded graphs. Choose a new file name for each run.

.. code-block:: console

   python -m tests.performance.search_cost search-cost.csv

Regret measures the loss relative to the best available score. The CSV
includes the chosen candidate, exact evaluation count, regret,
elapsed time and peak traced allocation. Compare times on the same hardware.
See the :download:`test and experiment guide <../../tests/README.md>`
for the other suites and the
:download:`MIOBI protocol <../../tests/reproduction/miobi/README.md>`
for external inputs and published targets.

The :doc:`reproducibility` guide explains which historical comparisons
need external datasets. Download the :ref:`shortlist measurements <plan-12>` and the
:ref:`rewiring checkpoints <campaign-study>` to compare with your run.
