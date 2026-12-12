Choosing an experiment
======================

Use :doc:`combinations` for the rules governing actions, timelines and
weighted graphs. See :doc:`parallelism` for CPU workers and GPU support.

Start with the outcome you want to compare. For example, a network can
keep most of its reachable pairs while a few trips become much longer.
In that case, report both reachability and detour length.

.. list-table::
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
     - :doc:`plans`, examples 7 and 12
     - Rescore a shortlist with the exact objective. On a small graph,
       compare the winner with exhaustive search.
   * - How much do changes to several edges help together?
     - :doc:`plans`, examples 2, 3 and 9
     - Compare ranked, greedy and joint search on the same candidate pool.
       Specify which endpoints or degrees a rewire must preserve.
   * - Which intervention slows a process?
     - :doc:`epidemics`, :doc:`influence` and :doc:`cascades`
     - Match initial states and seeds. Compare the full trajectory and
       the termination condition. Examples 5 and 6 show how timing matters.
   * - What happens when failures are correlated?
     - :func:`graph_tiger.failures.sample_failures` and :doc:`api-plans`
     - Keep a common set of scenarios. Compare independent failures with
       a shared risk or a spatial outage.
   * - Which defense protects the most service?
     - :doc:`attacks`, :doc:`defenses` and :doc:`plans`, examples 8–11
     - Fix the budget and compare an advance decision with a response
       chosen after observing the outage.
   * - How soon can a monitor detect a disruption?
     - :doc:`plans`, example 13
     - Evaluate each placement against the same trajectories and specify
       how missed detections affect the score.
   * - Do different backends agree?
     - :doc:`api-utils` and :doc:`gpu`
     - Compare unrounded values and selected actions before measuring speed.
       Check approximation error separately against a direct reference.

Checking the results
--------------------

Run these commands from the root of a source checkout after following
:doc:`installation`. The first two commands run offline checks. The last
one prints the options for a full MIOBI run without loading its datasets.

.. code-block:: console

   python -m pytest tests/accuracy tests/experiments tests/performance
   python -m pytest tests/reproduction
   python -m tests.reproduction.miobi.run --help

The accuracy suite uses small constructed graphs and stored dataset values.
The scenario tests check feasible edits and intervention ordering. Performance
tests check the number of exact evaluations for each search strategy.

Running a study
---------------

Use ``tests/experiments/`` for studies and ``tests/reproduction/`` for paper
comparisons. Pytest collects only test files. Run larger studies explicitly.
For example, the following command compares three search methods on five
seeded graphs. Choose a new file name for each run.

.. code-block:: console

   python -m tests.performance.search_cost search-cost.csv

The CSV includes the chosen candidate, exact evaluation count, regret,
elapsed time and peak traced allocation. Compare times on the same hardware.
See the :download:`test and experiment guide <../../tests/README.md>`
for the other suites and the
:download:`MIOBI protocol <../../tests/reproduction/miobi/README.md>`
for external inputs and published targets.

The :doc:`reproducibility` guide explains which historical comparisons
need external datasets. The :doc:`plans` guide includes downloadable
measurements for the spectral shortlist and rewiring experiments.
