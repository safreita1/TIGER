Configuration and compatibility
===============================

The **objective** determines how TIGER ranks candidate plans. The
**metrics** determine what TIGER reports when you evaluate a plan. Include
the objective among those metrics to check the selected plan under the
same conditions.

For example, to compare a bypass with extra seats, list the upgrades in
``candidates`` and optimize ``delivered``. Request ``delivered`` in
``metrics`` when you evaluate the plan. Both calls need the same trip
requests and seat limits. The :ref:`investment example <plan-10>` shows
how to supply them.

Use the table to find a setting and an example of how to read its result.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 32 31 37

   * - Task
     - Setting
     - Where to check the result
   * - Interpret a link value
     - ``edge_fields``
     - :ref:`Roles and defaults <edge-weight-roles>`
   * - Keep the population fixed after an outage
     - ``metrics`` and ``disconnected``
     - :ref:`Pair denominators <structural-scores>` and case status
   * - Sample one score in a report
     - ``measure_options`` keyed by metric
     - :ref:`Mixed exact and sampled scores <mixed-measure-options>`
   * - Compare scores across graph sizes
     - ``normalized=True`` for supported measures
     - :ref:`Divisors and exceptions <measure-normalization>`
   * - Choose a feasible set
     - ``candidates``, ``budget`` and ``spend``
     - :doc:`Costs and service floors <portfolios>`
   * - Apply a plan during a process
     - ``scenarios`` with a timeline and ``at``
     - :doc:`Order of events <timelines>`
   * - Combine repeated outcomes
     - ``trials`` and ``aggregate``
     - :doc:`Case and trial comparisons <scenarios>`
   * - Measure downtime
     - ``trace`` and ``reducers``
     - :ref:`Downtime calculation <pump-downtime>`
   * - Choose an execution device
     - ``backend`` and ``n_jobs``
     - :doc:`Parallel execution <parallelism>`

Graph inputs
------------

* :doc:`network-inputs` covers direction, component selection
  and the :ref:`edge_fields table <edge-weight-roles>`. Supply units
  consistently across links. :doc:`catalog` identifies the input files
  and parallel-edge projections. See the :ref:`generator table
  <choosing-a-generator>` for model keys and example arguments.
* See :ref:`disconnected graphs and singletons <components-and-singletons>`. Check :ref:`score-options`
  and :ref:`additional-evaluator-keys` for per-measure options and
  :ref:`index-options` for reference-based scores.

Changing a graph
----------------

* Use :ref:`failure-options` to sample disruptions. Look up selection
  keys in :doc:`api-attacks` and :doc:`api-defenses`. See :doc:`rewiring`
  for allowed endpoints and budget units.
* :ref:`optimization-entry` lists objectives, actions, search methods
  and statuses. :ref:`costed-actions` covers prices and service limits.
  Check :doc:`acceleration` before combining numerical shortcuts.
* :ref:`evaluation-entry` describes scores, cases and traces. Use
  :doc:`scenarios` for scenario weights and :doc:`timelines` for the
  event and process compatibility tables. See :doc:`combinations`
  for a complete sequence.

Processes and execution
-----------------------

* :doc:`simulations` distinguishes a single history from an average.
  The constructors in :doc:`api-diffusion`, :doc:`api-influence` and
  :doc:`api-cascading` specify initial conditions and defaults.
* :doc:`parallelism` lists CPU and GPU support by operation.
  :doc:`gpu` covers installation, diagnostics and benchmarks.
  See :doc:`export` for plotting dependencies, paths and file formats.

.. _migration-and-compatibility:

Migration and compatibility
---------------------------

If you already use the simulation classes, you can keep those workflows and adopt the planner only where you need a budgeted search.

Existing selection calls ``run_attack_method`` and ``run_defense_method``
still return their established lists and dictionaries. In ``Attack`` an
advance edge defense is completed before ranking. In ``Defense`` an edge
response is selected after disruption. A node defense blocks attempts.
Corrected sampling and ordering can change seeded histories. Use
``run_measure(..., raw=True)`` when comparing values close to a display
rounding threshold.

For changes between versions, consult the
`release history <https://github.com/safreita1/TIGER/blob/master/CHANGELOG.md>`_.
