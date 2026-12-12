CPU workers and GPU acceleration
================================

Choose the unit of work first. Use **CPU workers** when independent trials,
cases or candidates dominate the runtime. Use a **GPU backend** when most
time goes into a supported operation on one graph. For a small graph, start
with the serial CPU result and time the complete call before scaling up.

.. list-table:: Execution settings
   :class: support-table
   :header-rows: 1
   :widths: 26 25 49

   * - Goal
     - Arguments
     - What runs
   * - Serial reference
     - ``backend='cpu', n_jobs=1``
     - The default. One TIGER task at a time. Numerical libraries may use
       their own threads.
   * - Concurrent CPU work
     - ``backend='cpu', n_jobs=4``
     - Up to four processes. Use ``-1`` for all CPUs available to Joblib,
       subject to the number of tasks.
   * - Choose per operation
     - ``backend='auto', n_jobs=1``
     - The node count, operation, runtime and applicable memory checks
       determine device eligibility. A changing graph can cross a threshold.
   * - Request a GPU implementation
     - ``backend='gpu', n_jobs=1``
     - GPU dispatch requires the corresponding runtime. Unsupported direct
       measures raise. The Python search, event loop and CPU-only policies
       can still execute on the host.

A top-level ``n_jobs`` of ``-1`` or greater than one requires
``backend='cpu'``, even if ``'auto'`` would select the CPU. Zero, other
negative counts and fractional counts are invalid. There is no built-in
multi-GPU scheduler. See :doc:`gpu` for installation, measurements and
automatic thresholds.

Where to set the worker count
-----------------------------

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 26 37 37

   * - Call
     - Independent work
     - What stays ordered
   * - ``evaluate``
     - Each scenario and trial combination. With a single combination,
       alternative-path betweenness can distribute its pairs.
     - Events within a trial and collection of metrics at the observation.
       Trial means precede scenario aggregation.
   * - ``optimize``
     - Candidate scores in one greedy step, the initial ranking, joint
       combinations, beam layers and MIOBI finalists.
     - Search decisions, spectral screens, low-rank updates and EdgeRewire's
       first improving swap. Candidate evaluations use one worker each.
   * - ``run_simulation``
     - Repetitions of ``Attack``, ``Defense``, ``Cascading``, ``Diffusion``
       and ``Influence``. Set ``n_jobs`` on construction or override it on
       this call.
     - Each run's time steps and the final reset. The caller renders the
       first run if requested. A single run cannot use several workers.
   * - ``alternative_betweenness``
     - All endpoint pairs or the ``q`` sampled pairs, each with up to
       ``k`` routes. This direct function uses the CPU.
     - Pair selection and credit accumulation in input order.
   * - ``run_measure``, ``run_attack_method``, ``run_defense_method``
     - These calls accept ``backend``. Use ``evaluate`` for a batch of
       cases or a simulation for repeated runs.
     - A single direct call has no ``n_jobs`` parameter. The same applies
       to ``run_single_sim`` and ``sample_failures``.

Use a seed and the same graph order for paired runs. This example checks
every trial record and reports uncertainty for the mean peak infection.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.cycle_graph(24)
   events = [{'start': 'SIS', 'infected': [0, 12], 'b': 0.4, 'd': 0.2},
             {'advance': 8}]
   options = dict(metrics='peak_infected', scenarios={'timeline': events},
                  seed=29, trials=12)
   serial = evaluate(graph, **options)
   parallel = evaluate(graph, n_jobs=2, **options)
   assert serial == parallel
   print(parallel['scores'], parallel['cases'][0]['standard_error'])

Set ``n_jobs`` again when replaying a plan. A replay inherits the plan's
backend, so override it with ``backend='cpu'`` to use CPU workers after a
GPU search. For candidate selection and replay see :ref:`parallel-experiments`.
For direct simulations see :download:`the epidemic script <../../examples/06_process.py>`.

GPU support by operation
------------------------

The tables identify the accelerated part of a call. A policy chooses
assets, an edit changes the graph and a measure scores that graph. These
are separate operations. For example, degree selection can run on the CPU
while a spectral measurement of the edited graph uses CuPy.

.. list-table:: Standalone measures and plan objectives on unit graphs
   :name: measure-devices
   :class: support-table
   :header-rows: 1
   :widths: 28 72

   * - Implementation
     - Keys accepted by ``run_measure``
   * - CuPy spectrum
     - ``spectral_radius``, ``spectral_gap``, ``natural_connectivity``,
       ``spectral_scaling``, ``generalized_robustness_index``,
       ``algebraic_connectivity``, ``number_spanning_trees``, ``effective_resistance``
   * - CuPy graph traversal
     - ``diameter``, ``average_distance``, ``average_inverse_distance``,
       ``largest_connected_component``
   * - nx-cugraph
     - ``average_vertex_betweenness``, ``average_edge_betweenness``,
       ``average_clustering_coefficient``
   * - CPU
     - ``node_connectivity``, ``edge_connectivity``

.. list-table:: Named attacks and defenses
   :name: policy-devices
   :class: support-table
   :header-rows: 1
   :widths: 21 40 39

   * - Calculation
     - Attack keys
     - Defense keys
   * - CuPy eigenpair
     - ``ns_node``, ``ns_line_edge``
     - ``ns_node``
   * - nx-cugraph centrality
     - ``pr_node``, ``eig_node``, ``ib_node``, ``rb_node``,
       ``pr_line_edge``, ``eig_line_edge``, ``ib_edge``, ``rb_edge``
     - ``pr_node``, ``eig_node``, ``ib_node``, ``rb_node``,
       ``add_edge_pr``, ``add_edge_eig``
   * - CPU selection
     - ``id_node``, ``rd_node``, ``rnd_node``, ``deg_line_edge``,
       ``id_edge``, ``rd_edge``, ``rnd_edge``, ``netmelt_edge``
     - ``id_node``, ``rd_node``, ``rnd_node``, ``add_edge_netgel``,
       ``add_edge_deg``, ``add_edge_random``, ``add_edge_preferential``,
       ``rewire_edge_random``, ``rewire_edge_random_neighbor``,
       ``rewire_edge_preferential``, ``rewire_edge_preferential_random``

NetShield uses the GPU for the eigenpair on a NetworkX input. Line-graph
attacks build the line graph before dispatch. NetMelt and NetGel use the
CPU. For the two policy selectors, passing ``backend='gpu'`` alone does
not demonstrate device use. Check the operation in the table above.

.. list-table:: Simulation and planning paths
   :class: support-table
   :header-rows: 1
   :widths: 26 37 37

   * - Workload
     - Direct simulation
     - Inside a plan timeline
   * - SIS and SIR
     - ``Diffusion`` supports CuPy transitions.
     - Timed steps use the CPU. An explicit GPU request raises.
   * - Independent cascade, linear threshold and competitive cascade
     - ``Influence`` supports CuPy transitions.
     - Timed steps use the CPU. An explicit GPU request raises.
   * - Voter
     - CPU, one asynchronous update per step.
     - CPU. An explicit GPU request raises.
   * - Motter–Lai and Crucitti
     - Unweighted betweenness can use nx-cugraph. Crucitti's weighted
       betweenness stays on the CPU. Its efficiency calculation can
       dispatch weighted shortest paths.
     - The same load and efficiency routines run within an ordered
       timeline. Graph edits and cascade control stay on the host.
   * - Local load sharing
     - Transfer and maximum flow run on the CPU. A supported tracked
       measure can use the GPU.
     - Transfers run on the CPU. Prefer CPU workers across cases.

For plans with explicit weights, structural scores, ``resistance_decrease``
or ``reference_efficiency_ratio``, use the CPU. These reject an explicit
GPU backend. Service calculations and custom Python callbacks have no
automatic GPU implementation. See :doc:`combinations` for search restrictions.

Check dispatch and compare results
----------------------------------

Run ``tiger-gpu-status`` in the environment that runs the study. CuPy and
nx-cugraph have separate readiness checks. This example works on a CPU
installation too. It checks both selectors and compares a direct GPU score
only when the CuPy runtime is ready.

.. code-block:: python

   from math import isclose
   import networkx as nx
   from graph_tiger.measures import run_measure
   from graph_tiger.utils import gpu_status, select_backend, select_networkx_backend

   graph = nx.cycle_graph(64)
   name = 'average_distance'
   for decision in (select_backend(graph, operation=name, k=1),
                    select_networkx_backend(graph, operation='pagerank')):
       print(decision['selected'], decision['reason'])
   reference = run_measure(graph, name, backend='cpu', raw=True)
   if gpu_status()['available']:
       value = run_measure(graph, name, backend='gpu', raw=True)
       assert isclose(reference, value, rel_tol=1e-10)

For a supported measure in ``evaluate``, pass the backend at the top level
and tune its threshold in ``measure_options``, for example
``{'average_distance': {'min_gpu_nodes': 5000}}``. The override changes
eligibility under ``'auto'``. It does not change the approximation budget.
``Cascading`` defaults to a 1,000-node override. Automatic largest-component
measurement stays on the CPU even with an override.

Timing and troubleshooting
--------------------------

* Use the same input, seeds, candidate order, approximation and budget.
  Compare unrounded scores with a numerical tolerance and check the actual
  selected actions. BLAS thread counts can change the last digits of
  spectral scores. For reference runs set ``OPENBLAS_NUM_THREADS``,
  ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` to ``1`` before starting Python.
* Measure the first call separately from repeated calls. Include graph
  conversion, worker startup and transfers when they matter to the user.
  Small calls can be faster serially. Increase the worker count gradually.
* Each process needs memory for its graph and solver. TIGER batches work,
  limits native threads in its workers and runs nested calls serially inside
  child processes. A long trace still stores every requested event.
  Keep callbacks serializable and independent of shared mutable state.
* In a custom dataset sweep, distribute either the datasets or the inner
  TIGER jobs. When an external pool already runs the datasets, leave
  ``n_jobs=1`` inside it. The MIOBI reproduction runner has its own
  ``--workers`` option. See :doc:`reproducibility`.
