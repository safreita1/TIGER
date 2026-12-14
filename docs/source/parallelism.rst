CPU workers and GPU acceleration
================================

TIGER supports parallel processing on the CPU and selected operations
on the GPU. For CPU parallelization, ``n_jobs`` controls the number of
workers. This multiprocessing option lets independent tasks overlap.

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
   * - Estimate a simulation worker count
     - ``backend='cpu', n_jobs='auto'``
     - For simulation repetitions only. Estimate a worker budget from
       the model, graph size, runs and steps. Small estimates stay serial.
   * - Choose per operation
     - ``backend='auto', n_jobs=1``
     - The node count, operation, runtime and applicable memory checks
       determine device eligibility. A changing graph can cross a threshold.
   * - Request a GPU implementation
     - ``backend='gpu', n_jobs=1``
     - GPU dispatch requires the corresponding runtime. Unsupported direct
       measures raise. The Python search, event loop and CPU-only policies
       can still execute on the host.

A top-level ``n_jobs`` of ``'auto'``, ``-1`` or greater than one requires
``backend='cpu'``, even if backend selection would choose the CPU. Zero, other
negative counts and fractional counts are invalid. There is no built-in
multi-GPU scheduler. See :doc:`gpu` for installation, measurements and
automatic thresholds.

.. _timing-workers:

Choose a starting configuration
-------------------------------

Starting processes, copying the graph and returning results all take time.
Independent runs can overlap only after each worker has received its inputs.
Choose a starting configuration based on the amount of work in each task.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 32 68

   * - Workload
     - First comparison to try
   * - One short simulation or a few small graphs
     - Start with one worker. Include the first call in your timing if
       you run a script once and exit.
   * - Many independent outbreaks or cascades
     - Compare one, two and four workers on the same seeds, then increase
       the count while total wall time falls. A worker runs a whole trial.
       Steps within a trial depend on earlier states.
   * - Outage scenarios or candidate edits
     - Set ``n_jobs`` on the outermost call. Independent scores can run
       together. Budget for a graph copy per worker and for collecting
       results before a greedy search chooses its next edit.
   * - One large spectral calculation
     - Compare the CPU with its usual numerical threads and one GPU
       process. For many independent spectra, try process workers with
       :ref:`one numerical thread each <native-threads>`.
   * - Sampled paths, betweenness or a partial spectrum
     - Fix the sampling or eigenpair budget across devices. Check
       :ref:`accuracy against a full calculation <gpu-accuracy>` first.

Measure the first call separately from subsequent calls in the same
process. For example, a study of 32 single-node outages measured average
distance on a 500-node Barabasi–Albert graph. On the test machine, the
first call took 3.54 seconds serially and 3.87 seconds with 16 workers.
With the pool ready, the next three calls had median times of 3.14 and
0.23 seconds, respectively. The pool startup cost matters for a one-off run.

A simulation step can mean one voter copying a neighbor or a whole
network recomputing shortest paths. The second task gives each worker
much more to do. To measure the benefit, keep the model, seed and
prepared graph fixed. Divide the median one-worker time by the median
time for each worker count. Values below one mean the parallel call
took longer.

.. _simulation-sweeps:

Reuse a graph across simulation runs
------------------------------------

When you change infection probabilities on a fixed network, the contacts
stay the same. Call ``prepare_graph`` once and pass its result to each
constructor. This example compares two transmission probabilities with
the same initial random streams. In this SIR model a recovered person
stays immune. Both groups start with 2% infected (``c``) and a 3%
per-round recovery probability (``d``). Only the transmission probability
per contact (``b``) changes. Compare the mean number recovered by round
20. An outbreak can still be active then.

.. code-block:: python

   import networkx as nx
   from graph_tiger.diffusion import Diffusion

   graph = nx.barabasi_albert_graph(1000, 4, seed=17)
   prepared = Diffusion.prepare_graph(graph)
   for probability in [0.04, 0.08]:
       sim = Diffusion(prepared, model='SIR', runs=32, steps=20,
                       b=probability, d=0.03, c=0.02, seed=17)
       curve = sim.run_simulation(n_jobs='auto')
       print(probability, curve[-1])  # Mean number recovered at step 20

All five simulation classes accept a prepared snapshot. Prepare it again
after changing the input topology or attributes. Treat the snapshot as
read-only. It follows NetworkX copy semantics for nested attribute values.
Ordinary NetworkX inputs still work. The original sparse adjacency matrix
is built only when you access ``sim.sparse_graph``.

Plain CPU SIS and SIR reuse indexed contacts, send seeds in groups and
record the counts needed for the mean. A prepared snapshot also reuses
these indices between calls. Interventions that change contact structure
use the full simulation path. Other simulation families share setup within
a batch and skip intermediate plotting data when it would be discarded.
A call to ``run_single_sim()`` still records a full history. When plotting
is enabled, the first realization runs in the caller before the rest.

For a cascade, preparing the graph also saves the most recent intact
CPU betweenness calculation. You can change the capacity margin without
repeating it. A sampled calculation requires the same sample count and
seed. Changing either triggers a fresh calculation. Each realization has
its own mutable loads and capacities. The model still recomputes loads
on the damaged network whenever its rules require it.

Choosing a worker count
~~~~~~~~~~~~~~~~~~~~~~~

The default is one worker. For ``n_jobs='auto'``, TIGER estimates work
from runs, steps and the cost of a round in the selected model. It uses
the number of nodes and contacts for epidemics, counts nodes for voter
updates, and accounts for repeated path searches in Motter–Lai and
Crucitti. For Motter–Lai, the source sample size ``c`` matters too.
The estimate also accounts for graph edits in attack and defense runs
and the work of local redistribution.

Automatic sizing prefers 1, 4, 8 or 16 workers and caps the result
at the number of runs and available CPUs. It cannot predict early
convergence, the cost of a custom measure or pool startup. Specify a
worker count to tune a particular study. Use integer budgets for
``evaluate``, ``optimize`` and path sampling.

From a source checkout, compare warm calls on the same prepared graph
with the following command. Choose a new output filename for each study.

.. code-block:: console

   python -m tests.performance.simulation_scaling times.csv --prepared --jobs 1 4 8 16 --cases SIR SIR-1000

The CSV separates the first call from the median of subsequent calls.
Each timing includes model construction, dispatch, averaging and reset.
The script verifies seeded trajectories and the next seed across worker
counts. Graph preparation and plotting are outside the timed section.

Omit ``--cases`` to include all five families. Add ``--large`` to run
longer trajectories on larger graphs. The large workloads range from
200 nodes for weighted Crucitti paths to 10,000 nodes for SIR and SIS.
The two path-based cascades sample 24 betweenness sources in this
suite. A full sweep can take several minutes.

.. _worker-settings:

.. _where-to-set-the-worker-count:

Parallel simulations and experiments with n_jobs
--------------------------------------------------

Choose the outermost call with enough independent work. For example, four outage scenarios can run on four workers even if each simulation has to advance one step at a time.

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

.. _native-threads:

CPU workers and SciPy threads
-----------------------------

Suppose you have four cores and four graphs. If each graph starts a
four-thread eigensolver, sixteen compute threads can compete for four
cores. Choose one level of parallelism.

* **One large graph.** Start with ``n_jobs=1``. NumPy and SciPy can use
  the threads available to their linear algebra libraries (BLAS and
  LAPACK). The same applies to a direct ``run_measure`` call.
* **Many independent tasks.** Set ``n_jobs`` on the outer TIGER call.
  TIGER limits supported BLAS and OpenMP runtimes to one thread per
  worker process. This covers exact and approximate measures alike.
  A nested TIGER call in a worker runs serially.

The limit applies to workers. The calling process keeps its original
settings, including when only one task is available and no pool starts.
For example, an optimization can compute its baseline in the caller and
then score candidates in separate workers.

If you run several parallel examples in a notebook, keep the working
directory available for the session. Joblib can start workers in that
directory and reuse them across calls. Use absolute paths for files
that your own functions read or write in workers.

When timing a sweep, remember that ``run_measure(timeout=...)`` limits
how long TIGER waits. A timed-out solver can still be running when the
next measurement starts. Leave the timeout unset for clean timing comparisons.

If you already distribute graphs yourself, set the thread limit in
**your outer pool**. Leaving ``n_jobs=1`` inside it prevents a second
TIGER pool but does not configure an external worker's BLAS library.
Here two Joblib processes each compute one exact spectral score.

.. code-block:: python

   import networkx as nx
   from joblib import Parallel, delayed, parallel_config
   from graph_tiger.measures import run_measure

   graphs = [nx.path_graph(20), nx.path_graph(30)]
   with parallel_config(backend='loky', inner_max_num_threads=1):
       values = Parallel(n_jobs=2)(
           delayed(run_measure)(g, 'effective_resistance', raw=True) for g in graphs)
   print(values)  # Approximately 1330 and 4495

To check a different pool, call ``threadpoolctl.threadpool_info()`` inside
a worker after the first measure. Inspect ``num_threads`` for each loaded
runtime. This is an upper limit. A solver may use fewer threads.
See the `SciPy parallel execution guide <https://docs.scipy.org/doc/scipy/tutorial/parallel_execution.html>`_
and `Joblib worker settings <https://joblib.readthedocs.io/en/stable/generated/joblib.parallel_config.html>`_.

.. _device-tables:

GPU support by operation
------------------------

Once you know which steps must run in order, check whether a GPU can accelerate the individual calculation. A policy chooses
assets, an edit changes the graph and a measure scores that graph. These
are separate operations. For example, degree selection can run on the CPU
while a spectral measurement of the edited graph uses CuPy.

Mapped strength and conductance use the same dense and sparse spectral
kernels on CPU and GPU. Weighted shortest paths, betweenness, clustering,
PageRank and eigenvector rankings use the CPU. Select ``auto`` or ``cpu`` for
those operations. Standalone epidemic and synchronous influence simulations
align edge values with contacts on either device. Prepared graphs share
topology across sweeps and keep routing fields separate. See :ref:`weighted-plans`.

.. list-table:: Standalone measures and plan objectives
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
automatic GPU implementation. See :ref:`search-numerics` for search restrictions.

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

After confirming that both paths agree on a small case, time the full workload and watch memory use as you add workers.

* Use the same input, seeds, candidate order, approximation and budget.
  Compare unrounded scores with a numerical tolerance and check the actual
  selected actions. BLAS thread counts can change the last digits of
  spectral scores. For reference runs set ``OPENBLAS_NUM_THREADS``,
  ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` to ``1`` before starting Python.
* Measure the first call separately from repeated calls. Include graph
  conversion, worker startup and transfers when they matter to the user.
  Small calls can be faster serially. Increase the worker count gradually.
* Each process needs memory for its graph and solver. TIGER batches work,
  but a long trace still stores every requested event.
  Keep callbacks serializable and independent of shared mutable state.
* The Oregon, road-service and MIOBI experiment commands use
  ``--workers`` for the process count. The MIOBI reproduction runner also
  limits the baseline calculation to a single native thread to match its
  workers. See :ref:`miobi-reproduction`.
