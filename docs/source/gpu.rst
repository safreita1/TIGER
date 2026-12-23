GPU acceleration
================

TIGER uses the CPU by default. A GPU can help when most of the time goes
into one calculation on a large graph. On small graphs, copying the data
to the GPU can take longer than the calculation. For many independent
runs, try :ref:`CPU workers <worker-settings>` first.

For :ref:`trace estimates <trace-estimators>`, spectral truncation can
use the GPU. Hutchinson, deflation and Hutch++ run on the CPU. Leave
``backend`` at its default or use ``"auto"`` for those methods.

TIGER uses CuPy for spectral calculations, exact distance reductions,
connected components, NetShield and models that update all nodes at once.
The ``nx-cugraph`` NetworkX backend handles some centrality and clustering
calculations. The :ref:`backend tables <device-tables>` list the available
options for each operation.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

Install GPU support
-------------------

Start with :ref:`tiger-gpu-status <install-gpu>` in the environment you
use for TIGER. It checks the NVIDIA driver, GPU model, operating system
and Python version before recommending a package. If CuPy can already
run a calculation, you can go straight to :ref:`choosing a backend <choose-backend>`.

How TIGER selects a package
~~~~~~~~~~~~~~~~~~~~~~~~~~~

CUDA is NVIDIA's software platform for running calculations on a GPU.
The driver determines which CUDA versions you can run. The GPU's
**compute capability** identifies the hardware features it supports.
TIGER checks both, so a new driver on an older GPU can still lead to a
CUDA 12 recommendation. With several GPUs, TIGER looks for a package
that supports all the devices reported by ``nvidia-smi``.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56

   * - System
     - Python
     - What pip installs
   * - Windows
     - 3.10–3.14
     - CuPy
   * - Linux or WSL2
     - 3.10
     - CuPy
   * - Linux or WSL2
     - 3.11–3.14
     - CuPy and ``nx-cugraph`` for NetworkX algorithms

TIGER uses `CuPy's installation extras <https://docs.cupy.dev/en/stable/install.html>`_
to install the CUDA libraries with pip. You need a working NVIDIA
driver, but you can skip the separate CUDA Toolkit download.

For NetworkX acceleration on Windows, install TIGER inside WSL2 and run
the check there. NVIDIA lists the supported Linux distributions and
Python versions in its `RAPIDS platform requirements
<https://docs.rapids.ai/platform-support/>`_. Python 3.11 uses an earlier
compatible release of ``nx-cugraph``.

Manual installation
~~~~~~~~~~~~~~~~~~~

Install one GPU package per environment. To check compatibility by
hand, run ``nvidia-smi --version`` for the driver's CUDA limit and
``nvidia-smi --query-gpu=name,compute_cap --format=csv`` for the compute
capability of each GPU. See `NVIDIA's compatibility table
<https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html>`_.

**CUDA 13** requires a driver that supports CUDA 13 and a GPU with
compute capability 7.5 or higher.

.. code-block:: console

   pip install "graph-tiger[gpu-cu13]"

**CUDA 12** requires a driver that supports at least CUDA 12.0 and
compute capability 5.0 or higher. For ``nx-cugraph``, the minimums are
CUDA 12.2 and compute capability 7.0. Windows on ARM64 requires CUDA 13.

.. code-block:: console

   pip install "graph-tiger[gpu-cu12]"

On Linux or WSL2 with Python 3.11 or later, append
``--extra-index-url https://pypi.nvidia.com`` to the command for
``nx-cugraph``. The recommendation from ``tiger-gpu-status`` already
includes this option when needed.

Check the device
----------------

Run ``tiger-gpu-status`` again after installation. TIGER runs a small
calculation with CuPy and waits for it to finish. The command exits
with code 0 on success and 1 otherwise. You can keep using the CPU
if the check fails.

- **No GPU detected.** Run ``nvidia-smi`` in the same terminal. If it
  cannot see your device, check the driver before installing packages.
- **CuPy is installed but the check fails.** Restart Python after any
  changes. Check ``pip list`` for conflicting CuPy packages. If several
  are present, install a single GPU extra in a clean environment.
- **CuPy works but NetworkX acceleration is unavailable.** CuPy operations
  are ready to use. Check the platform table above if you need ``nx-cugraph``.

NVIDIA has `deprecated nx-cugraph
<https://github.com/rapidsai/nx-cugraph/blob/main/README.md>`_ and identifies
RAPIDS 26.12 as its final release. Record the Python, NetworkX and RAPIDS
versions when reproducing results with this backend.

Use ``tiger-gpu-status --json`` to capture the report or check each
part from Python.

.. code-block:: python

   from graph_tiger.utils import gpu_status, networkx_gpu_status, system_gpu_status

   print(system_gpu_status())
   print(gpu_status())
   print(networkx_gpu_status())

.. _choose-backend:

Choose a backend
----------------

Once the device checks pass, choose whether the experiment requires a GPU or can fall back to the CPU.

``run_measure``, ``run_attack_method``, ``run_defense_method``, ``Attack``,
``Defense``, ``Cascading``, ``Diffusion``, ``Influence``, ``evaluate`` and
``optimize`` accept ``backend``. For ``'gpu'`` or ``'auto'`` keep
``n_jobs=1`` on calls that accept a worker count.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Value
     - Behavior
   * - ``"cpu"``
     - Always use the NumPy/SciPy/NetworkX implementation. This remains the
       default.
   * - ``"gpu"``
     - GPU-dispatched calculations require a working CUDA device and,
       for NetworkX dispatch, a usable ``nx-cugraph`` backend. Unsupported
       standalone measures raise. CPU-only policy selection and the search
       loop can still run on the host. Check :doc:`parallelism` for each key.
   * - ``"auto"``
     - Use a measured per-operation policy. Marginal or unsupported workloads
       stay on CPU. Spectral calls also require the estimated eigensolver
       working set to fit within half of currently free device memory.

To check agreement across backends, compare the spectral radius on the
same graph. Use ``raw=True`` to preserve small numerical differences.

.. code-block:: python

   from graph_tiger.graphs import graph_loader
   from graph_tiger.measures import run_measure

   graph = graph_loader("BA", n=5000, m=3, seed=17)

   cpu = run_measure(graph, "spectral_radius", backend="cpu", raw=True)
   auto = run_measure(graph, "spectral_radius", backend="auto", raw=True)
   print("Spectral radius with CPU and automatic selection", cpu, auto)

   # Run the next two lines only after the CUDA check succeeds.
   gpu = run_measure(graph, "spectral_radius", backend="gpu", raw=True)
   print("Spectral radius with GPU", gpu)

Similar answers cannot tell you which device ran the automatic call.
The next section shows how to check that choice.

The earlier ``use_gpu`` flag still works and emits a ``FutureWarning``.
Use ``backend="gpu"`` to require a GPU, ``backend="cpu"`` to stay on
the CPU, or ``backend="auto"`` to let TIGER choose.

.. _auto-devices:

.. _inspect-automatic-selection:

Automatic backend selection
---------------------------

``select_backend`` exposes the decision before a calculation starts. Its result
includes the requested and selected backends, device readiness, graph size,
the estimated device-memory requirement, and a plain-language reason.
An explicit CPU request skips device discovery, so ``available``,
``device_name`` and ``free_gpu_bytes`` are ``None``. Use ``gpu_status()``
to check the device separately.

.. code-block:: python

   from graph_tiger.graphs import graph_loader
   from graph_tiger.utils import select_backend

   graph = graph_loader("BA", n=5000, m=3, seed=17)

   decision = select_backend(
       graph,
       backend="auto",
       k=1,
       operation="spectral_radius"
   )
   print(decision["selected"], decision["reason"])

The spectral radius needs one leading eigenvalue, so this check uses
``k=1``. To inspect a 30-mode resistance calculation instead, change
both arguments to ``k=30`` and ``operation="effective_resistance"``.

``min_gpu_nodes`` is the node-count crossover used by supported operations
only when ``backend="auto"`` is requested. TIGER compares ``len(graph)`` with
the threshold immediately before the operation runs. A graph at or above the
threshold is eligible for GPU execution. Smaller graphs stay on the CPU.
The CUDA runtime and required GPU backend must also be ready. Spectral
operations must pass the device-memory check.

Keep the default when you are starting out. To test a different
threshold, pass a nonnegative integer as ``min_gpu_nodes``. For
example, compare the following settings on a 5,000-node graph.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Value
     - Meaning with ``backend="auto"``
   * - ``None``
     - Use TIGER's measured threshold for the particular operation and its
       exact or approximate form. This is the recommended default.
   * - ``5000``
     - Make the GPU eligible when the current graph contains at least 5,000
       nodes, subject to runtime and memory checks.
   * - ``0``
     - Make every supported graph size GPU-eligible. This is useful for
       crossover experiments, but it is not equivalent to
       ``backend="gpu"`` because unavailable runtimes still fall back to CPU.

The threshold only affects device selection. It leaves the accuracy
settings and random seed unchanged. To see the difference between
allowing and requiring a GPU, compare three calls to ``average_distance``.
Use automatic selection twice, first with the default threshold and
then with a threshold of 5,000. Require the GPU for the last call.

.. code-block:: python

   from graph_tiger.graphs import graph_loader
   from graph_tiger.measures import run_measure

   graph = graph_loader("BA", n=5000, m=3, seed=17)
   # Use TIGER's measured average-distance crossover.
   default = run_measure(graph, "average_distance", backend="auto")

   # Override the crossover for this call only.
   custom = run_measure(
       graph,
       "average_distance",
       backend="auto",
       min_gpu_nodes=5000
   )

   # Require GPU execution regardless of the automatic crossover.
   required = run_measure(graph, "average_distance", backend="gpu")
   print("Mean distance under default, custom and required GPU settings", default, custom, required)

On this graph the three calls should give the same average distance.
The first two allow a CPU fallback. The last requires a GPU.

The threshold depends on the operation. With the default settings, a
5,000-node graph clears the 250-node threshold for average distance.
Spectral radius requires 20,000 nodes before TIGER considers the GPU. The
table lists thresholds by operation and accuracy setting.

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Workload
     - Automatic GPU threshold
   * - Diameter, average distance and average inverse distance
     - 250 nodes
   * - Exact vertex betweenness, including node selection
     - 250 nodes
   * - Sampled vertex betweenness, including node selection
     - 500 nodes
   * - Exact or sampled edge betweenness
     - 5,000 nodes
   * - Average clustering
     - 1,000 nodes
   * - Exact natural connectivity, spanning trees, or effective resistance
     - 500 nodes, subject to memory
   * - Approximate spanning trees or effective resistance
     - 20,000 nodes
   * - PageRank or eigenvector attacks and defenses
     - 5,000 nodes
   * - Motter--Lai
     - 1,000 nodes
   * - Spectral radius, spectral gap, or algebraic connectivity
     - 20,000 nodes
   * - SIS, SIR, influence, NetShield, largest component, spectral scaling,
       generalized robustness index and approximate natural connectivity
     - CPU

These thresholds are starting points for sparse graphs. The calibration
used an RTX 5090 and mostly graphs with mean degree eight. For vertex
betweenness, an omitted sample count or a count at least as large as the
graph uses all sources. When inspecting a sampled call with
``select_networkx_backend``, pass ``exact=False``. Use ``min_gpu_nodes`` to
apply a crossover measured on your hardware.

The cost of computing betweenness depends on how many sources you visit.
Across nine new graphs of about 250 nodes, the median CPU time divided by
GPU time was 4.64 for all sources and 0.83 for 30 sources. Average clustering
rose from 0.54 at 500 nodes to 1.16 at 1,000. Each comparison used one
CPU numerical thread and included graph conversion. See
:ref:`the timing protocol <gpu-benchmark>` before applying these results to a
different workload.

``Attack``, ``Defense``, ``Cascading``, ``Diffusion`` and ``Influence`` store
``min_gpu_nodes`` and pass it to supported downstream
measure, centrality, and simulation operations. Operations on a changing graph
reconsider the current node count, so automatic execution may move from GPU to
CPU after enough nodes are removed. CPU-only operations still remain on CPU,
and largest-connected-component measurement deliberately ignores an automatic
override. Use ``backend="gpu"`` when explicitly testing that implementation.

For ``Cascading`` the default threshold is 1,000 nodes. For epidemic
and influence simulations, use the direct classes to request GPU
updates. Timed updates inside ``evaluate`` and ``optimize`` use the CPU.

For NetworkX-dispatched algorithms, use ``networkx_gpu_status`` and
``select_networkx_backend``. The former distinguishes a working CuPy device
from a complete ``nx-cugraph`` installation.

Supported measures
------------------

For a spectral measure, CuPy can solve for eigenvalues on the GPU.
The matrix depends on which feature of the network you want to study.

* **Adjacency.** For growth along contacts, start with spectral radius.
  The same matrix supplies spectral gap, natural connectivity, spectral
  scaling and the generalized robustness index.
* **Laplacian.** To study how well different parts of the graph connect,
  use algebraic connectivity, number of spanning trees or effective
  resistance.

On unweighted graphs, vertex and edge betweenness and clustering can use
``nx-cugraph``. TIGER applies the missing ``n/k`` rescaling to approximate edge
betweenness so its result matches NetworkX 3.6.1 rather than silently returning
a value smaller by the sampling fraction.

With hop distances, diameter, average distance and average inverse
distance share an exact CuPy implementation. It performs batched breadth-first traversals and reduces the
ordered distance sum, inverse-distance sum, diameter, and reachable-pair count
on the device instead of materializing all-pairs Python dictionaries. Largest
connected component also has an exact CuPy implementation. Its explicit GPU
path is useful for parity testing, but automatic selection keeps it on the CPU
to avoid transferring the entire graph for a single traversal.

In ``run_measure``, mapped path lengths, weighted betweenness and weighted
clustering use the CPU. The default spectral measures can use mapped
strengths or conductances on either device. The exact log tree count,
pair resistance and degree-normalized Laplacian use CPU solvers.
Explicitly selecting ``backend="gpu"`` for a CPU-only calculation
raises ``ValueError``. Use ``backend="auto"`` to allow CPU fallback.

For measures that expose it, a finite ``k`` has one of two meanings: retain
``k`` eigenpairs for a partial-spectrum measure, or sample ``k`` sources for a
betweenness measure. Clustering, diameter, average distance, average inverse
distance, and largest connected component are exact on both backends.

Partial spectral requests on the GPU use a dense solve through 256 nodes
to handle repeated eigenvalues. For larger graphs TIGER checks sparse
eigenvalues against the largest absolute row sum and checks that the returned
eigenvectors are orthonormal. If either check fails,
it retries with a dense GPU solve through 1,024 nodes and reports an error
above that size. This check cannot detect every missed repeated eigenvalue.
Compare with a full spectrum on a smaller representative graph.

Node connectivity and edge connectivity remain CPU-only. ``nx-cugraph`` does
not currently implement the NetworkX connectivity calls TIGER uses for them.

.. _supported-application-areas:

Attacks, defenses and simulations on the GPU
--------------------------------------------

A simulation can use the GPU for target selection, a state transition
or a tracked measure. Each decision is independent. A GPU score does
not imply that the entire simulation ran on the device.

* Supported selection operations include PageRank, eigenvector,
  betweenness and NetShield calculations. See the
  `policy table <parallelism.html#policy-devices>`_ for the exact keys.
* Motter–Lai uses ``nx-cugraph`` for unweighted load on the GPU.
  With distance weights, it computes paths on the CPU. CuPy can still
  accelerate the robustness measure.
* Direct SIS, SIR, independent cascade, linear threshold and competitive
  cascade simulations can accelerate synchronous transitions. The
  corresponding timed epidemic and influence steps run on the CPU.

Attack and Defense pass their ``backend`` and ``min_gpu_nodes`` settings into
``run_measure`` at every tracked step. Any GPU-capable measure listed above can
therefore be selected as ``robust_measure`` without a second integration path.
Automatic dispatch is evaluated again as the attacked graph shrinks, and the
largest-connected-component measure continues to select the CPU automatically.

The synchronous stochastic models use the same counter-based random values on
NumPy and CuPy. Equal seeds therefore produce identical trajectories, node
states, and recovery sets on CPU and GPU. This backend-independent stream can
produce different seeded trajectories than earlier TIGER releases, which used
iteration-dependent Python random draws.

Returning every node state to the CPU adds transfer time. For this reason,
``backend="auto"`` keeps SIS,
SIR, and influence models on CPU. Explicit GPU execution remains available for
experimentation. The asynchronous voter model, rewiring, local load allocation,
and maximum flow remain CPU-only. In the Crucitti model, weighted betweenness runs on
the CPU. Its separate efficiency calculation can use ``nx-cugraph`` for
weighted shortest paths.

.. _gpu-benchmark:

Benchmark CPU and GPU
---------------------

A supported operation can still be faster on the CPU. Test both devices with the same graph and accuracy settings before committing to a large study.

The benchmark supports all fifteen GPU-capable robustness measures on
Barabasi-Albert, Watts-Strogatz, and Erdos-Renyi graphs. The default command
retains the eight-measure spectral study at 1,000, 5,000, and 20,000 requested
nodes, three graph realizations per case, two warm-up runs, and seven timed
repetitions per backend. Select non-spectral measures explicitly because exact
all-pairs distance studies can be much longer than partial-spectrum runs.

Run the commands below from the root of a TIGER checkout with the GPU
dependencies installed. The examples use a trailing backslash to continue
a command in a Unix shell. In PowerShell, remove the backslashes and run
each command on one line. The source files are also available to download.

* :download:`Robustness measures <../../tests/experiments/robustness/gpu_benchmarks.py>`
* :download:`Benchmark report plotter <../../tests/experiments/robustness/plot_gpu_benchmarks.py>`
* :download:`Attacks, defenses and simulations <../../tests/experiments/gpu_application_benchmarks.py>`

.. code-block:: console

   python -m tests.experiments.robustness.gpu_benchmarks \
       --output gpu-benchmark-results.csv

For example, benchmark the remaining exact and sampled measures with:

.. code-block:: console

   python -m tests.experiments.robustness.gpu_benchmarks \
       --measures average_distance average_vertex_betweenness \
       average_edge_betweenness average_clustering_coefficient \
       largest_connected_component \
       --output gpu-remaining-measure-results.csv

The CSV records:

* graph family, realized node and edge counts, density, and random seed;
* the measure and its approximation parameter ``k`` (retained eigenpairs or
  sampled sources, depending on the measure);
* cold-start CPU and GPU time;
* median and 10th--90th percentile warm runtime;
* every individual timed observation;
* CPU-to-GPU speedup;
* absolute and relative result error;
* the numerical-parity decision; and
* the backend that automatic selection would choose.

The benchmark compares unrounded scores against the initial CPU result
and checks each CPU/GPU pair, including warm-ups. A missing or nonfinite
score, a nonpositive or nonfinite duration, or a failed comparison leaves
the speedup blank and makes the command exit unsuccessfully. Spectral
cases also compare the unrounded eigenvalues. The plotter rechecks saved
scores, timings and parity flags before summarizing older CSV files.

Use a small graph for a full-spectrum study. This example avoids the
spanning-tree product, which can overflow even on 500 nodes.

.. code-block:: console

   python -m tests.experiments.robustness.gpu_benchmarks --nodes 250 500 --exact \
       --measures natural_connectivity effective_resistance \
       --output gpu-exact-benchmark-results.csv

.. _gpu-accuracy:

.. _check-accuracy-before-timing-an-approximation:

Approximation error
~~~~~~~~~~~~~~~~~~~

Two devices can agree on a partial spectrum even when it gives a poor
estimate of the full score. Effective resistance sums reciprocal nonzero
Laplacian eigenvalues and multiplies the sum by the node count.
Dropping positive terms lowers the result. On this 1,000-node
Barabási–Albert graph, retaining 30 eigenpairs (including the zero
mode) underestimated resistance by about **93.5%**.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   graph = nx.barabasi_albert_graph(1000, 4, seed=17)
   name = 'effective_resistance'
   reference = run_measure(graph, name, raw=True)
   estimate = run_measure(graph, name, k=30, raw=True)
   print(reference, estimate)  # About 199576 and 13001
   print(abs(estimate - reference) / reference)  # About 0.935

Choose an acceptable error for your application. Check several budgets
against full scores on representative graphs before timing the two
devices at the same budget. For a zero reference, report absolute error.
For a disconnected graph, decide how to handle infinite resistance before
comparing scores. Backend selection never changes the requested budget.

.. _exact-measure-speedup:

CPU and GPU timings
~~~~~~~~~~~~~~~~~~~

Does the faster device change when you switch from an exact calculation
to a sample? Divide the median CPU time by the median GPU time for the
same operation. A value above one favors the GPU.

We tested TIGER 0.9.0 on an NVIDIA GeForce RTX 5090 under Linux (WSL2)
with Python 3.13.15, NetworkX 3.7, NumPy 2.5.5, SciPy 1.18.1,
CuPy 14.2.0 and nx-cugraph 26.12.0. Each size uses one Barabási–Albert
graph with seed 0 and four attachments per new node. The commands below
use one numerical thread, one warm-up and three timed calls per device.
The times include graph conversion and returning the result to the CPU.

.. code-block:: console

   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
   python -m tests.experiments.robustness.gpu_benchmarks \
       --nodes 250 1000 --families barabasi_albert --graph-seeds 1 \
       --warmups 1 --repeats 3 --exact --output exact.csv \
       --measures spectral_radius spectral_gap natural_connectivity spectral_scaling \
       generalized_robustness_index algebraic_connectivity effective_resistance \
       diameter average_distance average_inverse_distance average_vertex_betweenness \
       average_edge_betweenness average_clustering_coefficient largest_connected_component

For the second run, replace ``--exact --output exact.csv`` with
``--k 30 --output measures.csv`` and append ``number_spanning_trees`` to
the measure list. We omitted its exact product to avoid overflow.
The budget changes sampled betweenness and partial spectra. Measures
that ignore this budget are timed a second time. Small differences in
those rows reflect timing variation.

.. csv-table:: CPU time divided by GPU time
   :header: "Measure", "Exact 250", "Exact 1,000", "k=30, 250", "k=30, 1,000"
   :widths: 40, 15, 15, 15, 15

   "Diameter", "4.12×", "50.44×", "4.07×", "47.93×"
   "Average distance", "3.69×", "47.99×", "4.22×", "49.76×"
   "Average inverse distance", "4.07×", "50.58×", "4.37×", "46.72×"
   "Average vertex betweenness", "4.98×", "23.82×", "0.84×", "2.82×"
   "Average edge betweenness", "0.07×", "0.27×", "0.08×", "0.29×"
   "Average clustering coefficient", "0.26×", "1.50×", "0.25×", "1.44×"
   "Largest connected component", "0.07×", "0.12×", "0.06×", "0.10×"
   "Spectral radius", "0.32×", "0.30×", "0.28×", "0.31×"
   "Spectral gap", "0.43×", "0.16×", "0.40×", "0.16×"
   "Natural connectivity", "0.51×", "2.62×", "1.08×", "0.04×"
   "Spectral scaling", "1.12×", "7.17×", "0.61×", "0.04×"
   "Generalized robustness index", "1.12×", "6.87×", "0.74×", "0.04×"
   "Algebraic connectivity", "0.78×", "0.26×", "0.69×", "0.28×"
   "Number spanning trees", "—", "—", "2.61×", "0.23×"
   "Effective resistance", "0.53×", "2.31×", "2.59×", "0.23×"

For example, at 1,000 nodes the GPU was faster for the full natural
connectivity calculation. At 30 eigenpairs the CPU was faster.
Both devices agreed within tolerance for all 58 comparisons. This checks
the two implementations at the same budget. It leaves the
:ref:`approximation error <gpu-accuracy>` to be checked separately.

Download the `exact observations <timing-results/exact.csv>`_ and the
`second run <timing-results/measures.csv>`_ to inspect individual times,
the actual budget and the parity checks.

Plotting the benchmark results
------------------------------

Generate a multipage PDF containing an overall speedup comparison and a
runtime, crossover, and numerical-agreement page for every measure:

.. code-block:: console

   python -m tests.experiments.robustness.plot_gpu_benchmarks \
       gpu-benchmark-results.csv \
       --output gpu-benchmark-results.pdf

Interpret end-to-end time rather than eigensolver time alone. The public call
must construct a matrix, transfer it when needed, run the solver, and return a
NumPy result. Those costs determine whether GPU execution benefits an actual
TIGER study.

.. _benchmark-applications:

Application benchmarks
----------------------

A fast measure may account for only a small part of a simulation. Time the full application to include graph edits, state updates and history collection.

The non-spectral application benchmark covers three graph families, 1,000,
5,000, and 20,000 nodes, three topology seeds, ten workloads, one warm-up, and
three alternating timed repetitions:

.. code-block:: console

   python -m tests.experiments.gpu_application_benchmarks \
       --output gpu-application-benchmark-results.csv

The benchmark checks every warm-up and timed pair against the workload's
selection, trajectory, final state, failed-node set or load contract. It
leaves the speedup blank and exits unsuccessfully on a failed check.

For a smaller comparison on the same hardware as the measure table,
use one graph per size and topology seed 17. Keep the thread limits
from the measure benchmark.

.. code-block:: console

   python -m tests.experiments.gpu_application_benchmarks \
       --nodes 250 1000 --families BA --seeds 17 --output applications.csv

.. csv-table:: CPU time divided by GPU time for the full workload
   :header: "Workload", "250 nodes", "1,000 nodes"
   :widths: 50, 25, 25

   "PageRank attack", "0.17×", "0.43×"
   "Eigenvector attack", "0.56×", "2.24×"
   "Betweenness attack", "2.90×", "6.74×"
   "PageRank defense", "0.17×", "0.40×"
   "Motter–Lai", "1.00×", "2.63×"
   "SIS", "0.16×", "0.40×"
   "SIR", "0.16×", "0.40×"
   "Independent Cascade", "0.24×", "0.57×"
   "Linear Threshold", "0.42×", "1.17×"
   "Competitive Cascade", "0.16×", "0.40×"

All 20 `application comparisons <timing-results/applications.csv>`_
passed their outcome checks. At 1,000 nodes the betweenness attack was
faster on the GPU, while the SIR simulation finished sooner on the CPU.
For a new workload, time the complete experiment on your own hardware.
