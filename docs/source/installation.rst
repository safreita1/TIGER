Installation
============

Start with a small network on the CPU. The base package includes everything
you need to run the examples below, including Joblib for parallel runs.
Use a fresh Python environment and choose **one** installation method.

For a source checkout of TIGER 0.9.0, including a pre-release preview, run
this command from the directory containing ``setup.py``.

.. code-block:: console

   python -m pip install -e .

For the published package, use the version below once it is available
on PyPI. The new intervention tutorials require at least this version.

.. code-block:: console

   python -m pip install graph-tiger==0.9.0

.. _installation-section-1:

.. raw:: html

   <span id="section-1"></span>

Load a graph and measure it
---------------------------

.. raw:: html

   <p>Check the installation with a four-node path. Every node can reach every other node, so the largest connected component contains all four. This example needs no network access.</p><pre><code>from graph_tiger.graphs import graph_loader
   from graph_tiger.measures import run_measure

   graph = graph_loader("p4")
   size = run_measure(graph, "largest_connected_component")
   print(size)
   assert size == 4</code></pre>

For your own study, choose a :ref:`built-in network <dataset-catalog>`
or :ref:`read a graph from a file <network-file>`. You can skip the
optional packages below unless you need a particular layout or device.

.. _installation-section-2:

.. raw:: html

   <span id="section-2"></span>

Environment and optional dependencies
-------------------------------------

.. raw:: html

   <p>The package supports Python 3.8 and later. CuPy 14 requires Python 3.10 or later. For nx-cugraph 26.12, use Python 3.12–3.14 on Linux or WSL2. These documented results were run on Python 3.14 with dependency versions recorded by each benchmark. Use an isolated environment and start with a small graph. Basic plotting does not need ForceAtlas2 or edge bundling.</p><p>The visualization extra can require a compiler for optional dependencies. If it fails, use NetworkX spring or spectral layouts. On Windows the visualization extra includes an FFmpeg executable for MP4 export.</p>

For the optional layouts and edge bundling, use the visualization extra.
From a checkout, use ``python -m pip install -e ".[visualization]"``.
For the published package, use the following command.

.. code-block:: console

   python -m pip install "graph-tiger[visualization]==0.9.0"

.. _install-gpu:

GPU installation
----------------

If :ref:`your operation supports a GPU <device-tables>`, check whether
your environment can use it before installing CUDA packages. The base
installation leaves CUDA libraries out.

.. code-block:: console

   tiger-gpu-status

The diagnostic checks the NVIDIA driver with ``nvidia-smi``, then
reports which GPU libraries are ready. With a compatible driver,
install **one** extra matching your CUDA version. From a checkout,
replace the quoted package name with ``".[gpu-cu12]"`` or ``".[gpu-cu13]"``.
Use the NVIDIA package index for nx-cugraph.

For CUDA 12, run

.. code-block:: console

   python -m pip install "graph-tiger[gpu-cu12]==0.9.0" --extra-index-url https://pypi.nvidia.com

For CUDA 13, run

.. code-block:: console

   python -m pip install "graph-tiger[gpu-cu13]==0.9.0" --extra-index-url https://pypi.nvidia.com

Run ``tiger-gpu-status`` again after installation. TIGER checks a real CuPy
allocation and synchronization before selecting a GPU. It separately checks
that nx-cugraph is registered with NetworkX. ``backend="auto"`` falls back to
the CPU; ``backend="gpu"`` raises a clear error when its required runtime is
unavailable. RAPIDS centrality acceleration requires Linux or Windows through
WSL2. Native Windows can use TIGER's CuPy measure implementations, but not
nx-cugraph. See :doc:`gpu` for supported operations, selection policy, and
measured performance.

.. _installation-section-3:

.. raw:: html

   <span id="section-3"></span>

Loaders and troubleshooting
---------------------------

.. raw:: html

   <p>If the four-node example works but a dataset fails to load, check the <a href="network-inputs.html#dataset-files-and-cache-location">dataset cache</a>. If the graph loads but the score is undefined, check whether the <a href="measures.html">measure requires connectivity</a>.</p>

.. _checkout-tests:

Testing a source checkout
-------------------------

To verify the intervention tutorials, run ``python examples/02_choose.py``
from the checkout root. For the CPU test suite, install the test dependencies
and run the following commands.

.. code-block:: console

   python -m pip install -e ".[test]"
   python -m pytest tests --ignore=tests/integration/test_visualizations.py

For plotting tests use ``python -m pip install -e ".[test,visualization]"``.
On Linux and macOS, install FFmpeg for MP4 export. Run ``python -m pytest``
for all installed capabilities. See :ref:`experiment checks <experiment-tests>`
for smaller suites.
