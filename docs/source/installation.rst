Installation
============

First get a four-station line working on the CPU. You can add optional
layouts or GPU support later without changing the example.

Open a terminal. If you have a source checkout, start in the folder
containing ``setup.py`` and ``examples/``. Otherwise start in an empty
working folder. Create an isolated environment with
``python -m venv .venv``. Activate it with ``.venv\Scripts\Activate.ps1``
in Windows PowerShell or ``source .venv/bin/activate`` on Linux or macOS.
Keep using that terminal for the commands on this page.

Choose **one** installation method. For the development version or a
downloaded source tree, install the checkout in editable mode so that
Python picks up local changes.

.. code-block:: console

   python -m pip install -e .

For the packaged version, run the following once 0.9.0 is available
on PyPI. If pip cannot find that release, use the matching source checkout.

.. code-block:: console

   python -m pip install graph-tiger==0.9.0

Check ``python -m pip show graph-tiger``. The version must be at least
0.9.0 for the planning tutorials. The Python import name uses an
underscore, ``graph_tiger``.

If two checkouts share the same version number, verify which one Python
actually loads. Run this in the terminal or notebook where you plan to
work. An editable install should point into the checkout you chose.
A packaged install normally points into the environment's ``site-packages``.

.. code-block:: python

   import sys
   import graph_tiger

   print("Python", sys.executable)
   print("TIGER", graph_tiger.__file__)

If the paths disagree with your installation, activate the intended
environment or change the notebook kernel. Restart a running kernel
after switching installs.

Use the **Copy code** button on a code block to copy it. If your
browser blocks clipboard access, the button selects the text so you can
copy it with your keyboard. Run shell commands in a terminal and Python
examples in a script or notebook. Each example includes its own imports.

.. _installation-section-1:

.. raw:: html

   <span id="section-1"></span>

Load a graph and measure it
---------------------------

.. raw:: html

   <p>Save the Python block below as <code>check_tiger.py</code> and run <code>python check_tiger.py</code> in the same terminal. The loader key <code>p4</code> builds a four-node path. Every node can reach every other node, so the largest connected component contains all four. This example needs no network access.</p><pre><code>from graph_tiger.graphs import graph_loader
   from graph_tiger.measures import run_measure

   graph = graph_loader("p4")
   size = run_measure(graph, "largest_connected_component")
   print(size)
   assert size == 4</code></pre>

Expect ``4``. If Python cannot import TIGER, check that the terminal or
notebook uses the same interpreter in which you installed it.
To see how a closure affects the number of reachable pairs, try :ref:`plan-01`.

For your own study, choose a :ref:`built-in network <dataset-catalog>`
or :ref:`read a graph from a file <network-file>`. You can skip the
optional packages below unless you need a particular layout or device.

.. _installation-section-2:

.. raw:: html

   <span id="section-2"></span>

Environment and optional dependencies
-------------------------------------

.. raw:: html

   <p>The package supports Python 3.8 and later. CuPy runs array calculations on NVIDIA GPUs and nx-cugraph accelerates selected NetworkX algorithms. CuPy 14 requires Python 3.10 or later. For nx-cugraph 26.12, use Python 3.12–3.14 on Linux or WSL2. These documented results were run on Python 3.14 with dependency versions recorded by each benchmark. Use an isolated environment and start with a small graph. Basic plotting does not need ForceAtlas2 or edge bundling.</p><p>The visualization extra can require a compiler for optional dependencies. For the built-in layout, leave <code>node_style</code> and <code>edge_style</code> unset. On Windows the visualization extra includes an FFmpeg executable for MP4 export.</p>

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

A CPU-only environment can report an unavailable GPU and return a nonzero exit code. You can still run the CPU examples. The diagnostic checks the NVIDIA driver with ``nvidia-smi``, then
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

To verify the intervention tutorials, run ``python examples/01_evaluate.py``
from the checkout root. The scores should be about 0.333 and 0.167.
The assertions in each script check its expected result. For the CPU test suite, install the test dependencies
and run the following commands.

.. code-block:: console

   python -m pip install -e ".[test]"
   python -m pytest tests --ignore=tests/integration/test_visualizations.py

For plotting tests use ``python -m pip install -e ".[test,visualization]"``.
On Linux and macOS, install FFmpeg for MP4 export. Run ``python -m pytest``
for all installed capabilities. See :ref:`experiment checks <experiment-tests>`
for smaller suites.
