Installation
============

Installing TIGER
----------------

TIGER requires Python 3.8 or later. Run this command in a terminal.

.. code-block:: console

   pip install graph-tiger

.. _installation-section-1:

.. raw:: html

   <span id="section-1"></span>

.. _load-a-graph-and-measure-it:

Checking the installation
-------------------------

In the same terminal, run the tests included with TIGER 0.9.0 or later.

.. code-block:: console

   python -m graph_tiger.tests

These quick tests run offline on small graphs. Look for ``passed`` in the
summary. The tests listed as ``deselected`` run with the
:ref:`full package suite <installed-package-checks>`.

If the check passes, you can start :doc:`your first analysis <first-analysis>`.
If pip installs an older release, :ref:`install from source <install-from-source>`.

.. _installation-section-2:

.. raw:: html

   <span id="section-2"></span>

.. _environment-and-optional-dependencies:

Optional packages
-----------------

Basic plotting works with the standard installation. For ForceAtlas2
layouts and edge bundling, install the visualization extra.

.. code-block:: console

   pip install "graph-tiger[visualization]"

Some layouts require a compiler. On Windows, this extra also includes
FFmpeg for MP4 export.

.. _install-gpu:

GPU installation
----------------

For :ref:`GPU acceleration <device-tables>`, check your NVIDIA driver
and available GPU libraries first.

.. code-block:: console

   tiger-gpu-status

On a CPU-only machine this command may return a nonzero exit code.
You can still run TIGER on the CPU.

Install the extra that matches your CUDA version. CuPy 14 requires
Python 3.10 or later. For nx-cugraph 26.12, use Python 3.12–3.14 on
Linux or WSL2.

For CUDA 12

.. code-block:: console

   pip install "graph-tiger[gpu-cu12]" --extra-index-url https://pypi.nvidia.com

For CUDA 13

.. code-block:: console

   pip install "graph-tiger[gpu-cu13]" --extra-index-url https://pypi.nvidia.com

Run ``tiger-gpu-status`` again to check that CuPy can use the GPU and
that NetworkX recognizes nx-cugraph. Native Windows supports CuPy.
For nx-cugraph on Windows, use WSL2. See :doc:`gpu` for supported
operations and backend selection.

.. _install-from-source:

Installing from source
----------------------

Download or clone the `TIGER repository <https://github.com/safreita1/TIGER>`_.
From the folder containing ``setup.py``, run the following command.

.. code-block:: console

   pip install -e .

Run the :ref:`installation check <load-a-graph-and-measure-it>` in the same terminal.
