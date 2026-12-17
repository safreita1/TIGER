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

If all tests pass, TIGER is ready to use. Continue to :doc:`fundamentals`.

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

On Windows, FFmpeg is included automatically. On Linux and macOS,
install FFmpeg separately if you want to export MP4 videos.

.. _install-gpu:

GPU installation
----------------

TIGER uses the CPU by default. To find the right package for your
NVIDIA GPU, run

.. code-block:: console

   tiger-gpu-status

If TIGER prints an installation command, run it in the same terminal.
Run ``tiger-gpu-status`` again to confirm that **GPU acceleration is ready**.

See :doc:`GPU acceleration <gpu>` for supported operations, manual setup
and troubleshooting.

.. _install-from-source:

Installing from source
----------------------

Download or clone the `TIGER repository <https://github.com/safreita1/TIGER>`_.
From the folder containing ``setup.py``, run the following command.

.. code-block:: console

   pip install -e .

Run the :ref:`installation check <load-a-graph-and-measure-it>` in the same terminal.
