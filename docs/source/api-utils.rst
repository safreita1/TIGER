Utilities API
=============

Use these helpers to inspect the graph matrices used by a measure or to find out where a calculation will run. For a first CPU and GPU comparison see :ref:`device-tables`.

GPU readiness and backend selection
-----------------------------------

``system_gpu_status`` detects NVIDIA hardware through ``nvidia-smi`` without
requiring CuPy. ``gpu_status`` then verifies that CuPy can see a device,
allocate memory, and synchronize work. ``networkx_gpu_status`` additionally
checks that nx-cugraph is registered with NetworkX.

Automatic selection uses measured per-operation thresholds. ``min_gpu_nodes``
is an optional, nonnegative node-count override used only by
``backend='auto'``: ``None`` selects TIGER's measured operation-specific
default, while an integer makes graphs with at least that many current nodes
GPU-eligible. Runtime availability and spectral memory checks still apply.
The override does not affect sampling, numerical accuracy, or random seeds.
Explicit ``backend='cpu'`` and ``backend='gpu'`` requests ignore the crossover;
GPU requests remain strict and raise when the required runtime is unavailable.
See :doc:`parallelism` for CPU worker settings and :doc:`gpu` for examples, workload thresholds, and propagation through
attacks, defenses, cascades, epidemics, and influence simulations.

Graph and device helpers
------------------------

To inspect a spectral calculation, start with the sparse adjacency matrix
or Laplacian and then request the corresponding spectrum. For shortest
paths and connectivity, use the distance and component helpers. The
backend selectors explain the choice of device for each operation.

.. automodule:: graph_tiger.utils
   :members:
   :undoc-members:

GPU diagnostic command
----------------------

Use ``tiger-gpu-status`` in a terminal to check the environment. The functions below let Python code read or print the same report.

.. automodule:: graph_tiger.gpu
   :members:
