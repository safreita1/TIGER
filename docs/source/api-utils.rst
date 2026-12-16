Utilities API
=============

Use these helpers to construct graph matrices or to check which
backend TIGER will select for a calculation. The :ref:`support table
<device-tables>` lists the operations available on each device.

GPU readiness and backend selection
-----------------------------------

``system_gpu_status`` detects NVIDIA hardware through ``nvidia-smi`` without
requiring CuPy. ``gpu_status`` then verifies that CuPy can see a device,
allocate memory, and synchronize work. ``networkx_gpu_status`` additionally
checks that nx-cugraph is registered with NetworkX.

With ``backend='auto'``, the default ``min_gpu_nodes=None`` uses TIGER’s
measured threshold for each operation. Supply a nonnegative integer to
make graphs of that size or larger eligible for GPU execution. Runtime
availability and spectral memory checks still apply. The largest
component calculation stays on the CPU in automatic mode even with
an override.

An explicit CPU or GPU request ignores the threshold. A GPU request
raises an error if the required runtime is unavailable. Changing the
threshold leaves the sampling budget and random seed unchanged.
See :doc:`gpu` for measured thresholds and :doc:`parallelism` for workers.

Graph and device helpers
------------------------

To inspect a spectral calculation, start with the sparse adjacency matrix
or Laplacian and then request the corresponding spectrum. For shortest
paths and connectivity, use the distance and component helpers. The
backend selectors explain the choice of device for each operation.

.. py:module:: graph_tiger.utils

.. tiger-api::

   graph_tiger.utils.automatic_gpu_threshold
   graph_tiger.utils.system_gpu_status
   graph_tiger.utils.gpu_status
   graph_tiger.utils.gpu_available
   graph_tiger.utils.networkx_gpu_status
   graph_tiger.utils.select_networkx_backend
   graph_tiger.utils.networkx_backend
   graph_tiger.utils.networkx_backend_kwargs
   graph_tiger.utils.counter_random
   graph_tiger.utils.select_backend
   graph_tiger.utils.get_sparse_graph
   graph_tiger.utils.get_largest_component_size
   graph_tiger.utils.get_shortest_path_statistics
   graph_tiger.utils.get_adjacency_spectrum
   graph_tiger.utils.get_laplacian_spectrum
   graph_tiger.utils.get_laplacian

GPU diagnostic command
----------------------

Use ``tiger-gpu-status`` in a terminal to check the environment. The functions below let Python code read or print the same report.

.. py:module:: graph_tiger.gpu

.. tiger-api::

   graph_tiger.gpu.gpu_report
   graph_tiger.gpu.main
