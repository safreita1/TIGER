Laplacian spectral measures
===========================

A network can have many links within each group yet rely on very
few links between groups. The **graph Laplacian** reveals these weak
connections. It is the diagonal matrix of node degrees minus the
adjacency matrix. Each connected component contributes one zero
eigenvalue. In a connected network, a second eigenvalue close to zero
can reveal a bottleneck between groups.

The Laplacian also describes how electric current divides among
parallel paths. For weighted networks, each link contributes its
:ref:`conductance <edge-weight-roles>` to the degrees of its endpoints
and to the adjacency matrix. Parallel paths reduce the effective
resistance between two nodes. A bottleneck common to all paths
limits that reduction.

.. measure-table::

.. rst-class:: practice

   **Practice**  :doc:`Calculating spectral measures <tutorial-spectra>`
