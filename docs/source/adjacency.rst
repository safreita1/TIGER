Adjacency spectral measures
===========================

The **adjacency matrix** records the direct connections between nodes.
Following a sequence of links gives a **walk**, which may revisit nodes
and links. Squaring the adjacency matrix counts two-step walks between
each pair of nodes. Higher powers count longer walks. With weighted
edges, each walk contributes the product of the :ref:`link strengths
<edge-weight-roles>` along it.

The eigenvalues of the adjacency matrix form its **spectrum**. They
describe how quickly the number of walks grows with length and how
often walks return to their starting points. The same abundance of
routes that helps information spread can also accelerate an epidemic.

.. measure-table::

.. rst-class:: practice

   **Practice**  :doc:`Calculating spectral measures <tutorial-spectra>`
