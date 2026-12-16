NetShield
=========

Two well-connected sites can owe much of their importance to the
same link. How much should the second one count after the first has
already been chosen?

NetShield estimates how far the leading adjacency eigenvalue will fall
when a set of sites is removed. For an undirected unweighted graph, let
:math:`\lambda` be that eigenvalue and :math:`u` its unit eigenvector.
For the selected sites :math:`S`, let :math:`E(S)` be the edges with
both endpoints in :math:`S`. Count each of these edges once. The
shield score is

.. math::

   2\lambda \sum_{i\in S} u_i^2 - 2\sum_{\{i,j\}\in E(S)} u_i u_j

The first sum rewards individually prominent sites. The second removes
the double credit for a shared link. On a graph of two linked sites,
the two squared entries are each one half and the leading eigenvalue is
one. The first site earns one unit. Adding its neighbor earns no more.

What the greedy score selects
-----------------------------

For each step of `NetShield <https://www.cs.cmu.edu/~htong/pdfs/icdm10_tong.pdf>`_,
compare the chosen site's score with all one-site extensions of the
current set. Then remove the complete set and recompute the actual
spectral radius.

On 995 connected graph-atlas entries with two to seven nodes, all
8,943 greedy choices maximized the shield score at their step, including
ties. A greedy choice can still miss the best pair. On atlas graph 122
the greedy pair leaves a spectral radius of 1.4142. Checking every pair
gives a minimum of 1.

From a source checkout, run ``python -m tests.reproduction.netshield.run``
to check each greedy step for node removal, protection and link removal
on a :doc:`line graph <attacks>`. The command also compares shield scores
with actual drops in spectral radius on the karate club graph. The
paper used conference networks for this comparison.

The tests below include the exhaustive pair comparison on graph 122.

.. code-block:: console

   python -m pytest tests/reproduction/netshield
