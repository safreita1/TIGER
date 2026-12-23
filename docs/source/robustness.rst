.. _ii-measuring-vulnerability-and-robustness:

.. _vulnerability-and-robustness:

Robustness measures
===================

**Robustness** is the ability of a network to maintain its function
when nodes or links fail. **Vulnerability** describes the loss of
function a disruption can cause. The same network can be robust to
random failures and vulnerable to the loss of a few critical nodes.

TIGER groups robustness measures into four families.

* :doc:`Structural measures <measures>` describe connectivity, distances and
  the importance of individual nodes and links.
* :doc:`Adjacency spectral measures <adjacency>` describe how the pattern
  of connections amplifies or limits activity as it spreads.
* :doc:`Laplacian spectral measures <laplacian>` reveal weak connections
  between groups and the redundancy of routes across the network.
* :doc:`Service measures <service>` track how much demand the network
  meets during a disruption and how long recovery takes.

Each table links to the API and lists the :ref:`edge weight
<edge-weight-roles>` each measure uses. A dash in that column means the measure
uses no edge weights. The :ref:`normalization rules <measure-normalization>`
explain how to compare networks of different sizes.

**Edge monotonicity** describes what happens when you add an edge while
keeping the nodes and existing edge weights fixed. A nondecreasing score
can rise or stay the same. A nonincreasing score can fall or stay the same.
Removing an edge reverses these directions. A dash means TIGER makes no
guarantee. See :ref:`edge-monotonicity` for the scope of these rules.

:doc:`Approximation <approximation>` reduces the cost of computing scores
on large networks. :doc:`Optimization <optimize-measures>` uses those scores
to select the most effective changes within a budget.

.. toctree::
   :maxdepth: 1
   :hidden:

   measures
   adjacency
   laplacian
   service
   approximation
   optimize-measures
