Laplacian spectral measures
===========================

Connect the ends of a four-site line to make a ring. All six pairs
could already reach each other. What does the extra link buy us?
It lets the endpoints exchange information directly and gives
current a second route between every pair.

Algebraic connectivity
----------------------

Imagine four sensors comparing their readings. Each sensor subtracts
each neighbor’s reading from its own and adds up the differences.
A sensor reading 3 with neighbors reading 1 and 2 gets
(3 − 1) + (3 − 2) = 3. If everyone agrees, every sum is zero.

The **graph Laplacian** performs this calculation at all sites.
Its diagonal holds the degrees. Subtract the :doc:`adjacency matrix
<adjacency>` to account for the neighbors. With weighted links, use
``conductance`` for the neighbor contributions and their sum in place
of each degree.

If the network splits into two groups, all sensors within each group
can agree while the two groups disagree. The Laplacian sees zero
differences in both groups. Each connected component contributes
one zero eigenvalue.

**Algebraic connectivity** is the second smallest Laplacian
eigenvalue. On a graph with at least two sites, it is zero exactly
when the graph is disconnected. A small positive value can indicate
two weakly linked groups. The corresponding eigenvector, called a
**Fiedler vector**, can help locate that division.

The four-site line scores about **0.586**. What happens if we
join its ends? Every site on the ring has degree two. The Laplacian
therefore doubles each reading and subtracts the sum from its
neighbors. For each of the `four signal patterns
<adjacency.html#counting-walks-with-the-adjacency-matrix>`_, subtract
its adjacency eigenvalue from two. This turns 2, 0, 0 and −2 into
**0, 2, 2 and 4**. The second smallest value is now **2**.

Algebraic connectivity describes the whole network. To see what
the extra link does for a particular pair, follow both routes.

.. _measures-section-3:

.. raw:: html

   <span id="section-3"></span>

Effective graph resistance
--------------------------

Give each link a resistance of one ohm. **Effective resistance**
between two sites is the voltage needed to send one unit of current
between them. Current can split across routes, so a second route
reduces the voltage required.

On the line, resistances along each route add. Three pairs are one
link apart, two are two links apart and one is three links apart.
**Effective graph resistance** sums over all pairs, giving
3 × 1 + 2 × 2 + 3 = **10 ohms**.

On the ring, the two routes between a pair act in parallel. For
resistances :math:`a` and :math:`b`, the combined resistance is
:math:`ab/(a+b)`.

* Each of the four adjacent pairs has routes of one and three ohms.
  The combined resistance is 3/4 ohm.
* Each of the two opposite pairs has two routes of two ohms each.
  The combined resistance is one ohm.

The sum is 4 × 3/4 + 2 × 1 = **5 ohms**. The new link halves it.
For a larger network, TIGER can compute the same sum from the
Laplacian eigenvalues. For :math:`n` sites in a connected graph,
let :math:`\mu_j` denote these values in ascending order and
:math:`R_{ij}` the resistance between sites :math:`i` and :math:`j`.

.. math::

   R = \sum_{i < j} R_{ij} = n \sum_{j=2}^{n} \frac{1}{\mu_j}

Skip the first eigenvalue, which is zero. On the ring we get
:math:`4(1/2+1/2+1/4)=5`, matching the sum over pairs above. Use
``pair_resistance`` for a single pair and ``resistance_decrease``
to compare edits on a fixed set of sites.

Counting alternative trees
--------------------------

How many ways can we connect all four sites with just three links?
A **spanning tree** connects every site without a cycle. The line
has only one spanning tree. The ring has four because removing
any one of its four links leaves a different tree.

Changing every conductance
--------------------------

**Conductance** is the reciprocal of resistance. A one-ohm link
has a conductance of one siemens. If the data give resistances,
take their reciprocals before mapping them to ``conductance``.

Double each conductance on the ring. The Laplacian doubles, so its
second eigenvalue doubles and the reciprocal sum halves. The
weighted tree count multiplies the conductances in each tree and
adds those products. Each of the four trees now contributes
:math:`2^3=8`, giving a weighted count of **32**.

.. code-block:: python

   import math
   import networkx as nx
   from graph_tiger.evaluation import evaluate

   line = nx.path_graph(4)
   ring = nx.cycle_graph(4)
   nx.set_edge_attributes(ring, 2, 'siemens')
   metrics = ['algebraic_connectivity', 'effective_resistance', 'number_spanning_trees']
   for graph, fields in [(line, {}), (ring, {}), (ring, {'conductance': 'siemens'})]:
       scores = evaluate(graph, metrics=metrics, edge_fields=fields)['scores']
       print(*(round(scores[name], 3) for name in metrics))
   assert math.isclose(scores['algebraic_connectivity'], 4)
   assert math.isclose(scores['effective_resistance'], 2.5)
   assert math.isclose(scores['number_spanning_trees'], 32)

The last row gives **4**, **2.5 ohms** and **32**. The physical
ring still has four trees. Only their weights changed. For very
large counts, use ``log_spanning_trees`` in ``evaluate``.

Break two opposite links in the ring. Two separate pairs remain, so
there is no spanning tree and algebraic connectivity is zero. Resistance
between sites on opposite sides is infinite. By contrast, the total
resistance of a single site is zero because there are no distinct pairs
to sum. That zero says nothing about route redundancy.

Alternative connections help only if they can :doc:`carry the demand <service>`.

.. rst-class:: practice

   **Practice**  :doc:`Calculating spectral measures <tutorial-spectra>`
