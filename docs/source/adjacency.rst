Adjacency spectral measures
===========================

A message starts at one site on a four-site ring. Each site forwards
every copy it receives to both neighbors, including the sender. After
one round there are two copies, after two rounds four, then eight.
What happens to that growth if one link breaks?

Each copy follows a **walk**, a sequence of linked sites that can
repeat a site or link. For example, 0–1–0 and 0–1–2 are two different
walks of length two. The first is a **closed walk** because it returns
to its starting point.

Counting walks with the adjacency matrix
----------------------------------------

The **adjacency matrix** has one row and one column per site.
An entry is 1 if those sites share a link and 0 otherwise. Multiplying
this matrix by a column of message counts adds up the copies arriving
at each site. A second multiplication counts arrivals after two rounds.

Start with one copy at **every** site on the ring. After one round the
counts are 2, 2, 2 and 2. When multiplication scales a nonzero column
by a single factor, the column is an **eigenvector** and the factor
is its **eigenvalue**. Here the factor is 2. The full list of
eigenvalues is the **spectrum**.

To find the other factors, let entries represent signed signals.
Each site still adds the signals from its two neighbors. With
(1, −1, 1, −1), the first site gets −2 and the next gets 2.
The pattern flips and doubles, giving a factor of **−2**.
With (1, 0, −1, 0) or (0, 1, 0, −1), the two inputs cancel at
every site. These two patterns each give a factor of **0**.
Together the four patterns give the spectrum **2, 0, 0, −2**.

What changes when a link breaks?
---------------------------------

* The **spectral radius** is the largest absolute eigenvalue. It gives
  the long-run growth factor for the total number of walks. On the
  ring it is **2**. Breaking a link gives the two endpoints just one
  neighbor each, so the number of copies grows more slowly.
* The **spectral gap** is the largest eigenvalue minus the second
  largest, here **2 − 0 = 2**. It measures how far the leading value
  stands above its nearest rival. Two separate identical lines would
  tie for the largest value, giving a gap of zero. A positive gap
  alone cannot establish connectivity.
* **Natural connectivity** counts closed walks, giving shorter walks
  more weight. It includes immediate returns like 0–1–0, so even a
  line scores above zero. To calculate it, exponentiate each
  eigenvalue, average the results and take the natural logarithm.
  On the ring this gives

  .. math::

     \log \left(\frac{e^2 + 1 + 1 + e^{-2}}{4}\right) \approx 0.868.

Compare the ring with the line left after removing link 0–3. Use
``raw=True`` to keep the precision until the final rounding step.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   names = ['spectral_radius', 'spectral_gap', 'natural_connectivity']
   for graph in [nx.cycle_graph(4), nx.path_graph(4)]:
       scores = [run_measure(graph, name, raw=True) for name in names]
       print(*(round(score, 3) for score in scores))

The growth factor falls from **2 to 1.618**, the gap from **2 to 1**
and natural connectivity from **0.868 to 0.647**. All six pairs can
still communicate. What changed is the number of ways a message can
travel and return.

Doubling the interaction strength
---------------------------------

Suppose each pair of neighbors now exchanges two messages for
every copy received. Map the number of contacts to ``strength``.
It replaces the 1 in the adjacency matrix. Each site now receives
two copies from each of two neighbors, so we expect a factor of four.

.. code-block:: python

   import math
   import networkx as nx
   from graph_tiger.measures import run_measure

   ring = nx.cycle_graph(4)
   nx.set_edge_attributes(ring, 2, 'contacts')
   plain = run_measure(ring, 'spectral_radius', raw=True)
   weighted = run_measure(ring, 'spectral_radius', raw=True, edge_fields={'strength': 'contacts'})
   print(plain, weighted)
   assert math.isclose(plain, 2) and math.isclose(weighted, 4)

The radius doubles from 2 to 4. A walk of two steps now contributes
2 × 2 = 4 copies. For a longer walk, multiply the strengths of all
the links it follows.

.. _measures-section-2:

.. raw:: html

   <span id="section-2"></span>

Spectral scaling
----------------

Do sites that rank highly by :doc:`eigenvector centrality <centrality>`
also participate in many odd-length closed walks? **Spectral scaling**
measures the discrepancy between those two patterns. A value near zero
means the predicted and observed scores agree closely.

The ring above has only even-length closed walks. Adding a diagonal
creates a triangle. Its three links let a signal return to its starting
point in an odd number of steps. When links have strengths, only those
with positive strength contribute to these walks.

The **generalized robustness index** estimates the same discrepancy
using a chosen number of eigenvalues and their eigenvectors. Each
such pair is a **mode**. Compare the full score with an estimate using
the two modes with the largest eigenvalue magnitudes (``k=2``).

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   ring = nx.cycle_graph(4)
   assert run_measure(ring, 'spectral_scaling') is None
   ring.add_edge(0, 2)
   full = run_measure(ring, 'spectral_scaling', raw=True)
   estimate = run_measure(ring, 'generalized_robustness_index', k=2, raw=True)
   print(round(full, 3), round(estimate, 3))

The intact ring gives ``None`` because there are no odd closed walks
to compare. Adding the diagonal gives **0.172** with all four modes
and **0.138** with two. The smaller estimate comes from omitting two
modes on the very same graph. Use the same rank when comparing graphs.

How the discrepancy is calculated
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For each eigenvalue :math:`\lambda_j` of the adjacency matrix, let
:math:`u_j(i)` be the value at node :math:`i` in the corresponding unit-length
eigenvector. Use an orthonormal set so that the vectors are mutually
perpendicular and their scales are fixed.
The leading pair has index 1. **Odd subgraph centrality** weights shorter
odd walks more heavily. The hyperbolic sine :math:`\sinh(x)=(e^x-e^{-x})/2`
selects the odd powers in the walk count. The constant :math:`C` sets
the predicted scale.

.. math::

   \mathrm{SC}_{\mathrm{odd}}(i) =
   \sum_{j=1}^n u_j(i)^2 \sinh(\lambda_j)

.. math::

   C = \bigl[\sinh(\lambda_1)\bigr]^{-1/2}

The residual :math:`e_i` compares the observed and predicted values on a
logarithmic scale. Spectral scaling :math:`\xi` summarizes those differences
as a root mean square.

.. math::

   e_i = \log_{10}\left(\frac{|u_1(i)|}{C\sqrt{\mathrm{SC}_{\mathrm{odd}}(i)}}\right),
   \qquad \xi = \sqrt{\frac{1}{n}\sum_{i=1}^n e_i^2}

Both measures require a connected graph with an odd cycle after
ignoring zero-strength links. TIGER returns ``None`` outside this domain
or if the retained modes leave a logarithm undefined.

The adjacency matrix describes how a signal spreads. The :doc:`Laplacian <laplacian>` helps identify groups with few connections between them.

.. rst-class:: practice

   **Practice**  :doc:`Calculating spectral measures <tutorial-spectra>`
