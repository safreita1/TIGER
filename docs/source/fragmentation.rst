Cuts and fragmentation
======================

Two closures can split a line into the same number of pieces and
leave very different levels of service. Suppose a crew can serve only
the largest connected group. Which closure costs more?

A **vertex cut** is a set of sites whose removal separates the
network. On the line **0–1–2–3–4**, any interior station by itself
is a cut. To compare the damage, count the stations removed, the
pieces left and the size of the largest piece.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Stations closed
     - Remaining groups
     - Number of groups
     - Largest group
   * - 1
     - 0 and 2–3–4
     - 2
     - 3
   * - 2
     - 0–1 and 3–4
     - 2
     - 2
   * - 1 and 3
     - 0, 2 and 4
     - 3
     - 1

If station 1 closes, the crew can still serve three stations.
If station 2 closes, it can serve only two. Closing both 1 and 3
leaves the crew with a single station.

Which cut causes the most damage?
----------------------------------

A **cut index** reduces the damage and the cost of causing it to
one number. Different indices can select different cuts of the same
network. For the crew, start with the size of the largest group.

* **Vertex integrity** minimizes the number removed plus the largest
  remaining size. Closing 2 gives 1 + 2 = **3**. Closing 1 gives 4.
  A low minimum means a small loss can leave only small groups.
* **Vertex tenacity** divides that sum by the number of pieces, then
  takes the minimum. Closing 2 gives 3/2. Closing 1 and 3 gives
  (2 + 1)/3 = **1**. Tenacity favors the second cut because it
  leaves more pieces.

If each separate group needs a crew regardless of its size, count
pieces instead.

* **Toughness** minimizes removals per remaining group. Either single
  closure gives **1/2**. The double closure gives 2/3.
* **Scattering number** maximizes the number of groups minus the
  number removed. All three cuts give **1**. A larger value means
  more pieces for the same removal count.

These examples close stations. For a link failure, **edge expansion**
minimizes the number of links crossing a division of the network
divided by the number of sites on the smaller side. Separating 0–1
from 2–3–4 cuts one link for two sites, giving **1/2**. With
``strength``, sum the crossing strengths in the numerator.

The table shows only three possibilities. Use ``cut_indices`` to
search the whole graph and check the best value for each index.

.. code-block:: python

   import networkx as nx
   from graph_tiger.indices import cut_indices

   scores = cut_indices(nx.path_graph(5))
   print(scores)
   assert scores['vertex_integrity'] == 3
   assert scores['vertex_tenacity'] == scores['scattering_number'] == 1
   assert scores['toughness'] == scores['edge_expansion'] == 0.5

Toughness, scattering and tenacity consider only removals that leave
at least two components. Integrity considers all removal sets. The
exact search defaults to a 16-node limit. See `cut conventions
<api-plans.html#measuring-the-damage-from-a-cut>`_ for graphs with no separating cut.

Can we spot a bottleneck without trying every cut? First see how the
:doc:`adjacency matrix <adjacency>` counts walks through a network.
Then use the :doc:`Laplacian <laplacian>` to study separation.

.. rst-class:: practice

   **Practice**  :doc:`Measuring network performance <tutorial-measure>` · :doc:`Identifying critical components <tutorial-importance>`
