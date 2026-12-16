.. _internet-networks:

Internet infrastructure
=======================

The **degree sequence** records how many neighbors each node has. It
leaves open which nodes are connected to one another. Changing those
connections can change how much of the network depends on a hub.

**Does a fixed degree sequence determine damage?**

Each site represents an autonomous system, a network under one routing
administration. Each link represents a connection between two systems. We
compare the effect of hub failures before and after rewiring the links
while preserving every system’s degree.

Comparison
----------

Use the full Oregon-1 graph from ``graph_loader("oregon_1")``.
Record the five sites with the most neighbors. To change the links
while keeping those counts, exchange endpoints. For instance, A–B
and C–D can become A–C and B–D if neither new link exists. All four
sites still have the same degree.

For each seed from 0 through 9, start from the original and make
500 such swaps. Verify every degree, then remove the same five sites
from both graphs. Divide the remaining connected pair count by
10,670 × 10,669 / 2 = **56,919,115** original pairs. Keeping this
denominator fixed also counts any pairs separated by the swaps.

Results
-------

The original retains **68.83%** of pairs. The ten rewired graphs average **69.23%**, with a range of 68.83% to 69.51%.

.. figure:: _extra/study-results/internet.svg
   :alt: The original retains 68.83% of pairs. The ten rewired graphs average 69.23%, with a range of 68.83% to 69.51%.
   :align: center

   Dots mark the mean. Lines span observed values within each group.

The repeated original value represents a fixed control. Swaps can change connectivity and are not a uniform sample of all possible graphs. These data describe topology. They cannot establish routing policy or traffic volumes.

Does a spectral gain protect routes?
------------------------------------

Testing every missing link on the full graph would be expensive. Use
the first 35 sites visited by depth-first search from the largest hub
in loader order. Keep every original edge between those sites. This
deliberately small connected subgraph is a check on the method.

Choose the single missing link that maximizes algebraic connectivity.
Compare it with one uniformly sampled missing link. Separately, compare
one verified :doc:`EdgeRewire swap <research-edgerewire>` with one
random connected swap. Check the degree of every site after a swap.
Keep the selected addition and swap fixed. For each of ten seeds,
draw a fresh random addition and a fresh connected swap on separate
copies. Remove the hub and the same second site from all four graphs. The script samples
sites and missing links in traversal order so that the same seed
selects the same inputs on a fresh run. The ``second_site`` column
identifies the outage paired with the hub.

There are 595 pairs among the original 35 sites. After two failures
the 33 survivors can connect at most 528 pairs, or 88.74% of the
original total. Compare this service measure with the gain in
algebraic connectivity before either site fails.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Action
     - Selected gain
     - Mean random gain
     - Pairs retained, selected
     - Pairs retained, random
   * - Addition
     - 0.1451
     - 0.0017
     - 87.70%
     - 88.74%
   * - Swap
     - 0.0187
     - −0.0151
     - 87.70%
     - 87.16%

Both selected designs improve algebraic connectivity more than their
random controls on average. The estimated swap gain was 0.8941,
far above the measured 0.0187. Each search ran once. The CSV repeats
its elapsed time for every outage tested on the same plan.

The selected addition loses more routes than the random additions
on average. One outage explains the gap. When site 194 fails with
the hub, the selected addition retains 78.32% of pairs. The random
addition for that trial keeps every surviving site connected. The
other nine trials tie. If the goal is to keep routes open after an
outage, compare that outcome directly when selecting the plan.

Recreating the comparison
-------------------------

Extract the `study bundle <tiger-studies.zip>`_ as described in :doc:`case-studies`. Run the command from the extracted folder.

.. code-block:: console

   python studies.py results --full --study internet

`Observations <study-results/internet.csv>`_ · `Figure <study-results/internet.svg>`_ · `Follow-up data <study-results/design.csv>`_ · `Follow-up figure <study-results/design.svg>`_ · `Settings <study-results/settings.json>`_ · `Sources <study-results/sources.txt>`_

**Related tutorials**  :doc:`tutorial-spectra` · :doc:`tutorial-removals` · :doc:`tutorial-choose` · :doc:`tutorial-swaps` · :doc:`tutorial-estimates` · :doc:`tutorial-workers`
