Comparing failures and attacks
==============================

Removing high-degree nodes tests how strongly a network depends on its
hubs. To see how the pattern of connections affects the damage, apply the
same removal rule to networks of similar size and density.

Use 100 sites and about 200 links in each network. One grows by
preferential attachment (BA), which favors sites that already have many
neighbors. The other places a fixed number of links uniformly at random
(GNM).

.. rst-class:: lesson-start

About 15 minutes · Builds on :doc:`Comparing graph families <tutorial-generate>`

Which network survives the first few closures?
----------------------------------------------

The rule ``rnd_node`` removes sites in random order. The rule
``rd_node`` finds the highest degree again after each removal.
Run each rule six times on the same graph, removing 20 sites per run.
The seed changes the random order. For recalculated degree, graph
order resolves ties, so all six targeted runs agree. Each curve shows
the mean size of the largest connected group.
There are 21 points because the first records the intact network.

Run ``python removals.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/removals.py
   :language: python

:download:`Download removals.py <../../examples/removals.py>`

.. figure:: _static/lessons/removals.svg
   :alt: Four curves compare random and targeted removals in growth and uniform networks.
   :align: center

   Dashed curves show random removals. Solid curves use recalculated degree.
   The shaded regions span the minimum and maximum of six runs per curve.

Checking the result
-------------------

The BA graph starts with all 100 sites connected. The largest group
in the GNM graph starts at 98. After 20 targeted removals, those groups
have shrunk to 13 and 70 sites respectively. Random removal leaves
78 and 76.5 sites on average. Targeting hubs does more damage on this
particular BA graph. To compare the models in general, repeat with
different graph seeds.

**Try it.** Add ``('id_node', ':')`` to the list of rule and line-style
pairs to rank once at the start. Compare each dotted curve with the
solid curve for the same graph. In the recorded run the component
sizes first differed after nine removals for BA and six for GNM.
Different targets can leave groups of the same size.

**In the guide**  :doc:`disruptions` · :doc:`failures` · :doc:`attacks` · :doc:`results-plots`

**Applications**  :doc:`study-water` · :doc:`study-internet`

**Next**  :doc:`Does a road cross the affected area? <tutorial-exposure>`
