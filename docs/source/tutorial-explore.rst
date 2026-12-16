Exploring a network
===================

A **path** connects two nodes through a sequence of links. Closing a node
removes all its links, so even nodes that stay open can lose their only
path to one another.

On the line 0–1–2–3, closing an endpoint leaves the other stations
connected. Closing station 1 separates station 0 from stations 2 and 3.
The example measures how that split affects the number of possible trips.

.. rst-class:: lesson-start

About 5 minutes · Start with :doc:`installation`

Which trip survives a closure?
------------------------------

Before the closure, each station can reach three others. That gives
4 × 3 / 2 = 6 pairs, counting each trip and its reverse only once.
After the closure, each separate group of stations that can still reach
one another forms a **component**. An isolated station counts as one
component even though it offers no trips.

Pass the closure to ``evaluate`` as a scenario. The scores count
reachable pairs and components. With ``trace='graph'``, the last
entry (``[-1]``) in the first case (``[0]``) also gives us the graph to draw.

Run ``python explore.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/explore.py
   :language: python

:download:`Download explore.py <../../examples/explore.py>`

.. figure:: _static/lessons/stations.svg
   :alt: Station 0 loses its link and stations 2 and 3 stay connected.
   :align: center

   Both views use the original station positions.

Checking the result
-------------------

Each degree counts the neighbors of one station. From 0 to 3, the
counts on the original line are 1, 2, 2 and 1. In ``stations.png`` the gap at 1 separates the isolated station 0 from the pair 2–3.

**Try it.** Change ``remove_nodes`` to ``[0]``. Expect three reachable
pairs in one component. Update the assertion and the plot label.
Then use ``nx.path_graph(5)`` and close station 2. Expect two reachable
pairs in two components. Update the assertion and label again.
Widen the x-axis to ``(-.4, 4.4)`` so the fifth station is visible.

**In the guide**  :doc:`installation` · :doc:`first-analysis` · :doc:`network-inputs` · :doc:`drawing-networks`

**Applications**  :doc:`study-roads`

**Next**  :doc:`How do neighborhoods differ at similar density? <tutorial-generate>`
