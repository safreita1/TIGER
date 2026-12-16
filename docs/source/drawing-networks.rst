Drawing a network
=================

A network drawing shows which links connect each node to the rest of the
graph. Keeping each node in the same position across drawings makes it
easier to see which links a failure removes.

The two views of the :doc:`four-station line <first-analysis>` use the
same positions before and after station 1 closes.

.. figure:: _static/lessons/stations.svg
   :alt: Four stations in order. After station 1 closes, station 0 is isolated and 2 and 3 remain linked.
   :align: center

   Station 0 is still open but has no links. Stations 2 and 3 remain connected.

.. _visualization-visualization-layouts:

.. raw:: html

   <span id="visualization-layouts"></span>

.. _layouts-and-node-states:

Labeling edges
--------------

Edge labels let you show travel times without changing the layout.
Here the stations are evenly spaced, but travel times between
successive stops vary from two to eight minutes.

In NetworkX, ``pos`` maps each station to its (x, y) coordinates.
The ``labels`` dictionary maps each pair of adjacent stations to the
text displayed on the link between them.

.. code-block:: python

   import matplotlib.pyplot as plt
   import networkx as nx

   rail = nx.path_graph(4)
   pos = {station: (station, 0) for station in rail}
   labels = {(0, 1): '2 min', (1, 2): '8 min', (2, 3): '3 min'}

   fig, ax = plt.subplots(figsize=(7, 1))
   nx.draw_networkx(rail, pos, ax=ax, node_color='#cce9e3')
   nx.draw_networkx_edge_labels(rail, pos, edge_labels=labels, ax=ax)
   ax.set_axis_off()
   fig.savefig('travel-times.png', dpi=160, bbox_inches='tight')

.. figure:: _static/lessons/travel-times.png
   :alt: Three equally long links labeled 2 minutes, 8 minutes and 3 minutes.
   :width: 560px
   :align: center

   The trip from station 1 to station 2 accounts for eight of the
   thirteen minutes on the line.

The labels are for display. To calculate travel times, store the
minutes as numbers on the edges and :ref:`use them as distances
<graph-weights>`.

Closing the link between stations 1 and 2 splits the line into
two groups, **0–1** and **2–3**.
Adding a link between 0 and 3 :doc:`closes the ring <tutorial-spectra>`
and gives stations 1 and 2 a second route.

.. rst-class:: practice

   **Practice**  :doc:`Exploring a network <tutorial-explore>` · :doc:`Working with weighted networks <tutorial-weights>`
