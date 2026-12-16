Drawing a network
=================

Return to the :doc:`four-station line <first-analysis>`. When station 1
closes, what happens to station 0? Keeping the stations in the same
positions in both drawings makes it easy to spot the missing links.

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

The drawing shows the order of the stops. Can you tell which part
of the trip takes the longest?

Suppose the train takes 2 minutes from 0 to 1, 8 minutes from 1 to 2
and 3 minutes from 2 to 3. Keep the stations evenly spaced and label
each link with its travel time. In NetworkX, ``pos`` gives each station
an (x, y) position. Using the station number for x and zero for y
places all four stops on one horizontal line.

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

   In ``travel-times.png``, the middle link takes eight minutes, longer
   than the other two combined.

The labels are for display. To calculate travel times, store the
minutes as numbers on the edges and :ref:`use them as distances
<graph-weights>`.

Suppose a bus replaces the train between stations 1 and 2. The trip
now takes 30 minutes instead of eight. Every station is still reachable.
:doc:`How much service have passengers lost? <robustness>`

.. rst-class:: practice

   **Practice**  :doc:`Exploring a network <tutorial-explore>` · :doc:`Working with weighted networks <tutorial-weights>`
