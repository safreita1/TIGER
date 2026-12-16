Transportation networks
=======================

A road network can remain connected even when detours make some journeys
impractical. A **detour limit** sets the largest increase in route length
that still counts as acceptable service.

**How many trips become impractical when roads close?**

Start with the largest connected component of Seattle’s arterial road
network. Eleven junctions lie inside the city’s mapped flood-prone areas,
including their buffer. Assume all eleven close together. This
hypothetical outage leaves 1,901 of the original 2,016 junctions in one
component. The detour limit lets us check whether drivers in that
component can still make their usual trips.

.. figure:: _extra/study-results/junctions.svg
   :alt: Seattle arterial roads after closure. Crosses mark the eleven exposed junctions and dots mark the 104 other sites outside the largest component.
   :align: center

   North is up. Dots show the 104 open junctions cut off from the
   largest component. Crosses can overlap where closures are close
   together. Lines join consecutive junctions on operating roads.
   The graph uses road lengths for routing even where the drawing shows a
   straight segment. `Open the map <study-results/junctions.svg>`_ or check
   the `data sources and license <study-results/sources.txt>`_.

Comparison
----------

Suppose drivers will accept a detour of up to 50%. A trip that
used to take 4 km still qualifies at 6 km. Count the trip as lost
if the shortest route exceeds that limit, a junction at either end
closes or no route remains. Apply the same rule to every original
pair, using its own shortest distance before the closures.

Compare the eleven exposed junctions with eleven high-degree
junctions and ten uniform samples of eleven junctions. The chart
shows the fraction **outside** the limit, so lower is better.

Results
-------

The footprint puts **10.82%** of pairs outside the limit. High-degree closure puts 1.21% outside it. Random closures average 1.36%, ranging from 1.10% to 1.98%.

.. figure:: _extra/study-results/roads.svg
   :alt: The footprint puts 10.82% of pairs outside the limit. High-degree closure puts 1.21% outside it. Random closures average 1.36%, ranging from 1.10% to 1.98%.
   :align: center

   Dots mark the mean. Lines span observed values within each group.

The footprint concentrates damage along particular routes. The comparison counts junction pairs equally and uses road lengths. Travel times, traffic volume and actual flooding would require additional observations. The input contains the selected arterial component. It omits local streets.

Separate disconnection from delay
---------------------------------

Counting each trip and its reverse once gives
2,016 × 2,015 / 2 = 2,031,120 original pairs. Under the flood footprint,
89.18% remain connected. Only **41** of the connected pairs exceed the
detour limit. Almost all the loss comes from disconnection. By contrast,
closing the high-degree sites keeps 98.91% of pairs connected.

For a stricter travel limit, change ``stretch`` in the
:ref:`pair service calculation <trip-service-options>` and keep the same
closures. Compare the change in the fraction outside the limit with
the unchanged connected fraction.

Would one bypass shorten trips beyond its endpoints?
----------------------------------------------------

Choose a bypass using only the eleven mapped closures. For each closed
junction, consider pairs of surviving neighbors without a direct link.
Among pairs still connected, take the largest increase over the old
two-link distance. Give the new link that old length. This is a
hypothetical connection with no construction cost or feasibility model.

The route from junction 53109974 to 53123943 grows from 1.229 to
2.420 km. That adds 1.191 km and takes the route to 1.97 times the
two-link length. A bypass helps this particular trip by construction.
Does it help the rest of the origin's trips?

Keep the flood closures, then close one additional junction in each of
twenty draws, excluding both endpoints. For each draw compare the same
2,015 original destinations from 53109974 with and without the bypass.
Count trips within 1.5 times their intact shortest distance.

.. figure:: _extra/study-results/detours.svg
   :alt: A bypass increases the mean share of destinations within the distance limit by 0.10 percentage points.
   :align: center

   Matched closures, twenty draws. The lines show the observed ranges.


The mean rises from **94.05% to 94.15%**. That is two more destinations
within the limit per draw on average. The result is local to this origin
and these additional closures. A large saving on one route need not
improve access across the city.

Recreating the comparison
-------------------------

Extract the `study bundle <tiger-studies.zip>`_ as described in :doc:`case-studies`. Run the command from the extracted folder.

.. code-block:: console

   python studies.py results --full --study roads

`Observations <study-results/roads.csv>`_ · `Figure <study-results/roads.svg>`_ · `Follow-up data <study-results/detours.csv>`_ · `Follow-up figure <study-results/detours.svg>`_ · `Settings <study-results/settings.json>`_ · `Sources <study-results/sources.txt>`_

**Related tutorials**  :doc:`tutorial-weights` · :doc:`tutorial-measure` · :doc:`tutorial-bottlenecks` · :doc:`tutorial-exposure` · :doc:`tutorial-investments`
