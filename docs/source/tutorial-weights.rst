Working with weighted networks
==============================

How you combine edge weights depends on what they represent. Travel times
add along a route. The link with the fewest seats limits how many
passengers can take the entire route.

Eight people want to travel from A to C. The direct train takes 12 minutes
and has eight seats. The train from A to B takes four minutes and has six
seats. From B to C the trip takes six minutes and only four seats are
available. We compare the route with the fewest links and the route with
the shortest travel time.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`Nodes and edges <tutorial-explore>`

When does a faster route carry fewer passengers?
------------------------------------------------

Run ``python weighted_routes.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

Map each role to the attribute that stores it. For example, in
``{'capacity': 'seats'}``, ``capacity`` is the role and ``seats`` is
the column to read.

The script writes a temporary GraphML file, a format that stores
both the links and their attributes. It reads the file back to check
that the station labels, minutes and seats survived. The first call
to ``delivery`` maps seats to capacity and chooses the fewest links.
The second also maps minutes to distance and chooses the fastest route. Use the labels in ``trains.png``
to check the two routes. ``delivery`` chooses one route for the group
and leaves any excess demand unserved. It does not send the remaining
passengers along the other route.

.. literalinclude:: ../../examples/weighted_routes.py
   :language: python

:download:`Download weighted_routes.py <../../examples/weighted_routes.py>`

.. figure:: _static/lessons/trains.svg
   :alt: A to B takes four minutes with six seats. B to C takes six with four seats. A to C takes twelve with eight seats.
   :align: center

   The faster route through B has a four-seat limit on the second leg.

Checking the result
-------------------

The route through B takes ten minutes. Its bottleneck is four seats. The direct link takes twelve minutes and can carry all eight. A distance field changes route selection while a capacity field limits service.

**Try it.** Set ``minutes=9`` on the direct link before writing the file.
The direct train is now the fastest and has the fewest stops. Both routing
rules carry eight passengers, so change the last check to ``assert
direct['delivered'] == fast['delivered'] == 8``.

**In the guide**  :doc:`network-inputs` · :doc:`drawing-networks` · `Distances and alternative routes <measures.html#distances-and-alternative-routes>`__ · :doc:`service`

**Applications**  :doc:`study-roads` · :doc:`study-households`

**Next**  :doc:`Which pairs belong in the denominator? <tutorial-measure>`
