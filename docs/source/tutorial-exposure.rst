Generating correlated failures
==============================

A geographic hazard can affect a link anywhere along its length. Testing a
single point on the link can miss a crossing through the affected area.

Three junctions numbered 0, 1 and 2 lie at kilometers 0, 10 and 20 along a
straight road. A storm affects everything within one kilometer of the 2 km
mark. A test based on the midpoint of each road segment misses the section
inside the storm.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`Matched closures <tutorial-removals>`

Does a road cross the affected area?
------------------------------------

The first comparison tests whether the storm covers a link’s midpoint or
any part of its route. The second holds the number of failed sites fixed
and varies their spacing. On the seven-site line 0–1–2–3–4–5–6, compare
adjacent losses at 2 and 3 with separated losses at 1 and 5. Each call
supplies one group. With ``count=1`` the sampler selects that group and
both members fail together.

Run ``python footprint.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/footprint.py
   :language: python

:download:`Download footprint.py <../../examples/footprint.py>`

Checking the result
-------------------

.. figure:: _static/lessons/footprint.png
   :alt: The exposure disk crosses the first segment between sites 0 and 1 but misses both crosses marking midpoints.
   :align: center

   The orange circle has a radius of one kilometer. Crosses mark the two road midpoints.

The storm covers kilometers 1 to 3 of the first road segment. Its midpoint
at kilometer 5 lies outside that interval. The midpoint test leaves all
three pairs connected. The route test closes 0–1, leaving only the pair
1–2. In the second experiment the adjacent losses leave groups of two and
three, giving 1 + 3 pairs. The separated losses leave only one group of
three and two isolated sites, giving three pairs.

**Try it.** Move the center from ``(2, 0)`` to ``(5, 0)``, keeping
the radius at one. Both rules now close the first link, so change the
first check to ``assert value == 1``. Try ``(22, 0)`` and check for
three pairs under both rules. For the last plot, widen ``xlim`` to
``(-1, 25)`` so the new storm center stays visible. Leave the common-cause cases unchanged.

**In the guide**  :doc:`failures` · :doc:`hazards` · :doc:`degradation`

**Applications**  :doc:`study-roads` · :doc:`study-power`

**Next**  :doc:`Can someone be infected twice? <tutorial-epidemic>`
