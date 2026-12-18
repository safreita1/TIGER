Simulating cascading failures
=============================

A **cascade** begins when a failure shifts enough load onto other sites to
make them fail in turn. Whether it spreads depends on the extra load each
site receives and the spare capacity it has.

In a star, the central site (the hub) is the only neighbor of each outer
site (a leaf). When the hub fails, the three leaves share its load. Each
leaf starts with one unit of load. We compare capacities of 1.5 and 2
units per leaf.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`Performance after a closure <tutorial-measure>`

How much reserve prevents a second failure?
-------------------------------------------

On the star, each site starts with one unit of load per link.
The reserve fraction ``r`` determines the extra load it can carry.
For a leaf, ``r=.5`` gives capacity 1 + 0.5 = 1.5. The parameter
``beta`` controls how the failed hub’s load is divided. At
``beta=0`` each leaf receives 3 / 3 = 1 unit.

The second part of the script replaces the star with a four-site ring.
The same closure now has two possible effects. Local sharing sends
load to adjacent sites, while rerouting sends trips around the ring.

Run ``python redistribution.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/redistribution.py
   :language: python

:download:`Download redistribution.py <../../examples/redistribution.py>`

Checking the result
-------------------

The first curve counts sites in the **largest connected component**.
It starts at one because the hub has already failed and each leaf
stands alone.

* With 50% reserve, two units exceed each leaf's capacity of 1.5.
  All three fail in round one. The curve is ``[1, 0, 0, 0]``. With
  nobody left to accept the load, all six units are lost in round two.
* With 100% reserve, each leaf can carry both units. All three keep
  working, yet the curve is ``[1, 1, 1, 1]`` because they remain isolated.
  No load is lost.

On the ring, local sharing gives each adjacent site one extra unit,
which fits its spare capacity. In :doc:`Motter–Lai rerouting <cascades>`,
the opposite site used to carry half the traffic between its neighbors.
With 50% reserve its capacity is 0.5 × 1.5 = 0.75. It now carries one unit and
fails on the next update. The two surviving sites are isolated.
The first two entries count operating sites before and immediately
after the initial failure. Both are at time zero. Compare these counts
with the star’s largest connected component. An isolated site can still
operate even if it cannot reach any of its neighbors.

The two rules start with the same failure. Their operating site counts
first diverge when the rerouted load exceeds the opposite site’s capacity.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Rule
     - Intact
     - Trigger
     - Round 1
     - Round 3
   * - Local sharing
     - 4
     - 3
     - 3
     - 3
   * - Motter–Lai
     - 4
     - 3
     - 2
     - 2

**Try it.** Extend the ring simulations to six rounds. Allow three extra entries in the assertions. The counts should end at three and two again. Compare this with a larger ring where traffic can take a longer detour.

**In the guide**  :doc:`simulations` · :doc:`cascades` · :doc:`process-plots` · :doc:`snapshots`

**Applications**  :doc:`study-power` · :doc:`study-supply`

**Next**  :doc:`Does a blocked attack use up the budget? <tutorial-protection>`
