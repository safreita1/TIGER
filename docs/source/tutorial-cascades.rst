Simulating cascading failures
=============================

A star has a central site, the hub, and three outer sites, the leaves.
Each leaf connects only to the hub. When the hub fails, it divides
three units of load equally among the leaves. Each starts with one
unit and receives one more. Predict what happens if a leaf can handle 1.5 units, then repeat with capacity two.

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

Read across each row to see when the two rules first disagree.
The entries count operating sites. The trigger removes one site
under either rule, so the first difference must come from the
way its work moves.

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
