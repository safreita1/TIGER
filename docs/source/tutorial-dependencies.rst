Modeling network dependencies
=============================

A **dependency** lets an outage in one network interrupt service in
another. Backup capacity gives a repair crew time to intervene before the
outage spreads.

A pump has one round of backup power. Record the missing sites before a crew acts and pay for up to two repairs. Compare a crew arriving at round 1 with one arriving at round 4.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`Timing and repair <tutorial-response>`

.. _can-two-repairs-finish-alike-but-serve-different-customers:

How long is the pump out of service?
------------------------------------

Four sites form two separate lines, grid–supply and pump–town.
The **operating fraction** counts working sites out of four. A
working pump can supply the town even if the other line is down.
The support rule says the pump needs electricity from ``supply``.
It adds no physical link to the water network. The supply fails at
time zero. With ``delay=1`` the pump can run through the first round
on backup power. It fails at time two if power is still out.
Each repair costs one unit, so the crew can restore both sites.

The ``pump_downtime``
function reads the history after each run. For each interval it checks
whether the pump was missing at the start and, if so, adds the elapsed
rounds to the total.

Run ``python dependencies.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/dependencies.py
   :language: python

:download:`Download dependencies.py <../../examples/dependencies.py>`

Checking the result
-------------------

At time one only the provider needs repair. By time four the pump
has been down since time two. Its two missing rounds explain the
difference even though both final operating fractions are one.

**Try it.** Add ``"grid"`` to the pump’s ``providers`` list. A single
working provider suffices. Even the late crew should now see only
the failed supply. Change the last check to expect zero pump downtime
for both arrival times.

**In the guide**  :doc:`dependencies` · :doc:`recovery` · :doc:`combinations`

**Applications**  :doc:`study-supply`

**Next**  :doc:`Can a fast estimate hide the best choice? <tutorial-estimates>`
