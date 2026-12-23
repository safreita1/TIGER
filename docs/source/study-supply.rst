Interdependent infrastructure
=============================

A temporary loss of supply need not interrupt service if a backup lasts
until the repair is complete. Once that reserve runs out, even a
successful repair can leave customers without service for several rounds.

**How early must a repair crew arrive?**

A pump can operate for one round after losing its electricity provider. A crew can repair up to two assets. Every schedule can restore the system by the end of round four.

Comparison
----------

Use two separate links, grid to supplier and pump to town. The
pump depends on the supplier for power. If the supplier fails at
time zero, backup power keeps the pump running through round one.
It fails at time two unless power has returned.

When the crew arrives, restore the missing sites and continue to
round four. For each interval between events, count its duration
as downtime if the pump was missing at the start.

Results
-------

Arrival at rounds 1 and 2 gives **zero downtime**. Arrival at round 3 loses one round and arrival at round 4 loses two. Every final operating fraction is 1.

.. figure:: _extra/study-results/supply.svg
   :alt: Arrival at rounds 1 and 2 gives zero downtime. Arrival at round 3 loses one round and arrival at round 4 loses two. Every final operating fraction is 1.
   :align: center

   Each point represents one deterministic schedule.

At round 2 the pump can fail and be repaired at the same timestamp. No time passes between those events. This convention matters whenever service is billed by elapsed time. The dependency and repair budget are synthetic.

Which repair should come first?
-------------------------------

Now both supply and town fail directly. The crew repairs one of them
at time one and the other at time two. There is no third repair for
the pump. Count rounds without the pump–town link through time four.
A working pump alone cannot deliver service to a closed town.

The table compares rounds without water for the two repair orders. Backup
power changes how long the crew can leave the supplier offline.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Pump support
     - Supply first
     - Town first
   * - No backup rounds
     - 4
     - 4
   * - One backup round
     - 2
     - 3
   * - Two backup rounds
     - 2
     - 1
   * - Second live provider
     - 2
     - 1

Without backup power the pump fails before the first repair. Neither
schedule includes a pump repair, so the town loses all four rounds.
With one backup round, restoring town first gives one round of service
before the pump fails. Restoring the supplier first prevents that
failure. With two backup rounds, the pump lasts until either repair
schedule restores supply. Town then becomes the priority. An independent
second provider has the same effect here because either provider
can meet the full requirement.

Recreating the comparison
-------------------------

Extract the `study bundle <tiger-studies.zip>`_ as described in :doc:`case-studies`. Run the command from the extracted folder.

.. code-block:: console

   python studies.py results --full --study supply

`Observations <study-results/supply.csv>`_ · `Figure <study-results/supply.svg>`_ · `Follow-up data <study-results/priority.csv>`_ · `Follow-up figure <study-results/priority.svg>`_ · `Settings <study-results/settings.json>`_ · `Sources <study-results/sources.txt>`_

**Related tutorials**  :doc:`tutorial-bottlenecks` · :doc:`tutorial-cascades` · :doc:`tutorial-investments` · :doc:`tutorial-response` · :doc:`tutorial-dependencies`
