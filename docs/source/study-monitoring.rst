Network monitoring
==================

Detection time depends on where an outbreak starts. A monitor that detects
nearby outbreaks quickly may be slow to detect distant ones. Compare each
location’s longest observed delay to see which offers the most protection
against late detection.

**Which monitor limits the longest wait?**

On a line with a possible source at either end, a monitor at an endpoint
can report immediately or miss the outbreak entirely. A central monitor
must wait for the infection to reach it from either direction.

Comparison
----------

Number the nine sites from 0 to 8 along a line. Place one monitor at
0, 2 or 4. Start an SIR outbreak at site 0 or 8. Each infectious
contact transmits with probability 0.75 per round and nobody recovers.

The score is the round when the monitored site first becomes infected.
A source at the monitor scores zero. If it stays uninfected through
round ten, assign a penalty of twelve rounds. Run forty seeds per
source, giving 80 scores per placement.

Even if every contact succeeds, a monitor at 0 takes eight rounds
to see an outbreak starting at 8. A monitor at 4 can detect either
source after four rounds. A failed transmission can add to the wait,
so check the longest observed wait and the number of misses as well
as the average.

Results
-------

Mean scores are **5.39, 5.45 and 5.38** respectively. The worst observed scores are 12, 12 and 9. Only the central monitor detects every run in this sample.

.. figure:: _extra/study-results/monitoring.svg
   :alt: Mean scores are 5.39, 5.45 and 5.38 respectively. The worst observed scores are 12, 12 and 9. Only the central monitor detects every run in this sample.
   :align: center

   Dots mark the mean. Lines span observed values within each group.

The worst observation depends on the sample. The penalty for a miss is a choice, so the average score includes both delay and coverage. Detection itself does not interrupt transmission.

What if a miss costs more?
--------------------------

Sites 0, 2 and 4 miss 22, 5 and 0 of the 80 trials. Raising the penalty
from 12 to 20 adds eight rounds for each miss. At site 0 this adds
22 × 8 / 80 = 2.2 rounds to the mean. The mean scores become
7.59, 5.95 and 5.38. A stricter penalty widens the advantage of the
central site even though the detections stay the same. Test the chosen
location on new starts before adding a response rule.

How many further infections can a response prevent?
---------------------------------------------------

Fix the monitor at 4 before drawing new trials. For each endpoint and
each transmission probability use seeds 40 through 79. Record the
first detection, then replay that seed and block contacts at 4 at
the recorded time. Check that detection still occurs at the same
time in the replay. If the monitor misses the infection, do nothing.

With no recovery, the infected count at round ten includes everyone
reached. A block can stop further transmission across the middle
without undoing infections that have already occurred.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Transmission
     - Misses in 80 runs
     - Mean with no response
     - Mean with a block
   * - 0.50
     - 11
     - 5.99
     - 4.81
   * - 0.75
     - 0
     - 8.28
     - 5.00

At a transmission probability of 0.50, the runs with a block averaged
about 5.99 − 4.81 = 1.18 fewer infections. At 0.75 the difference
was about 8.28 − 5.00 = 3.28. The monitor caught every outbreak in
that sample at the higher rate.

.. figure:: _extra/study-results/response.svg
   :alt: With both rates pooled, the mean count after blocking is 4.91. An unblocked outbreak can reach all nine.
   :align: center

   All 160 trials per policy pooled across the two rates. Use the table to compare rates separately.


In the downloadable observations, empty detection fields are misses. Both means include them.
This rule uses only information available at detection. Blocking a
contact changes transmission and leaves the underlying path connected.

Recreating the comparison
-------------------------

Extract the `study bundle <tiger-studies.zip>`_ as described in :doc:`case-studies`. Run the command from the extracted folder.

.. code-block:: console

   python studies.py results --full --study monitoring

`Observations <study-results/monitoring.csv>`_ · `Figure <study-results/monitoring.svg>`_ · `Follow-up data <study-results/response.csv>`_ · `Follow-up figure <study-results/response.svg>`_ · `Settings <study-results/settings.json>`_ · `Sources <study-results/sources.txt>`_

**Related tutorials**  :doc:`tutorial-epidemic` · :doc:`tutorial-messages` · :doc:`tutorial-choose` · :doc:`tutorial-investments` · :doc:`tutorial-response`
