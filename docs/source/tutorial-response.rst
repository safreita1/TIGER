Scheduling interventions
========================

A scheduled action depends on the time. A response to an observation also
depends on what the network reveals. Delays in detection can therefore
change which interventions are still useful.

First schedule a change, then let a crew respond to an observation.
Finally choose where to monitor a process whose source is uncertain.

.. rst-class:: lesson-start

About 20 minutes · Builds on :doc:`Ordered actions <tutorial-protection>`

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _plan-05:

.. _time-an-intervention:

Open a bypass during a cascade
------------------------------

Traffic between S and T normally passes through A or B. Losing A sends
more traffic through B, which may then overload. A third route, S–C–D–T,
takes three hops and carries no S–T traffic while a two-hop route remains.
The six sites give 6 × 5 / 2 = 15 pairs. A direct link from S to T can
relieve pressure on B.

In this Motter–Lai simulation, each site can handle 120% of its original
shortest-path load. After A fails, open the bypass immediately, wait one
round or wait two rounds. A bypass can prevent further failures, but it
cannot restore a site that has already failed.

The script counts reachable pairs at the end of round five. Without a
bypass (``None``), none of the original 15 pairs remain connected. Opening
the bypass immediately preserves 10 pairs. Waiting one round leaves 6,
and waiting two leaves 1. Only ``advance`` moves the clock, so the last
step runs for the number of rounds left until round five.

Run ``python 05_timing.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/05_timing.py
   :language: python

:download:`Download 05_timing.py <../../examples/05_timing.py>`

.. _plan-11:

.. _repair-an-observed-failure:

Find and repair a failed link
-----------------------------

A scheduled bypass has a fixed location. A repair depends on which link
failed. Here five stations form a line with a two-minute trip between
neighbors. The end-to-end trip takes 4 × 2 = 8 minutes. In each of ten
trials, one link fails. The ``observe`` function compares the damaged line
with the original and sends the list of missing links to ``repair``. The
crew restores the link and its travel time.

After the repair, the diameter is back to eight minutes and the network
has recovered all of its original efficiency. Those final scores hide
the outage. The ``smallest`` function checks the whole history and reports
that the number of working links dropped from four to three. TIGER takes
the minimum across the ten scenarios separately for each score.

Run ``python 11_observed_response.py`` in the same folder.

.. literalinclude:: ../../examples/11_observed_response.py
   :language: python

:download:`Download 11_observed_response.py <../../examples/11_observed_response.py>`

.. _plan-13:

.. _detect-or-interrupt-spread:

.. _reduce-detection-delay-or-interrupt-spread:

Reduce detection delay with one monitor
---------------------------------------

The repair crew received a complete list of missing links. With a single
monitor, the location of that monitor determines how soon the crew learns
about a problem.

An infection starts at either end of a five-site line. A monitor detects
it only when it reaches the monitored site. You have to choose the site
before you know which end is infected. Every infectious contact
transmits (``transmission=1``) and nobody recovers (``recovery=0``), so the infection
moves one link per round. Score a missed detection as six rounds, longer than
the entire four-round observation window. Minimize the larger delay over
the two possible sources. The middle site detects either source within two rounds.

A monitor alone cannot stop an infection. The second example blocks
transmission across one link while keeping the route open for travel. Starting from 0, blocking transmission
between 1 and 2 confines infection to two sites. All ten station pairs
can still use the physical links.

Run ``python 13_monitoring.py`` in the same folder.

.. literalinclude:: ../../examples/13_monitoring.py
   :language: python

:download:`Download 13_monitoring.py <../../examples/13_monitoring.py>`

Checking the result
-------------------

Opening the bypass immediately saves ten pairs at round five. Waiting one
or two rounds leaves six or one. A missing-link report lets the crew
restore the eight-minute path, though only three links worked during the
outage. The middle monitor sees either endpoint source within two rounds.

Events with the same timestamp still run in the order listed. A missed
detection carries a penalty, so its recorded score can exceed the length
of the observation window.

**Try it.** In ``05_timing.py`` change the last delay from two to
three and update the printed label. The expression ``5 - (delay or 0)``
keeps the final time at five. The last result is still one pair.
Inspect ``failed`` in each entry of ``result['cases'][0]['trace']``.
A fails at time zero, B in round one, and C and D in round two.
Only S and T are left when the bypass opens. It connects those two
sites, but cannot restore the four that have already failed.

**In the guide**  :doc:`timelines` · :doc:`evaluation` · :doc:`monitoring` · :doc:`recovery`

**Applications**  :doc:`study-power` · :doc:`study-supply`

**Next**  :doc:`How long is the pump out of service? <tutorial-dependencies>`
