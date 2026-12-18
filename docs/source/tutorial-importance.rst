Identifying critical components
===============================

**Degree** measures how many neighbors a node has. **Betweenness**
measures how much other nodes rely on it for shortest paths. Nodes with
the same degree can differ sharply in how many trips their removal
interrupts.

Each interior station on a seven-stop line has two neighbors. Rank the
stations by the share of routes passing through them, then remove each
one from a fresh copy of the line. Count lost trips, including trips to
the closed station.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`Counting lost trips <tutorial-measure>`

.. _are-equally-busy-stations-equally-important:

Can two stations with the same degree differ in importance?
-----------------------------------------------------------

With seven stations there are 21 unordered pairs. Closing any station
costs its six trips to other sites. A closure can also separate two
open stations. The script subtracts the remaining pair count from 21
to capture both losses.

The ranking uses :ref:`alternative-path betweenness <alternative-score-api>`.
Here ``k=2`` allows up to two routes per pair. On a line there is only
one. A station between the endpoints gets one unit of credit for
that pair. In the last part of the script, a new link from 0 to 4
creates a second route from 0 to 6. Each route now gets
half a unit. A station on both routes still gets a full unit.

Run ``python importance.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/importance.py
   :language: python

:download:`Download importance.py <../../examples/importance.py>`

.. figure:: _static/lessons/damage.svg
   :alt: Stations with higher route centrality lose more pairs on this line.
   :align: center

   Compare stations 1 and 3, which have the same degree.

Checking the result
-------------------

On the original line, closing station 1 leaves ten pairs and loses
eleven. Closing station 3 leaves two groups of three with three pairs
apiece and loses fifteen.

The horizontal axis counts only trips **through** a station. TIGER
divides by the 15 pairs among the other six stations. Station 1
scores 5/15, station 3 scores 9/15. The vertical axis adds the
six trips that start or end at the closed station, giving 11 and
15. Symmetric sites coincide in the scatter plot.

Adding 0–4 gives two routes from 0 to 6. One uses three links and the
other uses six, but both depend on 4–5 and 5–6. Counting two routes alone
would overstate protection against either link failing.

**Try it.** Recompute the loss list after adding the bypass. Sites 0 and 1 both have degree two on this new graph. Compare either with site 5, also of degree two. Only closing 5 isolates station 6.

**In the guide**  `Node and edge importance <measures.html#node-and-edge-importance>`__ · `Cuts and fragmentation <measures.html#cuts-and-fragmentation>`__

**Applications**  :doc:`study-water` · :doc:`study-power`

**Next**  :doc:`What changes when the two ends meet? <tutorial-spectra>`
