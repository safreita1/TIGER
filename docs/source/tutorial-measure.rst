Measuring network performance
=============================

The denominator determines whose service a score describes. A fraction
based on surviving nodes excludes everyone who lost access at a closed
node. A fraction based on the original network keeps those losses in the
comparison.

Calculate both fractions after the same station closure.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`A single closure <tutorial-explore>`

.. _plan-01:

.. _measure-the-same-population:

Count reachable pairs after a closure
-------------------------------------

Closing station 1 on the line 0–1–2–3 leaves three open stations. Of the
three possible pairs, only 2 and 3 can still reach each other. They are
one stop apart. The other two pairs contribute zero to average inverse
distance, so the average over open stations is **1/3**.

To include the closed station in the comparison, use
``reachable_pair_retention``. The original line had six reachable pairs.
One remains, so retention is **1/6**.

Run ``python 01_evaluate.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/01_evaluate.py
   :language: python

:download:`Download 01_evaluate.py <../../examples/01_evaluate.py>`

Checking the result
-------------------

Both results have a numerator of one, for different reasons. The trip
from 2 to 3 has length one, so its inverse distance is one. Retention
counts it as one reachable pair regardless of how long the trip takes.

Closing station 0 leaves all three other stations connected. Two trips
take one hop and the third takes two. Average inverse distance becomes (1
+ 1 + ½) / 3, while retention becomes 3 / 6. Update both assertions if you
run this variation, then restore the original closure.

**Try it.** Add an isolated station 4 before closing station 1. The four survivors have six possible pairs, so the average inverse distance becomes 1/6. Update the first assertion to match. The isolated site never had a route, so the initial six reachable pairs and their 1/6 retention stay unchanged.

**In the guide**  :doc:`first-analysis` · `Connectivity and reachability <measures.html#connectivity-and-reachability>`__ · `Service between node pairs <service.html#pair-service>`__

**Applications**  :doc:`study-roads` · :doc:`study-water`

**Next**  :doc:`Can two stations with the same degree differ in importance? <tutorial-importance>`
