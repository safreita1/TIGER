Calculating spectral measures
=============================

An extra link can change how strongly nodes interact and how easily the
network can split. The **adjacency matrix** and the **graph Laplacian**
capture these effects in different ways.

Connect the ends of a four-station line to form a ring. Compare the scores
before and after adding the second route.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`Comparing scores <tutorial-measure>`

What changes when the two ends meet?
------------------------------------

The adjacency matrix records direct links. Its largest eigenvalue,
the **spectral radius**, increases when we connect the endpoints here.
The Laplacian subtracts that matrix from the diagonal matrix of
degrees. Its second-smallest eigenvalue, **algebraic connectivity**,
is zero on a disconnected graph. Adding a route around the middle
link raises it on this line.

To calculate **effective resistance**, treat each link as a one-ohm
resistor. Parallel paths let current split, reducing the resistance
between two stations. TIGER sums these values over all station pairs.

Run ``python spectra.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/spectra.py
   :language: python

:download:`Download spectra.py <../../examples/spectra.py>`

Checking the result
-------------------

Closing the ring raises the spectral radius from about 1.618 to 2 and
algebraic connectivity from about 0.586 to 2. Effective resistance falls from
10 to 5 ohms. On the line, each pair has only one route. Three pairs are
one link apart, two are two apart and one is three apart, giving 3 + 4 + 3
= 10. The ring lets current split between routes. Its Laplacian
eigenvalues are 0, 2, 2 and 4, so algebraic connectivity is 2. For a
connected graph, multiply the number of sites by the sum of the
reciprocals of the positive Laplacian eigenvalues to get
:doc:`effective resistance <laplacian>`. Here that gives 4 × (½ + ½ + ¼) = 5
ohms.

**Try it.** After the loop, ``network`` is the ring. Set
``nx.set_edge_attributes(network, 2, 'weight')``. Repeat
``evaluate(network, metrics=metrics, edge_fields={'strength': 'weight'})``.
The radius doubles to 4. Replace ``strength`` with ``conductance`` in
the mapping. The radius returns to 2, algebraic connectivity doubles
to 4 and effective resistance falls to 2.5 ohms.

**In the guide**  :doc:`adjacency` · :doc:`laplacian` · :doc:`approximation`

**Applications**  :doc:`study-internet` · :doc:`study-households`

**Next**  :doc:`How many passengers can actually travel? <tutorial-bottlenecks>`
