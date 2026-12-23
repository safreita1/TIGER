Accelerating calculations
=========================

**Screening** saves work by using estimated scores to narrow the search.
Scoring the finalists exactly cannot recover a good candidate that the
screen discarded.

Compare a shortlist with a complete search on the same graph. Use the same
candidates and final scoring rule so you can isolate the effect of
screening.

.. rst-class:: lesson-start

About 20 minutes · Builds on :doc:`Direct scoring <tutorial-choose>`

.. _plan-07:

.. _check-what-screening-misses:

Check whether a shortlist includes the best link
------------------------------------------------

Suppose you can add only one link to the tree in :doc:`tutorial-choose`. To save
time, you could estimate how much each link improves algebraic
connectivity and calculate the exact score for just the top three.

The estimate predicts the effect of one link using the original graph’s
eigenvectors. An exact calculation uses the graph with the link in place.
The difference between the best of the three shortlisted scores and the
best of all ten measures how much improvement the search missed.

Run ``python 07_screen.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/07_screen.py
   :language: python

:download:`Download 07_screen.py <../../examples/07_screen.py>`

The best of the three shortlisted links scores about 0.764.
Checking all ten links gives 1.000. The difference of 0.236 is
the cost of discarding the best link.

Screening can change the chosen link. Approximating a measure can also
change the reported score for a fixed graph. The second experiment in
``07_screen.py`` uses an 80-site small-world graph. It compares each
estimate with the full score on that graph. Divide the absolute difference
by the full score and multiply by 100 to get the percentage error. For
betweenness, ``k`` counts sampled source sites. For resistance, it limits
the number of Laplacian eigenvalues used. The labels in ``estimates.png``
show the four values of ``k``.

On the 80-site graph, retaining five modes for resistance gave about
59% relative error in the recorded run. Forty modes still gave about
15%. For sampled betweenness the error rose slightly from twenty to
forty sources on this draw. Repeat over several seeds before deciding
how many sources are enough.

.. _trace-comparison:

Compare estimates across networks
---------------------------------

The same number of eigenvalues can capture different fractions of a
network's effective resistance. A path, ring and rectangular grid each
have 48 nodes here. For each graph, compare all four :ref:`trace
estimators <trace-estimators>` with the full score. The bars show the
mean absolute percentage error across 24 seeds.

.. figure:: _static/lessons/trace-errors.png
   :alt: At 12 modes spectral truncation misses 5 percent on the path and 32 percent on the grid. Deflation stays below 2 percent on all three.

   Spectral truncation keeps 12 or 36 modes, including zero. Each
   random method gets 12 or 36 matrix actions. Deflation also computes
   five modes. The script reports elapsed time separately because a
   mode and a probe have different costs.

With 12 modes, truncation misses about 5% on the path and 32% on the
grid. With 12 probes, deflation stays below 2% on all three. At 36
probes Hutch++ has the smallest mean error on the path and ring.
To compare timings on your machine, install the visualization
dependencies and run ``python trace_study.py`` from the tutorial folder.

:download:`Download trace_study.py <../../examples/trace_study.py>`

.. literalinclude:: ../../examples/trace_study.py
   :language: python

.. _plan-12:

.. _screen-a-large-candidate-pool:

Use eigenvectors to shortlist new links
---------------------------------------

The first script started with ten known candidates. On a larger
graph even listing all missing links can be expensive. Start with
a 60-site small-world graph and use its eigenvectors to propose
links. Then check two choices, replacing a link or adding one.

For each of three nonconstant eigenvectors of the graph Laplacian,
pair the four sites with the lowest values with the four that have
the highest. This gives a list of possible links across weak connections.

To replace an existing link, first add a proposed link. It forms a loop
with the shortest path between its endpoints. Removing any one link
on that path keeps the graph connected. The script considers up to three
such removals per proposal. It ranks the replacements using a first-order
estimate and calculates the actual gain for the top five.

If the budget allows an extra link, the script estimates the drop in
effective resistance for each addition. It uses the same random test
vectors (probes) for each link. TIGER scores the five most promising
additions with a low-rank update and checks the chosen link by
recomputing resistance.

For the resistance comparison, ``resistance_decrease`` computes just the
change from the initial graph. It avoids two full eigendecompositions.

Run ``python 12_spectral_shortlist.py`` in the same folder.

.. literalinclude:: ../../examples/12_spectral_shortlist.py
   :language: python

:download:`Download 12_spectral_shortlist.py <../../examples/12_spectral_shortlist.py>`

Checking the result
-------------------

The first two lines of ``12_spectral_shortlist.py`` report different
replacements. Searching for higher algebraic connectivity gives a
gain of about 0.094. Searching for lower resistance gives a decrease
of about 122.8. These scores have different units.

The final line compares two numbers
for the same addition. The probes predicted a drop in resistance of
about 184.1. The measured drop was about 138.9. Use the measured
value when reporting the benefit.

Checking the finalists corrects their scores. To find out whether
screening discarded a better link, compare with the full search as in
``07_screen.py``. The :ref:`19-network comparison <shortlist-accuracy>`
shows how often the best link survived screening with different numbers
of probes.

**Try it.** In ``07_screen.py`` change ``keep`` from three to ten.
The shortlist now contains all missing links. Replace the strict loss
check with ``assert abs(direct['after'] - screened['after']) < 1e-10``
and change the expected evaluation count from 3 to 10.

**In the guide**  :doc:`approximation` · :doc:`acceleration` · :doc:`results-plots` · :doc:`search-methods`

**Applications**  :doc:`study-internet`

**Next**  :doc:`Do two workers give the same answer? <tutorial-workers>`
