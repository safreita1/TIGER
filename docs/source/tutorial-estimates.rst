Accelerating calculations
=========================

Compare a shortlist with a complete search before trusting it on a larger graph. Keep the candidates and the final scoring rule the same.

.. rst-class:: lesson-start

About 20 minutes · Builds on :doc:`Direct scoring <tutorial-choose>`

.. _plan-07:

.. _check-what-screening-misses:

Check whether a shortlist includes the best link
------------------------------------------------

Suppose you can add only one link to the tree in :doc:`tutorial-choose`. To save
time, you could estimate how much each link improves algebraic
connectivity and calculate the exact score for just the top three.
This is called **screening**.

The estimate predicts the effect of one link using the original
graph’s eigenvectors. An exact calculation uses the graph with the
link in place. Compare the best of the three shortlisted scores with
the best of all ten. Is the saving worth the difference?

Run ``python 07_screen.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/07_screen.py
   :language: python

:download:`Download 07_screen.py <../../examples/07_screen.py>`

The best of the three shortlisted links scores about 0.764.
Checking all ten links gives 1.000. The difference of 0.236 is
the cost of discarding the best link.

What if we keep the graph fixed and approximate just its score?
The second experiment in ``07_screen.py`` uses an 80-site small-world
graph. It compares each estimate with the full score on that graph.
Divide the absolute difference by the full score and multiply by 100
to get the percentage error. For betweenness, ``k`` counts sampled source sites.
For resistance, it limits the number of Laplacian eigenvalues used. The labels in
``estimates.png`` show the four values of ``k``.

On the 80-site graph, retaining five modes for resistance gave about
59% relative error in the recorded run. Forty modes still gave about
15%. For sampled betweenness the error rose slightly from twenty to
forty sources on this draw. Repeat over several seeds before deciding
how many sources are enough.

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

Direct verification corrects the scores of surviving candidates. Only a comparison with the full pool reveals whether the best link was discarded.

How often did the best link make the shortlist? In a separate test
on 19 graphs with 200 candidates each, the best edge
reached the five finalists on 7 graphs with 30 probes and 11 with 100.
The mean loss relative to the best available gain fell from 3.46% to
1.65%. On the 30,000-site small-world graph the 100-probe shortlist
missed 13.63% of the gain. These are single-seed results. Repeat with
several seeds or enlarge the shortlist when a missed winner is costly.
See :download:`the measured scores <_extra/plan-results/probe-quality.csv>`.

To repeat all 19 comparisons, run the following command from a TIGER
0.9.0 checkout with the :ref:`study dependencies <core-rerun>`. The
largest sparse solves can take several minutes and substantial memory.
The default runs one graph at a time.

.. code-block:: console

   python -m tests.experiments.scalability.probe_report probe-quality.csv

**Try it.** In ``07_screen.py`` change ``keep`` from three to ten.
The shortlist now contains all missing links. Replace the strict loss
check with ``assert abs(direct['after'] - screened['after']) < 1e-10``
and change the expected evaluation count from 3 to 10.

**In the guide**  :doc:`approximation` · :doc:`acceleration` · :doc:`results-plots` · :doc:`search-methods`

**Applications**  :doc:`study-internet`

**Next**  :doc:`Do two workers give the same answer? <tutorial-workers>`
