Generating networks
===================

The rule that generates a network influences which patterns tend to
appear. At the same size and density, one rule may produce tightly
connected neighborhoods while another favors a few hubs with many
neighbors.

Compare three rules for placing links. Generate five networks under
each rule so you can see how much the results vary even when the
rule stays the same.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`Reading a graph <tutorial-explore>`

.. _do-the-same-number-of-links-make-the-same-neighborhoods:

How do neighborhoods differ at similar density?
------------------------------------------------

**Density** is the fraction of possible links present. With 100 sites,
each has 99 possible neighbors. Counting each pair once gives
100 × 99 / 2 = 4,950 possible links. Aim for 200 links, or about 4%
density. To measure **clustering** at a site, find the fraction of
pairs of its neighbors that also share a link. If the site has four
neighbors, there are six such pairs. Three links between them give
3/6 = **0.5**. Average these scores over all sites, counting zero
for sites with fewer than two neighbors.

The argument ``m`` counts different things in each model.

* **GNM** places ``m=200`` links uniformly at random.
* **WS** starts each site with ``m=4`` neighbors on a ring. Each
  ring link has an 8% chance of rewiring (``p=.08``).
* **BA** adds ``m=2`` links from each new site to existing sites,
  favoring those that already have many neighbors.

Each link contributes one neighbor to each endpoint. With about 200
links and 100 sites, expect about 2 × 200 / 100 = 4 neighbors per site
on average. Vary the seed to draw five networks from each model.

Run ``python ensembles.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/ensembles.py
   :language: python

:download:`Download ensembles.py <../../examples/ensembles.py>`

Checking the result
-------------------

Across the five draws in ``ensembles.png``, the mean degrees are 4, 4 and
3.92 for GNM, WS and BA. The mean clustering coefficients in the recorded
run are 0.045, 0.408 and 0.141. The rewired ring has the most clustering
even though the growth model has the largest hub. The highest degrees
across the five draws are 10 for ``GNM``, 6 for ``WS`` and 31 for ``BA``.
Why is the BA mean a little lower than four? TIGER starts with three sites
and two links. Adding 97 sites with two new links each gives 196 links, so
the mean degree is 2 × 196 / 100 = 3.92.


.. figure:: _static/lessons/ensembles.png
   :alt: The BA degree distribution extends furthest to the right. WS has the highest clustering across all five seeds.
   :align: center

   The left panel pools 500 sites per model. Each point on the right represents one 100-site graph.

Could the degree counts alone explain the clustering? The script
makes 30 random swaps on a copy of the fifth BA graph. Each site
keeps its degree, but clustering falls from about 0.170 to 0.112
in this draw. Who connects to whom matters too.

**Try it.** Repeat the swap on fresh copies of the same BA graph with seeds 0 through 4. Keep the degrees fixed and record the five changes in clustering. A degree check should always pass even if the changes differ in sign.

**In the guide**  :doc:`generating-networks` · `Communities and cohesive subgraphs <measures.html#communities-and-cohesive-subgraphs>`__

**Applications**  :doc:`study-social`

**Next**  :doc:`When does a faster route carry fewer passengers? <tutorial-weights>`
