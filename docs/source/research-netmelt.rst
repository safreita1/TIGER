NetMelt and NetGel
==================

NetMelt ranks deletions. NetGel ranks additions. Both use a first-order change in spectral radius. An undirected edge changes two matrix entries. A directed arc changes one. Check which convention the input uses before comparing scores.

On an undirected graph, take a unit leading eigenvector. Multiply its
entries at the two endpoints by each other and double that product
for a unit link. The first-order prediction adds this amount for an
addition and subtracts it for a deletion. A batch reuses the same
original vector, even when an edit would change it. Recompute the
eigenvalue of the entire edited graph to measure the error.

On the :doc:`four-site ring <tutorial-spectra>` the spectral radius is 2
and all four entries of the unit leading eigenvector are 1/2.
Removing one link gives a predicted drop of 2 × 1/2 × 1/2 = **0.5**.
The remaining line has radius about 1.618, an actual drop of
**0.382**. A useful ranking can still overestimate the size of
the change.

.. _netmelt-paper-reproduction:

.. _netmelt-and-netgel-paper-verification:

NetMelt and NetGel results
--------------------------

Table 3 of the `NetMelt and NetGel study <https://www.cs.cmu.edu/~htong/pdfs/cikm12_tong.pdf>`_
compares the predicted and measured leading eigenvalues after random
deletions. Pearson correlation measures how closely the two series
vary together. Two sets of Oregon data let us check different aspects
of that result.

Deleting entries or whole links
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The original ``MIOBI Codes.zip`` archive contains nine Oregon matrices with the Table 2
node and link counts. On each graph we tested five deletion budgets with
100 repetitions per budget. Across 45 correlations, the mean absolute
difference from the published correlations was 0.00075 for directed
adjacency entries and 0.01558 for undirected links.

Deleting 1,000 entries on Oregon-A gave 0.9271. Deleting 1,000 whole links gave 0.5245.
The published value was 0.924. The deletion unit matters most when a large
fraction of links can disappear. Matching counts alone cannot establish
identical edge lists or random draws.

:download:`Download both comparisons <_extra/netgel-results/miobi-oregon-correlations.csv>`.
To repeat the comparison, start in the checkout root and replace
the ZIP filename with the path to your copy of the archive.
Install the historical study dependencies first.

.. code-block:: text

   python -m pip install -r tests/reproduction/miobi/requirements.txt
   python -m tests.reproduction.netmelt_netgel.oregon_correlations "MIOBI Codes.zip" correlations.csv

This tests a perturbation estimate on random deletions.
It cannot establish that a selected set maximizes a service loss.

Testing the deletion rule on a different graph
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`Table 3 reproduction runner <../../tests/reproduction/netmelt_netgel/run.py>` independently recomputes the paper's Pearson correlation between actual post-deletion leading eigenvalues and their first-order estimates. It models each undirected Oregon link as two directed adjacency entries, matching the paper's doubled edge counts. Every run records the deletion budget, repetition count, seed, graph size, representation, observed correlation, published value, and whether the input exactly matches Table 2.

.. raw:: html

   <p>The paper reports correlations from 0.924 to 1.000. Its random seed and number of repetitions are unknown. On the SNAP Oregon-1 graph from March 31, 2001 (10,670 nodes and 22,002 undirected edges), 100 repetitions gave correlations of 0.999997, 0.999713, 0.999850, 0.999279 and 0.998024 for deletion budgets of 10, 50, 100, 500 and 1,000 entries. This checks the method on a different graph. <a href="netgel-results/oregon1-method-reproduction.csv">Observations</a> · <a href="netgel-results/oregon1-method-reproduction.metadata.json">Versions, seed and input hash</a>.</p>

The runner checks graph sizes against Table 2 by default. To use this
separate SNAP dataset, explicitly allow a different input.

.. code-block:: console

   python -m tests.reproduction.netmelt_netgel.run datasets/as-oregon1.txt --allow-other-data --name SNAP-Oregon1-010331 --output oregon1-method-reproduction.csv

.. _which-direction-changes-the-spectrum:

Checking NetGel additions
-------------------------

The deletion test leaves open how well NetGel selects new links.
To repeat the addition comparison, install the dependencies listed in
``tests/reproduction/miobi/requirements.txt`` and run
``python -m tests.reproduction.netmelt_netgel.additions "MIOBI Codes.zip" additions.csv``
from the source checkout. An independent scan of every missing edge
confirmed all ten selected first-order scores on each Oregon graph.
The :download:`recomputed spectral-radius increases <_extra/netgel-results/additions.csv>` ranged from 0.585 to 0.876 and
exceeded all 20 uniform random sets on each input. This tests a ranking
rule and a small set of controls. It does not certify joint optimality.

Recompute the full edit set to measure the realized change. See :doc:`additions` for the construction constraints.

Run the offline checks for both methods with

.. code-block:: console

   python -m pytest tests/reproduction/netmelt_netgel
