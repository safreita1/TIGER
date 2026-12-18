EdgeRewire
==========

A proposal can improve a first-order score yet fail to improve the recomputed eigenvalue. Verify the graph after each accepted swap and compare the final algebraic connectivity with the initial value.

A degree-preserving proposal exchanges two links. TIGER uses the
Fiedler vector, an eigenvector for the second-smallest Laplacian
eigenvalue, to order candidate exchanges. It tests the resulting
graph, rejects disconnections and accepts a swap only when recomputing
algebraic connectivity confirms an improvement above the tolerance.
In the :ref:`ten-site example <plan-09>` the estimated gain is
1.113. Recomputing the score gives a gain of only 0.563. Use
the measured change when reporting the improvement.

For comparisons across networks, divide the measured change by
the starting score. A rise from 0.2 to 0.5 is an absolute gain of
0.3 and a percentage gain of 100 × 0.3 / 0.2 = **150%**.

Which constraints survive a swap?
---------------------------------

Compare the `EdgeRewire paper <https://www.andrew.cmu.edu/user/lakoglu/pubs/16-DAMI-PKDD-rewiring.pdf>`_ with :ref:`the 14-graph comparison <campaign-study>`. The new
selector preserved degree and connectivity for all 2,800 swaps. At 40 swaps,
the modified selector gave larger gains on Oregon-A and Oregon-B than
the paper reported. The next comparison gives the values for each graph.
The offline tests also compare the swap filter with exhaustive six-vertex
trials and check the large sparse solver against a cut bound.

The current selector replaces the original procedure. See :doc:`rewiring` for the three general modes.

From a source checkout, run the focused checks with

.. code-block:: console

   python -m pytest tests/reproduction/edgerewire

.. _oregon-study:

.. _oregon-verification:

EdgeRewire on two Oregon networks
---------------------------------

To see how the modified EdgeRewire search affects a published comparison, start with two Oregon networks.

On the supplied Oregon-A and Oregon-B matrices, algebraic connectivity
increased by 148.84% and 105.14% after 40 swaps. The corresponding printed
values in the paper were 95.90% and 61.09%. These comparisons use the
modified selector and do not establish an advantage on other graphs.

From the checkout root, replace ``"MIOBI Codes.zip"`` with the path
to the original archive. Choose new names for both output files. The runner verifies the input digest,
recomputes each score independently and checks every degree after each swap.

.. code-block:: console

   python -m tests.reproduction.edgerewire.oregon_swaps "MIOBI Codes.zip" fresh-swaps.csv --scores scores.csv

:download:`Download the 80 verified step scores <_extra/plan-results/oregon-verified.csv>`.

The archive is optional. All :doc:`tutorials <plans>` run without it.

.. _campaign-study:

.. _fourteen-graph-comparison:

EdgeRewire on 14 networks
-------------------------

The next comparison extends the same degree and connectivity checks to fourteen networks.

The extended run selected 200 complete swaps per graph. Every swap
preserved degrees and required an increase in algebraic connectivity.
The independent replay rebuilt the inputs and checked all 2,800 moves.
Across the 2,814 initial and edited states, the largest absolute
score difference in the fresh replay was 4.72 × 10⁻¹⁴.

The paper reports percentage gains after 40 swaps. To compare like
budgets, read the 40-swap result for each network in the figure.
The remaining 160 swaps test whether improvements continue.

.. image:: _extra/plan-results/campaign.svg
   :alt: Across 14 graphs, verified gains at 40 swaps range from 35.6 to 486.8 percent.

The median gain at 40 swaps was 129.86%, compared with 65.46% for the
printed rows of Table 3. These are descriptive results for one modified
selector. The comparison uses largest components and binary undirected
links. The Airport input has 17,214 undirected links in its largest
component. Counting adjacency entries in the full graph gives different
totals. The historical solver, inputs and tie choices can affect gains.
The final scores in Table 5 use 200 swaps and are absolute values.

:download:`Download all checkpoints <_extra/plan-results/campaign.csv>`.
The public table gives graph sizes, the baseline, step 40, steps 99 and
100, steps 199 and 200 and elapsed seconds for selection with checks.
To redraw the figure using those observations, run
``python -m tests.reproduction.edgerewire.campaign_report`` from the checkout.

To repeat selection, supply the Oregon archive, the uncompressed
Gnutella snapshots 06, 08 and 09 in ``snap/``, and the KONECT archives
for US airports and OpenFlights in ``konect/``. The scripts verify the
input hashes. For example, start with Oregon-A and an empty ``traces``
directory.

.. code-block:: console

   python -m tests.reproduction.edgerewire.verified_campaign O-A "MIOBI Codes.zip" snap konect traces/O-A.csv
   python -m tests.reproduction.edgerewire.replay_campaign O-A "MIOBI Codes.zip" snap konect traces

Repeat both commands with the graph key and matching filename for
``O-B`` through ``O-I``, ``P-A`` through ``P-C``, ``Airport`` and ``Flight``.
Then run ``python -m tests.reproduction.edgerewire.campaign_report --folder traces``
to replace the checkout's campaign table and plot with your run.
