Plotting experimental results
=============================

The mean of repeated runs describes the average outcome. It can hide large
differences between runs, especially when some networks split apart and
others stay connected. Plot the spread of outcomes at each removal budget
alongside the mean.

Start with a connected six-by-six grid. In each of 40 runs, remove 16
sites in random order. By default, ``Attack`` records the size of the
largest connected component before any removals and after each one.
That gives 17 observations per run. Divide by the original 36 sites
so the denominator stays fixed.

Each position on the horizontal axis represents the same number of
removals across all 40 runs. The **median** is the average of the 20th and
21st fractions after sorting. The shaded band spans the 10th to the 90th
percentile. Each row of the array represents one run, so ``axis=0``
compares runs at the same removal count.

.. code-block:: python

   import matplotlib.pyplot as plt
   import networkx as nx
   import numpy as np
   from graph_tiger.attacks import Attack

   graph = nx.grid_2d_graph(6, 6)
   runs = [Attack(graph, attack='rnd_node', runs=1, steps=16, seed=s).run_simulation()
           for s in range(40)]
   fractions = np.asarray(runs) / len(graph)
   low, middle, high = np.quantile(fractions, [.1, .5, .9], axis=0)
   assert np.all(fractions[:, 0] == 1)
   fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
   ax.fill_between(range(17), low, high, color='#b9e1d8', label='10th to 90th percentile')
   ax.plot(middle, color='#00685b', label='Median')
   ax.set(xlabel='Sites removed', ylabel='Largest component / 36', ylim=(0, 1.05))
   ax.legend()
   fig.savefig('retention.png')

.. figure:: _static/lessons/retention.svg
   :alt: The median share in the largest component falls and the band spreads as more sites fail.
   :align: center

   At each removal count the band covers the middle 80% of observed fractions, with ties at the limits.

After eight removals the median is 28/36. All 28 surviving sites
are still together in at least half the runs. After 16 removals the
median is 13/36, about **36%**. Seven other sites are still open
outside that group. The widening band shows how much the order of
removal matters.

The band describes differences **between runs** at each budget. To estimate
uncertainty in the mean difference between two policies, pair the runs
by disruption, resample whole pairs and recompute the mean difference.
Resampling time points would discard the dependence within each run.

Choosing the horizontal axis
----------------------------

For a recovery history, use elapsed rounds and mark the intervention
time. For a parameter sweep, vary one quantity along the axis and put
different assumptions in separate curves. For an approximation, show
error against elapsed time on the same inputs. Mark exact solutions
and any change of winner. See :doc:`approximation` for measured examples.

For a sensitivity plot, hold the trial seeds fixed across parameter
values. For a speed comparison, label the hardware and separate the
first call from later calls. On an accuracy plot, include the exact
result or a zero-error line. A faster estimate can change which
intervention wins, as the :doc:`screening exercise <tutorial-estimates>` shows.

Once the comparison is legible on a static page, :doc:`choose the export format <export>`.

.. rst-class:: practice

   **Practice**  :doc:`Comparing failures and attacks <tutorial-removals>` · :doc:`Optimizing under constraints <tutorial-investments>` · :doc:`Accelerating calculations <tutorial-estimates>` · :doc:`Running reproducible experiments <tutorial-workers>`
