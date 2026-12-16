Running reproducible experiments
================================

Independent simulation runs can use separate CPU workers. Keeping the
graph and random seeds fixed lets you check whether parallel execution
preserves the mean trajectory across runs.

Prepare one graph, vary transmission probability between batches and reuse
the same twelve run seeds for each worker count. Check the results before
comparing elapsed times.

.. rst-class:: lesson-start

About 15 minutes · Builds on :doc:`Repeated simulations <tutorial-epidemic>`

Do two workers give the same answer?
------------------------------------

The script generates one network of 150 people. Each SIS run starts
with 15 infections (``c=.1``). Each infected person has a 20% chance of
recovery per round (``d=.2``) and can be infected again. For each
transmission probability per contact (``b``), run the same 30 rounds
with one worker and then two. Each row of ``sweep.csv`` records
the time for a batch of twelve outbreaks and the average number of
people infected at the last step. The assertion checks every step,
including time zero.

Run ``python sweep.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/sweep.py
   :language: python

:download:`Download sweep.py <../../examples/sweep.py>`

Checking the result
-------------------

In the recorded run, the means at round 30 were 14.50, 65.67 and
97.25 for transmission probabilities 0.05, 0.10 and 0.20. Each pair
of worker settings produced the same entire curve. Timings include
any worker startup on that call. The timer starts after the graph
and the simulation object are ready.


.. figure:: _static/lessons/sweep.png
   :alt: Three mean infection curves end near 15, 66 and 97 infections as transmission increases.
   :align: center

   Mean number infected in twelve SIS runs on a fixed graph of 150 sites. The two worker settings agree at every step.

Each rate has two rows in ``sweep.csv``. Short jobs can spend more time starting workers than running the model. Repeat with a longer horizon before choosing the worker count.

For a given probability, divide the one-worker time by the two-worker
time. If they were 0.6 and 0.4 seconds, the speedup would be
0.6 / 0.4 = **1.5**. A ratio below one means the extra worker took
more time.

Use ``settings.json`` to check the graph seed, model settings and
software versions. The three curves in ``sweep.png`` show how the
transmission probability changes persistence.

For a GPU comparison, first check :ref:`device support <device-tables>`.
Use one worker and change only the backend. Compare the outputs with the
appropriate numerical tolerance before comparing times. See
:doc:`parallelism` for checking which backend ran.

**Try it.** Copy ``sweep.py`` to an empty directory and run it there. Compare the two CSV files by probability and worker count. Keep the counts for comparison and summarize the timings separately. Then change only the graph seed and check agreement between workers again.

**In the guide**  :doc:`scenarios` · :doc:`results-plots` · :doc:`export` · :doc:`parallelism` · :doc:`experiments`

**Applications**  :doc:`study-internet` · :doc:`study-social`

**Next**  :doc:`Apply these comparisons to a case study <case-studies>`
