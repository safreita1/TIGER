.. _reproduce-the-results:

Reproducing experiments
=======================

To repeat a result, match the graph, software versions, seeds and
stopping rule. A matching seed alone cannot account for changes in
the graph or the algorithm.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _reproducibility-section-1:

.. raw:: html

   <span id="section-1"></span>

.. _run-the-documented-examples:

Running the examples
--------------------

To repeat one :doc:`tutorial <plans>`, download its Python file and run
it in an empty directory. The assertions check the results before you
change any settings.

For just the :doc:`case studies <case-studies>`, extract
`tiger-studies.zip <tiger-studies.zip>`_ and run ``python studies.py results --full``.
The network loaders may download data on the first run. The larger
download below includes the four network files.

.. _core-rerun:

.. _core-guide-studies:

Rebuilding the figures and tables
---------------------------------

Download `tiger-experiments.zip <tiger-experiments.zip>`_ and extract it
into a new folder. It contains the inputs, the tutorial examples and
the programs that produce the guide and case study figures. It contains
no saved results.

Open a terminal in that folder. With Python 3.12 in a clean environment,
install the same versions used here, then run the studies.

.. code-block:: console

   python -m pip install "graph-tiger[visualization]==0.9.0" -c requirements-lock.txt
   python reproduce.py results

If 0.9.0 is unavailable from your package index, use the 0.9.0
:ref:`source checkout <install-from-source>`. In the first command replace
``graph-tiger[visualization]==0.9.0`` with the path to the checkout followed
by ``[visualization]``. Keep the quotes and the constraints file.

Allow several minutes for the simulations. The runner requires a new
or empty output folder. Compare its contents with the linked observations
below each figure.

* ``results/guide-results`` holds the attack, defense, epidemic, influence,
  cascade and visualization studies.
* ``results/study-results`` holds eight case studies, their follow-up
  experiments and the Seattle map.
* ``results/lessons`` holds the diagrams and tutorial output.
  ``results/plan-results`` compares ranked, greedy and joint selection.
* ``results/approximation-results`` pairs each error with a runtime.
  To redraw the timing plots without measuring again, change to
  ``results`` and run ``python ../approximation-results/render-approximation.py``.

The :doc:`GPU benchmarks <gpu>` and the :doc:`worker timings <parallelism>`
have separate commands because timings depend on the machine.
The :doc:`resistance shortlist study <tutorial-estimates>` uses larger
graphs. The paper comparisons give their own input requirements.

.. _extended-rerun:

.. _influence-rerun:

Running one comparison
~~~~~~~~~~~~~~~~~~~~~~

For example, to reproduce just the epidemic figures, run these
commands in the extracted folder. They write to ``guide-results``
beside the scripts. Repeating a command replaces that study's files.

.. code-block:: console

   python guide-results/run-guide-studies.py epidemics
   python guide-results/run-extended-studies.py sir_ensemble process_snapshots

The first command runs the vaccination and contact studies and one
SIR outbreak. The second runs the ensemble and draws the snapshots.
For all four influence models, run ``python guide-results/run-influence-guide.py``.

.. _reproducibility-section-2:

.. raw:: html

   <span id="section-2"></span>

.. _what-is-recorded:

Checking a result
-----------------

For the :ref:`vaccination comparison <epidemics-sis-studies>`, start with
`the observations <guide-results/epidemics.csv>`_. Keep the rows for
step 150, transmission probability 0.04 and no vaccination. Each row
gives the infected fraction for one seed. The mean should be 14.25%.

.. code-block:: python

   import csv
   from statistics import mean

   with open('results/guide-results/epidemics.csv') as stream:
       fractions = [float(row['value']) for row in csv.DictReader(stream)
                    if row['policy'] == 'none' and int(row['step']) == 150
                    and float(row['b']) == 0.04]
   assert len(fractions) == 20
   print(f'{mean(fractions):.2%}')

The `experiment manifest <guide-results/manifest.json>`_ records versions
and SHA-256 hashes of inputs, scripts and outputs. Text hashes use LF line
endings. The `download checksums <checksums.txt>`_ cover files exactly
as served. Compare those first if a download looks incomplete.

For a fresh run, compare seeds, graph settings and individual observations
before comparing averages. Elapsed time, rendering details and the last
digits of floating-point results can vary across machines.

.. _reproducibility-section-3:

.. raw:: html

   <span id="section-3"></span>

.. _repeated-runs-and-uncertainty:

Variation across runs and confidence intervals
----------------------------------------------

How much does the outcome vary from one run to the next? The
:doc:`removal tutorial <tutorial-removals>` shades the range from the
smallest to the largest observation in six runs. The
`repeated SIR experiment <study-households.html#repeated-sir-outbreaks>`_
shades the 10th to 90th percentiles of prevalence across 100 runs.
Both bands describe individual outcomes at each step.

How precisely have we estimated the mean? A confidence interval addresses
that question. More independent runs can narrow the interval even when
the outcomes of individual runs still vary widely.

To compare two policies, try both on each disruption and
:doc:`resample the paired results <results-plots>`. Check what the runs
actually share. Changing the graph can change which people are infected
first, even with the same random seed. Record the initial infections
if you want to compare responses to the same outbreak.
