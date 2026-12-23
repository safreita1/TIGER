.. _optimization-and-evaluation-tutorials:

.. _choosing-and-evaluating-plans:

.. _tutorials-for-choosing-and-evaluating-plans:

Tutorials
=========

The tutorials build from describing a network to measuring the effects of
a disruption and choosing a response. Each lesson introduces one
comparison and gives you a script to test it. The scripts create their own
graphs, so you can start at any lesson.

With :doc:`TIGER 0.9.0 or later <installation>`, `download the tutorial
scripts (ZIP) <tiger-tutorials.zip>`_, extract the files and run ``python
explore.py`` in the extracted folder. From a source checkout, run ``python
examples/explore.py``. The first script prints the result and saves
``stations.png``. Each script runs offline on a CPU. The assertions check
the expected result for the supplied settings. If you change a closure or
budget, update the expected values to match the new scenario.

Each lesson links to the earlier skill it uses. If you already have a
graph, start with :doc:`tutorial-measure`. For process models, start with
:doc:`tutorial-epidemic`. To design an intervention, start with
:doc:`tutorial-choose`. The time estimates assume TIGER is installed.

.. raw:: html

   <span id="network-fundamentals"></span>

Working with networks
---------------------

Inspect a small graph before choosing a comparison network or adding measurements to its links.

.. toctree::
   :maxdepth: 1

   tutorial-explore
   tutorial-generate
   tutorial-weights

Measuring robustness
--------------------

Count reachable pairs, check a ranking against actual losses and compare a line with a ring. Then ask how many passengers can travel.

.. toctree::
   :maxdepth: 1

   tutorial-measure
   tutorial-importance
   tutorial-spectra
   tutorial-bottlenecks

Network disruptions
-------------------

Compare random and targeted closures, trace a storm’s footprint and follow infections, messages and overloads one round at a time.

.. toctree::
   :maxdepth: 1

   tutorial-removals
   tutorial-exposure
   tutorial-epidemic
   tutorial-messages
   tutorial-cascades

Network interventions
---------------------

Compare a fixed defense with a choice of projects. Then let the decision depend on what you observe.

.. toctree::
   :maxdepth: 1

   tutorial-protection
   tutorial-choose
   tutorial-swaps
   tutorial-investments
   tutorial-response

Advanced experiments
--------------------

Combine services, measure the cost of an approximation and repeat an experiment across worker counts.

.. toctree::
   :maxdepth: 1

   tutorial-dependencies
   tutorial-estimates
   tutorial-workers
