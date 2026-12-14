Introduction
============

.. raw:: html

   <div class="tag">TIGER documentation</div>
   <p class="lead">TIGER is a Python toolkit for measuring and improving network robustness. Use a weighted or unweighted NetworkX graph to identify vulnerable nodes and edges, compare defenses against targeted attacks, and simulate cascading failures, epidemics, or the spread of information.</p>
   <div class="call"><strong>Where would you add two new rail links?</strong> <a href="plans.html#choosing-two-rail-links">Try the example</a> to find out which links keep the most pairs of stations connected after a closure.</div>

.. _index-section-1:

.. raw:: html

   <span id="section-1"></span>

What you can study
------------------

.. raw:: html

   <div class="grid"><div class="card"><p class="card-title"><a href="measures.html">Measure network structure</a></p><p>Count how many sites can reach each other, measure journey lengths, or find links that carry many shortest paths.</p></div><div class="card"><p class="card-title"><a href="attacks.html">Stress-test the network</a></p><p>Compare random and targeted node or edge attacks under the same removal budget, including policies that recalculate priorities as damage accumulates.</p></div><div class="card"><p class="card-title"><a href="defenses.html">Evaluate interventions</a></p><p>Try protecting a node, adding a link or rewiring the network. Compare how much service survives the same disruption.</p></div><div class="card"><p class="card-title"><a href="epidemics.html">Simulate epidemics</a></p><p>Model an infection on a contact network. Compare what happens when recovered people become susceptible again or remain immune.</p></div><div class="card"><p class="card-title"><a href="influence.html">Simulate information diffusion</a></p><p>Study how a message spreads, when neighbors adopt an idea, or which of two competing messages reaches more people.</p></div><div class="card"><p class="card-title"><a href="cascades.html">Simulate cascading failures</a></p><p>Use global rerouting or local load sharing when component failures redistribute load through the network.</p></div></div>

.. _index-section-3:

.. raw:: html

   <span id="section-3"></span>

Where to go next
----------------

Start with :doc:`installation`, then :doc:`load a graph <network-inputs>`
and :doc:`choose a measure <measures>`. For a worked problem, follow the
:ref:`first of 13 tutorials <plan-01>` or :doc:`choose an experiment <experiments>`
by the question you want to answer.

If links have weights, start with :ref:`edge fields <weighted-plans>`.
Try :ref:`travel time and capacity <plan-10>` on the same links or
:ref:`transmission probabilities <plan-06>` on a contact network.

Once you have a baseline, use :doc:`combinations` to decide when to intervene.
:doc:`Visualize the result <visualization>` and :doc:`record the settings <reproducibility>`
before you :doc:`scale up with CPU workers or a GPU <parallelism>`.

.. toctree::
   :maxdepth: 3
   :hidden:
   :includehidden:

   self
   installation
   network-inputs
   measures
   attacks
   defenses
   epidemics
   influence
   cascades
   plans
   combinations
   parallelism
   gpu
   visualization
   experiments
   reproducibility
   historical-figures
   references
   api
