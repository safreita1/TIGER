API reference
=============

Start with the task you want to perform. To score a graph or search
for changes under a budget, use :ref:`evaluation-entry` and
:ref:`optimization-entry`. To follow the network over time, open the
simulation module for your process. Each entry gives the call signature
and explains the result.

Check :doc:`combinations` before mixing processes and policies. See
:ref:`device-tables` for CPU and GPU support.

.. _api-section-1:

.. raw:: html

   <span id="section-1"></span>

API modules
-----------

For example, to compare how quickly two attacks break up a network,
find the removal policies in ``graph_tiger.attacks`` and the connectivity
score in ``graph_tiger.measures``.

.. raw:: html

   <div class="table-scroll"><table><thead><tr><th>Module</th><th>Contents</th></tr></thead><tbody><tr><td><a href="api-plans.html">Optimization and evaluation</a></td><td>Search, plan replay, outcomes and timelines.</td></tr><tr><td><a href="api-graphs.html">graph_tiger.graphs</a></td><td>Graph generators, dataset loaders, and small reference networks.</td></tr><tr><td><a href="api-measures.html">graph_tiger.measures</a></td><td>Structural measures and measure-name dispatch.</td></tr><tr><td><a href="api-attacks.html">graph_tiger.attacks</a></td><td>Node and edge selection and attack simulation.</td></tr><tr><td><a href="api-defenses.html">graph_tiger.defenses</a></td><td>Node protection, edge addition, and rewiring.</td></tr><tr><td><a href="api-simulations.html">graph_tiger.simulations</a></td><td>Shared execution, random state, and plotting.</td></tr><tr><td><a href="api-cascading.html">graph_tiger.cascading</a></td><td>Global rerouting and local redistribution cascades.</td></tr><tr><td><a href="api-diffusion.html">graph_tiger.diffusion</a></td><td>SIS and SIR epidemic processes and interventions.</td></tr><tr><td><a href="api-influence.html">graph_tiger.influence</a></td><td>Independent-cascade, threshold, voter, and competitive influence processes.</td></tr><tr><td><a href="api-utils.html">graph_tiger.utils</a></td><td>Graph matrices, eigenvalues and device diagnostics.</td></tr></tbody></table></div>

.. toctree::
   :hidden:
   :maxdepth: 1

   api-plans
   api-graphs
   api-measures
   api-attacks
   api-defenses
   api-simulations
   api-cascading
   api-diffusion
   api-influence
   api-utils
