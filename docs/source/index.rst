Introduction
============

.. raw:: html

   <p class="lead">TIGER is a Python toolkit for network analysis and simulation. Use it to measure network vulnerability and robustness, compare attacks and defenses, optimize network design, and simulate epidemics, information diffusion, cascading failures and lateral movement.</p>
   <p><span aria-hidden="true">💡</span> Check <a href="graph-support.html">which operations support directed, weighted or disconnected graphs</a> and <a href="network-inputs.html#graph-weights">how to specify edge weights</a>.</p>

.. _index-section-1:

.. raw:: html

   <span id="section-1"></span>

.. _what-you-can-study:

.. _network-experiments:

Core features
-------------

Start with a question about your network, or :doc:`follow the user guide <guide>` in order.

.. raw:: html

   <div class="grid">
     <div class="card"><p class="card-title"><a href="robustness.html">Measure network vulnerability and robustness</a></p>
     <p>Measure how connectivity, path lengths and access to alternative routes change when nodes or edges fail.</p></div>
     <div class="card"><p class="card-title"><a href="attacks.html">Compare random and targeted attacks</a></p>
     <p>Compare the damage from removing highly ranked nodes or edges with losses from random failures.</p></div>
     <div class="card"><p class="card-title"><a href="defenses.html">Test network defenses</a></p>
     <p>Compare different ways to protect nodes, add links or rewire the network. <a href="optimize-measures.html">Optimize a plan</a> for a given budget.</p></div>
     <div class="card"><p class="card-title"><a href="epidemics.html">Simulate epidemics</a></p>
     <p>Track infections and recoveries over time. Compare how vaccination and changes in contact patterns affect an outbreak.</p></div>
     <div class="card"><p class="card-title"><a href="influence.html">Model how information spreads</a></p>
     <p>Study how people adopt ideas, change opinions and respond to competing messages.</p></div>
     <div class="card"><p class="card-title"><a href="cascades.html">Simulate cascading failures</a></p>
     <p>Trace how the load from a failed component spreads through the network and test ways to prevent further failures.</p></div>
   </div>

.. _section-3:

.. _index-section-3:

.. _where-to-go-next:

Getting started
---------------

.. code-block:: console

   pip install graph-tiger
   python -m graph_tiger.tests

Look for ``passed`` in the summary. TIGER 0.9.0 and later include this check.
See :doc:`installation` for other options.

.. toctree::
   :maxdepth: 1
   :hidden:

   installation
   guide
   plans
   case-studies
   research
   reference
