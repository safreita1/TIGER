.. _graph-tiger-cascading:

Cascading failures API
======================

``graph_tiger.cascading``

``Cascading`` tracks failures as the network redistributes load. The :doc:`cascade model <cascades>` determines where the load goes. Inspect a single run with ``run_single_sim()`` or average repeated runs with the inherited `run_simulation() <api-simulations.html#api-simulations-Simulation-run_simulation>`_.

By default, the standalone simulation targets up to ten high-degree sites
before recording step zero. The budget cannot exceed the number of
available targets. On a small graph set ``k_a=1`` for one target
or ``attack=None`` for an intact start. For local sharing,
``initial_failures`` names the sites to fail in place of the attack.
When you supply it, omit the attack method and budget. An empty list
starts with no failures. To set node capacities, supply either a reserve
fraction ``r`` or a complete ``capacities`` mapping. Supplying both raises
``ValueError``, including on a timeline.
Only ``allocation="degree"`` uses ``beta`` to weight the recipients.
Omit ``beta`` for the other allocation rules.

For :ref:`weighted cascades <edge-weight-roles>`, local load sharing
uses ``strength`` for the default load and ``capacity`` to limit transfers.
Motter–Lai uses ``distance`` for routing. The :doc:`cascade tutorial
<tutorial-cascades>` compares those two models on the same ring.
Crucitti uses ``efficiency`` and routes by its reciprocal. Links with
zero efficiency are unavailable for routing.

.. raw:: html

   <span id="module-cascading"></span>

.. py:module:: graph_tiger.cascading

.. tiger-api::

   cascading.Cascading
   cascading.Cascading.validate_parameters
   cascading.Cascading.get_load
   cascading.Cascading.shed_load
   cascading.Cascading.get_efficiency_graph
   cascading.Cascading.get_efficiency
   cascading.Cascading.reset_simulation
   cascading.Cascading.track_simulation
   cascading.Cascading.run_motter_lai_step
   cascading.Cascading.run_crucitti_step
   cascading.Cascading.run_local_load_sharing_step
   cascading.Cascading.run_legacy_step
   cascading.Cascading.run_single_sim
