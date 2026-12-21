.. _graph-tiger-influence:

Information diffusion API
=========================

``graph_tiger.influence``

``Influence`` models adoption, competition and changes in opinion. The :doc:`update rules <influence>` explain how each model uses the initial state. One voter step updates a single node. The other models update a whole round.

For independent cascade and linear threshold, list the initial
adopters in ``seeds``. The default is an empty set. For linear threshold,
pass a positive threshold for all nodes, a mapping from nodes to
thresholds or the name of a node attribute. Each newly active neighbor
contributes once. A node activates when the combined influence reaches
its threshold. For example,
contributions of 0.1 in the first round and 0.2 and 0.7 in the second
reach a threshold of 1 in round two. Simulations and timelines use
the same rule. Near a threshold TIGER sums the decimal values before
rounding the total for display. A shortfall keeps the node inactive.

For the voter model, assign an opinion to every node in ``initial_state``.
For competition, give each message a disjoint set of starting sites in
``message_seeds``. For different transmission rates, map each message
to its own ``probability`` value. Use ``tracked_state`` to choose which opinion or
message to count. Supply a ``priority`` list only with
``tie_break="priority"``. Include each message once in order of preference.

Use :ref:`edge_fields <edge-weight-roles>` to set the transmission
probability of each contact in an independent cascade, or the strength
of a neighbor’s influence in the threshold and voter models.
In the signature, ``Ellipsis`` means the ``probability`` argument is
omitted. A cascade then uses the mapped probabilities if supplied,
or 0.1 per contact otherwise. The
:doc:`information diffusion tutorial <tutorial-messages>` shows how to
interpret a tie between messages.

.. raw:: html

   <span id="module-influence"></span>

.. py:module:: graph_tiger.influence

.. tiger-api::

   influence.Influence
   influence.Influence.validate_parameters
   influence.Influence.reset_simulation
   influence.Influence.run_independent_cascade_step
   influence.Influence.run_linear_threshold_step
   influence.Influence.run_voter_step
   influence.Influence.run_competitive_cascade_step
   influence.Influence.track_simulation
   influence.Influence.run_single_sim
   influence.Influence.get_plot_title
   influence.Influence.plot_results
   influence.Influence.get_visual_settings
   influence.Influence.plot_graph_transition
