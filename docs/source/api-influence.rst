.. _graph-tiger-influence:

Information diffusion API
=========================

``graph_tiger.influence``

``Influence`` models adoption, competition and changes in opinion. The :doc:`update rules <influence>` explain how each model uses the initial state. One voter step updates a single node. The other models update a whole round.

For independent cascade and linear threshold, list the initial
adopters in ``seeds``. The default is an empty set. For linear threshold,
give every node a positive ``threshold`` attribute or pass a positive
common threshold.

For the voter model, assign an opinion to every node in ``initial_state``.
For competition, give each message a disjoint set of starting sites in
``message_seeds``. Use ``tracked_state`` to choose which opinion or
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
