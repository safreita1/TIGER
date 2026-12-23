.. _graph-tiger-lateral:

Lateral movement API
====================

``graph_tiger.lateral``

``LateralMovement`` estimates the probability of reaching any target
by each step. The :doc:`guide <lateral>` compares fixed and randomly
generated access sets on synthetic graphs.

The method names ``random_node``, ``degree`` and ``pagerank`` correspond to
the original ``rnd_node``, ``id_node`` and ``pr_node``. Both forms work in
the simulation and in timelines.

Prefer a simple ``nx.DiGraph`` to preserve one-way connections.
For :ref:`symmetric connections <lateral-direction>`, a simple
``nx.Graph`` works with fixed account assignments. Automatic placement
treats every node in an undirected graph as a workstation, so
``server_logons`` has no effect.

Use ``credentials={label: {"stored": nodes, "opens": nodes}}`` to
specify the two node collections for each abstract account label.
With ``credentials=None``, each run calls ``place_credentials`` using
the :ref:`hygiene settings <lateral-credentials>`. Supply only labels
and node collections. No passwords or tokens are needed.

For a single run, ``sim_info[t]`` records ``reached`` (zero or one),
``compromised`` (nodes in visit order), ``failed`` (their count),
``status`` (0 for other nodes, 1 for unreached targets and 2 for
visited nodes in graph order) and ``outcome`` (``active``, ``reached``,
``caught`` or ``stuck``). A run can still be active when its step budget
expires. See `Outputs and history <simulations.html#outputs-and-history>`_
for resets and averages.

Use ``{"start": "lateral_movement"}`` in a :ref:`timeline <timeline-results>`
to evaluate a sequence of attacks and defenses or optimize a response.
Set the number of steps with ``advance``. Use ``trials`` for repeated runs
and ``n_jobs`` for CPU workers. See :ref:`lateral-timeline` for a complete
example and :ref:`lateral-lanl` for a comparison of account layouts.

.. raw:: html

   <span id="module-lateral"></span>

.. py:module:: graph_tiger.lateral

.. tiger-api::

   lateral.place_credentials
   lateral.LateralMovement
   lateral.LateralMovement.validate_parameters
   lateral.LateralMovement.reset_simulation
   lateral.LateralMovement.run_step
   lateral.LateralMovement.track_simulation
   lateral.LateralMovement.run_single_sim
   lateral.LateralMovement.get_plot_title
   lateral.LateralMovement.plot_results
   lateral.LateralMovement.get_visual_settings
