.. _graph-tiger-simulations:

Simulations API
===============

``graph_tiger.simulations``

A single run records one possible sequence of events. Averaging several
runs estimates the typical outcome at each step. Model classes,
``simulate`` and ``evaluate`` use the same trial mean. An integral mean of
integer counts stays exact, even above the precision of a float. An
undefined observation or a mix of positive and negative infinities
gives ``None`` at that step. Standard errors require at least two trials
and a finite mean.

Use :ref:`tiger.simulate <simulation-names>` for the mean curve and
final score. Set ``keep_trials=True`` to inspect each trajectory with
``result.trial(i).history()``. See :ref:`trial-replay` to repeat a run.
The model classes accept the same descriptive names for model settings,
including ``trials`` for ``runs``.

Call ``run_single_sim()`` to inspect one realization. Read its
``sim_info`` before resetting. Use ``run_simulation()`` for a mean curve.
It resets the state after every run, including the last. See
`output conventions <simulations.html#outputs-and-history>`_ and
:ref:`worker-settings`.

For ``Attack`` and ``Defense``, ``sim_info[t]["failed"]`` counts failed
assets. The lists ``failed_nodes`` and ``failed_edges`` identify them.
A surviving node outside the largest component appears in
``disconnected_nodes``. For example, removing the middle node of a
five-node path leaves two pairs of operating nodes. Only one node has
failed. In a tie, TIGER selects the component containing the first
surviving node in graph order among the tied components.

To reuse a graph across runs, call ``prepare_graph``
(for example, ``Diffusion.prepare_graph(graph)``) and pass the result to
the constructor, ``tiger.simulate`` or ``tiger.get_simulations``. Use the
original NetworkX graph for measures, attacks, defenses, evaluation and
optimization. The :doc:`parallel simulation tutorial <tutorial-workers>`
checks that the results agree across worker counts.

Use ``recalculate=True`` to update a :ref:`degree or betweenness
ranking <named-policies>` after each selection. It applies to the
attack in ``Attack`` and ``Cascading``, the protection policy in
``Defense``, and the intervention method in ``Diffusion``. In a
:doc:`timeline <timelines>`, set it separately on each event.

In standalone simulations, supply ``edge_attributes`` only when the
defense adds or rewires links. For a timeline, supply them once to
``evaluate`` or ``optimize`` so later events can use them.

Use a collection for the initial nodes, even for a single label.
For example, ``seeds=["AB"]`` activates one node in an influence model.
Use ``infected=["AB"]`` to start an epidemic at that node in a timeline.

Choosing the scale of a simulation curve
----------------------------------------

On a three-node path, losing the middle node leaves two isolated nodes.
The largest component has size one, half the surviving population and
one third of the original population. Choose the denominator that answers
your question before averaging runs.

Here ``degree`` targets the highest-degree site, the middle one.
The first run divides component size by the surviving population.
The second measures the diameter in travel time. Each link takes two
minutes, and we allow up to four minutes per link for the comparison.

.. code-block:: python

   import networkx as nx
   from graph_tiger.attacks import Attack

   graph = nx.path_graph(3)
   nx.set_edge_attributes(graph, 2, "minutes")
   sim = Attack(graph, steps=1, attack="degree", normalized=True)
   assert sim.run_single_sim() == [1, 0.5]

   options = {"diameter": {"normalized": True, "weight_bound": 4, "raw": True}}
   sim = Attack(graph, steps=1, attack="degree", edge_fields={"distance": "minutes"},
                robust_measure=options)
   assert sim.run_single_sim() == [0.5, None]

The intact path takes four minutes. Its reference is two links at four
minutes each. After the failure, diameter is undefined. A mean curve
keeps ``None`` at a step if any run has an undefined observation.

* ``Attack``, ``Defense`` and the Motter–Lai, local load sharing and legacy
  cascades use ``robust_measure``. Pass ``normalized``, ``weight_bound``,
  ``ideal_efficiency`` and ``raw`` directly or put them under that key in
  ``measure_options``. Supply each setting once. See :ref:`measure-normalization`
  for the supported combinations. Set ``raw=True`` to keep full precision
  before averaging. Use ``edge_attributes`` for the mapped values of new links.
* Crucitti reports network efficiency over surviving pairs. With
  ``normalized=True``, supply a positive ``ideal_efficiency`` in the same
  units. The ratio can exceed one if the chosen reference is lower.
* Diffusion and influence return counts by default. With ``normalized=True``,
  they divide the infected (SIS), recovered (SIR), active or tracked-state
  count by the initial population. With no nodes, the count is zero and
  the fraction is undefined (``None``). On a timeline, fractions use the
  population still operating at the time of observation.
  Use ``evaluate`` with a timeline to score structural measures alongside
  these outcomes.
* :doc:`Lateral movement <api-lateral>` returns an indicator of whether a
  target has been reached by each step. Its mean is already a probability.
  Use :ref:`a timeline <lateral-timeline>` to combine this indicator with
  structural measures, attacks and defenses.

Built-in plots convert ordinary component sizes and counts to fractions
of the original population. They leave normalized curves unchanged.

.. raw:: html

   <span id="module-simulations"></span>

.. py:module:: graph_tiger.simulations

.. tiger-api::

   simulations.Simulation
   simulations.Simulation.prepare_graph
   simulations.Simulation.sparse_graph
   simulations.Simulation.begin_reset
   simulations.Simulation.get_random_seed
   simulations.Simulation.child_class
   simulations.Simulation.get_graph_coordinates
   simulations.Simulation.plot_results
   simulations.Simulation.get_plot_title
   simulations.Simulation.plot_graph_transition
   simulations.Simulation.get_visual_settings
   simulations.Simulation.draw_graph
   simulations.Simulation.plot_network
   simulations.Simulation.create_simulation_gif
   simulations.Simulation.run_simulation
   simulations.Simulation.reset_simulation
   simulations.Simulation.run_single_sim
   simulations.Simulation.get_effective_strength

For event snapshots, see :doc:`api-visualization`.
