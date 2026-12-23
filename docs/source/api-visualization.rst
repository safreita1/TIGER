Visualization API
=================

A sequence of network drawings requires a record of the graph after each
change. To plot a plan, call ``evaluate`` with ``trace='graph'`` and pass
the resulting report to ``plot_timeline``. The indices in ``steps`` start
at zero and refer to events. Several events can occur at the same time.
See :doc:`snapshots` for a three-panel example.

Plot a plan or timeline
-----------------------

.. tiger-api::

   graph_tiger.simulations.plot_timeline

Drawing a simulation
--------------------

For one :doc:`simulation <api-simulations>`, call
``curve = sim.run_single_sim()`` first. Use ``sim.draw_graph(0)`` to
inspect its initial state or ``sim.plot_results(curve)`` to save
the trajectory. Draw individual steps before resetting the simulation.

* :doc:`Layouts and edge bundling <visualization>` explain how positions and link styles are chosen.
* `draw_graph <api-simulations.html#api-simulations-Simulation-draw_graph>`_ draws one step on the current axes.
* `plot_network <api-simulations.html#api-simulations-Simulation-plot_network>`_ saves one snapshot.
* `plot_results <api-simulations.html#api-simulations-Simulation-plot_results>`_ plots the trajectory.
* `create_simulation_gif <api-simulations.html#api-simulations-Simulation-create_simulation_gif>`_ exports a movie or individual frames. Check :doc:`export` for file formats and platform support.
