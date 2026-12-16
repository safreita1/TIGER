Running a simulation
====================

An infection starts at one end of a three-person chain. Suppose every
contact transmits and nobody recovers. At the first update only the
middle person can catch it. The person at the other end becomes infected
at the second update. If all three were infected after the first update,
the model would be using new infections too soon.

A **step** updates the simulation once. Its duration depends on the model.
A **susceptible** person is someone who can catch the infection.
In each step, every infected person can transmit to each susceptible
neighbor. A **run** follows the process from the initial
state through all the requested steps. In the
susceptible–infected–susceptible (SIS) model, a person can catch the infection again after
recovering. Here, ``b=1`` makes transmission certain on each contact and
``d=0`` prevents recovery.

A **timeline** lists the events in order. Start with person 0 infected,
then use ``advance`` to run two steps. Set ``trace=True`` to keep the
initial infection count and the count after each step. With one scenario,
``cases[0]`` is its report. Each item in its ``trace`` records one observation.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   events = [{'start': 'SIS', 'infected': [0], 'b': 1, 'd': 0}, {'advance': 2}]
   report = evaluate(nx.path_graph(3), scenarios={'timeline': events},
                     metrics='infected_count', trace=True)
   counts = [frame['outcomes']['infected_count'] for frame in report['cases'][0]['trace']]
   print(counts)
   assert counts == [1, 2, 3]

The result is ``[1, 2, 3]``. Each count includes people who were already
infected. The first entry records time zero, before anyone transmits.

.. _reproducibility-section-4:

.. raw:: html

   <span id="section-4"></span>

Outputs and history
-------------------

Now lower the chance of transmission to one half per contact.
The sequence of counts in one run is its **trajectory**. Suppose
two runs give ``[1, 2, 3]`` and ``[1, 1, 2]``. Averaging the counts
at each step gives the **mean trajectory** ``[1, 1.5, 2.5]``.
The last number averages three infections in one run and two in
the other. It tells us how many people are infected on average,
but cannot tell us who caught the infection.

When the same rules apply throughout, use a simulation class such
as ``Diffusion``. Choose the call based on what you need to keep.

* ``run_single_sim()`` returns one trajectory. Inspect ``sim_info[t]``
  for the state at step ``t``. The model keeps its final state. Use ``reset_simulation()`` to start a fresh run.
* ``run_simulation()`` returns the average at each step across the
  requested runs. It resets the model after each run, including the
  last, so save individual histories with the first method.

Both curves include the starting value. What that value counts
depends on the model. In the next example, the same three people
start with one infection and no recoveries.

What does recovery change? :doc:`Compare reinfection with lasting immunity <epidemics>`.

.. rst-class:: practice

   **Practice**  :doc:`Simulating epidemics <tutorial-epidemic>` · :doc:`Simulating information diffusion <tutorial-messages>` · :doc:`Simulating cascading failures <tutorial-cascades>`
