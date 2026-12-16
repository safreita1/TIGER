Running a simulation
====================

A **run** follows a process from an initial state through a sequence of
updates. Each **step** applies the model’s update rule once. In a
synchronous model, all changes in one step take effect together.

In the susceptible–infected–susceptible (SIS) model, a **susceptible**
person can catch the infection from an infected neighbor. An infected
person can recover and become susceptible again.

To see how timing works, start an infection at one end of a three-person
chain. Set ``b=1`` so transmission is certain on every contact and ``d=0``
so nobody recovers. Only the middle person can catch the infection at the
first update. The person at the other end becomes infected at the second.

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

Whether a recovered person can become infected again determines
:doc:`which epidemic model to use <epidemics>`.

.. rst-class:: practice

   **Practice**  :doc:`Simulating epidemics <tutorial-epidemic>` · :doc:`Simulating information diffusion <tutorial-messages>` · :doc:`Simulating cascading failures <tutorial-cascades>`
