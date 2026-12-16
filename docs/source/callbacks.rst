Extending TIGER
===============

A **custom measure** is a function that scores the graph using a
definition of service specific to your application. For example, access to
one critical destination can matter more than the total number of
connected pairs.

Station 0 serves a hospital. If the station closes, even a large
connected group elsewhere cannot reach the hospital by train. Count
the stations that can reach station 0, including the station itself.
Return zero if it closes.

On a five-station line, station 1 is about to close. Which of two new
links would keep the hospital accessible? Pass the same function to
``optimize`` and ``evaluate``. Its name becomes the key in ``scores``.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   def hospital_access(graph):
       return len(nx.node_connected_component(graph, 0)) if 0 in graph else 0

   rail = nx.path_graph(5)
   closure = {'remove_nodes': [1]}
   plan = optimize(rail, 'add_edge', 1, hospital_access, 'maximize',
                   candidates=[(0, 2), (1, 4)], scenarios=closure)
   result = evaluate(rail, plan, scenarios=closure, metrics=hospital_access)
   assert result['scores']['hospital_access'] == 4

Without construction, only station 0 can reach the hospital.
The link from 0 to 2 keeps stations 0, 2, 3 and 4 together, raising
the score from **one to four**. The alternative link from 1 to 4
disappears with station 1. Limiting ``candidates`` keeps the search inside the construction
options. A graph score cannot tell how long access was interrupted.

Which function receives which information?
------------------------------------------

Choose a function by the point at which TIGER needs its answer.
The hospital score reads the graph after a closure. To decide where to
send a repair crew, the function needs the information gathered during
the inspection. To count hours without access, it needs the whole run.

* **New link.** Supply ``edge_attributes(u, v)`` to return the attributes
  of a proposed edge before it is scored. Include every mapped field.
  See :doc:`additions`.
* **Failure.** A fragility function maps an asset and its exposure to a
  probability in [0, 1]. See :doc:`hazards` for the sampling step.
* **Response.** An observation reads the current graph. The policy uses
  the saved observation to return a list of actions within the event
  budget. See :doc:`tutorial-response`.
* **Service.** A solver reads the state before a coupled update and
  returns its changes and measurements. See :doc:`dependencies` for the
  input and return dictionaries.
* **History.** A reducer reads one trial's event history and returns a
  scalar. :doc:`tutorial-dependencies` integrates the duration of a pump
  outage across different event times.

Keep callbacks independent of shared mutable state. Test the function
on an intact graph, a disconnected graph and a missing target before
using it to rank plans.

A graph callback sees one state. A history reducer sees the sequence
for a single trial. Use the former for access to the hospital now and
the latter for hours without access. The :doc:`pump example <combinations>`
shows how to multiply each interval by its service loss before summing.

Events within a trial must run in order. Independent trials can :doc:`run
in parallel <parallelism>`, even when each trial uses the same callback.

.. rst-class:: practice

   **Practice**  :doc:`Scheduling interventions <tutorial-response>` · :doc:`Modeling network dependencies <tutorial-dependencies>`
