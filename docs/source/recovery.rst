Repair and recovery
===================

**Recovery** describes how service returns after a disruption. The time
spent without service depends on when repairs take effect, even if every
repair plan eventually restores the same network.

Consider two crews that both finish by round four. One arrives while the
pump is still running on backup power. The other has to restart the pump,
leaving customers without service for two rounds.

Returning failed assets to service
----------------------------------

Use ``repaired_nodes`` for sites. A restored site recovers its links
to operating neighbors unless a link also failed separately. Use
``repaired`` for a failed link once both endpoints are available.
A new construction action cannot replace an explicit repair.

On the line 0–1–2, fail link 0–1 first and station 1 second. Repair
the station before the link. Use ``trace='graph'`` to count the links
after each event.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   events = [{'remove_edges': [(0, 1)]}, {'remove_nodes': [1]},
             {'actions': [{'repaired_nodes': [1]}]}, {'actions': [{'repaired': [(0, 1)]}]}]
   report = evaluate(nx.path_graph(3), scenarios={'timeline': events},
                     metrics='reachable_pairs', trace='graph')
   links = [len(step['graph'].edges) for step in report['cases'][0]['trace']]
   print(links)
   assert links == [1, 0, 1, 2]

The working link counts are 1, 0, 1 and 2. Repairing site 1 restores link 1–2. Link 0–1 needs a separate repair.

Counting downtime
-----------------

For consecutive observations multiply the service shortfall after each
event by the time until the next event. Actions at the same time add
zero duration. Summing these contributions distinguishes a brief
interruption from an extended one. The :doc:`supply study <study-supply>`
shows why counting events instead of elapsed rounds would be misleading.

For a pump with one round of backup, removing its supplier at time
zero leaves the pump running through the first update. It stops at
time two. Repair at time four costs two rounds of service. Repair at
time two costs zero elapsed rounds even though a failure appears in
the log. The :ref:`pump example <pump-downtime>` puts the outage,
inspection and repair on one timeline so you can check the timestamps.

For partial service, record the requests received and filled in each
interval. The :ref:`recovery calculation <service-history-example>`
compares the time above a target with the fraction of requests left
unserved.

.. rst-class:: practice

   **Practice**  :doc:`Scheduling interventions <tutorial-response>` · :doc:`Modeling network dependencies <tutorial-dependencies>`
