Monitoring and adaptive response
================================

A **monitor** records when a process reaches a chosen node without
changing the process itself. A good location depends on whether early
detection matters most on average or for the hardest source to detect.

Suppose an infection starts at either end of a five-site line and moves
one link per round. A monitor at an endpoint detects one source
immediately and the other after four rounds. The middle site detects
either source after two rounds.

Number the sites 0 through 4. Give each endpoint an equal chance of
being the source. Place the monitor before the outbreak, set transmission
to certain and recovery to zero, and watch for four rounds. A miss costs
five rounds so that it scores worse than even the latest detection.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   for site in [0, 2]:
       delays = []
       for source in [0, 4]:
           plan = {'actions': [{'monitors': [site]}]}
           events = [{'decision': 'place'}, {'start': 'SIR', 'infected': [source], 'b': 1, 'd': 0},
                     {'advance': 4}]
           score = evaluate(nx.path_graph(5), plan, scenarios={'timeline': events},
                            metrics='detection_delay', measure_options={'detection_delay': {'miss': 5}})
           delays.append(score['scores']['detection_delay'])
       print(site, delays)
       assert delays == ([0, 4] if site == 0 else [2, 2])

Both monitors average two rounds. The central monitor halves the longest wait. With a three-round horizon the endpoint misses the more distant source.
The miss penalty of five would then give endpoint scores ``[0, 5]``.

What does a missed detection cost?
----------------------------------

Choose an observation horizon and record misses separately. For
``detection_delay`` supply a finite ``miss`` penalty in ``measure_options``.
A value beyond the horizon makes an undetected event worse than any
observed delay. Compare both the average score and the least favorable
source in the :doc:`monitoring study <study-monitoring>`.

Responding to an observation
----------------------------

An ``observe`` callback receives the current graph. Pass only the
information available to the operator. A following ``policy`` event
receives that observation and returns proposed actions within its
budget. To make another decision, observe again. Installing a monitor
records detection time. It does not automatically schedule a response.

A fixed instruction to repair link 0–1 is useful only where that link
failed. A policy that repairs the first missing link can return a
different action on the next trial. Keep the rule and its budget
fixed across trials, then inspect what the rule selected in each one.
The :doc:`response exercise <tutorial-response>` runs both an observation
and a repair on each of ten outages.

Two crews may restore the same links at different times. To compare
their responses, :doc:`measure how long service was interrupted <recovery>`.

.. rst-class:: practice

   **Practice**  :doc:`Scheduling interventions <tutorial-response>`
