.. _choosing-a-tiger-interface:

Choosing a function
===================

Use a measure to describe the current graph, evaluation to score a
proposed change and optimization to choose among changes. The same measure
can serve all three purposes.

A town can add one link to the line **0 – 1 – 2 – 3 – 4**. Count each
link as one hop. Passengers always take the route with the fewest hops.

* **How long is the longest trip?** Use `run_measure
  <api-measures.html#api-measures-run_measure>`_ for a single score.
  Here ``diameter`` gives the largest hop count across all pairs.
* **What would a link from 0 to 2 change?** Use `evaluate
  <api-plans.html#graph_tiger.evaluation.evaluate>`_ to score
  that proposal. Check both the diameter
  and the number of bridges. A bridge is a link whose removal splits
  a connected group.
* **Which link would shorten the longest trip the most?** Use
  `optimize <api-plans.html#graph_tiger.optimization.optimize>`_ to
  search for a link. Pass the returned plan to ``evaluate`` to check
  the same two scores.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   rail = nx.path_graph(5)
   print(run_measure(rail, 'diameter'))

   scores = ['diameter', 'bridges']
   proposal = {'actions': [{'added': [(0, 2)]}]}
   print(evaluate(rail, proposal, metrics=scores)['scores'])

   plan = optimize(rail, 'add_edge', 1, 'diameter', 'minimize')
   print(plan['actions'])
   print(evaluate(rail, plan, metrics=scores)['scores'])

The longest trip takes four hops on the original line. Adding 0–2
cuts it to three, but losing either 2–3 or 3–4 still divides the line.
TIGER chooses 0–4. Closing the ring brings the longest trip down to
two hops and leaves no bridges.

The search used only the diameter. Counting bridges reveals a second
benefit of the chosen link. To see how a proposal holds up when a
station closes, see :doc:`evaluation`.
