.. _choosing-investments-under-a-budget:

Budget-constrained optimization
===============================

A new bypass can shorten a trip without giving everyone a seat.
First check how many passengers would benefit from one new link.
Then compare the bypass with other projects that fit the same budget.

.. _weighted-plans:

.. _weights-outages-and-replay:

.. _edge-weights-with-edge-fields:

Adding a link to carry more passengers
--------------------------------------

Six passengers want to travel from A to C. The train from A to B takes
two minutes and has three seats. From B to C it takes three minutes and
has five seats. Would a one-minute direct train with five seats help?

Use separate traffic counts as interaction strengths. Assume eight
passengers on A–B, four on B–C and six on the proposed A–C link over
a reference period. These counts describe usage across departures.
Seats limit how many people can board a single departure.

Use the :ref:`edge_fields options <edge-weight-roles>` to assign a role to
each attribute. Here ``diameter`` uses travel times, ``delivered`` uses travel
times and seats, and ``spectral_radius`` uses passenger counts.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.measures import run_measure
   from graph_tiger.optimization import optimize

   graph = nx.Graph()
   graph.add_edge("A", "B", minutes=2, traffic=8, seats=3)
   graph.add_edge("B", "C", minutes=3, traffic=4, seats=5)
   fields = {"distance": "minutes", "strength": "traffic", "capacity": "seats"}
   assert run_measure(graph, "diameter", edge_fields={"distance": "minutes"}) == 5

   options = {"delivered": {"trips": [("A", "C", 6)]}}
   metrics = ["diameter", "delivered", "spectral_radius"]
   result = evaluate(graph, edge_fields=fields, metrics=metrics, measure_options=options)
   assert result["scores"]["delivered"] == 3

   plan = optimize(graph, "add_edge", 1, "delivered", "maximize",
                   edge_fields=fields, measure_options=options,
                   edge_attributes={"minutes": 1, "traffic": 6, "seats": 5})
   replay = evaluate(graph, plan, metrics=metrics, measure_options=options)
   assert replay["scores"]["delivered"] == plan["after"] == 5
   print("Before the bypass", result["scores"])
   print("After the bypass", replay["scores"])

Before the addition, the trip takes five minutes and the first link
limits delivery to three passengers. A faster direct link carries five.
``delivered`` assigns this trip to one shortest route. The sixth passenger
does not take the slower train via B.
To check the diameter after the addition, compare the shortest times
for all three pairs. A–C takes one minute, A–B takes two and B–C
takes three. The diameter falls from five minutes to three. The spectral radius rises from about **8.94 to 12.15**. It uses
traffic on both graphs. A higher score indicates stronger interactions,
even though one passenger still lacks a seat.

**Adding a link by hand.** Supply one dictionary per new link in
``attributes``. The bypass in this example is
``{'added': [('A', 'C')], 'attributes': [{'minutes': 1, 'traffic': 6, 'seats': 5}]}``.

**Replaying the plan.** The optimizer saves the chosen link’s attributes
and the ``edge_fields`` mapping. The second call to ``evaluate`` uses that
mapping automatically and returns it with the scores.
Changing that mapping, an active input value, or the node order invalidates
the plan. Use the same scenarios when comparing the plans.

Comparing projects with different costs
----------------------------------------

Suppose a bypass costs three units and two upgrades cost one and
two units respectively. With a budget of three you can build the
bypass or buy both upgrades. Compare the passengers served by each
combination in the :doc:`investment tutorial <tutorial-investments>`.

Use ``action='portfolio'`` and give each project in ``candidates`` an
integer ``cost``. Use ``method='joint'`` to select projects together.
A service requirement such as ``floors={'delivered': 4}`` rules out
plans that serve fewer than four passengers in any scenario. Among
the remaining plans, maximize the number served.

For individually priced edge edits, use ``budget_unit='cost'`` and
map the cost attribute. Check ``spent`` and ``remaining``. If you require
exact spending, distinguish an infeasible budget from a search that
stopped before it checked all the possibilities.

If ten sites could each receive one of several upgrades, checking
every affordable combination becomes expensive. Which evaluations
can you :doc:`avoid or speed up <acceleration>`?

.. rst-class:: practice

   **Practice**  :doc:`Optimizing under constraints <tutorial-investments>`
