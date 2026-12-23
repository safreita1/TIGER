Interdependent networks
=======================

A **dependency** means that a site needs another site’s service to keep
operating. A dependency can transmit a failure between networks even when
no traffic crosses between them.

For example, a pump needs power, but water cannot travel along a power
line. Represent the power supply separately from the pipes that carry
water.

.. _support-loss:

.. _when-one-service-depends-on-another:

.. _dependencies-between-networks:

Coupled networks and support rules
----------------------------------

A pumping station can keep operating on backup power for one round.
A neighborhood needs the pump to remain online. Label sites by layer
when identifiers overlap. Keep support rules separate from travel links
so a power connection never becomes a shortcut for water.

A **provider** supplies a service and the **target** needs it.
For the pump, ``providers=[power]`` names the electrical supply and
``delay=1`` allows one full round without it. The district needs the
pump and has no such grace period.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   power, pump, district = ('power', 1), ('water', 1), ('water', 2)
   graph = nx.Graph([(pump, district)])
   graph.add_node(power)
   rules = [dict(target=pump, providers=[power], delay=1),
            dict(target=district, providers=[pump])]
   events = [dict(start='coupled', dependencies=rules),
             dict(remove_nodes=[power]), dict(advance=3)]
   report = evaluate(graph, metrics='reachable_pairs', scenarios=dict(timeline=events), trace=True)
   assert [e['failed'] for e in report['cases'][0]['trace']] == [[], [power], [], [pump], [district]]

The five trace entries record initialization, the power cut and three
rounds. Each ``failed`` list contains only new failures. The pump survives
round one on backup, fails in round two and leaves the district without
support in round three.

All rules read the operating sites at the beginning of a round. Failures
take effect together at its end. A rule needs one live provider by default.
List the providers to count each one equally. For unequal contributions,
map each provider to its supply and set ``minimum`` to the required total.
A supply equal to the minimum is sufficient. TIGER compares the sum of
the providers' contributions with the minimum before rounding. This
keeps a fractional shortfall visible even when the total is large.
Every rule on the same target must hold. A full round
with enough supply resets the delay. Restoration requires a repair action.
Protection blocks explicit outages. It does not supply missing inputs.

For example, two suppliers can contribute three units and two units.
With a minimum of three, losing the smaller one leaves exactly enough.
Losing the larger one starts the delay. Restoring supply after the pump
has already failed does not restart it. Include a separate pump repair.
The :doc:`repair comparison <study-supply>` varies the crew’s arrival time.

A live provider may still be unable to deliver enough water. When
supply depends on the remaining routes, calculate it again each round.

Pass ``solver=solve`` on the start event. TIGER
calls ``solve(graph_copy, round_number)`` before each advance, starting at
round one. Return a dictionary with optional ``failed_nodes``, ``failed_edges``
and finite scalar ``outcomes``. The latest result is available with a
``solver_`` prefix. A solver sees the pre-round graph, while the trace
stores the post-round graph. Advance once more to recalculate after a repair.

For a simple flow calculation, suppose every link on a four-site ring has
three lanes. Assume each lane carries one unit of traffic per round.
The solver finds the maximum flow from 0 to 2 before and after we close
link 0–1. TIGER prefixes the returned name ``flow`` with ``solver_``.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   def solve(graph, step):
       value = nx.maximum_flow_value(graph, 0, 2, capacity='lanes')
       return {'outcomes': {'flow': value}}

   graph = nx.cycle_graph(4)
   nx.set_edge_attributes(graph, 3, 'lanes')
   events = [dict(start='coupled', solver=solve), dict(advance=1),
             dict(remove_edges=[(0, 1)]), dict(advance=1)]
   report = evaluate(graph, metrics='solver_flow', scenarios=dict(timeline=events))
   assert report['scores']['solver_flow'] == 3

At first, two routes each carry three units. Losing link 0–1 leaves
only the route through site 3, so the second flow bound is three. For pressure or electrical redispatch, connect
a domain solver with the appropriate physical equations and units.
Keep callbacks deterministic for replay. Use a fixed horizon for coupled
runs because support delays can change the next outcome on an unchanged graph.

A delay between a supply failure and a service outage gives a crew time to
act. :doc:`Intervention planning <decisions>` distinguishes choices made
in advance from those that can wait for an observation.

.. rst-class:: practice

   **Practice**  :doc:`Modeling network dependencies <tutorial-dependencies>`
