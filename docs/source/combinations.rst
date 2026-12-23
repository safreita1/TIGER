.. _combining-measures-policies-and-simulations:

.. _attacks-defenses-and-simulations:

Combining attacks, defenses and simulations
===========================================

A **timeline** lists events in the order they happen. The order matters
because each action changes the conditions for the next event. Two plans
can end with the same network after very different losses of service.

For example, a power outage can stop a pump even when every pipe is
intact. Suppose we can protect one site before the outage and repair two
afterward. To find out whether the town loses water, track service
throughout the outage.

Pass the timeline to ``optimize`` to choose a junction or to ``evaluate``
to test a particular choice. For a simulation with a built-in attack or
defense schedule, the simulation class can return the average curve over
several runs.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _pump-downtime:

From a power outage to a working pump
-------------------------------------

There are two physical links, grid–supply and pump–town. A support
rule says the pump needs the supply after one round of backup. Protect
the town against a direct closure. This leaves the supply exposed.

Suppose the crew inspects and repairs both damaged sites at time four.
Downtime starts when the pump stops serving the town, which can be later
than the power failure.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Time
     - Event
     - What remains in service
   * - 0
     - Protect town, start the support rule, then target supply and town.
     - Town survives the attempt. The pump uses backup power.
   * - 1
     - Finish the first update.
     - The pump still serves town.
   * - 2
     - Finish the second update.
     - The pump stops and both physical links are down.
   * - 4
     - Observe the missing sites and repair both.
     - Both links work again. Two rounds of service were lost.

Here the town has water whenever the pump–town link is present.
The support rule transfers no water. Only the inspection report goes
to the repair policy. The score for
downtime uses the complete history after the run. Each interval takes
the state at its left endpoint, so two events at time four cannot
add a round of downtime.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.Graph([('grid', 'supply'), ('pump', 'town')])
   rule = {'target': 'pump', 'providers': ['supply'], 'delay': 1}
   plan = {'actions': [{'protected_nodes': ['town']}]}

   def repair(missing):
       return [{'repaired_nodes': [site]} for site in missing]

   def downtime(history):
       return sum(b['time'] - a['time'] for a, b in zip(history, history[1:])
                  if not a['graph'].has_edge('pump', 'town'))

   events = [{'decision': 'before'}, {'start': 'coupled', 'dependencies': [rule]},
             {'remove_nodes': ['supply', 'town']}, {'advance': 4},
             {'observe': lambda current: [v for v in graph if v not in current]},
             {'policy': repair, 'budget': 2}]
   result = evaluate(graph, plan, scenarios={'timeline': events}, trace='graph',
                     metrics=['reachable_pairs', 'downtime'], reducers={'downtime': downtime})
   history = result['cases'][0]['trace']
   assert history[2]['blocked'] == ['town']
   assert [row['edges'] for row in history[2:7]] == [1, 1, 0, 0, 0]
   assert result['scores'] == {'reachable_pairs': 2, 'downtime': 2}
   print(result['scores'])

The physical network has just two reachable pairs even when fully
restored. Water cannot travel along the support rule. For an inspection at time two, change ``advance`` to 2. Update the
edge-count check to compare ``history[2:5]`` with ``[1, 1, 0]`` and
the expected downtime to zero. Both pairs are still connected at the end. The :doc:`supply study <study-supply>`
asks which repair should come first when the crew can do only one at a time.

.. _choosing-a-call-for-a-combined-experiment:

Here we chose the protected site in advance and used ``evaluate`` to
measure the outcome. When several sites are eligible, ``optimize``
can compare the choices at the same decision point. The next example
also varies the time between protection and an attack.

.. _a-complete-example:

Protecting a node during an SIS outbreak
----------------------------------------

During an outbreak you can protect one site after two rounds of
transmission. An attacker targets two nodes by degree, either immediately
after protection or two rounds later. Which site should you guard if
you want the most pairs to stay connected?

Each timing defines a **scenario**. A **trial** repeats the scenario
with a new random draw. TIGER runs each scenario three times and picks
the node that keeps the most pairs connected on average across the six
trials. The example also reports the mean of the six individual infection
peaks. Infection alone leaves the sites and links in place, so attack
timing can affect infections even when the final pair counts agree.

The graph has two four-node groups joined by a path through two more
sites. Infection starts at node 0. In each round an infected node can
infect a neighbor with probability ``b=0.4`` and recover with probability
``d=0.2``. Protection starts at round two. With zero delay the attack
follows immediately. With a delay of two it occurs at round four.
Advancing another ``4 - delay`` rounds brings both cases to round six.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   graph = nx.barbell_graph(4, 2)
   cases = []
   for delay in (0, 2):
       events = [{'start': 'SIS', 'infected': [0], 'b': 0.4, 'd': 0.2},
                 {'advance': 2}, {'decision': 'harden'}, {'advance': delay},
                 {'attack': 'id_node', 'budget': 2}, {'advance': 4 - delay}]
       cases.append({'timeline': events})

   settings = dict(scenarios=cases, aggregate='mean', trials=3, seed=29, n_jobs=2)
   plan = optimize(graph, 'protect_node', 1, 'reachable_pairs', 'maximize',
                   at='harden', method='joint', spend='exact', **settings)
   report = evaluate(graph, plan, metrics=['reachable_pairs', 'peak_infected'],
                     trace=True, **settings)
   assert report['scores']['reachable_pairs'] == plan['after']
   trial = report['cases'][0]['trials'][0]
   attack = next(row for row in trial['trace'] if 'attack' in row['event'])
   print(plan['actions'], report['scores'], attack['failed'], attack['blocked'])

The attack targets sites 3 and 6, where the two groups meet the path.
Protecting 3 blocks one removal and leaves 6 to fail. The six sites
on one side contribute 6 × 5 / 2 = 15 reachable pairs. The three on
the other side contribute three more. That explains the score of
**18**. Protecting 6 gives the same pair count by symmetry.

The infection peak can still differ across trials. For example,
a mean peak of 5.67 means the six individual peak counts sum to
34. They need not occur in the same round.

When the same action has different effects
------------------------------------------

Guarding a site blocks its removal. It can still transmit infection.
To interrupt transmission while keeping a route open, use
``blocked_nodes`` or ``blocked_edges``. Check both the number of connected
pairs and the peak infection count before deciding which action to take.

A timeline can start one process. Attach support rules or a solver to
that start if the system depends on another service. The plan has one
decision slot. Separate observations and policy events allow later
responses. Use :doc:`timelines` for the event schema and model restrictions.

To see which sites failed and which remained open, compare
:doc:`drawings of the network <visualization>` before and after the attack.

.. rst-class:: practice

   **Practice**  :doc:`Comparing attack and defense strategies <tutorial-protection>` · :doc:`Scheduling interventions <tutorial-response>` · :doc:`Modeling network dependencies <tutorial-dependencies>`
