.. _iii-simulating-network-processes:

.. _network-processes:

Network simulations
===================

A **network simulation** tracks how the state of each node changes over
time. The network determines which nodes can interact. The model
determines how those interactions change a node’s state and when the
change takes effect.

In a synchronous update, all nodes use the state at the start of the step.
An infection acquired during this step can spread only in a later step.
Start by :doc:`tracing two rounds of an outbreak <simulations>`, then
compare the rules below.

:doc:`epidemics`
   Follow infections and recoveries. Compare an outbreak in which people
   can be infected again with one in which recovery gives lasting immunity.

:doc:`influence`
   Trace a message through a contact network, model adoption after
   several recommendations, or follow changes in opinion.

:doc:`cascades`
   When a station closes, nearby stations may take on more passengers
   than they can handle. Track which stations overload as demand shifts.

:doc:`lateral`
   Estimate how often a process reaches a target when each move
   requires both a network connection and access through an account.

:doc:`attacks`
   Measure the damage after each removal. Compare a fixed list of
   targets with one that changes as the network shrinks.

:doc:`defenses`
   Protect stations before a disruption or add links afterward.
   Measure how many destinations remain reachable as the network changes.

To test when to intervene, use :doc:`timelines`. For example, compare
protecting a station before a disruption with repairing it afterward.

.. toctree::
   :maxdepth: 1
   :hidden:

   simulations
   epidemics
   influence
   lateral
   timelines
