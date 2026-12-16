.. _iii-simulating-network-processes:

.. _network-processes:

Network simulations
===================

If a passenger forwards a service alert to a friend, can that friend
pass it on in the same round? In the independent cascade model, the
friend must wait until the next round. The alert can travel at most
one link per step.

The same timing rule applies to infections. Start by
:doc:`tracing two rounds of an outbreak <simulations>` on a three-person
network. Then choose a simulation based on what changes at each step.

:doc:`epidemics`
   Follow infections and recoveries. Compare an outbreak in which people
   can be infected again with one in which recovery gives lasting immunity.

:doc:`influence`
   Trace a message through a contact network, model adoption after
   several recommendations, or follow changes in opinion.

:doc:`cascades`
   When a station closes, nearby stations may take on more passengers
   than they can handle. Track which stations overload as demand shifts.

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
   timelines
