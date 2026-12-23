Glossary and notation
=====================

.. glossary::

   Robustness and vulnerability
      Robustness describes retained performance under a specified
      disruption. Vulnerability describes the loss. State the baseline
      and the observation time. See :doc:`robustness`.

   Reference population
      The sites or pairs used for comparison. A surviving pair fraction
      and a fraction of originally reachable pairs use different
      denominators. See :ref:`pair counts <structural-scores>`.

   Edge fields
      The mapping from a role to the name of a stored edge attribute.
      The same link can carry a travel time and a passenger limit.
      See the :ref:`edge field table <edge-weight-roles>`.

   Budget
      The permitted cost, number of assets or number of attempts.
      Replacing two links in one swap uses two replacement units.
      See :doc:`rewiring` and :doc:`disruptions`.

   Objective and constraint
      A search compares feasible plans by one objective. A constraint
      can rule out a plan even if it improves that objective.
      See :doc:`portfolios`.

   Detection and response
      A monitor records when a process reaches a site. Intervention
      requires an action, such as blocking contacts. See :doc:`monitoring`.

   Order and size
      A graph with ``n`` nodes and ``m`` edges has order ``n`` and size ``m``.
      A simple undirected graph has :math:`n(n-1)/2` possible pairs.

   Component
      A maximal set of mutually reachable sites. The largest connected
      component (LCC) need not include all surviving nodes. See `Connectivity and reachability <measures.html#connectivity-and-reachability>`__.

   Distance and efficiency
      Distance adds link lengths along a shortest path. Efficiency averages
      reciprocal distances, giving disconnected pairs zero. See `Global efficiency <measures.html#average-inverse-distance>`__.

   Strength and conductance
      Strength weights interactions. Electrical conductance weights the
      Laplacian. Cut conductance measures separation of a set. See
      :ref:`weight roles <edge-weight-roles>` and `cut conductance <measures.html#conductance>`__.

   Spectral radius and algebraic connectivity
      The adjacency spectral radius is the largest eigenvalue magnitude.
      With nonnegative link strengths the largest eigenvalue attains
      that magnitude.
      Algebraic connectivity is the second smallest Laplacian eigenvalue.
      See :doc:`adjacency` and :doc:`laplacian`.

   Capacity and reserve
      Link capacity limits a transfer. A node's capacity limits its load.
      In :doc:`cascades`, :math:`r` is reserve relative to starting load.
      For degree-based sharing, a larger :math:`\beta` sends more load to
      neighbors with higher degree or, with mapped strengths, higher strength.

   Step and event
      A step updates a process once. Several events can occur at the
      same time. Only ``advance`` moves the clock in :doc:`timelines`.

   Recovery
      An SIS recovery restores susceptibility. An SIR recovery gives
      immunity. Infrastructure recovery restores service through
      :doc:`repair or replacement <recovery>`.

   Scenario, trial and run
      A scenario specifies a disruption or event sequence. A trial is one
      realization of that scenario. A simulation run is one trajectory
      before averaging. See :doc:`experiments`.

   Plan and policy
      A plan specifies actions. A policy chooses actions from information
      available at a given event. See :doc:`decisions` and :doc:`monitoring`.
