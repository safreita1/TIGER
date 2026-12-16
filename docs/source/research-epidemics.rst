Epidemic spreading
==================

Recovery restores susceptibility in SIS and gives immunity in SIR. A
deterministic example isolates the effect of that difference.

Start with a single infection at one end of a path. With transmission and
recovery both certain, the source recovers as its neighbor becomes
infected. At the next update SIS permits reinfection. SIR keeps the source
immune.

The simulation updates all states after processing the contacts for a
round. A person infected in that round first transmits in the following
one. Use the timeline's ``infected_count`` for both models. The direct SIR
curve counts recoveries, so testing it against an infected count would
give a different answer even with the correct update.

Recovery and reinfection
------------------------

On a five-person path, infect the center and follow four updates. The SIS
infected counts are 1, 2, 3, 2, 3 including time zero. In SIR the counts
are 1, 2, 2, 0, 0. The difference first appears when infection can return
to the center.

For a stochastic check, put one susceptible person between two infectious
neighbors. With transmission probability 0.4 and recovery probability
0.3, the probability of infection is one minus the chance of avoiding
both exposures. The expected infected count after one step is

.. math::

   2(1-0.3) + 1-(1-0.4)^2 = 2.04.

The regression compares the average over 512 trials with 2.04 infections
and 0.6 recoveries, allowing absolute errors of 0.15 and 0.13 respectively.
This checks :doc:`TIGER's discrete steps <epidemics>`. The
`published epidemic threshold <https://arxiv.org/abs/cond-mat/0010317>`_
concerns a different time model and network ensemble.

From a source checkout, run the focused checks with

.. code-block:: console

   python -m pytest tests/reproduction/epidemic
