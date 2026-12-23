Simulating epidemics
====================

Recovery changes the course of an epidemic by determining who can be
infected again. In the susceptible–infected–susceptible (**SIS**) model, a
recovered person becomes susceptible again. In the
susceptible–infected–recovered (**SIR**) model, recovery gives immunity
for the rest of the run.

Compare these rules on the same contact graph. Then vary the probability
of transmission across contacts during an outbreak.

.. rst-class:: lesson-start

About 15 minutes · Builds on :doc:`Assigning weights to links <tutorial-weights>`

.. _plan-06:

.. _run-an-epidemic-comparison:

Compare SIS and SIR outbreaks
-----------------------------

Start with 72 people on a ring with four contacts each.
Rewiring with probability 0.12 introduces longer-range
contacts. The graph seed fixes this network, and the simulation seed
controls the random events on it. Set ``c`` to the initial infected
fraction, ``b`` to the transmission probability per infectious contact
and ``d`` to the recovery probability per round.

In SIS, recovery restores susceptibility. In SIR, recovery gives
immunity. Both trajectories include time zero and 25 updates. The
first comparison averages ten runs of each model. With ``c=0.06``,
rounding down 72 × 0.06 gives four initial infections. The endpoints
count people **infected at** round 25 for SIS and people **recovered by**
round 25 for SIR.

To compare the same outcome, start both models with person 0 infected.
Record current infections after every update, including time zero. In the
first round, only direct contacts of person 0 can acquire the infection.
Newly infected neighbors must wait for the second round to pass it on.
Compare the mean curve across ten runs with the first run.

A new link can improve connectivity while giving an infection another
route. In the final experiment, the expression ``u // 12`` assigns person
``u`` to a group of 12. Transmission probability per contact is 12% within
a group and 4% between groups. Map the ``risk`` attribute to
``probability`` and omit the global ``b``.

Start with person 0 infected. After five SIS rounds, one scenario uses the
``add_edge_preferential`` defense to connect two low-degree sites. The new
contact has a 4% transmission probability. The other scenario keeps the
original graph. Both run for another 20 rounds with the same trial count
and seed.

Compare ``prevalence`` across the two printed rows. It is the mean
fraction infected at round 25. For ``peak_infected``, find the highest
infected count in each trial and then average those ten peaks. The
standard error for each mean is the trial sample standard deviation
divided by the square root of ten. A lower mean in ten trials alone
does not establish a protective effect. Repeat with more trials and
fresh seeds before drawing a conclusion.

Run ``python 06_process.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/06_process.py
   :language: python

:download:`Download 06_process.py <../../examples/06_process.py>`

.. figure:: _static/lessons/infections.svg
   :alt: Ten-run means and one realization for SIS and SIR, both measured by current infections.
   :align: center

   Each process begins with one infection. Solid lines show the mean.
   Dashed lines follow one run from the same starting site.

Checking the result
-------------------

In the recorded run the first two lines give 9.7 current infections in
SIS and 17.9 recoveries in SIR. Comparing those numbers would mix two
outcomes. Open ``infections.png``. Both curves use the
same timeline metric, the number currently infected. Solid lines show
the ten-run means and dashed lines show the first realization.
The timeline starts with one infected person in both models.

In the last comparison, mean prevalence at round 25 was about 4.6%
without the extra link and 2.5% with it. The mean peak fell from 4.9
to 3.7 people. The reported standard errors were about
1.7 and 1.0 people. With this much variation, repeat the experiment
before attributing the lower peak to the new contact.

**Try it.** In the loop over the ten timeline seeds, change
``'d': .2`` to ``'d': 0`` in the start event. With no recovery, the
infection count can only stay level or rise. The two models now give
the same histories for the same seeds. Leave the later experiment
with link-specific risks unchanged.

**In the guide**  :doc:`simulations` · :doc:`epidemics` · :doc:`timelines`

**Applications**  :doc:`study-households` · :doc:`study-monitoring`

**Next**  :doc:`What happens when messages meet? <tutorial-messages>`
