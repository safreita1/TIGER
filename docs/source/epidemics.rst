Epidemic simulations
====================

.. raw:: html

   <p class="lead">An outbreak can end with no one infected even if almost everyone caught the disease. To measure the burden at any one time, track <strong>prevalence</strong>, the fraction currently infected. To measure the reach of the outbreak, count everyone infected at least once. Whether recovery confers immunity determines how you can calculate that total.</p>

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _epidemics-models:

.. raw:: html

   <span id="models"></span>

.. _choose-an-epidemic-model:

SIS, SIR and SI models
----------------------

Each step gives infected people a chance to transmit the disease to their
contacts. The models differ in whether people recover and whether recovery
confers immunity.

.. _epidemics-sis-model:

.. raw:: html

   <span id="sis-model"></span>

.. _sis-reinfection-is-possible:

SIS and reinfection
~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p>In the susceptible–infected–susceptible (SIS) model, recovery puts a node back at risk. Use SIS when infection can recur and current prevalence or extinction is the primary outcome.</p>

.. _epidemics-sir-model:

.. raw:: html

   <span id="sir-model"></span>

.. _sir-recovery-is-lasting:

SIR and immunity after recovery
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p>In the susceptible–infected–recovered (SIR) model of <a href="references.html#ref-kermack">Kermack and McKendrick (1927)</a>, recovery gives lasting immunity. With no vaccinations or removals, the number currently infected plus the number recovered counts everyone infected so far.</p>

.. _epidemics-si-limit:

.. raw:: html

   <span id="si-limit"></span>

.. _si-the-no-recovery-limit:

SI without recovery
~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p>The susceptible–infected (SI) model permits transmission but no recovery, so the infected set can only grow. TIGER exposes <code>SIS</code> and <code>SIR</code> as named models; set the recovery probability <code>d</code> to zero with <code>model="SIS"</code> for the same SI state transitions. <code>model="SI"</code> is not an accepted value.</p>

.. _epidemic-first-run:

.. _compare-the-two-trajectories:

Infected and recovered counts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The infected count tracks the current outbreak. The recovered count in
SIR records how many people have already passed through infection.

On a triangle of three people, let one start infected. Every contact
transmits and every infected person recovers in the same round. Both
changes take effect **at the end** of the round. Reinfection first affects
the count in the second round.

* After round one, the two neighbors are infected and the original
  patient has recovered. In either model, **prevalence** is 2/3.
* In round two, the original patient can catch the infection again
  in SIS. In SIR that person is immune. The other two recover in
  both models, leaving **one infection in SIS and none in SIR**.

Use ``c=1/3`` to select one of three people at random. To start every
trial with the same person, replace ``c`` with ``infected=[0]`` for node 0.
Both options work in standalone simulations and on timelines. Set
the transmission probability ``b`` and recovery probability ``d``
to one. The SIS curve counts current infections. The SIR curve
counts people who have recovered or were already immune. Read
``sim_info[t]['failed']`` to compare current infections in both.

.. code-block:: python

   import networkx as nx
   from graph_tiger.diffusion import Diffusion

   for model in ['SIS', 'SIR']:
       sim = Diffusion(nx.complete_graph(3), model=model, c=1/3, b=1, d=1,
                       steps=2, runs=1, seed=17)
       curve = sim.run_single_sim()
       infected = [sim.sim_info[t]['failed'] for t in range(3)]
       print(model, curve, infected)
       assert infected == ([1, 2, 1] if model == 'SIS' else [1, 2, 0])

The SIR curve rises from zero to three as everyone recovers.
To calculate **SIR prevalence**, divide the number currently
infected by three. It goes from 1/3 to 2/3 to zero, even though
all three people caught the infection. With vaccination, subtract
the number immune at the start before counting recoveries due to
infection.

The sketches show why the choice of count matters over a longer
outbreak. In SIS, reinfection can keep the infected count above zero.
In SIR, recoveries accumulate even as the infected count falls.

.. raw:: html

   <div class="figure"><svg viewBox="0 0 900 290" width="100%" aria-label="SIS and SIR trajectories">
   <g transform="translate(35 20)"><text x="175" y="15" text-anchor="middle" font-weight="700">SIS: infection may persist</text><path d="M0 230H360M0 230V35" stroke="#607a80" stroke-width="2"/><path d="M0 215C55 65 105 68 145 135S225 183 270 130S330 98 360 122" fill="none" stroke="#c54c54" stroke-width="7"/><text x="155" y="270">time</text><text x="18" y="55" fill="#c54c54">infected</text></g>
   <g transform="translate(505 20)"><text x="175" y="15" text-anchor="middle" font-weight="700">SIR: outbreak ends</text><path d="M0 230H360M0 230V35" stroke="#607a80" stroke-width="2"/><path d="M0 218C75 205 95 48 170 72S245 197 360 222" fill="none" stroke="#c54c54" stroke-width="7"/><path d="M0 227C95 222 130 168 190 110S295 64 360 62" fill="none" stroke="#3979aa" stroke-width="7"/><text x="155" y="270">time</text><text x="250" y="47" fill="#3979aa">recovered</text><text x="218" y="202" fill="#c54c54">infected</text></g></svg>
   <div class="cap">Illustrative curves. Red shows current infections and blue shows recoveries.</div></div>

.. _epidemics-simulation-rule:

.. raw:: html

   <span id="simulation-rule"></span>

.. _simulation-rule-and-time-scale:

Time steps and transition probabilities
---------------------------------------

On the triangle every contact transmitted infection. When transmission
is uncertain, the chance of infection depends on the number of infectious
contacts and the duration of a step.

.. _epidemics-transition:

.. raw:: html

   <span id="transition"></span>

Synchronous transitions
~~~~~~~~~~~~~~~~~~~~~~~

In ``Diffusion``, a directed contact can transmit only from its source
to its target. For an undirected contact, either endpoint can transmit.
At the start of a step, suppose a susceptible node has :math:`m` infected
neighbors that can reach it in one step. Each transmits independently
with probability :math:`b`.
The node escapes infection only if every attempt fails. Its chance of
infection is therefore

.. math::

   P(\text{infection in one step}) = 1 - (1-b)^m

When some contacts are more likely to transmit, store a per-step
probability in the ``risk`` attribute of every edge and pass ``edge_fields={'probability': 'risk'}`` instead of ``b``.
See the :ref:`edge_fields options <edge-weight-roles>` for allowed values.
If the infected neighbors have probabilities :math:`p_1,\ldots,p_m`,
the same independence assumption gives

.. math::

   P(\text{infection in one step}) = 1 - \prod_{j=1}^{m}(1-p_j)

For two contacts with probabilities 0.2 and 0.5, the chance of avoiding
both infections is 0.8 × 0.5 = 0.4. The chance of infection is therefore
1 − 0.4 = 0.6. :ref:`The outbreak comparison <plan-06>` adds another contact during a simulation.

The edge probabilities govern transmission. Each previously infected node
recovers independently with probability :math:`d`. All changes take effect together. A newly infected node can
first transmit in the next step. Recovery returns the node to susceptibility
in SIS and to lasting immunity in SIR.

.. _epidemics-time-calibration:

.. raw:: html

   <span id="time-calibration"></span>

.. _calibrate-the-time-step:

Choosing a time step
~~~~~~~~~~~~~~~~~~~~

Using a daily probability in an hourly simulation gives a contact 24
chances to transmit in a day. Choose the duration :math:`\Delta t` first.
For constant per-contact transmission rate :math:`\lambda` and recovery
rate :math:`\mu`, convert each rate to a per-step probability.

.. math::

   b = 1 - e^{-\lambda \Delta t}, \qquad d = 1 - e^{-\mu \Delta t}

TIGER takes those probabilities as inputs. Keep the units of the rates
and the duration consistent.

.. _epidemics-strength:

.. raw:: html

   <span id="strength"></span>

Effective strength
~~~~~~~~~~~~~~~~~~

The same transmission probability can produce different outcomes on a
chain and a dense contact network. Effective strength combines the
spectral radius of the adjacency matrix :math:`A` with transmission
relative to recovery. The ratio is finite for positive recovery
probabilities. With ``d=0`` TIGER reports infinity.

.. math::

   s = \lambda_{\max}(A)\,\frac{b}{d}

On the :doc:`four-site ring <tutorial-spectra>` the radius is 2. With
``b=0.08`` and ``d=0.20``, effective strength is 2 × 0.08 / 0.20 = **0.8**.
Doubling transmission raises it to **1.6**. In a simple approximation
to early SIS spread, values below one predict declining infections
and values above one predict growth. Even above one, a finite
simulation can lose its last infection.


``get_effective_strength()`` uses the simulation graph, which still
contains vaccinated nodes. With edge probabilities the matrix :math:`P`
stores each contact’s transmission probability. The effective strength is
:math:`\lambda_{\max}(P)/d`. See the `threshold derivation by Wang et al. <references.html#ref-wang2003epidemic>`_ for the underlying model.

.. _epidemics-outputs:

.. raw:: html

   <span id="outputs"></span>

.. _initial-conditions-runs-and-outputs:

Initial conditions and results
------------------------------

The starting fraction ``c`` gives ``floor(c × n)`` initial infections
among ``n`` people. TIGER chooses those people at random before
vaccination. Repeating a run lets you see how much the outcome depends
on the starting group and on chance transmission and recovery.

Use ``run_single_sim()`` for one trajectory. A second call continues
the outbreak. Call ``reset_simulation()`` first for a fresh start.
In SIR, ``sim_info[t]["failed"]`` counts current infections and
``sim_info[t]["recovered"]`` counts everyone immune at step ``t``.

Use ``run_simulation()`` for the mean curve across runs. To estimate
how often an outbreak dies out, keep the individual outcomes. The
:doc:`epidemic tutorial <tutorial-epidemic>` compares the two models
using the same definition of prevalence.

.. _epidemics-interventions:

Interventions
-------------

.. raw:: html

   <p>To suppress infection, use node selection for vaccination or edge removal to reduce contacts. To promote a desirable diffusion process, use edge addition or rewiring to create transmission opportunities. Compare interventions with the same model, graph, time scale, initial infection rule, run count, and action budget.</p>

Compare the resulting trajectories in the :doc:`household study <study-households>`.
If adoption depends on several neighbors together, consider :doc:`influence`.

.. rst-class:: practice

   **Practice**  :doc:`Simulating epidemics <tutorial-epidemic>`
