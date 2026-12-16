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

Start with a contact network and a set of infected people. Each step gives
infected people a chance to transmit the disease and, if the model allows
it, to recover. What happens after a recovery?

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

On a triangle of three people, let one start infected. Every
contact transmits and every infected person recovers in the same
round. Both changes take effect **at the end** of the round.
What do the two models report?

* After round one, the two neighbors are infected and the original
  patient has recovered. In either model, **prevalence** is 2/3.
* In round two, the original patient can catch the infection again
  in SIS. In SIR that person is immune. The other two recover in
  both models, leaving **one infection in SIS and none in SIR**.

Use ``c=1/3`` to start with one of three people infected. Set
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
all three people caught the infection. With vaccination, subtract the number immune at the
start before counting recoveries due to infection.

What happens when a contact can fail to transmit? Return to the
karate club. A single run now depends on the starting person and
the chance outcomes of each contact.

.. raw:: html

   <div class="call"><strong>Parameters.</strong> <code>b</code> is the per-step transmission probability to each susceptible neighbor, <code>d</code> is the per-step recovery probability for each infected node, and <code>c</code> sets the starting fraction. TIGER selects <code>floor(c × n)</code> people at random before vaccination. On the 34-member karate club graph, 0.05 × 34 = 1.7 rounds down to one initial infection.</div>
   <p>Use each club link as a possible contact. For illustration, give every contact an 8% chance of transmission per step and each infected person a 20% chance of recovery. Run each model 100 times for 150 steps. These probabilities are assumptions for the example.</p>
   <pre><span class="kw">from</span> graph_tiger.diffusion <span class="kw">import</span> Diffusion
   <span class="kw">from</span> graph_tiger.graphs <span class="kw">import</span> karate

   G = karate()
   sis = Diffusion(G, model=<span class="st">"SIS"</span>, runs=100, steps=150,
                   b=0.08, d=0.20, c=0.05, seed=17)
   sir = Diffusion(G, model=<span class="st">"SIR"</span>, runs=100, steps=150,
                   b=0.08, d=0.20, c=0.05, seed=17)
   sis_curve = sis.run_simulation()
   sir_curve = sir.run_simulation()
   print("SIS mean infected at the final step", sis_curve[-1])
   print("SIR mean recovered at the final step", sir_curve[-1])</pre>
   <p>At step 150 the recorded SIS runs averaged 7.77 current infections among 34 members. That gives a mean prevalence of 7.77 / 34, about <strong>23%</strong>. The SIR runs averaged 11.04 recoveries by then. Dividing that count by 34 gives the fraction who recovered. To measure SIR prevalence, divide each run’s current infected count by 34 and average those fractions.</p>
   <p>Imagine that everyone has recovered. The infected count falls to zero, but the SIR recovered count stays high. The sketches show how both can be true.</p>
   <div class="figure"><svg viewBox="0 0 900 290" width="100%" aria-label="SIS and SIR trajectories">
   <g transform="translate(35 20)"><text x="175" y="15" text-anchor="middle" font-weight="700">SIS: infection may persist</text><path d="M0 230H360M0 230V35" stroke="#607a80" stroke-width="2"/><path d="M0 215C55 65 105 68 145 135S225 183 270 130S330 98 360 122" fill="none" stroke="#c54c54" stroke-width="7"/><text x="155" y="270">time</text><text x="18" y="55" fill="#c54c54">infected</text></g>
   <g transform="translate(505 20)"><text x="175" y="15" text-anchor="middle" font-weight="700">SIR: outbreak ends</text><path d="M0 230H360M0 230V35" stroke="#607a80" stroke-width="2"/><path d="M0 218C75 205 95 48 170 72S245 197 360 222" fill="none" stroke="#c54c54" stroke-width="7"/><path d="M0 227C95 222 130 168 190 110S295 64 360 62" fill="none" stroke="#3979aa" stroke-width="7"/><text x="155" y="270">time</text><text x="250" y="47" fill="#3979aa">recovered</text><text x="218" y="202" fill="#c54c54">infected</text></g></svg>
   <div class="cap">Schematic trajectories, not simulation results. SIS permits reinfection; SIR recovery accumulates as the outbreak ends.</div></div>

.. _epidemics-simulation-rule:

.. raw:: html

   <span id="simulation-rule"></span>

.. _simulation-rule-and-time-scale:

Time steps and transition probabilities
---------------------------------------

The curves depend on who can infect whom during one step and on how long that step lasts.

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

On the :doc:`four-site ring <adjacency>` the radius is 2. With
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

.. raw:: html

   <p><code>run_single_sim()</code> returns one trajectory and leaves its per-step state in <code>sim_info</code>. A second call continues the same outbreak. Call <code>reset_simulation()</code> first to begin an independent outbreak. <code>run_simulation()</code> runs the requested number of realizations and returns their mean primary trajectory.</p><p>In a single SIR run, <code>sim_info[t]["failed"]</code> counts the people currently infected and <code>sim_info[t]["recovered"]</code> counts everyone immune. Subtract the number immune at time zero to count new recoveries. Use repeated runs when reporting extinction probability, peak prevalence, outbreak size, or uncertainty. A mean curve alone does not show the distribution of outcomes.</p>

.. _epidemics-interventions:

Interventions
-------------

.. raw:: html

   <p>To suppress infection, use node selection for vaccination or edge removal to reduce contacts. To promote a desirable diffusion process, use edge addition or rewiring to create transmission opportunities. Compare interventions with the same model, graph, time scale, initial infection rule, run count, and action budget.</p>

Compare the resulting trajectories in the :doc:`household study <study-households>`.
If adoption depends on several neighbors together, consider :doc:`influence`.

.. rst-class:: practice

   **Practice**  :doc:`Simulating epidemics <tutorial-epidemic>`
