.. _graph-tiger-diffusion:

Epidemic spreading API
======================

``graph_tiger.diffusion``

``Diffusion`` simulates an epidemic on a contact graph. The :doc:`epidemic model <epidemics>` determines whether recovery gives immunity. The returned curve counts infected nodes for SIS and recovered nodes for SIR. After ``run_single_sim()``, read ``sim.sim_info[t]["failed"]`` for current SIR infections. The SIR recovered count includes pre-vaccinated nodes. Subtract the step-zero count for recoveries due to infection.

Omit ``b`` when mapping the :ref:`probability field <edge-weight-roles>`
for contact-specific risks. In the signature, ``Ellipsis`` indicates an
omitted argument. Without a mapping, the default is 0.00208 per contact.
The :doc:`epidemic tutorial <tutorial-epidemic>` compares current infections
in both models at the same time.

.. raw:: html

   <span id="module-diffusion"></span>

.. py:module:: graph_tiger.diffusion

.. tiger-api::

   diffusion.Diffusion
   diffusion.Diffusion.get_effective_strength
   diffusion.Diffusion.reset_simulation
   diffusion.Diffusion.validate_parameters
   diffusion.Diffusion.track_simulation
   diffusion.Diffusion.run_single_sim
