Information diffusion
=====================

In independent cascade, only newly activated sites try to pass on the
message in the next round. If several routes lead to the same site, a
successful delivery along any one of them activates that site.

In a four-site ring drawn as a diamond, a message can reach the opposite
site along either branch. Even if both branches succeed, the receiving
site counts as one activation.

Which neighbors can transmit?
-----------------------------

Start with one active site and count active sites **after two rounds**.
In round one each neighbor has a 0.5 chance of receiving the message.
In round two the message can reach the opposite site. Each route
needs two successful transmissions, with probability 0.5 × 0.5 = 0.25.
The routes share no links, so the chance that both fail is 0.75 squared.
Add the original seed, the two neighbors' expected contribution and
the opposite site's activation probability.

.. math::

   1 + 2(0.5) + 1 - 0.75^2 = 2.4375.

The 512-trial check allows an absolute error of 0.17 active sites.
With certain activation the trajectory is 1, 3, 4. For the threshold check, set
every edge's ``share`` to 0.5 and map it to ``strength``. A threshold of
0.5 gives the same trajectory because one active neighbor suffices.
At 0.6 neither neighbor can activate and the count stays at one. With
unit link strengths, both thresholds would give the same trajectory.

These checks cover the update rules used in
`influence maximization <https://www.cs.cornell.edu/home/kleinber/kdd03-inf.pdf>`_.
They leave the published large-network seed selection results untested.
The :doc:`message exercise <tutorial-messages>` makes two separate
checks. A voter update can change at most one opinion. An equal-time
arrival at the middle of a five-site line gives the priority message
three sites. These checks use different definitions of a step.

From a source checkout, run the focused checks with

.. code-block:: console

   python -m pytest tests/reproduction/influence
