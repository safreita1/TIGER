Optimization under uncertainty
==============================

A **scenario** describes one possible sequence of events. To choose a plan
before the outcome is known, decide how to combine its scores across
scenarios. The expected score gives more weight to likely events. The
worst score shows what happens under the most damaging case for that plan.

Four stations form a line, 0–1–2–3. A flood will hit either station 0
or station 1. Station 0 is three times as likely to flood. If you
can protect one station, should you protect the one most likely to
close or the one whose closure would cause more damage?

Without protection, closing station 0 leaves three connected pairs.
Closing station 1 leaves just one. The weighted mean is
(3 × 3 + 1) / 4 = 2.5 pairs. The minimum is one pair.

Use ``aggregate='mean'`` to maximize the expected number of connected
pairs. Use ``aggregate='min'`` to maximize the number you can guarantee
in both cases.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   cases = [{'remove_nodes': [0], 'weight': 3}, {'remove_nodes': [1], 'weight': 1}]
   for how in ['mean', 'min']:
       result = evaluate(nx.path_graph(4), scenarios=cases, metrics='reachable_pairs', aggregate=how)
       print(how, result['scores'])
       plan = optimize(nx.path_graph(4), 'protect_node', 1, 'reachable_pairs', 'maximize',
                       scenarios=cases, aggregate=how)
       print(plan['actions'], plan['after'])
       assert result['scores']['reachable_pairs'] == (2.5 if how == 'mean' else 1)
       assert plan['after'] == (4.75 if how == 'mean' else 3)

* **The mean favors station 0.** Protecting it keeps six pairs in the
  more frequent case and one in the other. The mean rises to
  (3 × 6 + 1) / 4 = 4.75.
* **The minimum favors station 1.** Protecting it keeps three pairs
  when station 0 closes and six when the flood hits station 1. The mean
  is (3 × 3 + 6) / 4 = 3.75, but at least three pairs can always travel.

If the score counts lost trips instead, the worst case is the largest
loss. Use ``aggregate='max'`` and minimize that loss.

Comparing plans across scenarios
--------------------------------

Use the same constraints and observation rules for every plan you compare.

* ``connectivity`` constrains each completed edit. ``preserve`` keeps
  previously connected survivors together and ``require`` demands one
  connected component. A later outage can still disconnect the network.
* ``disconnected`` controls observation. ``by_measure`` preserves each
  definition, ``raise`` rejects empty or disconnected states, and
  ``largest_component`` changes the observed population. Compare
  ``observed_nodes`` and ``reference_nodes`` in each trial.
* The default is the weighted mean across cases. Use ``aggregate='min'``
  or ``'max'`` for an extreme. Only the mean uses case weights. An undefined trial prevents aggregation
  for that metric. Search requires a finite baseline and skips candidates
  with undefined or nonfinite objectives. Inspect ``status`` and
  ``metadata['skipped']``.
* Replay on the original graph with the same node and edge order.
  The plan supplies the original scenarios, objective, reducers and seed.
  A selected plan fixes its edits. Named policies are recalculated.
  To check a plan with full scores, pass ``measure_options={}`` to clear
  the settings inherited from the plan. You can also :ref:`sample just
  one measure <mixed-measure-options>`. A new worker count changes
  execution only.

With repeated trials TIGER computes each
case mean before comparing cases. Check individual records for rare
losses. Evaluate your chosen plan on new cases after selection.

A high average can hide a day when nobody can travel. If a minimum
number of passengers must get through in every case, make that
:doc:`a requirement when choosing projects <portfolios>`.

.. rst-class:: practice

   **Practice**  :doc:`Optimizing under constraints <tutorial-investments>` · :doc:`Running reproducible experiments <tutorial-workers>`
