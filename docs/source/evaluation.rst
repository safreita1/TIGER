Evaluating plans
================

Compare a proposal with doing nothing before searching for alternatives.
A plan lists actions in order. All edits in a single action must work
together. On the line 0–1–2–3–4, station 2 will close. Compare doing
nothing (``None``) with adding link 1–3 before the closure. Set
``trace=True`` to record the order of events.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   g = nx.path_graph(5)
   plan = {'actions': [{'added': [(1, 3)]}]}
   for choice in [None, plan]:
       result = evaluate(g, choice, metrics=['reachable_pairs', 'diameter'],
                         scenarios={'remove_nodes': [2]}, trace=True)
       case = result['cases'][0]
       print(result['scores'], case['status'])
       print([step['edges'] for step in case['trace']])

Without the shortcut only two pairs can communicate and the diameter
is undefined. With the shortcut, four sites form a single path. All
six pairs can communicate and the diameter is three.

The lists ``[4, 2]`` and ``[5, 3]`` count links after the decision and
after the closure. The extra link is already present when station 2
closes. Both networks then lose the two links incident to that station.

Reading a result
----------------

Look at the first line of output. The diameter in ``scores`` is
``None``. In ``cases[0]['status']`` its entry is ``'undefined'``
because there is no route between 0 and 4. The pair count still
has status ``'ok'``. A missing value for one measure need not
invalidate the other.

With several scenarios, ``scores`` combines their results and
``cases`` lets you inspect them separately. With repeated trials,
check the case mean and its standard error, an estimate of how
much the mean would vary across independent repetitions of the
experiment. Use the trial traces to see what happened in order.

To replay the result of ``optimize``, pass the returned plan with the
same reference graph, node order and edge roles. Supply the intended
scenarios and metrics. Fixed actions stay fixed. A named policy in a
timeline makes its choice on the state it encounters.

If the replay differs, compare the first event where the ``failed``
or ``blocked`` lists diverge. A node label identifies a site even
when its current rank has changed.

Replay tells you what one proposed link would change. If you can
build two, :doc:`how should you compare the possible pairs <search-methods>`?

.. rst-class:: practice

   **Practice**  :doc:`Measuring network performance <tutorial-measure>` · :doc:`Optimizing robustness measures <tutorial-choose>` · :doc:`Scheduling interventions <tutorial-response>`
