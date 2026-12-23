[![Run Python Tests](https://github.com/safreita1/TIGER/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/safreita1/TIGER/actions/workflows/ci.yml)
![Version](https://img.shields.io/pypi/v/graph-tiger?color=dark)
[![Python 3](https://img.shields.io/badge/python-3.8|3.9|3.10|3.11|3.12|3.13|3.14-blue.svg)](https://www.python.org/downloads/)
[![Operating systems](https://img.shields.io/badge/OS-Ubuntu|Mac|Windows-blue.svg)](https://graph-tiger.readthedocs.io/en/latest/installation.html)
[![Documentation Status](https://readthedocs.org/projects/graph-tiger/badge/?version=latest)](https://graph-tiger.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2006.05648-b31b1b.svg)](https://arxiv.org/pdf/2006.05648.pdf)


![TIGER Library](images/tiger-logo.jpg)

# TIGER

TIGER is a Python toolkit for network analysis and simulation. Use it to
measure network vulnerability and robustness, compare attacks and defenses,
optimize network design, and simulate epidemics, information diffusion,
cascading failures and lateral movement.

TIGER accepts directed and undirected graphs. Pass `directed=True` to `get_measures`, `get_attack_methods` or `get_defense_methods` to list directed options. Degree rankings use total degree by default. Choose `direction="in"` or `"out"` to rank one direction. Component scores use weak connectivity by default and accept `connectivity_kind="strong"` for mutual reachability.

💡 Check [which operations support directed, weighted or disconnected graphs](https://graph-tiger.readthedocs.io/en/latest/graph-support.html) and [how to specify edge weights](https://graph-tiger.readthedocs.io/en/latest/network-inputs.html#graph-weights).


## Core features

* [Measure vulnerability and robustness](https://graph-tiger.readthedocs.io/en/latest/robustness.html) through connectivity, path lengths, redundancy and service.
* [Simulate epidemics](https://graph-tiger.readthedocs.io/en/latest/epidemics.html), [information diffusion](https://graph-tiger.readthedocs.io/en/latest/influence.html), [cascading failures](https://graph-tiger.readthedocs.io/en/latest/cascades.html) and [lateral movement](https://graph-tiger.readthedocs.io/en/latest/lateral.html).
* [Compare failures and attacks](https://graph-tiger.readthedocs.io/en/latest/disruptions.html) and [test defenses](https://graph-tiger.readthedocs.io/en/latest/defenses.html) under the same disruptions. Use a [timeline](https://graph-tiger.readthedocs.io/en/latest/lateral.html#lateral-timeline) to evaluate and optimize a response during lateral movement.
* [Optimize network design](https://graph-tiger.readthedocs.io/en/latest/optimize-measures.html) by choosing links, rewiring a network or allocating a budget.
* [Visualize changes](https://graph-tiger.readthedocs.io/en/latest/figures.html) and [repeat experiments](https://graph-tiger.readthedocs.io/en/latest/experiment-design.html) across networks and scenarios.

## Getting started

```sh
pip install graph-tiger
python -m graph_tiger.tests
```

Look for `passed` in the summary. The quick check and examples require TIGER 0.9.0 or later.
See [installation](https://graph-tiger.readthedocs.io/en/latest/installation.html) for earlier versions and optional packages.

### Which trips remain possible after a closure?

Four stations form a line, **0–1–2–3**. Counting each pair once gives
4 × 3 / 2 = 6 possible trips. Close station 1 and only the trip between
2 and 3 remains possible. `reachable_pairs` counts that one trip.
`reachable_pair_retention` divides it by the six trips possible before the closure.

```python
import networkx as nx
import graph_tiger as tiger

rail = nx.path_graph(4)
assert tiger.measure(rail, 'reachable_pairs') == 6
result = tiger.evaluate(rail, metrics=['reachable_pairs', 'reachable_pair_retention'],
                        scenarios={'remove_nodes': [1]})
assert result.scores['reachable_pair_retention'] == 1 / 6

plan = tiger.optimize(rail, 'add_edge', 1, maximize='reachable_pairs',
                      scenarios={'remove_nodes': [1]})
assert tiger.evaluate(rail, plan).scores['reachable_pairs'] == 3
```

The new edge reconnects all three remaining stations. Both `tiger.evaluate` and
`graph_tiger.evaluation.evaluate` reuse the plan’s objective and closure.
Pass `scenarios=None` to test the plan without the closure.
See [package functions](https://graph-tiger.readthedocs.io/en/latest/api-shortcuts.html)
for simulations, timelines and result history. Use `metrics="process"` in
`tiger.evaluate` to select a timeline model’s default score. To track it
alongside a graph measure, use `metrics=["process", "reachable_pairs"]`
and `trace="metrics"`. Plot the two series with `result.plot("process")`
and `result.plot("reachable_pairs")`. Use `trace="both"` to keep graph snapshots
alongside the scores. Both `tiger.evaluate` and `tiger.simulate` accept
`trial_seed` to repeat a single run. Use `keep_trials=True` in `tiger.simulate`
to retain individual curves and seeds. For sampled cascades, keep the
[initial load seed](https://graph-tiger.readthedocs.io/en/latest/api-shortcuts.html#trial-replay)
with the trial seed when exporting a run.

Check `tiger.get_simulations(details=True)["linear_threshold"]["parameters"]`
for the inputs specific to that model. Use `timeline=True` for a scheduled process.
Standalone simulations include their intervention settings. On a timeline,
schedule attacks and defenses as separate events. The `aliases` entry, when
present, maps older option names to their descriptive equivalents.
TIGER raises `ValueError` if you supply another model’s settings, such as a
transmission probability for a threshold model.

Use the same measure names and labels in `tiger.measure`, `tiger.evaluate`,
`tiger.optimize` and simulations that record a graph measure.
For [node and edge measures](https://graph-tiger.readthedocs.io/en/latest/api-structure.html#node-edge-measures),
`tiger.measure(rail, 'degree')` returns a dictionary for all stations.
Use `node=1` for one station or pass `metrics={'degree': {'node': 1}}`
to `tiger.evaluate`. Find other measures with `tiger.get_measures(target='node')`.
The [measure API](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#measure-options)
shows how to reuse options across plans and simulations.

All six [discovery functions](https://graph-tiger.readthedocs.io/en/latest/capability-discovery.html) accept
`details=True`. For example, `tiger.get_measures(rail, details=True)["delivered"]["required"]`
lists the required inputs for a delivery calculation. All six functions report
`parameters` for required and optional inputs. For measures, check `scalar_required` for the inputs
needed to evaluate or optimize a single score. With a graph and `details=True`,
`tiger.get_attacks` and `tiger.get_defenses` also report a `budget_bound` for each policy.
Check `parameter_locations` to see which function accepts each option. For example,
pass `budget_rule` to `tiger.attack` and `edge_attributes` to the experiment. Use
`tiger.get_simulations(rail, timeline=True, details=True)` to find each process
and its available `outcomes`. Pass `timeline=events` to
`tiger.evaluate` or `tiger.optimize`. When optimizing, include one
`tiger.decision()` event to mark when the plan takes effect. TIGER finds
candidates on the network at that event. A fixed plan must work in every trial.

[See the network before and after the closure](https://graph-tiger.readthedocs.io/en/latest/drawing-networks.html) or [follow the first two rounds of an outbreak](https://graph-tiger.readthedocs.io/en/latest/simulations.html).

## Guides and examples

* The [user guide](https://graph-tiger.readthedocs.io/en/latest/guide.html) covers inputs, measures, simulations, failures, interventions, visualization and experiments.
* Compare [spectral truncation, Hutchinson, deflation and Hutch++](https://graph-tiger.readthedocs.io/en/latest/approximation.html#trace-estimators) and check the uncertainty of a score.
* Work through [20 tutorials](https://graph-tiger.readthedocs.io/en/latest/plans.html) or run the [Python scripts](examples/) individually.
* Explore [eight case studies](https://graph-tiger.readthedocs.io/en/latest/case-studies.html) or see how TIGER compares with published results in [Research validation](https://graph-tiger.readthedocs.io/en/latest/research.html).
* Find [API signatures](https://graph-tiger.readthedocs.io/en/latest/api.html), [edge weight options](https://graph-tiger.readthedocs.io/en/latest/network-inputs.html#edge-weight-roles), [CPU and GPU support](https://graph-tiger.readthedocs.io/en/latest/parallelism.html) and [test commands](https://graph-tiger.readthedocs.io/en/latest/testing.html).

## Cite TIGER

[**Evaluating Graph Vulnerability and Robustness using TIGER**](https://arxiv.org/pdf/2006.05648.pdf).
[**Scott Freitas**](https://scottfreitas.com), Diyi Yang, Srijan Kumar, Hanghang Tong, and Duen Horng (Polo) Chau.
*CIKM Resource Track, 2021.*

```bibtex
@article{freitas2021evaluating,
    title={Evaluating Graph Vulnerability and Robustness using TIGER},
    author={Freitas, Scott and Yang, Diyi and Kumar, Srijan and Tong, Hanghang and Chau, Duen Horng},
    journal={ACM International Conference on Information and Knowledge Management},
    year={2021}
}
```

## License

[MIT License](LICENSE)
