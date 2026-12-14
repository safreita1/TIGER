[![Run Python Tests](https://github.com/safreita1/TIGER/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/safreita1/TIGER/actions/workflows/ci.yml)
![Version](https://img.shields.io/pypi/v/graph-tiger?color=dark)
[![Python 3](https://img.shields.io/badge/python-3.8|3.9|3.10|3.11|3.12|3.13|3.14-blue.svg)](https://www.python.org/downloads/)
[![Operating systems](https://img.shields.io/badge/OS-Ubuntu|Mac|Windows-blue.svg)](https://graph-tiger.readthedocs.io/en/latest/installation.html)
[![Documentation Status](https://readthedocs.org/projects/graph-tiger/badge/?version=latest)](https://graph-tiger.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2006.05648-b31b1b.svg)](https://arxiv.org/pdf/2006.05648.pdf)


![TIGER Library](images/tiger-logo.jpg)

# TIGER

If a station closes, which passengers can still reach their destinations?
Would a new link help more than protecting an existing one?

TIGER is a Python toolkit for studying network robustness on weighted and
unweighted NetworkX graphs. You can measure lost service, compare attacks and
defenses, and simulate epidemics, information spread and cascading failures.

[User guide](https://graph-tiger.readthedocs.io/) · [13 runnable tutorials](examples/) · [API reference](https://graph-tiger.readthedocs.io/en/latest/api.html)

## Get started on a CPU

The examples below use TIGER 0.9.0. For a development checkout, open a terminal
in the folder containing `setup.py` and install the code you have in front of you.

```sh
python -m pip install -e .
```

For a published version, use `python -m pip install --upgrade graph-tiger` in a
fresh environment. Check `python -m pip show graph-tiger` before continuing.
If PyPI supplies an older version, use the checkout for the 0.9.0 examples.
See [installation](https://graph-tiger.readthedocs.io/en/latest/installation.html)
for environment setup. Each Python block below runs independently.
Save one as `check_tiger.py` and run `python check_tiger.py` in the same
environment, or paste it into a notebook cell. An `assert` line checks the
expected answer and stays silent when the answer matches.

## What changes when a station closes?

Start with four stations in a line, 0–1–2–3. Each pair of stations counts
once, so the intact line serves six pairs. Closing station 1 isolates 0.
Only 2 and 3 can still reach each other.

```python
import networkx as nx
from graph_tiger.evaluation import evaluate

line = nx.path_graph(4)
closure = {"remove_nodes": [1]}
bypass = {"actions": [{"added": [(0, 2)]}]}
for plan in [None, bypass]:
    report = evaluate(line, plan, metrics="reachable_pairs", scenarios=closure)
    print("With bypass" if plan else "No bypass", report["scores"]["reachable_pairs"])
```

Expect **1** without the bypass and **3** with it. The new link connects
all three open stations. The closed station stays unavailable. Both calls
start from the same line, so you can change one decision at a time.
[Try choosing two links under three possible closures](https://graph-tiger.readthedocs.io/en/latest/plans.html#choosing-two-rail-links).

## What if passengers care about travel time?

Reachability treats every working route alike. **Diameter** measures the
longest of the shortest trips between any two stations. On this triangle,
every pair has a direct link, but the fastest route from A to C goes through B.
Use `edge_fields` to tell TIGER which attribute to add along a route.

```python
import networkx as nx
from graph_tiger.measures import run_measure

graph = nx.Graph()
graph.add_edge("A", "B", minutes=2)
graph.add_edge("B", "C", minutes=3)
graph.add_edge("A", "C", minutes=8)
hops = run_measure(graph, "diameter")
minutes = run_measure(graph, "diameter", edge_fields={"distance": "minutes"})
print(hops, minutes)
assert hops == 1 and minutes == 5
```

The two legs take 2 + 3 = **5 minutes**, beating the direct 8-minute link.
One graph can hold multiple attributes. If you also record a positive
`seats` value on every link, use
`edge_fields={"distance": "minutes", "capacity": "seats"}` when travel time
determines the route and seats limit how many passengers can use it.
See the [edge roles](https://graph-tiger.readthedocs.io/en/latest/combinations.html#weighted-plans).

If your input uses NetworkX’s `weight` attribute for minutes, pass
`edge_fields={"distance": "weight"}`. The [travel time and capacity example](examples/10_portfolio.py)
uses two fields together. The [epidemic example](examples/06_process.py)
sets separate transmission probabilities for contacts within and between
groups, then compares adding a contact with leaving the network unchanged.

## How do you choose links under a budget?

When you know the proposed changes, `evaluate` scores them. When you have
a budget and a goal, `optimize` can choose the changes. Suppose all stations
are connected but a few junctions tie the branches together. To strengthen
those connections, maximize **algebraic connectivity**, a score that is zero
when the network is disconnected and tends to be small near a bottleneck.

The six stations below have 15 possible links and five existing ones.
With three new links to buy, `method='joint'` compares all 120 groups
of three from the ten missing links. `spend='exact'` requires all three.
Replay the winner to check both the objective and a second measure that
rewards short routes.

```python
import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize

graph = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 4), (1, 5)])
plan = optimize(graph, action='add_edge', budget=3,
                objective='algebraic_connectivity', direction='maximize',
                method='joint', spend='exact', seed=29)
report = evaluate(graph, plan, metrics=['algebraic_connectivity', 'average_inverse_distance'])
print(plan['actions'][0]['added'], report['scores'])
assert plan['spent'] == 3
assert abs(report['scores']['algebraic_connectivity'] - 2) < 1e-10
```

Adding 0–3, 3–4 and 3–5 raises algebraic connectivity from about 0.486
to **2**. Ranking links once and choosing the best remaining link at each
step both reach **1**. The [three-way comparison](examples/02_choose.py)
shows why the best set can differ from the best individual choices.

![Three additions selected by ranked, greedy and joint search. The final scores are 1, 1 and 2.](docs/source/_extra/plan-results/selection.svg)

## What happens after the first failure?

### Follow an overload

A link can stay intact while a site takes on more work than it can handle.
On a line of three sites, site 0 fails first. Its three units of load move
to site 1, which already carries two. Each site can carry four units.

```python
import networkx as nx
from graph_tiger.cascading import Cascading

cascade = Cascading(nx.path_graph(3), model="local_load_sharing",
                    initial_load={0: 3, 1: 2, 2: 1}, capacities={0: 4, 1: 4, 2: 4},
                    initial_failures=[0], attack=None, runs=1, steps=2)
sizes = cascade.run_simulation()
print(list(map(int, sizes)))
assert list(sizes) == [2, 1, 0]
```

The largest connected group has **2** sites immediately after the initial
failure. Site 1 fails with five units, then site 2 fails with six. Try
raising site 1's capacity to five and changing the expected sizes in the
assertion to `[2, 2, 2]`. A site fails only when its load exceeds capacity.
[Compare redistribution rules](https://graph-tiger.readthedocs.io/en/latest/cascades.html).

### Follow an infection

Unlike a permanently failed site, a person can recover and become susceptible
again. In this susceptible–infected–susceptible (SIS) example, one of four
people starts infected (`c=0.25`). Set transmission (`b`) and recovery (`d`)
probabilities to one so you can follow each step by hand.

```python
import networkx as nx
from graph_tiger.diffusion import Diffusion

model = Diffusion(nx.cycle_graph(4), model="SIS", c=0.25, b=1, d=1,
                  runs=1, steps=2, seed=29)
counts = model.run_simulation()
print(list(map(int, counts)))
assert list(counts) == [1, 2, 2]
```

The first person infects both neighbors and recovers in the same round.
Those two neighbors then infect the opposite pair. The last two counts
are equal even though the infected people changed.
[Compare SIS with immunity after recovery](https://graph-tiger.readthedocs.io/en/latest/epidemics.html)
or [model competing messages](https://graph-tiger.readthedocs.io/en/latest/influence.html).

## Choose your next experiment

All [13 tutorials](examples/) run offline after installation. From a source
checkout, try `python examples/01_evaluate.py`. If you installed the package
without the source tree, download a script from the
[tutorial guide](https://graph-tiger.readthedocs.io/en/latest/plans.html#plan-01)
and run it from its download folder with `python 01_evaluate.py`.

| Task | Use |
| --- | --- |
| Inspect a single metric | `run_measure` with optional `raw=True` for full precision |
| Select a named policy | `run_attack_method` or `run_defense_method` |
| Choose edits under a budget | `optimize` with an explicit objective and direction |
| Compare observations and replay decisions | `evaluate` with fixed outages or a timed scenario |
| Run an epidemic or influence study | `Diffusion` or `Influence` |

- [Load a network](https://graph-tiger.readthedocs.io/en/latest/network-inputs.html) and [choose a measure](https://graph-tiger.readthedocs.io/en/latest/measures.html) that reflects the service you care about.
- [Compare attacks](https://graph-tiger.readthedocs.io/en/latest/attacks.html) with a random baseline, then [test a defense](https://graph-tiger.readthedocs.io/en/latest/defenses.html) under the same conditions.
- [Change the timing of a repair](examples/05_timing.py) or [respond to an observed outage](examples/11_observed_response.py). Use the [visualization guide](https://graph-tiger.readthedocs.io/en/latest/visualization.html) to inspect the network at each step.
- [Screen a large set of proposals](examples/12_spectral_shortlist.py) and [check the loss from screening](examples/07_screen.py) before scaling up.
- [Place monitors](examples/13_monitoring.py) to detect a process earlier without changing its trajectory.

## Scale up and verify results

Start with one CPU worker. Set `n_jobs=4` for independent cases, trials or
candidate scores and keep the seed fixed when comparing results. Workers
need their own memory and can cost more than they save on short runs.
[Reuse a prepared graph](https://graph-tiger.readthedocs.io/en/latest/parallelism.html#simulation-sweeps)
and [time the first and subsequent calls](https://graph-tiger.readthedocs.io/en/latest/parallelism.html#timing-workers).
TIGER limits supported numerical libraries to one thread per worker.
[Check the operation and device tables](https://graph-tiger.readthedocs.io/en/latest/parallelism.html)
before [installing optional GPU support](https://graph-tiger.readthedocs.io/en/latest/installation.html#install-gpu).

For the CPU tests, run these commands from the checkout root.

```sh
python -m pip install -e ".[test]"
python -m pytest tests --ignore=tests/integration/test_visualizations.py
```

The [test guide](tests/README.md) covers optional plotting dependencies,
individual test suites and independent reference calculations.
The [reproduction guide](https://graph-tiger.readthedocs.io/en/latest/reproducibility.html)
distinguishes published results from new experiments, including the
[MIOBI comparison](tests/reproduction/miobi/README.md).

## Methods and references

The list below links individual methods to their API entries and papers.
For inputs, supported combinations and current limitations, see the
[experiment guide](https://graph-tiger.readthedocs.io/en/latest/combinations.html).

<details>
<summary>Measures, attacks, defenses and simulation models</summary>

**Vulnerability and Robustness Measures:**

* **[Vertex Connectivity](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-node_connectivity)**
<br> Ellens *et al.* [Graph measures and network robustness](https://arxiv.org/pdf/1311.5064.pdf) (arXiv 2013)
* **[Edge Connectivity](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-edge_connectivity)**
<br> Ellens *et al.* [Graph measures and network robustness](https://arxiv.org/pdf/1311.5064.pdf) (arXiv 2013)
* **[Diameter](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-diameter)**
<br> Ellens *et al.* [Graph measures and network robustness](https://arxiv.org/pdf/1311.5064.pdf) (arXiv 2013)
* **[Average Distance](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-avg_distance)**
<br> Ellens *et al.* [Graph measures and network robustness](https://arxiv.org/pdf/1311.5064.pdf) (arXiv 2013)
* **[Average Inverse Distance (Efficiency)](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-avg_inverse_distance)**
<br> Ellens *et al.* [Graph measures and network robustness](https://arxiv.org/pdf/1311.5064.pdf) (arXiv 2013) 
* **[Average Vertex Betweenness](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-avg_vertex_betweenness)**
<br> Ellens *et al.* [Graph measures and network robustness](https://arxiv.org/pdf/1311.5064.pdf) (arXiv 2013)
* **[Approximate Average Vertex Betweenness](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-avg_vertex_betweenness)**
<br> Brandes *et al.* [Centrality Estimation in Large Networks](https://www.worldscientific.com/doi/10.1142/S0218127407018403) (International Journal of Bifurcation and Chaos 2007)
* **[Average Edge Betweenness](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-avg_edge_betweenness)**
<br> Ellens *et al.* [Graph measures and network robustness](https://arxiv.org/pdf/1311.5064.pdf) (arXiv 2013)
* **[Approximate Average Edge Betweenness](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-avg_edge_betweenness)**
<br> Brandes *et al.* [Centrality Estimation in Large Networks](https://www.worldscientific.com/doi/10.1142/S0218127407018403) (International Journal of Bifurcation and Chaos 2007)
* **[Average Clustering Coefficient](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-average_clustering_coefficient)**
* **[Largest Connected Component](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-largest_connected_component)**
* **[Spectral Radius](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-spectral_radius)**
<br> Tong *et al.* [On the Vulnerability of Large Graphs](http://people.seas.harvard.edu/~babis/netshield-icdm10.pdf) (ICDM 2010)
* **[Spectral Gap](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-spectral_gap)**
<br> Estrada [Network robustness to targeted attacks. The interplay of expansibility and degree distribution](https://link.springer.com/article/10.1140/epjb/e2006-00330-7) (European Physical Journal B 2006)
* **[Natural Connectivity](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-natural_connectivity)**
<br> Jun *et al.* [Natural connectivity of complex networks](https://iopscience.iop.org/article/10.1088/0256-307X/27/7/078902) (Chinese Physics Letters 2010)
* **[Approximate Natural Connectivity](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-natural_connectivity)**
* **[Spectral Scaling](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-spectral_scaling)**
<br> Estrada [Network robustness to targeted attacks. The interplay of expansibility and degree distribution](https://link.springer.com/article/10.1140/epjb/e2006-00330-7) (European Physical Journal B 2006)
* **[Generalized Robustness Index](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-generalized_robustness_index)**
<br> Malliaros *et al.* [Fast Robustness Estimation in Large Social Graphs: Communities and Anomaly Detection](https://epubs.siam.org/doi/10.1137/1.9781611972825.81) (SDM 2012)
* **[Algebraic Connectivity](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-algebraic_connectivity)**
<br> Chan *et al.* [Optimizing network robustness by edge rewiring: a general framework](https://link.springer.com/article/10.1007/s10618-015-0447-5) (DMKD 2016)
* **[Number of Spanning Trees](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-num_spanning_trees)**
<br> Baras *et al.* [Efficient and robust communication topologies for distributed decision making in networked systems]() (CDC 2009)
* **[Approximate Number of Spanning Trees](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-num_spanning_trees)**
* **[Effective Resistance](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-effective_resistance)**
<br> Klein [Resistance distance](https://link.springer.com/article/10.1007/BF01164627) (Journal of Mathematical Chemistry 1993)
* **[Approximate Effective Resistance](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-effective_resistance)**


**Attack Strategies:**
* **[Remove Node: NetShield](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_node_ns)**
<br> Tong *et al.* [On the Vulnerability of Large Graphs](http://people.seas.harvard.edu/~babis/netshield-icdm10.pdf) (ICDM 2010)
* **[Remove Node: PageRank](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_node_pr)**
<br> Page *et al.* [The PageRank Citation Ranking: Bringing Order to the Web](http://ilpubs.stanford.edu:8090/422/1/1999-66.pdf)
* **[Remove Node: Eigenvector Centrality](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_node_eig)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Remove Node: Initial Degree (ID)](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_node_id)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Remove Node: Recalculated Degree (RD)](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_node_rd)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Remove Node: Initial Betweenness (IB)](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_node_ib)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Remove Node: Recalculated Betweenness (RB)](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_node_rb)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Remove Node: Random](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_node_rnd)**
<br> Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://dl.acm.org/doi/10.1145/2396761.2396795) (CIKM 2012)
* **Remove Edge: NetMelt (K-EDGEDELETION)** — method key `netmelt_edge`
<br> Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://doi.org/10.1145/2396761.2396795) (CIKM 2012)
* **[Remove Edge: NetShield Line](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_line_ns)**
* **[Remove Edge: PageRank Line](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_line_pr)**
<br> Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://dl.acm.org/doi/10.1145/2396761.2396795) (CIKM 2012)
* **[Remove Edge: Eigenvector Centrality Line](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_line_eig)**
<br> Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://dl.acm.org/doi/10.1145/2396761.2396795) (CIKM 2012)
* **[Remove Edge: Degree Line](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_line_deg)**
<br> Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://dl.acm.org/doi/10.1145/2396761.2396795) (CIKM 2012)
* **[Remove Edge: Random](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_rnd)**
<br> Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://dl.acm.org/doi/10.1145/2396761.2396795) (CIKM 2012)
* **[Remove Edge: Initial Betweenness (IB)](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_ib)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Remove Edge: Recalculated Betweenness (RB)](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_rb)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Remove Edge: Initial Degree (ID) Removal](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_id)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Remove Edge: Recalculated Degree (RD) Removal](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_rd)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)


**Defense Strategies:**
* **Add Edge: NetGel (K-EDGEADDITION)** — method key `add_edge_netgel`
<br> Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://doi.org/10.1145/2396761.2396795) (CIKM 2012)
* **[Vaccinate Node: NetShield](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-get_node_ns)**
<br> Tong *et al.* [On the Vulnerability of Large Graphs](http://people.seas.harvard.edu/~babis/netshield-icdm10.pdf) (ICDM 2010)
* **[Vaccinate Node: PageRank](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-get_node_pr)**
<br> Page *et al.* [The PageRank Citation Ranking: Bringing Order to the Web](http://ilpubs.stanford.edu:8090/422/1/1999-66.pdf)
* **[Vaccinate Node: Eigenvector Centrality](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-get_node_eig)**
<br> Tong *et al.* [On the Vulnerability of Large Graphs](http://people.seas.harvard.edu/~babis/netshield-icdm10.pdf) (ICDM 2010)
* **[Vaccinate Node: Initial Degree (ID)](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-get_node_id)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Vaccinate Node: Recalculated Degree (RD)](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-get_node_rd)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Vaccinate Node: Initial Betweenness (IB)](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-get_node_ib)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Vaccinate Node: Recalculated Betweenness (RB)](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-get_node_rb)**
<br> Holme *et al.* [Attack vulnerability of complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.056109) (Physical Review E 2002)
* **[Vaccinate Node: Random](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-get_node_rnd)**
* **[Add Edge: PageRank](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-add_edge_pr)**
<br> Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://dl.acm.org/doi/10.1145/2396761.2396795) (CIKM 2012)
* **[Add Edge: Eigenvector Centrality](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-add_edge_eig)**
<br> Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://dl.acm.org/doi/10.1145/2396761.2396795) (CIKM 2012)
* **[Add Edge: Degree Centrality](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-add_edge_degree)**
<br>Tong *et al.* [Gelling, and melting, large graphs by edge manipulation](https://dl.acm.org/doi/10.1145/2396761.2396795) (CIKM 2012)
* **[Add Edge: Random](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-add_edge_rnd)**
Beygelzimer *et al.* [Improving network robustness by edge modification](https://www.sciencedirect.com/science/article/pii/S0378437105003523) (Physica A 2005)
* **[Add Edge: Preferential](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-add_edge_pref)**
Beygelzimer *et al.* [Improving network robustness by edge modification](https://www.sciencedirect.com/science/article/pii/S0378437105003523) (Physica A 2005)
* **[Rewire Edge: Random](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-rewire_edge_rnd)**
Beygelzimer *et al.* [Improving network robustness by edge modification](https://www.sciencedirect.com/science/article/pii/S0378437105003523) (Physica A 2005)
* **[Rewire Edge: Random Neighbor](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-rewire_edge_rnd_neighbor)**
Beygelzimer *et al.* [Improving network robustness by edge modification](https://www.sciencedirect.com/science/article/pii/S0378437105003523) (Physica A 2005)
* **[Rewire Edge: Preferential](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-rewire_edge_pref)**
Beygelzimer *et al.* [Improving network robustness by edge modification](https://www.sciencedirect.com/science/article/pii/S0378437105003523) (Physica A 2005)
* **[Rewire Edge: Preferential Random](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-rewire_edge_pref_rnd)**
Beygelzimer *et al.* [Improving network robustness by edge modification](https://www.sciencedirect.com/science/article/pii/S0378437105003523) (Physica A 2005)


**Simulation Frameworks:**
* **[Cascading Failure Models](https://graph-tiger.readthedocs.io/en/latest/api-cascading.html#api-cascading-Cascading)**
  * Motter and Lai [Cascade-based attacks on complex networks](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.66.065102) (Physical Review E 2002)
  * Crucitti, Latora, and Marchiori [Model for cascading failures in complex networks](https://doi.org/10.1103/PhysRevE.69.045104) (Physical Review E 2004)
  * Wei, Luo, and Zhang [Analysis of cascading failure in complex power networks under the load local preferential redistribution rule](https://doi.org/10.1016/j.physa.2011.12.030) (Physica A 2012)
  * Local allocation policies: equal/degree-weighted sharing, greedy or proportional spare-capacity sharing, and coordinated maximum-flow allocation. Supply application workloads, capacities, and initial failures; every policy transfers overflow rather than deliberately shedding work. See [the allocation tutorial](https://graph-tiger.readthedocs.io/en/latest/cascades.html#choose-a-local-allocation-policy) and [runnable comparisons](tests/experiments/simulations/cascading/local_allocation.py).
* **[Susceptible-Infected-Susceptible (SIS) Model](https://graph-tiger.readthedocs.io/en/latest/api-diffusion.html#api-diffusion-Diffusion)**
<br> Pastor-Satorras and Vespignani [Epidemic spreading in scale-free networks](https://doi.org/10.1103/PhysRevLett.86.3200) (Physical Review Letters 2001)
* **[Susceptible-Infected-Recovered (SIR) Model](https://graph-tiger.readthedocs.io/en/latest/api-diffusion.html#api-diffusion-Diffusion)**
<br> Kermack *et al.* [A contribution to the mathematical theory of epidemics](https://royalsocietypublishing.org/doi/10.1098/rspa.1927.0118) (Royal Society A 1927)

For information and opinion diffusion, see the
[Influence API](https://graph-tiger.readthedocs.io/en/latest/api-influence.html).

</details>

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
