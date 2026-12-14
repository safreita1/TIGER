[![Run Python Tests](https://github.com/safreita1/TIGER/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/safreita1/TIGER/actions/workflows/ci.yml)
![Version](https://img.shields.io/pypi/v/graph-tiger?color=dark)
[![Python 3](https://img.shields.io/badge/python-3.8|3.9|3.10|3.11|3.12|3.13|3.14-blue.svg)](https://www.python.org/downloads/)
[![Python 3](https://img.shields.io/badge/OS-Ubuntu|Mac|Windows-blue.svg)](https://www.python.org/downloads/release/python-360/)
[![Documentation Status](https://readthedocs.org/projects/graph-tiger/badge/?version=latest)](https://graph-tiger.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2006.05648-b31b1b.svg)](https://arxiv.org/pdf/2006.05648.pdf)


![TIGER Library](images/tiger-logo.jpg)

**TIGER** is a Python toolkit for studying robustness and vulnerability on
weighted and unweighted NetworkX graphs. Use it to

1. **Quantify** network *vulnerability* and *robustness*, 
2. **Simulate** network attacks, cascading failures, epidemics, and information or opinion diffusion
3. **Augment** a network's structure to resist *attacks* and recover from *failure* 
4. **Regulate** the dissemination of entities on a network (e.g., viruses, propaganda). 

<!---TIGER contains a wide range of techniques across conferences and journals in data mining ([ICDM](http://icdm.bigke.org/), 
[CIKM](http://www.cikmconference.org/), [SDM](https://www.siam.org/conferences/cm/conference/sdm21), [DMKD](https://www.springer.com/journal/10618)), 
and the natural sciences ([Physica A](https://www.journals.elsevier.com/physica-a-statistical-mechanics-and-its-applications), 
[Physical Review E](https://journals.aps.org/pre/), [EPJ](https://www.epj.org/)). 
-->

For additional information, take a look at the **[Documentation](https://graph-tiger.readthedocs.io/)** and our paper:

[**Evaluating Graph Vulnerability and Robustness using TIGER**](https://arxiv.org/pdf/2006.05648.pdf).
[**Scott Freitas**](https://scottfreitas.com), Diyi Yang, Srijan Kumar, Hanghang Tong, and Duen Horng (Polo) Chau.
*CIKM Resource Track, 2021.*

--------------------------------------------------------------------------------

### Setup
To quickly get started, install TIGER using pip

```sh
python -m pip install --upgrade graph-tiger
``` 

The default installation is CPU-only. NVIDIA GPU support is optional because
the package must match the installed CUDA generation. On CUDA 12 or CUDA 13,
install one of:

```sh
$ pip install "graph-tiger[gpu-cu12]" --extra-index-url https://pypi.nvidia.com
$ pip install "graph-tiger[gpu-cu13]" --extra-index-url https://pypi.nvidia.com
```

Run `tiger-gpu-status` before and after installing a GPU extra. It detects an
NVIDIA device without importing CuPy, then verifies that CuPy can allocate and
synchronize on the device and that NetworkX can see nx-cugraph. RAPIDS
centrality acceleration requires Linux or Windows through WSL2; native Windows
can use TIGER's CuPy measures but not nx-cugraph.

To run the tutorial files from a [TIGER checkout](https://github.com/safreita1/TIGER.git),
create a fresh environment and run `python -m pip install -e .` followed by
`python examples/02_choose.py` from the repository root.
To run the CPU checks, install `python -m pip install -e ".[test]"` and run
`python -m pytest tests --ignore=tests/integration/test_visualizations.py`. The full plotting
suite needs the visualization extra, which includes an FFmpeg executable
on Windows. Install FFmpeg separately on Linux and macOS.
See the [test and experiment guide](tests/README.md) to run individual suites,
compare search costs or [reproduce MIOBI](tests/reproduction/miobi/README.md).
The [structural score guide](docs/source/plans.rst) explains current and reference
populations and how to sample alternative-path betweenness. Set `k` for
routes per pair and `q` for the number of sampled endpoint pairs. Omit
`q` for full enumeration. The [reproduction guide](docs/source/reproducibility.rst) separates
published table comparisons, independent formula checks and new experiments.

--------------------------------------------------------------------------------

### Guides

Use the [generator guide](https://graph-tiger.readthedocs.io/en/latest/network-inputs.html#generators)
to choose a random graph family. The [timeline examples](https://graph-tiger.readthedocs.io/en/latest/combinations.html#support-loss)
show how to model shared outages, delayed support loss and repairs. Replay a
plan with `trace='graph'` and use `plot_timeline` to check its changing topology.

The **[documentation](https://graph-tiger.readthedocs.io/)** includes guides for [loading graphs](https://graph-tiger.readthedocs.io/en/latest/network-inputs.html), [robustness measures](https://graph-tiger.readthedocs.io/en/latest/measures.html), [attack types](https://graph-tiger.readthedocs.io/en/latest/attacks.html), [defense measures](https://graph-tiger.readthedocs.io/en/latest/defenses.html), [epidemic simulations](https://graph-tiger.readthedocs.io/en/latest/epidemics.html), [information diffusion](https://graph-tiger.readthedocs.io/en/latest/influence.html), [cascading failures](https://graph-tiger.readthedocs.io/en/latest/cascades.html), [visualization](https://graph-tiger.readthedocs.io/en/latest/visualization.html), and optional [GPU acceleration](https://graph-tiger.readthedocs.io/en/latest/gpu.html).

--------------------------------------------------------------------------------

### Citing

If you find *TIGER* useful in your research, please consider citing the following paper:

```bibtex
@article{freitas2021evaluating,
    title={Evaluating Graph Vulnerability and Robustness using TIGER},
    author={Freitas, Scott and Yang, Diyi and Kumar, Srijan and Tong, Hanghang and Chau, Duen Horng},
    journal={ACM International Conference on Information and Knowledge Management},
    year={2021}
}
```

--------------------------------------------------------------------------------


### Use edge weights

A passenger can reach C from A in one hop, but the two-hop route is faster.
Map the edge attribute that represents travel time to the `distance` role.

```python
import networkx as nx
from graph_tiger.measures import run_measure

graph = nx.Graph()
graph.add_edge("A", "B", minutes=2)
graph.add_edge("B", "C", minutes=3)
graph.add_edge("A", "C", minutes=8)
assert run_measure(graph, "diameter") == 1
assert run_measure(graph, "diameter", edge_fields={"distance": "minutes"}) == 5
```

If your input uses NetworkX’s `weight` attribute for minutes, pass
`edge_fields={"distance": "weight"}`. The [travel time and capacity example](examples/10_portfolio.py)
uses two fields together. The [epidemic example](examples/06_process.py) uses a different
transmission probability on each contact and sets it for a new link.

### Choose and evaluate a plan

TIGER 0.9.0 introduces `optimize` and `evaluate` for experiments on simple,
undirected graphs. The example below uses unit links. When edges carry
several quantities, pass a single mapping such as
`edge_fields={"distance": "minutes", "strength": "traffic", "capacity": "seats"}`
to measures, attacks, defenses, simulations and plans. Use one entry for
a single field. See the [role table and worked example](https://graph-tiger.readthedocs.io/en/latest/combinations.html#weighted-plans).

```python
import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize

graph = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 4), (1, 5)])
plan = optimize(graph, action='add_edge', budget=3,
                objective='algebraic_connectivity', direction='maximize',
                method='joint', spend='exact', seed=29)
report = evaluate(graph, plan, metrics=['algebraic_connectivity', 'average_inverse_distance'])
print(plan['actions'], plan['spent'], report['scores'])
```

All 120 triples are compared. Adding 0–3, 3–4 and 3–5 raises algebraic
connectivity from about 0.486 to 2. Both ranking once and recomputing
the best next move reach 1 on this example.

For larger CPU experiments, pass `n_jobs=4` to `optimize`, `evaluate`,
`run_simulation` or `alternative_betweenness`. The default is one worker.
Use `n_jobs=-1` for all available CPUs. Set a seed to compare the same
trials across worker counts. Each worker needs room for its own graph.
For repeated simulations, `n_jobs='auto'` estimates a CPU budget from
the model, graph size, runs and steps.
[Prepare a fixed graph once](https://graph-tiger.readthedocs.io/en/latest/parallelism.html#simulation-sweeps)
to reuse contacts for diffusion or intact CPU betweenness for cascades.
For short jobs, [time the first call and repeated calls separately](https://graph-tiger.readthedocs.io/en/latest/parallelism.html#timing-workers).
When sampling or using a partial spectrum, [check accuracy against a full score](https://graph-tiger.readthedocs.io/en/latest/gpu.html#gpu-accuracy)
before comparing devices.
In a parallel run, TIGER limits supported BLAS and OpenMP libraries to
one thread per worker. Serial calls keep your settings. If you already
parallelize across datasets, [set the limit in your outer pool](https://graph-tiger.readthedocs.io/en/latest/parallelism.html#native-threads).
See the [parallel experiment example](examples/06_process.py),
[CPU and GPU support tables](https://graph-tiger.readthedocs.io/en/latest/parallelism.html)
and [experiment combinations](https://graph-tiger.readthedocs.io/en/latest/combinations.html).

![Three additions selected by ranked, greedy and joint search. The final scores are 1, 1 and 2.](docs/source/_extra/plan-results/selection.svg)

| Task | Use |
| --- | --- |
| Inspect a single metric | `run_measure` with optional `raw=True` for full precision |
| Select a named policy | `run_attack_method` or `run_defense_method` |
| Choose edits under a budget | `optimize` with an explicit objective and direction |
| Compare observations and replay decisions | `evaluate` with fixed outages or a timed scenario |
| Run an epidemic or influence study | `Diffusion` or `Influence` |

Try the [13 runnable examples](examples/)
and the [experiment guide](https://graph-tiger.readthedocs.io/en/latest/plans.html).
The [timing example](examples/05_timing.py)
shows why installing one link immediately can leave 10 of 15 pairs reachable.
Waiting two rounds leaves just one pair reachable in the same example.
For a larger network, [shortlist replacements and verify their gains](examples/12_spectral_shortlist.py).
Use `resistance_decrease` to compare signed link changes without a full spectrum.
The [reference measurements](tests/README.md#reference-measurements) explain how to
check exact scores, measure approximation error and reproduce the comparisons.

For a capacity-constrained network, the [portfolio example](examples/10_portfolio.py)
selects a bypass for three credits. It delivers six of eight units on the
design case and four under an unseen outage. See also [observed repairs](examples/11_observed_response.py),
[verified spectral proposals](examples/12_spectral_shortlist.py) and
[monitor placement](examples/13_monitoring.py). The [API reference](docs/source/api-plans.rst)
explains units, weight conventions and the search limits.

### Quick Examples

#### EX 1. Calculate graph robustness (e.g., spectral radius, effective resistance)
    from graph_tiger.measures import run_measure
    from graph_tiger.graphs import graph_loader
    
    graph = graph_loader(graph_type='BA', n=1000, seed=1)
    
    spectral_radius = run_measure(graph, measure='spectral_radius')
    print("Spectral radius:", spectral_radius)
    
    effective_resistance = run_measure(graph, measure='effective_resistance')
    print("Effective resistance:", effective_resistance)
        
    

### EX 2. Run a cascading failure simulation on a Barabasi Albert graph

Use `model='motter_lai'` for permanent overload failures or `model='crucitti'` for dynamic edge-efficiency congestion. Crucitti results are average network efficiencies and are already normalized.

    from graph_tiger.cascading import Cascading
    from graph_tiger.graphs import graph_loader
    
    graph = graph_loader('BA', n=400, seed=1)
    
    params = {
        'model': 'motter_lai',
        'runs': 1,
        'steps': 100,
        'seed': 1,

        'r': 0.2,
        'c': int(0.1 * len(graph)),
    
        'k_a': 30,
        'attack': 'rb_node',
        'attack_approx': int(0.1 * len(graph)),
    
        'k_d': 0,
        'defense': None,
    
        'robust_measure': 'largest_connected_component',
    
        'plot_transition': True,  # False turns off key simulation image "snapshots"
        'gif_animation': False,  # True creates a video of the simulation (MP4 file)
        'gif_snaps': False,  # True saves each frame of the simulation as an image
    
        'edge_style': 'bundled',
        'node_style': 'force_atlas',
        'fa_iter': 2000,
    }
    
    cascading = Cascading(graph, **params)
    results = cascading.run_simulation()
    
    cascading.plot_results(results)
    
Step 0: Initial attacked state | Step 6: Beginning of cascading failure | Step 100: Final simulated state
:-------------------------:|:-------------------------:|:-------------------------:
![](images/Cascading--step=0,l=0.8,r=0.2,k_a=30,attack=rb_node,k_d=0,defense=None.jpg)  |  ![](images/Cascading--step=6,l=0.8,r=0.2,k_a=30,attack=rb_node,k_d=0,defense=None.jpg)  |  ![](images/Cascading--step=99,l=0.8,r=0.2,k_a=30,attack=rb_node,k_d=0,defense=None.jpg)
    
    
[comment]: ![](images/Cascading--step=100,l=0.8,r=0.2,k_a=30,attack=rb_node,k_d=0,defense=None_results.jpg)
    
### EX 3. Run an SIS virus simulation on a Barabasi Albert graph
    from graph_tiger.diffusion import Diffusion
    from graph_tiger.graphs import graph_loader
    
    graph = graph_loader('BA', n=400, seed=1)
    
    
    sis_params = {
        'model': 'SIS',
        'b': 0.001,
        'd': 0.01,
        'c': 1,
    
        'runs': 1,
        'steps': 5000,
        'seed': 1,
    
        'diffusion': 'min',
        'method': 'ns_node',
        'k': 5,
    
        'plot_transition': True,
        'gif_animation': False,
    
        'edge_style': 'bundled',
        'node_style': 'force_atlas',
        'fa_iter': 2000
    }
    
    diffusion = Diffusion(graph, **sis_params)
    results = diffusion.run_simulation()
    
    diffusion.plot_results(results)
    
    
Step 0: Virus infected network |Step 80: Partially infected network | Step 4999: Virus contained
:-------------------------:|:-------------------------:|:-------------------------:
![](images/SIS_epidemic--step=0,diffusion=min,method=ns_node,k=5.jpg)  |![](images/SIS_epidemic--step=80,diffusion=min,method=ns_node,k=5.jpg)  |  ![](images/SIS_epidemic--step=4999,diffusion=min,method=ns_node,k=5.jpg)

[comment]: ![](images/SIS_epidemic--step=5000,diffusion=min,method=ns_node,k=5_results.jpg)

--------------------------------------------------------------------------------

### Techniques Implemented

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
* **[Spectral Radius](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-spectral_radius)** (**GPU Accelerated: :heavy_check_mark:**)
<br> Tong *et al.* [On the Vulnerability of Large Graphs](http://people.seas.harvard.edu/~babis/netshield-icdm10.pdf) (ICDM 2010)
* **[Spectral Gap](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-spectral_gap)** (**GPU Accelerated: :heavy_check_mark:**)
<br> Estrada [Network robustness to targeted attacks. The interplay of expansibility and degree distribution](https://link.springer.com/article/10.1140/epjb/e2006-00330-7) (European Physical Journal B 2006)
* **[Natural Connectivity](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-natural_connectivity)** (**GPU Accelerated: :heavy_check_mark:**)
<br> Jun *et al.* [Natural connectivity of complex networks](https://iopscience.iop.org/article/10.1088/0256-307X/27/7/078902) (Chinese Physics Letters 2010)
* **[Approximate Natural Connectivity](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-natural_connectivity)** (**GPU Accelerated: :heavy_check_mark:**)
* **[Spectral Scaling](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-spectral_scaling)** (**GPU Accelerated: :heavy_check_mark:**)
<br> Estrada [Network robustness to targeted attacks. The interplay of expansibility and degree distribution](https://link.springer.com/article/10.1140/epjb/e2006-00330-7) (European Physical Journal B 2006)
* **[Generalized Robustness Index](https://graph-tiger.readthedocs.io/en/latest/api-measures.html#api-measures-generalized_robustness_index)** (**GPU Accelerated: :heavy_check_mark:**)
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
* **[Remove Node: Netshield](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_node_ns)**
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
* **[Remove Edge: Netshield Line](https://graph-tiger.readthedocs.io/en/latest/api-attacks.html#api-attacks-get_edge_line_ns)**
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
* **[Vaccinate Node: Netshield](https://graph-tiger.readthedocs.io/en/latest/api-defenses.html#api-defenses-get_node_ns)**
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

TIGER implements SIS and SIR as synchronous, discrete-time stochastic processes on a contact network.

--------------------------------------------------------------------------------

### License

[MIT License](LICENSE)
