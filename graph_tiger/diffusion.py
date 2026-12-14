import os
import numpy as np
from collections import defaultdict
from copy import deepcopy
from functools import partial
from numbers import Real

from graph_tiger._parallel import simulation_batches
from graph_tiger.simulations import Simulation
from graph_tiger.graphs import as_733
from graph_tiger.measures import spectral_radius
from graph_tiger.attacks import run_attack_method, get_attack_category
from graph_tiger.defenses import run_defense_method, get_defense_category
from graph_tiger.edge_manipulation import _apply_defense_step
from graph_tiger.utils import counter_random, select_backend


def _diffusion_steps(xp, sources, targets, infected, vaccinated, seed, model, steps, b, d, offset=0):
    """Yield synchronous states in the same contact and random-number order on both devices."""

    span = len(sources) + len(infected)
    for step in range(steps):
        edge_random = counter_random(xp, len(sources), seed, offset + step * span)
        node_random = counter_random(xp, len(infected), seed, offset + step * span + len(sources))
        successful = infected[sources] & ~infected[targets] & ~vaccinated[targets] & (edge_random < b)
        infected_new = xp.zeros(len(infected), dtype=xp.bool_)
        infected_new[targets[successful]] = True
        cured = infected & (node_random < d)
        infected = (infected | infected_new) & ~cured
        if model == 'SIR':
            vaccinated = vaccinated | cured
        yield infected, vaccinated


def _diffusion_batch(sources, targets, initial, model, steps, b, d, c, batch):
    """Return counts only. Each realization has its own seed and state arrays."""

    start, seeds = batch
    size = len(initial[0])
    curves = []
    for index, seed in enumerate(seeds, start):
        if index == 0:
            infected, vaccinated = initial
        else:
            infected = np.zeros(size, dtype=bool)
            selected = np.random.RandomState(seed).choice(size, size=int(c * size), replace=False)
            infected[selected] = True
            vaccinated = np.zeros(size, dtype=bool)
        curve = [np.count_nonzero(infected if model == 'SIS' else vaccinated)]
        states = _diffusion_steps(np, sources, targets, infected, vaccinated, seed, model, steps, b, d)
        for infected, vaccinated in states:
            curve.append(np.count_nonzero(infected if model == 'SIS' else vaccinated))
        curves.append(curve)
    return curves


class Diffusion(Simulation):
    """
    Simulates the propagation of a virus using either the SIS or SIR model :cite:`kermack1927contribution`.

    :param graph: contact network
    :param model: a string to set the model type (i.e., SIS or SIR)
    :param runs: an integer number of times to run the simulation
    :param steps: an integer number of steps to run a single simulation
    :param b: probability per contact (default 0.00208), omitted with a mapped probability
    :param d: float representing death rate of virus (probability of each infected node healing)
    :param c: fraction of initially infected nodes
    :param backend: cpu, gpu, or auto for synchronous state transitions
    :param kwargs: see parent class Simulation for additional options
    """

    _batch_history = 'none'

    def __init__(self, graph, model='SIS', runs=10, steps=5000, b=..., d=0.01, c=1, **kwargs):
        super().__init__(graph, runs, steps, **kwargs)

        if b is not ... and 'probability' in self.edge_fields:
            raise ValueError('choose b or an edge probability')
        self.prm.update({
            'model': model,
            'b': 0.00208 if b is ... else b,
            'd': d,
            'c': c,

            'diffusion': None,
            'method': None,
            'k': None,
            'backend': 'cpu',
            'min_gpu_nodes': None
        })

        self.prm.update(kwargs)
        self.validate_parameters()

        self.vaccinated = set()
        self.infected = set()

        if self.prm['plot_transition'] or self.prm['gif_animation']:
            self.node_pos, self.edge_pos = self.get_graph_coordinates()

        self.save_dir = os.path.join(os.getcwd(), 'plots', self.get_plot_title(steps))
        if kwargs.get('_prepare_plots', True):
            os.makedirs(self.save_dir, exist_ok=True)

        self.reset_simulation()

    def get_effective_strength(self):
        """
        Gets the effective strength of the virus. This is a factor of the spectral radius (first eigenvalue) of graph,
        the virus birth rate 'b' and the virus death rate 'd'

        :return: a float for virus effective strength
        """

        if self.prm['d'] == 0:
            return np.inf

        probability = self.edge_fields.get('probability')
        rate = 1 if probability else self.prm['b']
        radius = spectral_radius(self.graph, backend=self.prm['backend'], raw=True,
                                 edge_fields={'strength': probability} if probability else {},
                                 min_gpu_nodes=self.prm['min_gpu_nodes'])
        return round(radius * rate / self.prm['d'], 2)

    def reset_simulation(self):
        """
        Resets the simulation between each run
        """

        self.begin_reset()

        if self._prepared and self.prm['diffusion'] is None:
            self.graph = self.graph_og
        else:
            self.graph = self.graph_og.copy()
        self.vaccinated = set()
        self.sim_info = defaultdict()

        nodes = list(self.graph)
        selected = self.rng.choice(len(nodes), size=int(self.prm['c'] * len(nodes)), replace=False)
        self.infected = {nodes[i] for i in selected}

        # decrease network diffusion
        if self.prm['diffusion'] == 'min' and self.prm['k'] > 0:

            if get_attack_category(self.prm['method']) == 'node':
                self.vaccinated = set(run_attack_method(
                    self.graph, self.prm['method'], self.prm['k'],
                    seed=self.get_random_seed(), backend=self.prm['backend'],
                    edge_fields=self.edge_fields,
                    min_gpu_nodes=self.prm['min_gpu_nodes']
                ))
                self.infected = self.infected.difference(self.vaccinated)

            elif get_attack_category(self.prm['method']) == 'edge':
                edge_info = run_attack_method(
                    self.graph, self.prm['method'], self.prm['k'],
                    seed=self.get_random_seed(), backend=self.prm['backend'],
                    edge_fields=self.edge_fields,
                    min_gpu_nodes=self.prm['min_gpu_nodes']
                )
                self.graph.remove_edges_from(edge_info)
            else:
                raise ValueError('min diffusion requires an attack method')

        # increase network diffusion
        elif self.prm['diffusion'] == 'max' and self.prm['k'] > 0:

            if get_defense_category(self.prm['method']) == 'edge':
                edge_info = run_defense_method(
                    self.graph, self.prm['method'], self.prm['k'],
                    seed=self.get_random_seed(), backend=self.prm['backend'],
                    edge_fields=self.edge_fields, edge_attributes=self.prm.get('edge_attributes'),
                    min_gpu_nodes=self.prm['min_gpu_nodes']
                )

                for step in range(len(edge_info['added'])):
                    _apply_defense_step(self.graph, edge_info, step)
            else:
                raise ValueError('max diffusion requires an edge defense')

        elif self.prm['diffusion'] is not None:
            print(self.prm['diffusion'], "not available or k <= 0")

        self.track_simulation(step=0)

    def validate_parameters(self):
        """
        Validate discrete-time SIS/SIR parameters.
        """

        if self.prm['model'] not in ['SIS', 'SIR']:
            raise ValueError("model must be 'SIS' or 'SIR'")
        for key in ['b', 'd', 'c']:
            if not isinstance(self.prm[key], Real) or not 0 <= self.prm[key] <= 1:
                raise ValueError('{0} must satisfy 0 <= {0} <= 1'.format(key))
        if self.prm['runs'] <= 0:
            raise ValueError('runs must be positive')
        if self.prm['steps'] < 0:
            raise ValueError('steps must be nonnegative')
        if self.prm['diffusion'] not in [None, 'min', 'max']:
            raise ValueError("diffusion must be None, 'min', or 'max'")
        if self.prm['diffusion'] is not None and (self.prm['k'] is None or self.prm['k'] < 0):
            raise ValueError('k must be nonnegative when diffusion is requested')
        if self.prm['backend'] not in ['auto', 'cpu', 'gpu']:
            raise ValueError("backend must be one of 'auto', 'cpu', or 'gpu'")
        if (self.prm['min_gpu_nodes'] is not None
                and self.prm['min_gpu_nodes'] < 0):
            raise ValueError('min_gpu_nodes must be nonnegative')

    def track_simulation(self, step):
        """
          Keeps track of important simulation information at each step of the simulation

          :param step: current simulation iteration
          """

        self.sim_info[step] = {
            'status': [1 if n in self.infected else 0 for n in self.graph.nodes],
            'failed': len(self.infected),
            'recovered': len(self.vaccinated),
            'protected': self.vaccinated.copy()
        }

    def _edge_arrays(self):
        """Return stable source and target indices for every directed contact."""

        prepared = self._prepared if self.graph is self.graph_og else None
        if prepared and prepared.contacts is not None:
            return prepared.contacts
        node_order = tuple(self.graph.nodes)
        node_index = {node: index for index, node in enumerate(node_order)}
        sources = []
        targets = []
        for source in node_order:
            for target in self.graph.neighbors(source):
                sources.append(node_index[source])
                targets.append(node_index[target])
        contacts = node_order, np.asarray(sources, dtype=np.int64), np.asarray(targets, dtype=np.int64)
        if prepared:
            prepared.contacts = contacts
        return contacts

    def _transmission(self, nodes, sources, targets):
        key = self.edge_fields.get('probability')
        if key is None:
            return self.prm['b']
        return np.array([self.graph[nodes[i]][nodes[j]][key] for i, j in zip(sources, targets)])

    def _run_repetitions(self, count, jobs):
        """Share fixed contacts for unmodified CPU diffusion without per-step histories."""

        prm = self.prm
        if (self._history_mode() != 'none' or prm['backend'] != 'cpu'
                or prm['diffusion'] is not None or self._random_offset):
            return super()._run_repetitions(count, jobs)

        # A caller may have changed the first graph since reset. Later runs use graph_og.
        key = self.edge_fields.get('probability')
        if key and self.graph is not self.graph_og and any(
                not self.graph_og.has_edge(u, v) or data[key] != self.graph_og[u][v][key]
                for u, v, data in self.graph.edges(data=True)):
            return super()._run_repetitions(count, jobs)
        if self.graph is not self.graph_og and (
                tuple(self.graph) != tuple(self.graph_og) or
                any(tuple(self.graph[n]) != tuple(self.graph_og[n]) for n in self.graph)):
            return super()._run_repetitions(count, jobs)

        nodes, sources, targets = self._edge_arrays()
        initial = (np.asarray([n in self.infected for n in nodes], dtype=bool),
                   np.asarray([n in self.vaccinated for n in nodes], dtype=bool))
        rng = deepcopy(self._reset_rng)
        seeds = [self._run_seed] + rng.randint(0, np.iinfo(np.int32).max, size=count - 1).tolist()
        jobs = min(jobs, count)
        batches = [(i * count // jobs, seeds[i * count // jobs:(i + 1) * count // jobs])
                   for i in range(jobs)]
        run = partial(_diffusion_batch, sources, targets, initial, prm['model'],
                      prm['steps'], self._transmission(nodes, sources, targets), prm['d'], prm['c'])
        results = [curve for curves in simulation_batches(run, batches) for curve in curves]
        self._reset_rng.set_state(rng.get_state())
        return results

    def _run_array_simulation(self, selected):
        """Run synchronous SIS/SIR transitions with a NumPy or CuPy state."""

        if selected == 'gpu':
            import cupy as xp
        else:
            xp = np

        node_order, sources_host, targets_host = self._edge_arrays()
        sources = xp.asarray(sources_host, dtype=xp.int64)
        targets = xp.asarray(targets_host, dtype=xp.int64)
        infected = xp.asarray([node in self.infected for node in node_order], dtype=xp.bool_)
        vaccinated = xp.asarray([node in self.vaccinated for node in node_order], dtype=xp.bool_)
        self.track_simulation(step=0)
        offset = self._reserve_draws(self.prm['steps'] * (len(sources) + len(node_order)))
        states = _diffusion_steps(
            xp, sources, targets, infected, vaccinated, self._run_seed, self.prm['model'],
            self.prm['steps'], xp.asarray(self._transmission(node_order, sources_host, targets_host)),
            self.prm['d'], offset
        )
        for step, (infected, vaccinated) in enumerate(states):
            if selected == 'gpu':
                infected_host = xp.asnumpy(infected)
                vaccinated_host = xp.asnumpy(vaccinated)
            else:
                infected_host = infected
                vaccinated_host = vaccinated
            self.infected = {
                node for node, active in zip(node_order, infected_host) if active
            }
            self.vaccinated = {
                node for node, active in zip(node_order, vaccinated_host) if active
            }
            self.track_simulation(step + 1)

    def run_single_sim(self):
        """
        The initially infected nodes are chosen uniformly at random. At each time step,
        every infected-susceptible edge transmits independently with probability 'b'.
        Every node infected at the start of the step recovers with probability 'd' and
        becomes susceptible again in SIS or permanently recovered in SIR. NumPy and
        CuPy use the same counter-based random values for exact seeded parity.
        """

        selected = select_backend(
            self.graph, backend=self.prm['backend'], k=1,
            min_gpu_nodes=self.prm['min_gpu_nodes'],
            operation=self.prm['model'].lower()
        )['selected']
        self._run_array_simulation(selected)

        if self.prm['model'] == 'SIS':
            history = [self.sim_info[step]['failed'] for step in range(self.prm['steps'] + 1)]
        else:
            history = [self.sim_info[step]['recovered'] for step in range(self.prm['steps'] + 1)]

        return history

def main():
    graph = as_733()

    sis_params = {
        'model': 'SIS',
        'b': 0.001,  # karate=0.00208
        'd': 0.01,
        'c': 1,

        'runs': 1,
        'steps': 5000,
        'seed': 1,

        'diffusion': 'min',
        'method': 'ns_node',
        'k': 5,

        'plot_transition': True,
        'gif_animation': True,

        'edge_style': 'bundled',
        'node_style': 'force_atlas',
        'fa_iter': 20
    }

    ds = Diffusion(graph, **sis_params)
    results = ds.run_simulation()
    ds.plot_results(results)

    # sir_params = {
    #     'model': 'SIR',
    #     'b': 0.00208,
    #     'd': 0.01,
    #     'c': 0.1,
    #     'runs': 10,
    #     'steps': 5000,
    #
    #     'diffusion': 'min',
    #     'method': 'add_edge_random',
    #     'k': 15,
    #
    #     'seed': 1,
    #     'fast_plot': False,
    #     'plot_transition': True,
    #     'gif_animation': True
    # }

    # ds = Diffusion(graph, sir_params)
    # results = ds.run_simulation()
    # ds.plot_results(results)


if __name__ == '__main__':
    main()
