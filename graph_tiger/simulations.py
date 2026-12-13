import os
import random
import platform
from copy import copy, deepcopy
from functools import cached_property
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.interpolate import interp1d
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap

from graph_tiger._parallel import simulation_batches, simulation_workers
from graph_tiger.utils import get_sparse_graph


class _PreparedGraph:
    """An explicit snapshot shared by simulations in a parameter sweep."""

    def __init__(self, graph):
        self.graph = nx.freeze(graph.copy())
        self.contacts = None
        self.cascade_load = None


class Simulation:
    """
    The parent class for all simulation classes i.e., attack, defense, cascading failure and diffusion models.
    Provides a shared set of functions, largely for network visualization and plotting of results

    :param graph: undirected NetworkX graph
    :param runs: number of times to run the simulation
    :param steps: number of time steps to run each simulation
    :param n_jobs: CPU workers for repetitions (1 for serial, -1 for all CPUs or 'auto' for a model-based estimate)
    :param kwargs: optional parameters to change visualization settings
    """
    def __init__(self, graph, runs, steps, **kwargs):
        self._prepared = graph if isinstance(graph, _PreparedGraph) else None
        self.graph_og = self._prepared.graph if self._prepared else graph.copy()
        self.graph = self.graph_og if self._prepared else graph
        self._record_history = True

        self.prm = {
            'runs': runs,
            'steps': steps,

            'seed': 1,
            'n_jobs': 1,
            'max_val': 1,

            'gif_animation': False,
            'gif_snaps': False,
            'plot_transition': False,

            'edge_style': None,
            'node_style': None,
            'fa_iter': 200
        }

        self.prm.update(kwargs)

        if isinstance(runs, bool) or not isinstance(runs, (int, np.integer)) or runs <= 0:
            raise ValueError('runs must be a positive integer')
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError('steps must be a nonnegative integer')

        for key in ('k_a', 'k_d'):
            count = self.prm.get(key, 0)
            if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 0:
                raise ValueError(key + ' must be a nonnegative integer')
        simulation_workers(self.prm['n_jobs'], self.prm.get('backend', 'cpu'), self.graph, runs, steps)
        self.sim_info = defaultdict()

        self._reset_rng = np.random.RandomState(self.prm['seed'])
        self._run_seed = self.prm['seed']
        self.random = random.Random(self.prm['seed'])
        self.rng = np.random.RandomState(self.prm['seed'])

    @staticmethod
    def prepare_graph(graph):
        """Snapshot a NetworkX graph for repeated simulations on one topology.

        Pass the returned object as the graph argument to a simulation class.
        Diffusion reuses contacts and CPU cascades reuse matching intact loads.
        Prepare a new snapshot after changing the input graph or its attributes.
        """
        return _PreparedGraph(graph)

    @cached_property
    def sparse_graph(self):
        """Return the original adjacency matrix, building it only on first access."""
        return get_sparse_graph(self.graph_og)

    def begin_reset(self):
        """
        Start the next reproducible simulation run.
        """

        seed = int(self._reset_rng.randint(0, np.iinfo(np.int32).max))
        self._run_seed = seed
        self._random_offset = 0
        self.random = random.Random(seed)
        self.rng = np.random.RandomState(seed)

    def _reserve_draws(self, count):
        """Reserve distinct random counters until the next reset."""

        offset = self._random_offset
        self._random_offset += count
        return offset

    def get_random_seed(self):
        """
        Return the next reproducible seed for a child operation.
        """

        return int(self.rng.randint(0, np.iinfo(np.int32).max))

    def child_class(self):
        """
        Gets the child class name
        :return: string
        """
        return self.__class__.__name__

    def get_graph_coordinates(self):
        """
        Gets the graph coordinates, which can be:
        (1) set in the graph itself with the 'pos' tag on the vertices,
        (2) positioned according to the force atlas2 algorithm,
        (3) positioned using a spectral layout.

        Then lays out the edges, can be curved, bundled, or straight

        :return: Tuple containing node and edge positions
        """
        edge_pos = None

        node_pos = {k: v['pos'] for k, v in dict(self.graph.nodes).items() if 'pos' in v}   # check graph for coords
        node_pos = node_pos if len(node_pos) == len(self.graph) else None

        # node positions
        if self.prm['node_style'] == 'force_atlas' and node_pos is None:
            try:
                from fa2 import ForceAtlas2
            except ImportError as exc:
                raise ImportError("ForceAtlas2 layout requires the 'visualization' extra") from exc

            force = ForceAtlas2(outboundAttractionDistribution=True, edgeWeightInfluence=0, scalingRatio=6.0, verbose=False)
            node_pos = force.forceatlas2_networkx_layout(self.graph, pos=None, iterations=self.prm['fa_iter'])

        elif node_pos is None:
            node_pos = nx.spectral_layout(self.graph)

        # edge positions
        if self.prm['edge_style'] == 'bundled':
            try:
                from datashader.bundling import hammer_bundle
            except ImportError as exc:
                raise ImportError("edge bundling requires the 'visualization' extra") from exc

            # Datashader joins endpoints to the position table by row index.
            index = {node: i for i, node in enumerate(self.graph)}
            pos = pd.DataFrame([node_pos[node] for node in self.graph], columns=['x', 'y'])
            edges = [(index[u], index[v]) for u, v in self.graph.edges()]
            edge_pos = hammer_bundle(pos, pd.DataFrame(edges, columns=['source', 'target']))

        return node_pos, edge_pos

    def plot_results(self, results):
        """
        Plots the compiled simulation results

        :param results: a list of floats representing each simulation output
        """
        normalize = self.child_class() == 'Diffusion' or self.prm.get('robust_measure') == 'largest_connected_component'
        results_plot = [r / len(self.graph_og) for r in results] if normalize and len(self.graph_og) > 0 else results

        fig = plt.figure(figsize=(6.4, 4.8))

        if self.child_class() == 'Diffusion':
            plt.plot(results_plot, label="Effective strength: {}".format(self.get_effective_strength()))

            if self.prm['model'] == 'SIS':
                plt.ylabel('Infected Nodes')
            else:
                plt.ylabel('Recovered Nodes')

            plt.legend()
            plt.yscale('log')
            plt.ylim(0.001, 1)

        elif self.child_class() == 'Cascading' or self.child_class() == 'Attack' or self.child_class() == 'Defense':
            plt.plot(results_plot)
            plt.ylabel(self.prm['robust_measure'])
            if normalize:
                plt.ylim(0, 1)

        plt.xlabel('Steps')
        plt.title(self.child_class())
        plt.savefig(os.path.join(self.save_dir, self.get_plot_title(self.prm['steps']) + '_results.pdf'))
        plt.close(fig)

    def get_plot_title(self, step):
        """
        Gets the title for each plot

        :param step: the current simulation iteration
        :return: title string
        """
        if self.child_class() == 'Diffusion':
            title = '{}_epidemic--step={},diffusion={},method={},k={}'.format(self.prm['model'], step, self.prm['diffusion'], self.prm['method'], self.prm['k'])

        elif self.child_class() == 'Cascading':
            title = 'Cascading--step={},l={},r={},k_a={},attack={},k_d={},defense={}'.format(step, self.prm['l'], self.prm['r'], self.prm['k_a'],
                                                                                            self.prm['attack'], self.prm['k_d'], self.prm['defense'])
        elif self.child_class() == 'Attack':
            title = 'Attack--step={},attack={},k_d={},defense={}'.format(step, self.prm['attack'], self.prm['k_d'], self.prm['defense'])

        elif self.child_class() == 'Defense':
            title = 'Defense--step={},attack={},k_a={},defense={}'.format(step, self.prm['attack'], self.prm['k_a'], self.prm['defense'])

        else:
            title = ''

        return title

    def plot_graph_transition(self, sim_info):
        """
        Helper function to decide which snapshots to take for network visualization

        :param sim_info: the information stored at each step in the simulation
        """
        history = [info['failed'] for step, info in sim_info.items()]

        start = history[0]
        end = history[-1]
        middle = start - int((start - end) / 2)
        mid_step, _ = min(enumerate(history), key=lambda x: abs(x[1] - middle))

        steps_to_plot = [0, 1, 2, mid_step, self.prm['steps']]

        for step in sorted(set([step for step in steps_to_plot if step in sim_info])):
            self.plot_network(step=step)

    def get_visual_settings(self, step):
        """
        Sets the visual settings for the network visualization

        :param step: current iteration of the simulation
        :return: four lists, each containing a number corresponding to the size or color of each node in the graph + cmap representing color scheme
        """
        if self.child_class() == 'Cascading':
            nc, ns = [], []
            ew = 1
            ec = 'gray'

            for node, load in zip(self.graph_og.nodes, self.sim_info[step]['status']):
                capacity = self.capacity[node]
                if self.prm['max_val'] > 0:
                    cval = interp1d([0, self.prm['max_val']], [20, 1500])
                    ns.append(float(cval(capacity)))
                else:
                    ns.append(20)

                if capacity > 0 and load <= capacity:
                    cval = interp1d([0, capacity], [0, 0.8])
                    nc.append(float(cval(load)))
                elif load > capacity:
                    nc.append(1)
                else:
                    nc.append(0)

            cmap = plt.get_cmap('jet', 5)

        elif self.child_class() == 'Diffusion':
            nc, ns = [], []
            ew = 0.1
            ec = '#1F76B4'

            for node, s in zip(self.graph_og.nodes, self.sim_info[step]['status']):
                if node in self.sim_info[step]['protected']:
                    nc.append(0.5)
                    ns.append(200)
                elif s == 1:
                    nc.append(s)
                    ns.append(40)
                else:
                    nc.append(s)
                    ns.append(20)
            cmap = LinearSegmentedColormap.from_list('mycmap', ['#67CAFF', '#17255A', '#FF5964'])

        elif self.child_class() == 'Attack' or self.child_class() == 'Defense':
            ew = 5
            ec = 'gray'
            nc = self.sim_info[step]['status']
            ns = [120 if status == 1 else 40 for status in self.sim_info[step]['status']]
            cmap = plt.get_cmap('gist_rainbow_r')

        nc = np.array(nc)
        ns = np.array(ns)

        return nc, ns, ec, ew, cmap

    def draw_graph(self, step):
        """
        Draws the graph

        :param step: current iteration of the simulation
        :return: matplotlib.collections.PathCollection PathCollection` of the nodes.
        """
        nc, ns, ec, ew, cmap = self.get_visual_settings(step)

        if self.prm['edge_style'] == 'bundled':
            plt.plot(self.edge_pos.x, self.edge_pos.y, zorder=1, linewidth=ew, color=ec)

        else:
            nx.draw_networkx_edges(self.graph, pos=self.node_pos, width=ew, edge_color=ec)

        nodes = nx.draw_networkx_nodes(self.graph, pos=self.node_pos, cmap=cmap, vmin=0, vmax=self.prm['max_val'], node_size=ns, node_color=nc)

        return nodes

    def plot_network(self, step):
        """
        Plots the compiled simulation results

        :param step: current iteration of the simulation
        """
        fig = plt.figure(figsize=(20, 20))

        self.draw_graph(step)

        plt.axis('image')
        title = self.get_plot_title(step)
        plt.savefig(os.path.join(self.save_dir, title + '.pdf'))
        plt.close(fig)


    def create_simulation_gif(self):
        """
        Save MP4 on supported platforms and optional PDF frames on all platforms.
        """
        fig = plt.figure(figsize=(20, 20))
        nodes = self.draw_graph(step=0)

        def update(step):
            nc, ns, _, _, _ = self.get_visual_settings(step)

            nodes.set_array(nc)
            nodes.set_sizes(ns)

            if self.prm['gif_snaps']:
                snap_dir = os.path.join(self.save_dir, 'gif_snaps/')
                os.makedirs(snap_dir, exist_ok=True)

                plt.savefig(snap_dir + 'step_{}.pdf'.format(step))

            return nodes,

        if self.child_class() == 'Diffusion':
            frames = list(range(0, self.prm['steps'] + 1, 10))
            if self.prm['steps'] not in frames:
                frames.append(self.prm['steps'])
            interval = 20
            fps = 5
        elif self.child_class() == 'Cascading':
            frames = self.prm['steps'] + 1
            interval = 20
            fps = 3
        else:
            frames = self.prm['steps'] + 1
            interval = 20
            fps = 1

        if platform.system() != 'Windows':
            anim = animation.FuncAnimation(fig, update, frames=frames, interval=interval, blit=not self.prm['gif_snaps'], repeat=False)
            writer = animation.FFMpegWriter(fps=fps, extra_args=['-vcodec', 'libx264'])

            title = self.get_plot_title(self.prm['steps'])
            gif_path = os.path.join(self.save_dir, title + '.mp4')
            anim.save(gif_path, writer=writer)
        elif self.prm['gif_snaps']:
            for step in range(frames) if isinstance(frames, int) else frames:
                update(step)
            print('Saved PDF snapshots. MP4 export is unavailable on Windows.')
        else:
            print('MP4 export is unavailable on Windows. Set gif_snaps=True to save PDF snapshots.')

        plt.close(fig)

    def _history_mode(self):
        # Subclasses and instance-level hooks can consume intermediate states.
        if {'run_single_sim', 'reset_simulation', 'track_simulation'}.intersection(vars(self)):
            return 'all'
        return vars(type(self)).get('_batch_history', 'all')

    def _run_batch(self, start, stop, count):
        """Run consecutive realizations, keeping any history visible after reset."""

        history = self._history_mode()
        results = []
        try:
            for i in range(start, stop):
                self._record_history = history == 'all' or (history == 'last' and i == count - 1)
                if i:
                    self.reset_simulation()
                results.append(self.run_single_sim())
        finally:
            self._record_history = True
        return results

    def _batch_template(self, first=False):
        """Drop state that the next reset replaces. Keep custom simulations intact."""

        history = self._history_mode()
        if history == 'all' or self.child_class() == 'Diffusion':
            return self

        model = copy(self)
        model._prepared = None
        model.__dict__.pop('sparse_graph', None)
        if history == 'last':
            # Attack and Defense copy graph on reset, then edit graph_.
            model.graph_og = self.graph
            if not first:
                model.graph_ = None
        elif not first:
            model.graph = self.graph_og
            model.sim_info = {}
        return model

    def _parallel_runs(self, count, jobs):
        """Keep the caller's first state and send a smaller reset template to later batches."""

        try:
            from joblib.externals import cloudpickle
        except ImportError:
            import cloudpickle

        initial = cloudpickle.dumps(self._batch_template(first=True))
        template = self._batch_template()
        model = initial if template is self else cloudpickle.dumps(template)
        rng = deepcopy(self._reset_rng)
        jobs = min(count, jobs)
        batches = []
        for i in range(jobs):
            start, stop = i * count // jobs, (i + 1) * count // jobs
            batches.append((initial if i == 0 else model, start, stop, rng.get_state()))
            rng.randint(0, np.iinfo(np.int32).max, size=stop - max(start, 1))

        def run(batch):
            payload, start, stop, state = batch
            simulation = cloudpickle.loads(payload)
            simulation._reset_rng.set_state(state)
            results = simulation._run_batch(start, stop, count)
            keep = simulation._history_mode() != 'none'
            return results, simulation.sim_info if keep and stop == count else None

        results = []
        for curves, history in simulation_batches(run, batches):
            results.extend(curves)
            if history is not None:
                self.sim_info = history
        self._reset_rng.set_state(rng.get_state())
        return results

    def _run_repetitions(self, count, jobs):
        if jobs == 1 or count == 1:
            return self._run_batch(0, count, count)
        return self._parallel_runs(count, jobs)

    def run_simulation(self, n_jobs=None):
        """
        Averages the simulation over the number of 'runs'.

        :param n_jobs: override the configured worker count for this call.
        :return: a list containing the average value at each 'step' of the simulation.
        """
        print('Running simulation {} times'.format(self.prm['runs']))

        runs = int(self.prm['runs'])
        jobs = simulation_workers(
            self.prm['n_jobs'] if n_jobs is None else n_jobs, self.prm.get('backend', 'cpu'),
            self.graph_og, runs, self.prm['steps'],
            self.prm.get('model', self.child_class()), self.prm.get('c')
        )
        # Only the first realization writes figures, always in the caller.
        local = int(bool(self.prm['plot_transition'] or self.prm['gif_animation']))
        sim_results = []
        if local:
            sim_results.append(self.run_single_sim())

            if self.prm['plot_transition']:
                self.plot_graph_transition(self.sim_info)

            if self.prm['gif_animation']:
                self.create_simulation_gif()

            self.reset_simulation()

        if local < runs:
            sim_results.extend(self._run_repetitions(runs - local, jobs))
            self.reset_simulation()

        result_length = len(sim_results[0])
        if any(len(result) != result_length for result in sim_results):
            raise ValueError('simulation runs returned different timeline lengths')

        avg_results = []
        for t in range(result_length):
            avg_results.append(np.mean([sim_results[r][t] for r in range(self.prm['runs'])]))

        return avg_results

    def reset_simulation(self):
        """
        Implemented by child class
        """
        pass

    def run_single_sim(self):
        """
        Implemented by child class
        """
        pass

    def get_effective_strength(self):
        """
        Implemented by child class
        """
        pass
