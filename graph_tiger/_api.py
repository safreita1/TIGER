"""Convenience functions over the existing graph, measure and simulation APIs."""

from inspect import Parameter, signature

from graph_tiger._direction import policy_details
from graph_tiger._metrics import labeled_measure, measure_details, selections
from graph_tiger._validation import integer
from graph_tiger.measures import run_measure


def measure(graph, name, *, errors='raise', **options):
    """Calculate a full-precision score or vector. Coerce numerical failures with errors='coerce'."""
    name, settings = selections(name, None, single=True)
    if settings:
        if options.keys() & settings[name].keys():
            raise ValueError('supply each measure option only once')
        options.update(settings[name])
    if 'raw' in options or 'errors' in options or errors not in ('raise', 'coerce'):
        raise ValueError('measure uses full precision. Supply errors at the top level')
    name, options = labeled_measure(name, options)
    return run_measure(graph, name, raw=True, errors=errors, **options)


def _discover(keys, details, describe):
    if not isinstance(details, bool):
        raise TypeError('details must be a boolean')
    return {key: describe(key) for key in keys} if details else list(keys)


def get_measures(graph=None, target='all', *, details=False, **options):
    """List named graph, node or edge measures supported by the given graph."""
    from graph_tiger.measures import get_measures
    keys = get_measures(graph=graph, target=target, **options)
    directed = graph.is_directed() if graph is not None else options.get('directed', False)
    fields = options.get('edge_fields')
    return _discover(keys, details, lambda key: measure_details(key, directed, fields))


def get_attacks(graph=None, target='all', *, details=False, **options):
    """List attack policies for nodes, edges or both."""
    from graph_tiger.attacks import get_attack_methods
    return _discover(get_attack_methods(graph=graph, target=target, **options), details, policy_details)


def get_defenses(graph=None, target='all', *, details=False, **options):
    """List defense policies for nodes, edges or both."""
    from graph_tiger.defenses import get_defense_methods
    return _discover(get_defense_methods(graph=graph, target=target, **options), details, policy_details)


def get_generators(*, details=False):
    """List the synthetic network keys used by load_graph."""
    from graph_tiger.graphs import models

    def describe(key):
        parameters = signature(models[key]).parameters
        required = tuple(name for name, arg in parameters.items() if arg.default is Parameter.empty)
        return dict(required=required, directed='directed' in parameters or key in ('ENT', 'SWAP'))

    return _discover(models, details, describe)


def get_datasets(*, details=False):
    """List the empirical network keys used by load_graph."""
    from graph_tiger.graphs import datasets, _DIRECTED_DATASETS
    return _discover(datasets, details, lambda key: dict(directed=key in _DIRECTED_DATASETS))


def get_simulations(graph=None, *, timeline=False, details=False):
    """List models for simulate or, with timeline=True, processes for start."""
    import networkx as nx
    from graph_tiger.simulations import _models, _simulation_details

    if not isinstance(timeline, bool):
        raise TypeError('timeline must be a boolean')
    models = _models(timeline)
    if graph is not None:
        if graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError('simulation lookup requires a simple graph without loops')
        if not graph:
            models.pop('lateral_movement')
            models.pop('voter')
    return _discover(sorted(models), details, lambda key: _simulation_details(key, graph))


def attack(method, budget=1, **options):
    """Build an attack event for an evaluation timeline."""
    return dict(attack=method, budget=budget, **options)


def defend(method, budget=1, **options):
    """Build a defense event for an evaluation timeline."""
    return dict(defense=method, budget=budget, **options)


def start(model, **options):
    """Build an event that starts a process at the current time."""
    return dict(start=model, **options)


def advance(steps):
    """Build a timeline event that advances a running process."""
    return {'advance': steps}


def decision(name='initial'):
    """Mark the point where the selected plan takes effect."""
    return {'decision': name}


class Result(dict):
    """An evaluation dictionary or a simulation curve with access to its final score."""

    @property
    def scores(self):
        return self['scores']

    @staticmethod
    def _select(records, index, name):
        if index is None:
            if len(records) != 1:
                raise ValueError(f'specify a {name} index')
            index = 0
        if not integer(index) or not 0 <= index < len(records):
            raise IndexError(f'invalid {name} index')
        return records[index]

    @property
    def standard_error(self):
        """Standard errors for one scenario with repeated trials, when available."""
        record = self.case() if 'cases' in self else self
        return record.get('standard_error', {})

    def case(self, case=None):
        """Select a scenario by index, including its scores and trial statistics."""
        if 'curve' in self:
            raise ValueError('simulate returns a mean curve. Use evaluate for individual cases')
        return Result(self._select(self.get('cases', [self]), case, 'case'))

    def trial(self, trial=None, *, case=None):
        """Select a realization, whether the scenario ran once or several times."""
        record = self.case(case)
        return Result(self._select(record.get('trials', [record]), trial, 'trial'))

    def history(self, case=None, trial=None):
        """Return the mean simulation curve or the trace of one evaluation trial."""
        if 'curve' in self:
            if case is not None or trial is not None:
                raise ValueError('simulate returns a mean curve. Use evaluate for individual trials')
            return self['curve']
        run = self.trial(trial, case=case)
        if not run['trace']:
            raise ValueError('request trace=True or trace="graph" when evaluating')
        return run['trace']

    def graph(self, case=None, trial=None, step=-1):
        """Return a recorded graph, defaulting to the last snapshot."""
        if 'curve' in self:
            raise ValueError('graph snapshots require evaluate with trace="graph"')
        frame = self.history(case, trial)[step]
        if 'graph' not in frame:
            raise ValueError('request trace="graph" when evaluating')
        return frame['graph']

    def plot(self, metric=None, case=None, trial=None, ax=None):
        """Plot a mean simulation curve or a recorded outcome and return its Matplotlib axes."""
        import matplotlib.pyplot as plt

        history = self.history(case, trial)
        if 'curve' in self:
            if metric is not None and metric not in self.scores:
                raise ValueError('unknown simulation output')
            metric = next(iter(self.scores))
            x, y = range(len(history)), history
        else:
            metric = metric or 'nodes'
            x = [frame['time'] for frame in history]
            y = [frame[metric] if metric in ('nodes', 'edges') else frame['outcomes'].get(metric)
                 for frame in history]
            if all(value is None for value in y):
                raise ValueError('select nodes, edges or a recorded process outcome')
        if ax is None:
            _, ax = plt.subplots()
        ax.plot(x, y)
        ax.set(xlabel='Step', ylabel=metric.replace('_', ' '))
        return ax


def evaluate(graph, plan=None, metrics=None, scenarios=..., *, timeline=None, **options):
    """Replay the saved objective and scenarios. Explicit scenarios=None evaluates without outages."""
    from graph_tiger.evaluation import evaluate

    if timeline is not None:
        if scenarios is not ...:
            raise ValueError('supply timeline or scenarios only once')
        scenarios = None
    metadata = {}
    if isinstance(plan, dict):
        metadata = plan.get('metadata', {})
        if metrics is None:
            metrics = metadata.get('objective_fn', metadata.get('objective'))
        if scenarios is ...:
            scenarios = plan.get('scenarios')
        if 'reducers' in metadata:
            options.setdefault('reducers', metadata['reducers'])
    if scenarios is ...:
        scenarios = None
    if (scenarios is not None or timeline is not None) and not metadata.get('aggregate'):
        options.setdefault('aggregate', 'mean')
    return Result(evaluate(graph, plan, metrics=metrics, scenarios=scenarios, timeline=timeline, **options))


def simulate(graph, model, **options):
    """Run a model with its native defaults. Return the mean curve including time zero."""
    from graph_tiger.simulations import _default_output, _models

    cls = _models().get(model)
    if cls is None:
        raise ValueError(f'unknown simulation model {model!r}')
    if hasattr(cls, 'models'):
        options['model'] = model
    sim = cls(graph, _default_raw=True, **options)
    curve = sim.run_simulation()
    name = sim.prm.get('robust_measure', _default_output(model, sim.normalized))
    return Result(scores={getattr(sim, '_result_label', name): curve[-1]}, curve=curve)
