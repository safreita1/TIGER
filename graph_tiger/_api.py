"""Convenience functions over the existing graph, measure and simulation APIs."""

from inspect import Parameter, signature

from graph_tiger._direction import discovery_graph, policy_details
from graph_tiger._metrics import labeled_measure, measure_details, selections
from graph_tiger._validation import check_bool, check_trial_seed, integer
from graph_tiger.measures import _measure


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
    return _measure(graph, name, raw=True, errors=errors, **options)


def _discover(keys, details, describe):
    check_bool(details, 'details')
    return {key: describe(key) for key in keys} if details else list(keys)


def get_measures(graph=None, target='all', *, details=False, **options):
    """List named graph, node or edge measures supported by the given graph."""
    from graph_tiger.measures import get_measures
    keys = get_measures(graph=graph, target=target, **options)
    directed = graph.is_directed() if graph is not None else options.get('directed', False)
    fields = options.get('edge_fields')
    return _discover(keys, details, lambda key: measure_details(key, directed, fields, target))


def get_attacks(graph=None, target='all', *, details=False, **options):
    """List attack policies for nodes, edges or both."""
    from graph_tiger.attacks import get_attack_methods
    keys = get_attack_methods(graph=graph, target=target, **options)
    return _discover(keys, details, lambda key: policy_details(key, graph=graph, attack=True,
                                                               directed=options.get('directed', False)))


def get_defenses(graph=None, target='all', *, details=False, **options):
    """List defense policies for nodes, edges or both."""
    from graph_tiger.defenses import get_defense_methods
    keys = get_defense_methods(graph=graph, target=target, **options)
    return _discover(keys, details, lambda key: policy_details(key, options.get('edge_fields'), graph,
                                                               directed=options.get('directed', False)))


def _loader_parameters():
    from graph_tiger.graphs import graph_loader
    return tuple(name for name, arg in signature(graph_loader).parameters.items() if arg.default is not Parameter.empty)


def get_generators(*, details=False):
    """List the synthetic network keys used by load_graph."""
    from graph_tiger.graphs import models
    common = _loader_parameters()

    def describe(key):
        parameters = signature(models[key]).parameters
        required = tuple(name for name, arg in parameters.items() if arg.default is Parameter.empty)
        return dict(required=required, parameters=tuple(parameters) + common,
                    directed='directed' in parameters or key in ('ENT', 'SWAP'))

    return _discover(models, details, describe)


def get_datasets(*, details=False):
    """List the empirical network keys used by load_graph."""
    from graph_tiger.graphs import datasets, _DIRECTED_DATASETS
    common = _loader_parameters()

    def describe(key):
        directed = key in _DIRECTED_DATASETS
        return dict(directed=directed, required=(), parameters=common + (('directed',) if directed else ()))

    return _discover(datasets, details, describe)


def get_simulations(graph=None, *, timeline=False, details=False, edge_fields=None):
    """List models for simulate or, with timeline=True, processes for start."""
    from graph_tiger.simulations import _models, _PreparedGraph, _simulation_details

    check_bool(timeline, 'timeline')
    models = _models(timeline)
    if isinstance(graph, _PreparedGraph):
        graph = graph.graph
    graph, fields, _ = discovery_graph(graph, edge_fields)
    if graph is not None and not graph:
        models.pop('lateral_movement')
        models.pop('voter')
    elif fields and not timeline:
        # Timelines can use weights for other events and measures.
        models.pop('lateral_movement')
    return _discover(sorted(models), details, lambda key: _simulation_details(key, models[key], graph, timeline))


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


class _TrialSeed(int):
    """An integer trial seed carrying the shared initial sample for a cascade."""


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
    def seed(self):
        """The seed of an individual trial."""
        if 'seed' not in self:
            raise ValueError('select an individual trial to read its seed')
        return self['seed']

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
        if 'curve' in self:
            if case is not None or 'trials' not in self:
                raise ValueError('use keep_trials=True in simulate and select a trial without a case')
            record = self
        else:
            record = self.case(case)
        return Result(self._select(record.get('trials', [record]), trial, 'trial'))

    def history(self, case=None, trial=None):
        """Return the mean simulation curve or the trace of one evaluation trial."""
        if 'curve' in self:
            if case is not None or trial is not None:
                return self.trial(trial, case=case)['curve']
            return self['curve']
        run = self.trial(trial, case=case)
        if not run['trace']:
            raise ValueError('request trace=True, "metrics", "graph" or "both" when evaluating')
        return run['trace']

    def graph(self, case=None, trial=None, step=-1):
        """Return a recorded graph, defaulting to the last snapshot."""
        if 'curve' in self:
            raise ValueError('graph snapshots require evaluate with trace="graph" or "both"')
        frame = self.history(case, trial)[step]
        if 'graph' not in frame:
            raise ValueError('request trace="graph" or "both" when evaluating')
        return frame['graph']

    def plot(self, metric=None, case=None, trial=None, ax=None):
        """Plot a mean simulation curve or a recorded outcome and return its Matplotlib axes."""
        import matplotlib.pyplot as plt

        history = self.history(case, trial)
        xlabel = 'Step'
        if 'curve' in self:
            if metric not in (None, 'process') and metric not in self.scores:
                raise ValueError('unknown simulation output')
            metric = next(iter(self.scores))
            x, y = range(len(history)), history
        else:
            x = [frame['time'] for frame in history]
            if x[0] == x[-1]:
                x, xlabel = range(len(history)), 'Event'
            if metric == 'process' and not any(metric in frame.get('scores', {}) for frame in history):
                from graph_tiger.simulations import _timeline_output

                metric = _timeline_output(frame['event'] for frame in history)
            if metric is not None and any(metric in frame.get('scores', {}) for frame in history):
                y = [frame['scores'].get(metric) for frame in history]
                if metric in ('nodes', 'edges', 'time'):
                    metric += ' (score)'
            else:
                metric = metric or 'nodes'
                y = [frame[metric] if metric in ('nodes', 'edges', 'time') else frame['outcomes'].get(metric)
                     for frame in history]
            if all(value is None for value in y):
                raise ValueError('select nodes, edges or a recorded outcome, or request trace="metrics" or "both"')
        if ax is None:
            _, ax = plt.subplots()
        ax.plot(x, y, marker='o' if len(y) == 1 else None)
        ax.set(xlabel=xlabel, ylabel=metric.replace('_', ' '))
        return ax


def evaluate(graph, plan=None, metrics=None, scenarios=..., *, timeline=None, trial_seed=None, **options):
    """Replay the saved objective and scenarios. Explicit scenarios=None evaluates without outages."""
    from graph_tiger.evaluation import evaluate

    return Result(evaluate(graph, plan, metrics=metrics, scenarios=scenarios, timeline=timeline,
                           trial_seed=trial_seed, **options))


def simulate(graph, model, *, keep_trials=False, trial_seed=None, **options):
    """Return the mean curve and optionally retain each realization for inspection or replay."""
    from graph_tiger.evaluation import _mean, _standard_error
    from graph_tiger.simulations import _default_output, _models

    check_bool(keep_trials, 'keep_trials')
    if trial_seed is not None:
        trials = options.get('trials', options.get('runs', 1))
        options['_trial_seed'] = check_trial_seed(trial_seed, options.get('seed'), trials)
        if isinstance(trial_seed, _TrialSeed):
            options['_trial_seed'] = trial_seed
        if 'runs' not in options:
            options['trials'] = 1

    cls = _models().get(model)
    if cls is None:
        raise ValueError(f'unknown simulation model {model!r}')
    if hasattr(cls, 'models'):
        options['model'] = model
    sim = cls(graph, _default_raw=True, **options)
    if keep_trials:
        seeds, _ = sim._trial_seeds(sim.prm['runs'])
    if model in ('attack', 'defense'):
        sim._budgets = []
    curves = sim._run_curves()
    curve = sim._mean_curve(curves)
    name = sim.prm.get('robust_measure', _default_output(model, sim.normalized))
    name = getattr(sim, '_result_label', name)
    budget = {key: _mean([b[key] for b in sim._budgets]) for key in sim._budgets[0]} if sim._budgets else {}
    result = Result(scores={name: curve[-1]}, curve=curve, **budget)
    error = _standard_error([run[-1] for run in curves], curve[-1])
    if error is not None:
        result['standard_error'] = {name: error}
    if keep_trials:
        result['trials'] = [dict(seed=seed, scores={name: run[-1]}, curve=run,
                                 **(sim._budgets[i] if sim._budgets else {}))
                            for i, (seed, run) in enumerate(zip(seeds, curves))]
        if getattr(sim, 'load_seed', None) is not None:
            for trial in result['trials']:
                trial['load_seed'] = sim.load_seed
                trial['seed'] = _TrialSeed(trial['seed'])
                trial['seed'].load_seed = sim.load_seed
    return result
