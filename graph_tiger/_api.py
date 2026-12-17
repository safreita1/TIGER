"""Convenience functions over the existing graph, measure and simulation APIs."""

from graph_tiger._metrics import selections
from graph_tiger._validation import integer
from graph_tiger.measures import run_measure
from graph_tiger.utils import _items


def measure(graph, name, *, errors='raise', **options):
    """Calculate a full-precision score or vector. Coerce numerical failures with errors='coerce'."""
    name, settings = selections(name, None, single=True)
    if settings:
        if options.keys() & settings[name].keys():
            raise ValueError('supply each measure option only once')
        options.update(settings[name])
    if 'raw' in options or 'errors' in options or errors not in ('raise', 'coerce'):
        raise ValueError('measure uses full precision. Supply errors at the top level')
    return run_measure(graph, name, raw=True, errors=errors, **options)


def get_measures(graph=None, target='all', **options):
    """List named graph, node or edge measures supported by the given graph."""
    from graph_tiger.measures import get_measures
    return get_measures(graph=graph, target=target, **options)


def get_attacks(graph=None, target='all', **options):
    """List attack policies for nodes, edges or both."""
    from graph_tiger.attacks import get_attack_methods
    return list(get_attack_methods(graph=graph, target=target, **options))


def get_defenses(graph=None, target='all', **options):
    """List defense policies for nodes, edges or both."""
    from graph_tiger.defenses import get_defense_methods
    return list(get_defense_methods(graph=graph, target=target, **options))


def get_generators():
    """List the synthetic network keys used by load_graph."""
    from graph_tiger.graphs import models
    return list(models)


def get_datasets():
    """List the empirical network keys used by load_graph."""
    from graph_tiger.graphs import datasets
    return list(datasets)


def _models():
    from graph_tiger.attacks import Attack
    from graph_tiger.cascading import Cascading
    from graph_tiger.defenses import Defense
    from graph_tiger.diffusion import Diffusion
    from graph_tiger.influence import Influence
    from graph_tiger.lateral import LateralMovement

    models = dict(attack=Attack, defense=Defense, lateral_movement=LateralMovement)
    for cls in (Diffusion, Influence, Cascading):
        models.update(dict.fromkeys(cls.models, cls))
    return models


def get_simulations():
    """List the models accepted by simulate."""
    return sorted(_models())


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
        if 'cases' not in self:
            return {}
        return self._select(self['cases'], None, 'case').get('standard_error', {})

    def history(self, case=None, trial=None):
        """Return the mean simulation curve or the trace of one evaluation trial."""
        if 'curve' in self:
            if case is not None or trial is not None:
                raise ValueError('simulate returns a mean curve. Use evaluate for individual trials')
            return self['curve']
        record = self._select(self['cases'], case, 'case')
        run = self._select(record.get('trials', [record]), trial, 'trial')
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
        scenarios = {'timeline': _items(timeline, 'timeline')}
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
    if scenarios is not None and not metadata.get('aggregate'):
        options.setdefault('aggregate', 'mean')
    return Result(evaluate(graph, plan, metrics=metrics, scenarios=scenarios, **options))


def simulate(graph, model, **options):
    """Run a model with its native defaults. Return the mean curve including time zero."""
    cls = _models().get(model)
    if cls is None:
        raise ValueError(f'unknown simulation model {model!r}')
    if hasattr(cls, 'models'):
        options['model'] = model
    sim = cls(graph, **options)
    if hasattr(sim, '_score'):
        sim.measure_options.setdefault('raw', True)
    curve = sim.run_simulation()
    name = sim.prm.get('robust_measure')
    if name is None:
        if model == 'lateral_movement':
            name = 'reached'
        else:
            quantity = {'SIS': 'infected', 'SIR': 'recovered'}.get(model, 'active')
            name = quantity + ('_fraction' if sim.normalized else '_count')
    return Result(scores={name: curve[-1]}, curve=curve)
