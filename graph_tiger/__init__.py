"""Shortcuts for network experiments. Import optional dependencies only on first use."""

from importlib import import_module


_EXPORTS = {
    'load_graph': ('graphs', 'graph_loader'),
    'sample_failures': ('failures', 'sample_failures'),
    'optimize': ('optimization', 'optimize'),
    'OptimizationWarning': ('optimization', 'OptimizationWarning')
}
__all__ = list(_EXPORTS) + [
    'measure', 'evaluate', 'simulate', 'Result', 'attack', 'defend', 'start', 'advance', 'decision',
    'get_measures', 'get_attacks', 'get_defenses', 'get_simulations', 'get_generators', 'get_datasets'
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module, key = _EXPORTS.get(name, ('_api', name))
    value = getattr(import_module('.' + module, __name__), key)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
