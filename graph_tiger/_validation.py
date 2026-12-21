"""Common scalar checks for experiment settings. A flag is never a count."""

import math
from numbers import Integral, Real


def integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def check_k(k):
    if not integer(k) or k < 0:
        raise ValueError('k must be a nonnegative integer')


def nonnegative(value):
    return isinstance(value, Real) and not isinstance(value, bool) and 0 <= value < float('inf')


def positive(value):
    return nonnegative(value) and value > 0


def probability(value):
    return nonnegative(value) and value <= 1


def check_seed(seed):
    if seed is None:
        return None
    if not integer(seed) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer between 0 and 2**32 - 1')
    return int(seed)


def check_trial_seed(trial_seed, seed, trials):
    """A saved seed identifies one trial, independent of the experiment seed."""
    if seed is not None or not integer(trials) or trials != 1:
        raise ValueError('trial_seed replays one trial. Omit seed and use trials=1')
    return check_seed(trial_seed)


def check_trace(trace):
    if not isinstance(trace, bool) and not (isinstance(trace, str) and trace in ('graph', 'metrics')):
        raise ValueError("trace must be True, False, 'graph' or 'metrics'")


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def check_backend(backend, min_gpu_nodes=None):
    if backend not in ('auto', 'cpu', 'gpu'):
        raise ValueError("backend must be one of 'auto', 'cpu', or 'gpu'")
    if min_gpu_nodes is not None and (not integer(min_gpu_nodes) or min_gpu_nodes < 0):
        raise ValueError('min_gpu_nodes must be a nonnegative integer')
