"""Common scalar checks for experiment settings. A flag is never a count."""

from numbers import Integral, Real

import numpy as np


def integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def check_k(k):
    if not integer(k) or k < 0:
        raise ValueError('k must be a nonnegative integer')


def nonnegative(value):
    return isinstance(value, Real) and not isinstance(value, bool) and 0 <= value < float('inf')


def probability(value):
    return nonnegative(value) and value <= 1


def check_seed(seed):
    if isinstance(seed, (bool, np.bool_)):
        raise ValueError('seed cannot be a boolean')
    return int(seed) if isinstance(seed, Integral) else seed


def check_backend(backend, min_gpu_nodes=None):
    if backend not in ('auto', 'cpu', 'gpu'):
        raise ValueError("backend must be one of 'auto', 'cpu', or 'gpu'")
    if min_gpu_nodes is not None and (not integer(min_gpu_nodes) or min_gpu_nodes < 0):
        raise ValueError('min_gpu_nodes must be a nonnegative integer')
