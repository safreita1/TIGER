"""Compare unrounded CPU and CUDA results on 108 matched inputs."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from ..experiments.robustness.gpu_benchmarks import build_graph, synchronize_gpu
from graph_tiger.measures import run_measure
from graph_tiger.utils import gpu_status


def run(output):
    status = gpu_status()
    if not status['available']:
        raise RuntimeError(status['reason'])
    print(status['device_name'], flush=True)
    with output.open('x', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['graph', 'n', 'seed', 'metric', 'k', 'cpu', 'gpu', 'cpu_s', 'gpu_s', 'relative_error'])
        for size in [1000, 5000, 20000]:
            for family in ['barabasi_albert', 'watts_strogatz', 'erdos_renyi']:
                for seed in range(3):
                    graph = build_graph(family, size, 8, seed)
                    for measure, k in [('spectral_radius', np.inf), ('algebraic_connectivity', np.inf),
                                       ('natural_connectivity', 30), ('effective_resistance', 30)]:
                        values, times = [], []
                        for backend in ['cpu', 'gpu']:
                            synchronize_gpu()
                            start = perf_counter()
                            values.append(run_measure(graph, measure, k=k, backend=backend, seed=seed, raw=True))
                            synchronize_gpu()
                            times.append(perf_counter() - start)
                        relative = abs(values[1] / values[0] - 1)
                        writer.writerow([family, size, seed, measure, k, *values, *times, relative])
                        stream.flush()
                        assert np.isfinite(relative) and relative < .001


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)


if __name__ == '__main__':
    main()
