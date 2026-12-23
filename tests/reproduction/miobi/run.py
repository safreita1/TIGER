"""Run with python -m tests.reproduction.miobi.run --help."""

import argparse
import csv
import hashlib
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from threadpoolctl import threadpool_limits

from graph_tiger._parallel import init_worker
from . import core
from .data import GRAPHS, METHODS, PAPER, TARGETS, TASKS, TIMING, budgets, load_graph


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def jobs(phase):
    for graph in GRAPHS:
        for t in TASKS:
            if phase == 'timing' and not graph.startswith('O'):
                continue
            grid = TIMING[t] if phase == 'timing' else budgets(graph, t)
            if phase == 'baselines':
                for method in TARGETS[t]:
                    if method not in METHODS and method != 'budget':
                        for trial in range(10 if method == 'Random' else 1):
                            yield graph, t, method, trial, tuple(grid)
            else:
                for method in METHODS:
                    for points in ([(x,) for x in grid] if t == 4 else [tuple(grid)]):
                        yield graph, t, method, 0, points


def execute(phase, job, cache, root, before):
    graph, t, method, trial, points = job
    path = root / f'{graph}-{t}-{method}-{trial}-{max(points)}.json'
    if path.exists():
        rows = json.loads(path.read_text())
    else:
        a = sparse.load_npz(cache / (graph + '.npz'))
        if phase == 'baselines':
            from .baselines import benchmark
            rows = benchmark(a, t, method, trial, points, before)
        else:
            rows = core.evaluate(a, t, method == METHODS[1], points, before, phase == 'timing')
        rows = [dict(graph=graph, table=t, method=method, trial=trial, **row) for row in rows]
        tmp = path.with_suffix('.partial')
        tmp.write_text(json.dumps(rows, allow_nan=False))
        tmp.replace(path)
    fields = ['seconds'] if phase == 'timing' else ['seconds', 'change_pct']
    if tuple(row.get('k') for row in rows) != points or any(
        (r.get('graph'), r.get('table'), r.get('method'), r.get('trial')) != job[:4]
        or any(not isinstance(r.get(key), (int, float)) or isinstance(r[key], bool)
               or not np.isfinite(r[key]) for key in fields)
        or r['seconds'] < 0 for r in rows
    ):
        raise ValueError(f'Bad cache entry {path}')
    return rows


def run(args):
    phase, out = args.phase, args.out
    out.mkdir(parents=True, exist_ok=True)
    plan = list(jobs(phase))
    config = dict(paper=PAPER, phase=phase, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                  cpu=platform.processor(), workers=args.workers, blas_threads=1,
                  seed=42, spectral_pairs=50, measurement_pairs=25, which='LM',
                  statistic='100 * directional change in log(mean(exp(eig25))) / initial',
                  protocol='archive fixed vectors, full-row node delta, RC per 50 adjacency entries for nodes',
                  jobs=plan)
    modules = ['core.py', 'data.py', 'published.csv']
    if phase == 'timing':
        config['threadpoolctl'] = version('threadpoolctl')
    if phase == 'baselines':
        config['igraph'] = version('igraph')
        modules.append('baselines.py')
    config['files'] = {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                       for f in modules}
    cache = args.cache / 'graphs'
    cache.mkdir(parents=True, exist_ok=True)
    graphs = []
    before = {}
    for name in GRAPHS:
        a, facts = load_graph(name, args.archive, args.snap_dir)
        sparse.save_npz(cache / (name + '.npz'), a)
        with threadpool_limits(limits=1):
            before[name] = core.robustness(a)
        graphs.append(dict(**facts, before=before[name]))
    write_csv(out / 'datasets.csv', graphs)
    config['datasets'] = graphs
    # A change in worker count should not invalidate an effectiveness result.
    key = {k: v for k, v in config.items() if k != 'workers' or phase == 'timing'}
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    root = args.cache / (phase + '-' + digest)
    root.mkdir(parents=True, exist_ok=True)
    (out / f'{phase}.json').write_text(json.dumps(config, indent=2))
    print(phase, root, len(plan), 'jobs', flush=True)
    outputs = []
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'),
                             initializer=init_worker) as pool:
        pending = {pool.submit(execute, phase, job, cache, root, before[job[0]]): job
                   for job in sorted(plan, key=lambda j: -GRAPHS[j[0]][1] * max(j[4]))}
        for ix, future in enumerate(as_completed(pending), 1):
            job = pending[future]
            try:
                result = future.result()
                outputs.extend(result)
                print(ix, *job[:4], result[-1]['k'], round(result[-1].get('change_pct', 0), 5),
                      round(result[-1]['seconds'], 3), flush=True)
            except Exception as exc:
                errors.append((job, repr(exc)))
                print('FAILED', errors[-1], flush=True)
    if errors:
        raise RuntimeError(errors)
    unique = {(r['graph'], r['table'], r['method'], r['trial'], r['k']) for r in outputs}
    if len(unique) != len(outputs) or len(outputs) != sum(len(j[-1]) for j in plan):
        raise RuntimeError('Unexpected coverage')
    outputs.sort(key=lambda r: (r['table'], r['graph'], r['method'], r['k'], r['trial']))
    write_csv(out / f'{phase}.csv', outputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['miobi', 'baselines', 'timing'])
    parser.add_argument('--archive', type=Path, default=Path.home() / 'Downloads' / 'MIOBI Codes.zip')
    parser.add_argument('--snap-dir', type=Path, default=Path('tmp/miobi/snap'))
    parser.add_argument('--cache', type=Path, default=Path('tmp/miobi/cache'))
    parser.add_argument('--out', type=Path, default=Path('results/miobi'))
    parser.add_argument('--workers', type=int, default=min(12, os.cpu_count() or 1))
    run(parser.parse_args())
