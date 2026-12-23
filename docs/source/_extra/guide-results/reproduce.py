"""Rebuild the public TIGER figures and observations in an empty directory."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


source = Path(__file__).resolve().parent


def run(script, *args):
    print('Running', script, flush=True)
    subprocess.run([sys.executable, '-B', source / script, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if version('graph-tiger') != '0.9.0':
        parser.error('Install graph-tiger 0.9.0 before running the studies.')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose an empty output directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output)
    os.environ.update(PYTHONHASHSEED='0', MPLBACKEND='Agg', SOURCE_DATE_EPOCH='1704067200',
                      OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      NUMBA_NUM_THREADS='1', PYTHONUTF8='1')
    for study in ['guide-studies', 'extended-studies', 'cascade-guide-networks',
                  'local-allocation-study', 'influence-guide', 'visualization-gallery']:
        run('guide-results/run-' + study + '.py')
    run('approximation-results/run-approximation.py')
    run('study-results/studies.py', 'study-results', '--full')
    run('diagrams.py')

    record()


def record():
    inputs = [*sorted((source / 'datasets').glob('*')), source / 'study-results/seattle.csv',
              source / 'study-results/contacts.csv']
    scripts = sorted([*source.glob('*.py'), *source.glob('*-results/*.py'),
                      *source.glob('examples/*.py')])
    artifacts = {}
    for folder in ['guide-results', 'approximation-results', 'study-results', 'plan-results', 'lessons']:
        for path in sorted(Path(folder).glob('*.*')):
            if folder == 'lessons':
                if path.suffix != '.svg' and path.name not in {
                        'ensembles.png', 'footprint.png', 'recovery.png', 'sweep.png', 'trace-errors.png', 'travel-times.png'}:
                    continue
            elif path.suffix not in {'.svg', '.csv', '.pdf', '.gif', '.json'}:
                continue
            data = path.read_bytes()
            if path.suffix in {'.svg', '.csv', '.json'}:
                data = data.replace(b'\r\n', b'\n')
                if path.suffix == '.svg':
                    data = b'\n'.join(line.rstrip() for line in data.split(b'\n'))
                path.write_bytes(data)
            artifacts[path.as_posix()] = sha256(data).hexdigest()

    manifest = {
        'python': platform.python_version(), 'platform': platform.platform(),
        'versions': {name: version(name) for name in ['graph-tiger', 'networkx', 'numpy',
                                                      'scipy', 'pandas', 'matplotlib']},
        'inputs': {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs},
        'scripts': {p.relative_to(source).as_posix(): sha256(p.read_bytes()).hexdigest()
                    for p in scripts},
        'outputs': artifacts,
        'numerical_threads': 1,
    }
    Path('guide-results/manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
