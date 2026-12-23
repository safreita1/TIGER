"""Run TIGER's pytest suite on the installed package or a source checkout."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main(args=None):
    parser = argparse.ArgumentParser(prog='python -m graph_tiger.tests', description=__doc__)
    parser.add_argument('--full', action='store_true', help='run all package tests instead of the quick checks')
    parser.add_argument('-v', '--verbose', action='store_true', help='show individual test results')
    options = parser.parse_args(args)
    if not __debug__:
        parser.error('Tests require assertions. Run Python without -O or PYTHONOPTIMIZE.')

    package = Path(__file__).resolve().parent
    suite = package / '_tests'
    if not suite.is_dir() and (package.parent / 'setup.cfg').is_file():
        suite = package.parent / 'tests'

    command = [sys.executable, '-B', '-m', 'pytest', '-c', 'pytest.ini', str(suite),
               '--ignore', str(suite / 'documentation'), '--confcutdir', str(suite),
               '-rs', '-v' if options.verbose else '-q']
    if not options.full:
        command.extend(['-m', 'quick'])

    # Isolate plot files, pytest plugins and options from the calling project.
    paths = [str(package.parent), os.getenv('PYTHONPATH')]
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTEST_ADDOPTS='', PYTEST_PLUGINS='',
               PYTHONPATH=os.pathsep.join(filter(None, paths)), MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with TemporaryDirectory() as folder:
        Path(folder, 'pytest.ini').touch()
        return subprocess.call(command, cwd=folder, env=env)


if __name__ == '__main__':
    sys.exit(main())
