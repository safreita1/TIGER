"""Run the README and rendered TIGER guide examples from a trusted local build."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from bs4 import BeautifulSoup
import networkx as nx

from check_build import python_examples


def prepare_inputs(work, datasets):
    graph = nx.path_graph(8)
    nx.write_edgelist(graph, work / 'network.edgelist', data=False)
    nx.write_graphml(graph, work / 'network.graphml')
    nx.write_gml(graph, work / 'network.gml')
    (work / 'edges.csv').write_text('source,target\n001,002\n002,003\n')
    (work / 'weighted.edgelist').write_text('A B 2.0\nB C 1.0\n')
    cache = work / 'data/tiger'
    cache.mkdir(parents=True)
    shutil.copy(datasets / 'ky2.txt', cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    parser.add_argument('--full', action='store_true', help='include visualization and long KY2 studies')
    parser.add_argument('--gpu', action='store_true', help='also run examples requiring CUDA')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    readme = (root / 'README.md').read_text(encoding='utf8')
    pages = {p.name: BeautifulSoup(p.read_text(encoding='utf8'), 'html.parser')
             for p in sorted(args.html.glob('*.html'))}
    assert 'plans.html' in pages, 'build the documentation first'
    env = dict(os.environ, MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    # Keep the loader cache and the download guard out of the example's namespace.
    runner = """from graph_tiger import graphs
import runpy, sys
from unittest.mock import patch
graphs.graph_dir = sys.argv[1] + '/'
with patch('urllib.request.urlretrieve', side_effect=AssertionError('unexpected download')):
    runpy.run_path('example.py', run_name='__main__')
"""
    passed = skipped = 0
    for name, code in python_examples(readme, pages):
        study = 'graph_loader("ky2")' in code and 'np.quantile(' in code
        if not args.full and (name == 'visualization.html' or study):
            skipped += 1
            continue
        if name == 'gpu.html' and 'backend="gpu"' in code and not args.gpu:
            skipped += 1
            continue
        print(name, code.splitlines()[0], flush=True)
        with TemporaryDirectory() as directory:
            work = Path(directory)
            if name == 'network-inputs.html':
                prepare_inputs(work, root / 'datasets')
            (work / 'example.py').write_text(code, encoding='utf8')
            subprocess.run([sys.executable, '-B', '-c', runner, str(root / 'datasets')],
                           cwd=work, env=env, timeout=600, check=True)
            if 'savefig(' in code:
                assert any(p.stat().st_size for p in work.glob('*.png')), name
            if name == 'visualization.html':
                assert any(p.stat().st_size for p in work.rglob('*.pdf')), name
            if 'gif_snaps=True' in code:
                frames = {p.stem for p in work.rglob('gif_snaps/*.pdf') if p.stat().st_size}
                assert frames == {'step_0', 'step_10', 'step_20', 'step_30'}
            passed += 1
    print(passed, 'examples passed,', skipped, 'optional examples skipped')


if __name__ == '__main__':
    main()
