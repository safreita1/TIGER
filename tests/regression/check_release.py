"""Check the artifacts that would be published, before uploading either file."""

from email.parser import BytesParser
from importlib.metadata import version as installed_version
from importlib import import_module
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile


def check_install(version):
    import graph_tiger

    # Start with an empty user cache and use the public loader, just as a new user would.
    with TemporaryDirectory() as home, patch.dict(os.environ, HOME=home, USERPROFILE=home), \
            patch('urllib.request.urlretrieve', side_effect=AssertionError('unexpected download')):
        from graph_tiger.graphs import graph_loader

        for key, nodes, edges in [('ky2', 809, 1110), ('electrical', 4941, 6594), ('as_733', 3015, 5156),
                                  ('oregon_1', 10670, 22002), ('p2p_gnuetella08', 6301, 20777)]:
            graph = graph_loader(key)
            assert (len(graph), graph.size()) == (nodes, edges), key

    from experiments.robustness.miobi.data import TARGETS

    assert installed_version('graph-tiger') == version
    assert len(TARGETS) == 3
    for module in ['experiments.attack.attack_experiments', 'experiments.defense.defense_experiments',
                   'experiments.cascading.local_allocation', 'experiments.diffusion.sim_diffusion',
                   'experiments.robustness.gpu_benchmarks', 'experiments.gpu_application_benchmarks',
                   'experiments.robustness.approximation_experiments', 'experiments.robustness.miobi.run']:
        import_module(module)
    result = subprocess.run(['tiger-gpu-status', '--json'], capture_output=True, check=False)
    available = json.loads(result.stdout)['cupy']['available']
    assert result.returncode == (0 if available else 1)
    print('Installed', version, graph_tiger.__file__, 'GPU ready', available)


def main():
    root = Path(__file__).resolve().parents[2]
    dist = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'dist'
    conf = (root / 'docs/source/conf.py').read_text(encoding='utf8')
    version = re.search(r"^release = '([^']+)'", conf, re.M).group(1)
    if sys.argv[1:] == ['--installed']:
        check_install(version)
        return
    changelog = (root / 'CHANGELOG.md').read_text(encoding='utf8')
    assert re.search(r'^## (.+)', changelog, re.M).group(1).startswith(version + ' - '), version
    prefix = 'graph_tiger-' + version
    files = {p.relative_to(root).as_posix(): p for p in (root / 'graph_tiger').rglob('*.py')}
    for path in (root / 'tests').rglob('*'):
        relative = path.relative_to(root / 'tests')
        if relative.parts[0] == 'documentation':
            continue
        if path.suffix in ('.py', '.csv') or relative.match('fixtures/counterexamples/*.json'):
            files['graph_tiger/_tests/' + relative.as_posix()] = path
    files['experiments/robustness/miobi/published.csv'] = root / 'tests/reproduction/miobi/published.csv'
    assert 'graph_tiger/tests.py' in files
    with ZipFile(dist / (prefix + '-py3-none-any.whl')) as wheel, tarfile.open(dist / (prefix + '.tar.gz')) as source:
        assert not any(p.startswith('tests/') for p in wheel.namelist()), 'top-level tests package in wheel'
        assert {p for p in wheel.namelist() if Path(p).name.startswith('test_')} == {
            p for p in files if Path(p).name.startswith('test_')}
        for name, path in files.items():
            expected = path.read_bytes().replace(b'\r\n', b'\n')
            assert wheel.read(name).replace(b'\r\n', b'\n') == expected, name
            original = prefix + '/' + path.relative_to(root).as_posix()
            assert source.extractfile(original).read().replace(b'\r\n', b'\n') == expected, name
        for metadata in [wheel.read(prefix + '.dist-info/METADATA'), source.extractfile(prefix + '/PKG-INFO').read()]:
            message = BytesParser().parsebytes(metadata)
            assert message['Version'] == version
            for major in (12, 13):
                assert any(f'cupy-cuda{major}x[ctk]' in requirement and f'gpu-cu{major}' in requirement
                           for requirement in message.get_all('Requires-Dist', []))
            assert (message.get('License-Expression') or message.get('License')) == 'MIT'
            body = message.get_payload(decode=True).decode('utf8')
            for link in re.findall(r'\]\(([^)]+)\)', body):
                assert link.startswith(('https://', 'http://', '#')), link
            assert '/TIGER/' + version + '/images/tiger-logo.jpg' in body
            assert '/TIGER/tree/' + version + '/examples/' in body
    print('Verified release', version, 'including both archives, README links and', len(files), 'package files')


if __name__ == '__main__':
    main()
