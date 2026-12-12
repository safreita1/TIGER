"""Check the artifacts that would be published, before uploading either file."""

from email.parser import BytesParser
from importlib.metadata import version as installed_version
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from zipfile import ZipFile


def check_install(version):
    import graph_tiger
    from experiments.robustness.miobi.data import TARGETS

    assert installed_version('graph-tiger') == version
    assert len(TARGETS) == 3
    result = subprocess.run(['tiger-gpu-status', '--json'], capture_output=True)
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
    files = [p.relative_to(root).as_posix() for p in (root / 'graph_tiger').glob('*.py')]
    files.append('experiments/robustness/miobi/published.csv')
    with ZipFile(dist / (prefix + '-py3-none-any.whl')) as wheel, tarfile.open(dist / (prefix + '.tar.gz')) as source:
        assert not any(p.startswith('tests/') for p in wheel.namelist()), 'top-level tests package in wheel'
        for name in files:
            expected = (root / name).read_bytes().replace(b'\r\n', b'\n')
            assert wheel.read(name).replace(b'\r\n', b'\n') == expected, name
            assert source.extractfile(prefix + '/' + name).read().replace(b'\r\n', b'\n') == expected, name
        for metadata in [wheel.read(prefix + '.dist-info/METADATA'), source.extractfile(prefix + '/PKG-INFO').read()]:
            message = BytesParser().parsebytes(metadata)
            assert message['Version'] == version
            assert (message.get('License-Expression') or message.get('License')) == 'MIT'
            body = message.get_payload(decode=True).decode('utf8')
            for link in re.findall(r'\]\(([^)]+)\)', body):
                assert link.startswith(('https://', 'http://', '#')), link
            assert '/TIGER/' + version + '/images/tiger-logo.jpg' in body
            assert '/TIGER/tree/' + version + '/examples/' in body
    print('Verified release', version, 'including both archives, README links and', len(files), 'package files')


if __name__ == '__main__':
    main()
