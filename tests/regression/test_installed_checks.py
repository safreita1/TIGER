"""Check discovery, isolation and exit status for the installed test command."""

import subprocess
import sys

from graph_tiger import tests


def test_quick_checks(tmp_path, monkeypatch, capfd):
    project = tmp_path / 'tests'
    project.mkdir()
    (project / 'test_other.py').write_text('raise AssertionError("unrelated tests")')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTEST_ADDOPTS', '--invalid-project-option')
    assert tests.main([]) == 0
    output = capfd.readouterr().out
    assert 'passed' in output and 'deselected' in output
    assert list(tmp_path.iterdir()) == [project]


def test_failure_and_optional_skips(tmp_path, monkeypatch, capfd):
    (tmp_path / 'pytest.ini').write_text('[pytest]\naddopts = --invalid-parent-option\n')
    suite = tmp_path / '_tests'
    suite.mkdir()
    (suite / 'test_new.py').write_text(
        "import pytest\n"
        "def test_new_case():\n    assert False, 'incorrect plan'\n"
        "def test_optional():\n    pytest.skip('no device')\n")
    monkeypatch.setattr(tests, '__file__', str(tmp_path / 'tests.py'))
    assert tests.main(['--full', '-v']) == 1
    output = capfd.readouterr().out
    assert 'test_new_case FAILED' in output and 'incorrect plan' in output
    assert 'test_optional SKIPPED' in output and 'no device' in output


def test_disabled_assertions():
    result = subprocess.run([sys.executable, '-O', '-m', 'graph_tiger.tests'],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert 'python -m graph_tiger.tests' in result.stderr
    assert 'require assertions' in result.stderr
