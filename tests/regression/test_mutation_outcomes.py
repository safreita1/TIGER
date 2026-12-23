"""Only an assertion in the selected test should count as a detected mutation."""

from pathlib import Path
from tempfile import TemporaryDirectory

from . import mutations


def test_outcomes():
    with TemporaryDirectory() as work:
        package = Path(work, 'graph_tiger')
        package.mkdir()
        (package / '__init__.py').touch()
        case = Path(work, 'test_sample.py')
        for code, expected in [('assert False', 'assertion'), ('1 / 0', 'exception'), ('pass', 'survived'),
                               ('invalid syntax', 'invalid')]:
            case.write_text('def test_sample():\n    ' + code + '\n', encoding='utf8')
            result = mutations.run(work, [str(case)])
            assert mutations.outcome(result) == expected, result.stdout


def test_internal_assertion():
    with TemporaryDirectory() as work:
        package = Path(work, 'graph_tiger')
        package.mkdir()
        (package / '__init__.py').write_text('def operation():\n    assert False\n', encoding='utf8')
        case = Path(work, 'test_sample.py')
        case.write_text('import graph_tiger\ndef test_sample():\n    graph_tiger.operation()\n', encoding='utf8')
        result = mutations.run(work, [str(case)])
        assert mutations.outcome(result) == 'exception', result.stdout


def main():
    test_outcomes()
    test_internal_assertion()


if __name__ == '__main__':
    main()
