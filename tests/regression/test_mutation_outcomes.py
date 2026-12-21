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


def main():
    test_outcomes()


if __name__ == '__main__':
    main()
