"""Check checkout commands without starting any of the research runs."""

from pathlib import Path
import re


def test_documented_commands():
    root = Path(__file__).resolve().parents[2]
    sources = [root / 'README.md', root / 'tests/README.md']
    sources.extend((root / 'tests/reproduction').rglob('README.md'))
    sources.extend((root / 'docs/source').glob('*.rst'))
    sources.extend((root / '.github/workflows').glob('*.yml'))
    for source in sources:
        text = source.read_text(encoding='utf8')
        for module in re.findall(r'python -m ((?:tests|benchmarks|experiments)\.[\w.]+)', text):
            script = root.joinpath(*module.split('.')).with_suffix('.py')
            assert script.is_file(), (source, module)
        for path in re.findall(r'(?<![\w/])((?:tests|benchmarks|experiments)/[\w/.-]+\.(?:py|txt|csv))\b', text):
            assert (root / path).is_file(), (source, path)
