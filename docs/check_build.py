"""Check published navigation and assets against a freshly built HTML directory."""

import builtins
import json
from pathlib import Path
import re
import sys
import symtable
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup


def missing_names(code):
    """Find examples that depend on imports or variables from an earlier cell."""

    module = symtable.symtable(code, '<example>', 'exec')
    known = set(dir(builtins)) | {'__file__'}
    known.update(s.get_name() for s in module.get_symbols() if s.is_assigned() or s.is_imported())
    pending = [module]
    missing = set()
    while pending:
        scope = pending.pop()
        pending.extend(scope.get_children())
        for symbol in scope.get_symbols():
            if symbol.is_global() and symbol.is_referenced() and symbol.get_name() not in known:
                missing.add(symbol.get_name())
    return sorted(missing)


def python_examples(readme, pages):
    for code in re.findall(r'```python\n(.*?)\n```', readme, re.S):
        yield 'README.md', code
    for name, page in pages.items():
        if name.startswith('api-'):
            continue
        for block in page.select('pre'):
            code = block.get_text().strip()
            if not code.startswith(('python ', 'tiger-gpu-status')):
                yield name, code


def main():
    root = Path(__file__).resolve().parents[1]
    html = Path(sys.argv[1]).resolve()
    pages = {p.name: BeautifulSoup(p.read_text(encoding='utf8'), 'html.parser')
             for p in html.glob('*.html')}
    errors = []
    conf = (root / 'docs/source/conf.py').read_text(encoding='utf8')
    release = re.search(r"^release = '([^']+)'", conf, re.M).group(1)
    assert release in pages['index.html'].title.get_text()
    pins = re.findall(r'graph-tiger(?:\[[^\]]+\])?==([\d.]+)', pages['installation.html'].get_text())
    assert pins and set(pins) == {release}, pins

    def check(source, link):
        url = urlsplit(link)
        if url.scheme or url.netloc or url.path.startswith('/'):
            return
        page = unquote(url.path) or source
        if not (html / page).is_file():
            errors.append((source, link))
        elif url.fragment and page in pages:
            if pages[page].find(id=unquote(url.fragment)) is None:
                errors.append((source, link))

    for name, page in pages.items():
        for tag in page.select('a[href], img[src], script[src]'):
            check(name, tag.get('href', tag.get('src')))

    readme = (root / 'README.md').read_text(encoding='utf8')
    examples = list(python_examples(readme, pages))
    for name, code in examples:
        missing = missing_names(code)
        if missing:
            errors.append((name, code.splitlines()[0], missing))

    for name in ['README.md', 'CHANGELOG.md', 'benchmarks/regression/README.md',
                 'experiments/robustness/miobi/README.md']:
        document = root / name
        for link in re.findall(r'\]\(([^)]+)\)', document.read_text(encoding='utf8')):
            url = urlsplit(link)
            path = unquote(url.path)
            if url.netloc == 'github.com' and path.startswith('/safreita1/TIGER/'):
                match = re.match(r'/safreita1/TIGER/(?:tree|blob)/(?:master|main)/(.+)', path)
                if not match:
                    continue
                target = root / match.group(1)
            elif url.scheme or url.netloc or not path:
                continue
            else:
                target = document.parent / path
            if not target.exists():
                errors.append((name, link))

    downloads = {Path(a['href']).name: html / a['href'] for a in pages['plans.html'].select('a.download')
                 if a['href'].endswith('.py')}
    scripts = {p.name: p for p in (root / 'examples').glob('*.py')}
    assert set(downloads) == set(scripts)
    snippets = {code.strip() for name, code in examples if name == 'plans.html'}
    for name, script in scripts.items():
        source = script.read_text(encoding='utf8')
        assert source == downloads[name].read_text(encoding='utf8'), name
        assert source.strip() in snippets, name
    print(len(scripts), 'tutorials match the displayed and downloadable code')
    links = re.findall(r'\(https://graph-tiger\.readthedocs\.io/en/latest/([^)]+\.html[^)]*)\)', readme)
    for link in links:
        check('README.md', link)

    js = (html / '_static/search-index.js').read_text(encoding='utf8')
    entries = json.loads(js.split('=', 1)[1].strip().rstrip(';'))
    for entry in entries:
        check('search.html', entry['url'])
    assert {p.stem + '.html' for p in (root / 'docs/source').glob('*.rst')} <= {
        entry['url'] for entry in entries}
    for term in ['NetMelt', 'NetGel', 'optimize', 'evaluate', 'GPU']:
        assert any(term.lower() in (r['title'] + r['text']).lower() for r in entries), term
    assert not errors, errors
    print(len(examples), 'Python examples checked for missing names')
    print(len(pages), 'pages,', len(links), 'README links,', len(entries), 'search destinations checked')


if __name__ == '__main__':
    main()
