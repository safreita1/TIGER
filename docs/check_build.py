"""Check published navigation and assets against a freshly built HTML directory."""

import ast
import builtins
import hashlib
import json
from pathlib import Path
import re
import sys
import symtable
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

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


def check_navigation(pages, entries):
    """Catch links that resolve but land on a different example or topic."""

    guide = pages['plans.html']
    start = next(a for a in pages['index.html'].select('a[href]')
                 if a.get_text(strip=True) == 'Try the example')
    assert start['href'] == 'plans.html#choosing-two-rail-links', start
    example = guide.select_one('#choosing-two-rail-links pre').get_text()
    assert 'nx.path_graph' in example and 'reachable_pairs' in example

    for link in guide.select('a.download[href$=".py"]'):
        filename = Path(link['href']).name
        anchor = 'plan-' + filename.split('_')[0]
        section = link.find_parent('section')
        assert section.find(id=anchor) is not None, (filename, anchor)

    # A user searching by task should find a guide even without the API name.
    for page, terms in [('plans', ['tutorials', 'edge rewiring']),
                        ('measures', ['disconnected graphs', 'singletons']),
                        ('combinations', ['edge weights', 'edge_fields', 'low-rank']),
                        ('parallelism', ['parallel simulations', 'n_jobs'])]:
        titles = [entry['title'].lower() for entry in entries if entry['url'].split('#')[0] == page + '.html']
        for term in terms:
            assert any(term in title for title in titles), ('missing guide topic', page, term)

    destinations = {entry['url'] for entry in entries}
    for entry in entries:
        title = entry['title']
        assert '\uf0c1' not in title and '¶' not in title, ('permalink in search title', title)
        if title.startswith('graph_tiger.'):
            assert '(' not in title, ('full signature in search title', title)
    for name, page in pages.items():
        if name not in destinations:
            continue
        body = page.select_one('[itemprop="articleBody"]') or page.find('main')
        for heading in body.select('h2, h3, h4, h5, h6, details.api-entry, dt.sig'):
            anchor = heading.get('id') or heading.parent['id']
            assert name + '#' + anchor in destinations, ('missing search result', name, anchor)


def check_api(root, pages):
    """Compare rendered entries and option tables with the library being built."""

    from graph_tiger import attacks, defenses, graphs, measures, structure
    from graph_tiger.influence import Influence

    entries = {entry['id']: entry for name, page in pages.items() if name.startswith('api-')
               for entry in page.select('details.api-entry[id], dt.sig[id]')}
    count = 0
    for path in sorted((root / 'graph_tiger').glob('[a-z]*.py')):
        module = path.stem
        tree = ast.parse(path.read_text(encoding='utf8'))
        definitions = {}
        for item in tree.body:
            if isinstance(item, ast.FunctionDef) and not item.name.startswith('_'):
                if item.name != 'main' or module == 'gpu':
                    definitions[item.name] = item
            if isinstance(item, ast.ClassDef) and not item.name.startswith('_'):
                for method in item.body:
                    if not isinstance(method, ast.FunctionDef):
                        continue
                    if method.name == '__init__':
                        definitions[item.name] = method
                    elif not method.name.startswith('_'):
                        # A property and its setter share one reference entry.
                        definitions.setdefault(item.name + '.' + method.name, method)
        for name, item in definitions.items():
            count += 1
            key = 'graph_tiger.{}.{}'.format(module, name)
            if key in entries:
                continue
            # The collapsible pages render their signatures from the package,
            # but their explanatory parameter tables are maintained separately.
            entry = entries.get('api-' + module + '-' + name.replace('.', '-'))
            assert entry is not None, 'missing API entry for ' + key
            expected = {a.arg for a in item.args.args + item.args.kwonlyargs} - {'self'}
            if name in ['Simulation', 'Attack', 'Defense', 'Cascading', 'Diffusion', 'Influence']:
                expected.add('n_jobs')
                if name != 'Simulation':
                    expected.update(['backend', 'min_gpu_nodes'])
            listed = {cell.get_text(strip=True) for cell in entry.select('tbody tr td:first-child')}
            assert expected <= listed, (key, 'missing parameters', sorted(expected - listed))

    def column(table, number):
        return {c.get_text(strip=True) for c in table.select('tbody tr td:nth-child({}) code'.format(number))}

    for module, registry in [('measures', measures.measures), ('attacks', attacks.methods),
                             ('defenses', defenses.methods)]:
        table = pages['api-' + module + '.html'].find('table')
        assert column(table, 1) == set(registry), module
        for row in table.select('tbody tr'):
            key = row.td.get_text(strip=True)
            function = registry[key].__name__
            assert row.a.get_text(strip=True) == function, (module, key)
            assert row.a['href'] in {'#api-' + module + '-' + function,
                                     '#graph_tiger.' + module + '.' + function}, (module, key)

    devices = pages['parallelism.html']
    scores = devices.select_one('#measure-devices')
    policies = devices.select_one('#policy-devices')
    assert column(scores, 2) == set(measures.get_measures())
    gpu = {key.get_text() for row in scores.select('tbody tr') if row.td.get_text(strip=True) != 'CPU'
           for key in row.select('td:nth-child(2) code')}
    assert gpu == measures._GPU_CAPABLE_MEASURES, 'GPU measure support table is out of date'
    assert column(policies, 2) == set(attacks.get_attack_methods())
    assert column(policies, 3) == set(defenses.get_defense_methods())
    assert column(pages['api-plans.html'].select_one('#structural-keys'), 1) == set(structure.structural_scores)
    models = column(pages['combinations.html'].select_one('#timeline-models'), 1)
    assert models == set(Influence.models) | {'SIS', 'SIR', 'motter_lai', 'crucitti', 'local_load_sharing', 'coupled'}
    inputs = pages['network-inputs.html'].get_text(' ', strip=True)
    for group in json.loads(graphs.get_graph_options()).values():
        assert all(re.search(r'(?<!\w)' + re.escape(key) + r'(?!\w)', inputs) for key in group)
    print(count, 'API entries checked against the source and registered options')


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
        ids = set()
        for element in page.select('[id]'):
            anchor = element['id']
            if anchor in ids:
                errors.append((name, 'duplicate anchor', anchor))
            ids.add(anchor)
        for tag in page.select('a[href], img[src], script[src]'):
            check(name, tag.get('href', tag.get('src')))

    readme = (root / 'README.md').read_text(encoding='utf8')
    # Indented Markdown examples bypass the executable Python blocks below.
    outside = re.sub(r'^```.*?^```[ \t]*$', '', readme, flags=re.S | re.M)
    assert not re.search(r'^    (?:from graph_tiger|import networkx)', outside, re.M), \
        'Put standalone README examples in fenced Python blocks'
    examples = list(python_examples(readme, pages))
    for name, code in examples:
        missing = missing_names(code)
        if missing:
            errors.append((name, code.splitlines()[0], missing))

    for name in ['README.md', 'CHANGELOG.md', 'tests/README.md',
                 'tests/reproduction/miobi/README.md']:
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
    archive = html / 'tiger-tutorials.zip'
    with ZipFile(archive) as bundle:
        assert sorted(bundle.namelist()) == sorted(scripts)
        for name, download in downloads.items():
            assert bundle.read(name) == download.read_bytes(), name
    checksums = (html / 'checksums.txt').read_text(encoding='utf8').splitlines()
    for path in [archive, *html.glob('*-results/*.csv'), *html.glob('*-results/*.py')]:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest + '  ' + path.relative_to(html).as_posix() in checksums, path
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
    check_navigation(pages, entries)
    check_api(root, pages)
    for term in ['NetMelt', 'NetGel', 'optimize', 'evaluate', 'GPU', 'n_jobs', 'timeline', 'low_rank']:
        assert any(term.lower() in (r['title'] + r['text']).lower() for r in entries), term
    assert not errors, errors
    print(len(examples), 'Python examples checked for missing names')
    print(len(pages), 'pages,', len(links), 'README links,', len(entries), 'search destinations checked')


if __name__ == '__main__':
    main()
