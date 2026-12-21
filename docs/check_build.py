"""Check published navigation and assets against a freshly built HTML directory."""

import ast
import builtins
import hashlib
import json
from pathlib import Path
import re
import sys
import symtable
from unittest.mock import patch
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
        # Run a page's linked examples in reading order, keeping other examples independent.
        sequence = []
        for block in page.select('pre'):
            if block.find_parent(class_=['source-code', 'highlight-console']):
                continue
            code = block.get_text().strip()
            if code.startswith(('python ', 'pip install ', 'tiger-gpu-status')):
                continue
            if block.find_parent(class_='example-sequence'):
                sequence.append(code)
            else:
                yield name, code
        if sequence:
            yield name, '\n\n'.join(sequence)


def check_navigation(pages, entries):
    """Catch links that resolve but land on a different example or topic."""

    guide = pages['plans.html']
    menu = pages['index.html'].select('.wy-menu-vertical li.toctree-l1 > a')
    assert [a['href'] for a in menu] == [
        'installation.html', 'guide.html', 'plans.html', 'case-studies.html',
        'research.html', 'reference.html']
    reference = menu[-1].parent
    api = reference.select_one('li.toctree-l2 > a')
    assert api['href'] == 'api.html' and api.get_text(strip=True) == 'API'
    assert {a['href'] for a in api.parent.select('li.toctree-l3 > a')} == {
        name for name in pages if name.startswith('api-')}
    assert reference.select_one('li.toctree-l2 > a[href="interfaces.html"]')
    assert reference.select_one('a[href="references.html"]').get_text(strip=True) == 'Bibliography'
    assert all(a.parent.find('ul') for a in menu)
    for link in pages['index.html'].select('.wy-menu-vertical li > a'):
        assert not re.match(r'^(?:[IVX]+|\d+)\. ', link.get_text(strip=True)), link
    intro = pages['index.html'].select_one('#introduction')
    assert intro.select_one('#core-features') and not intro.select('pre, section#getting-started')
    topics = ['capability-discovery.html', 'network-inputs.html', 'generating-networks.html']
    overview = pages['fundamentals.html'].select('[itemprop="articleBody"] li a.reference.internal')
    sidebar = menu[1].parent.select_one('a[href="fundamentals.html"]').parent
    assert [a['href'] for a in overview] == topics
    assert [a['href'] for a in sidebar.select('li.toctree-l3 > a')] == topics
    assert pages['figures.html'].select_one('.toctree-wrapper a[href="drawing-networks.html"]')
    overview = pages['processes.html'].select_one('[itemprop="articleBody"]')
    for topic in ('simulations', 'epidemics', 'influence', 'cascades', 'lateral', 'attacks', 'defenses', 'timelines'):
        assert overview.select_one(f'a[href="{topic}.html"]'), topic
    example = pages['optimize-measures.html'].select_one('#choosing-two-rail-links pre').get_text()
    assert 'nx.path_graph' in example and 'reachable_pairs' in example
    for name in ('study-roads', 'api-plans'):
        body = pages[name + '.html'].select_one('[itemprop="articleBody"]')
        assert body.select_one('a[href="api-service.html#trip-service-options"]'), name
    lessons = guide.select('.toctree-wrapper a[href^="tutorial-"]')
    assert len(lessons) == 20
    assert len({a['href'] for a in lessons}) == len(lessons)
    prerequisites = {'installation.html'}
    for i, link in enumerate(lessons):
        lesson = pages[link['href']]
        assert link.get_text(strip=True) == lesson.h1.get_text(strip=True).rstrip('¶\uf0c1')
        assert lesson.select_one('a.download[href$=".py"]'), link
        assert lesson.select_one('#checking-the-result'), link
        assert 'Try it.' in lesson.get_text(), link
        assert lesson.select_one('p.lesson-start a')['href'] in prerequisites, link
        prerequisites.add(link['href'])
        assert lesson.select_one('a[href^="study-"]'), link
        following = lessons[i + 1]['href'] if i + 1 < len(lessons) else 'case-studies.html'
        assert lesson.select_one(f'p:last-child a[href="{following}"]'), link
        for script in lesson.select('a.download[href$=".py"]'):
            assert 'python ' + Path(script['href']).name in lesson.get_text(), link
            filename = Path(script['href']).name
            number = filename.split('_')[0]
            if number.isdigit():
                assert script.find_parent('section').find(id='plan-' + number), filename

    chapters = {a['href'] for a in menu[1].parent.select('li.toctree-l3 > a')}
    practice = {name for name, page in pages.items() if page.select_one('p.practice a[href^="tutorial-"]')}
    assert chapters and chapters == practice, ('check chapter practice links', chapters ^ practice)
    for prefix, count in [('study-', 8), ('research-', 7)]:
        assert sum(p.startswith(prefix) for p in pages) == count
    for name, page in pages.items():
        # A link rendered as literal markup has no href for the link checker.
        for text in page.find_all(string=re.compile(r'<a\s+href\s*=|:(?:doc|ref):`')):
            assert text.find_parent(['pre', 'code', 'script', 'style']), (name, 'unrendered link', text)
        for alias in page.select('a.moved'):
            destination, anchor = alias['href'].split('#')
            target = pages[destination].find(id=anchor)
            assert target and 'moved' not in target.get('class', []), (name, alias)

    # A user searching by task should find a guide even without the API name.
    for page, terms in [('plans', ['tutorials']), ('tutorial-swaps', ['edge rewiring']),
                        ('measures', ['node and edge importance', 'global efficiency', 'node centrality']),
                        ('adjacency', ['spectral radius', 'spectral gap']),
                        ('laplacian', ['algebraic connectivity', 'effective resistance']),
                        ('service', ['demand delivery', 'service over time']),
                        ('api-service', ['delivery fraction', 'recovery time']),
                        ('api-measures', ['normalization', 'disconnected graphs', 'singletons']),
                        ('network-inputs', ['edge weights', 'edge_fields']),
                        ('acceleration', ['low-rank']),
                        ('parallelism', ['parallel simulations', 'n_jobs'])]:
        titles = [entry['title'].lower() for entry in entries if entry['url'].split('#')[0] == page + '.html']
        for term in terms:
            assert any(term in title for title in titles), ('missing guide topic', page, term)

    resistance = pages['laplacian.html'].select_one('#effective-resistance a')
    assert resistance.get_text(strip=True) == 'Effective resistance'
    destinations = {entry['url'] for entry in entries}
    chapters = pages['index.html'].select_one('.wy-menu-vertical a[href="robustness.html"]').parent
    assert [a['href'] for a in chapters.select('li.toctree-l3 > a')] == [
        'measures.html', 'adjacency.html', 'laplacian.html', 'service.html',
        'approximation.html', 'optimize-measures.html']
    for name, page in pages.items():
        for row in page.select('.measure-table tr[id]'):
            assert name + '#' + row['id'] in destinations, row['id']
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

    import networkx as nx

    import graph_tiger
    from graph_tiger import attacks, defenses, graphs, indices, measures, service, structure
    from graph_tiger._metrics import EDGE_MONOTONICITY
    from graph_tiger._direction import policy_method
    from graph_tiger._edge_fields import _ROLES

    shortcuts = pages['api-shortcuts.html'].select_one('[role=main]').get_text()
    for name in graph_tiger.__all__:
        assert 'tiger.' + name in shortcuts, name

    entries = {entry['id']: entry for name, page in pages.items() if name.startswith('api-')
               for entry in page.select('details.api-entry[id]')}
    measure_names = {fn.__name__: key for key, fn in measures.measures.items()}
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
            entry = entries.get(key) or entries.get('api-' + module + '-' + name.replace('.', '-'))
            assert entry is not None, 'missing API entry for ' + key
            expected = {a.arg for a in item.args.posonlyargs + item.args.args + item.args.kwonlyargs} - {'self'}
            assert entry['data-name'] == key and entry.select_one('p.api-return').get_text(strip=True), key
            if item.args.kwarg:
                expected.add(item.args.kwarg.arg)
            if not expected:
                assert entry.select_one('.no-parameters'), key
            # Literal defaults in the parameter table should match the Python signature.
            args = item.args
            positional = args.posonlyargs + args.args
            defaults = dict(zip(reversed(positional), reversed(args.defaults)))
            defaults.update(zip(args.kwonlyargs, args.kw_defaults))
            literals = {arg.arg: repr(value.value) for arg, value in defaults.items()
                        if isinstance(value, ast.Constant) and value.value is not Ellipsis}
            if name == 'Diffusion':
                literals.update(b='0.00208', c='1')
            for row in entry.select('.api-parameters tbody tr'):
                cells = [cell.get_text(strip=True) for cell in row.select('td')]
                assert len(cells) == 4 and all(cells), key
                param, _, default, _ = cells
                if param in literals:
                    assert default == literals[param], (key, param, default, literals[param])
            if name in ['Simulation', 'Attack', 'Defense', 'Cascading', 'Diffusion', 'Influence', 'LateralMovement']:
                expected.add('n_jobs')
                if name not in ['Simulation', 'LateralMovement']:
                    expected.update(['backend', 'min_gpu_nodes'])
            listed = {cell.get_text(strip=True) for cell in entry.select('tbody tr td:first-child')}
            assert expected <= listed, (key, 'missing parameters', sorted(expected - listed))
            if module == 'measures' and name in measure_names:
                assert entry.select_one('.api-range') and entry.select_one('.api-scale'), key
                assert f'run_measure(graph, "{measure_names[name]}")' in entry.get_text(), key
                # Exercise the advertised option on a connected, non-bipartite graph.
                graph = nx.complete_graph(4)
                options = {}
                if 'weight_bound' in listed:
                    nx.set_edge_attributes(graph, 2, 'value')
                    fields = {role: 'value' for role in ('distance', 'strength', 'conductance')}
                    options.update(edge_fields=fields, weight_bound=2)
                if 'log' in listed:
                    options['log'] = True
                if 'ideal_efficiency' in listed:
                    options['ideal_efficiency'] = 1
                try:
                    measures.run_measure(graph, measure_names[name], normalized=True, raw=True, **options)
                except ValueError as exc:
                    assert 'normalized' in str(exc) and 'normalized' not in listed, key
                else:
                    assert 'normalized' in listed, key

    def column(table, number):
        return {c.get_text(strip=True) for c in table.select('tbody tr td:nth-child({}) code'.format(number))}

    catalog = pages['api-shortcuts.html'].select_one('#simulation-models')
    models = graph_tiger.get_simulations(details=True)
    models.update(graph_tiger.get_simulations(timeline=True, details=True))
    assert column(catalog, 2) == set(models)
    for row in catalog.select('tbody tr'):
        where, key, score, roles = [cell.get_text(strip=True) for cell in row.select('td')]
        assert models[key]['timeline'] == (where in ('Either', 'Timeline only'))
        assert models[key]['standalone'] == (where in ('Either', 'Standalone only'))
        assert score == (models[key]['default_output'] or '—')
        assert roles == (', '.join(models[key]['edge_roles']) or '—')

    for module, registry in [('measures', measures.measures), ('attacks', attacks.methods),
                             ('defenses', defenses.methods)]:
        table = pages['api-' + module + '.html'].select_one('.method-keys table')
        assert column(table, 1) == set(registry), module
        for row in table.select('tbody tr'):
            key = row.td.get_text(strip=True)
            function = registry[key].__name__
            assert row.a.get_text(strip=True) == function, (module, key)
            assert row.a['href'] in {'#api-' + module + '-' + function,
                                     '#graph_tiger.' + module + '.' + function}, (module, key)

    rankings = pages['api-attacks.html'].select_one('#selecting-a-ranking table')
    assert column(rankings, 2) == set(attacks.get_attack_methods(target='all'))
    assert column(rankings, 3) == set(attacks.get_attack_methods())
    for row in rankings.select('tbody tr'):
        originals = {code.get_text() for code in row.select('td:nth-child(3) code')}
        for key in row.select('td:nth-child(2) code'):
            assert policy_method(key.get_text()) in originals, key

    # Only public calculations belong in the guide. Options and returned fields
    # live inside their function's API entry.
    expected = dict(measures.measures)
    expected.update({key: fn for key, fn in structure.structural_scores.items()
                     if getattr(structure, key, None) is fn})
    for fn in (indices.cut_indices, service.delivery, service.pair_service, service.service_over_time):
        expected[fn.__name__] = fn
    found = set()
    for family in ('measures', 'adjacency', 'laplacian', 'service'):
        table = pages[family + '.html'].select_one('.measure-table')
        assert [cell.get_text() for cell in table.select('thead th')] == [
            'Measure', 'Definition', 'Interpretation', 'Edge weight', 'Edge monotonicity']
        for row in table.select('tr[data-key]'):
            key = row['data-key']
            assert key in expected and key not in found, (family, key)
            found.add(key)
            cells = row.select('td')
            assert len(cells) == 5 and all(c.get_text(strip=True) for c in cells), key
            rule = {1: 'Nondecreasing', -1: 'Nonincreasing'}.get(EDGE_MONOTONICITY.get(key), '—')
            assert cells[-1].get_text() == rule, key
            roles = re.split(' and | or ', cells[-2].get_text().lower())
            assert set(roles) <= _ROLES | {'—'}, key
            page, anchor = row.a['href'].split('#')
            entry = pages[page].find('details', id=anchor, class_='api-entry')
            fn = expected[key]
            assert entry and entry['data-name'] == fn.__module__ + '.' + fn.__name__, (key, row.a)
    assert found == set(expected), ('missing guide measures', set(expected) - found)
    options = {li.code.get_text() for entry in entries.values() for li in entry.select('.measure-options li')}
    assert set(structure.structural_scores) <= found | options
    assert not options.intersection(measures.measures)
    print(len(found), 'guide entries linked to their public functions')

    devices = pages['parallelism.html']
    scores = devices.select_one('#measure-devices')
    policies = devices.select_one('#policy-devices')
    assert column(scores, 2) == set(measures.get_measures())
    gpu = {key.get_text() for row in scores.select('tbody tr') if row.td.get_text(strip=True) != 'CPU'
           for key in row.select('td:nth-child(2) code')}
    assert gpu == measures._GPU_CAPABLE_MEASURES, 'GPU measure support table is out of date'
    assert column(policies, 2) == set(attacks.get_attack_methods())
    assert column(policies, 3) == set(defenses.get_defense_methods())
    assert column(pages['api-structure.html'].select_one('#structural-keys'), 1) == set(structure.structural_scores)
    assert column(pages['network-inputs.html'].select_one('#using-edge-weights #edge-weight-roles'), 1) == _ROLES
    models = pages['timelines.html'].select_one('#timeline-models')
    assert column(models, 1) == set(graph_tiger.get_simulations(timeline=True))
    datasets = pages['catalog.html'].select_one('#dataset-sources')
    assert column(datasets, 1) == set(graphs.datasets)
    for row in datasets.select('tbody tr'):
        key = row.td.get_text(strip=True)
        loader = graphs.datasets[key]
        assert row.a and row.a['href'] in loader.__doc__, key
        assert entries['api-graphs-' + loader.__name__].find('a', href=row.a['href']), key
        counts = tuple(int(cell.text.replace(',', '')) for cell in row.find_all('td')[3:6])
        with patch.object(graphs, 'graph_dir', str(root / 'datasets') + '/'):
            graph = graphs.graph_loader(key)
        assert not graph.is_directed() and not nx.number_of_selfloops(graph), key
        assert counts == (len(graph), graph.size(), nx.number_connected_components(graph)), key
    inputs = ' '.join(pages[name + '.html'].get_text(' ', strip=True)
                      for name in ['network-inputs', 'catalog', 'generating-networks'])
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
    assert all(pin == release for pin in pins), pins
    install = pages['installation.html'].select_one('pre').get_text().strip()
    assert install == 'pip install graph-tiger', install

    # All sidebar links occur on every page. Index each destination once.
    anchors = {name: {tag['id'] for tag in page.select('[id]')} for name, page in pages.items()}

    def check(source, link):
        url = urlsplit(link)
        if url.scheme or url.netloc or url.path.startswith('/'):
            return
        page = unquote(url.path) or source
        if not (html / page).is_file():
            errors.append((source, link))
        elif url.fragment and page in pages:
            if unquote(url.fragment) not in anchors[page]:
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

    # Retired pages must point directly to a live section, including old fragments.
    redirects = json.loads((root / 'docs/source/redirects.json').read_text(encoding='utf8'))
    for name, links in redirects.items():
        if '' in links:
            page = pages[name + '.html']
            assert page.find('a')['href'] == links['']
            for link in links.values():
                check(name + '.html', link)
                dest, anchor = link.split('#')
                assert 'moved' not in pages[dest].find(id=anchor).get('class', []), link

    readme = (root / 'README.md').read_text(encoding='utf8')
    assert install in readme.split('## Getting started', 1)[1].split('## ', 1)[0].splitlines()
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

    lessons = [page for name, page in pages.items() if name.startswith('tutorial-')]
    downloads = {Path(a['href']).name: html / a['href'] for page in lessons for a in page.select('a.download')
                 if a['href'].endswith('.py')}
    scripts = {p.name: p for p in (root / 'examples').glob('*.py')}
    assert set(downloads) == set(scripts)
    archive = html / 'tiger-tutorials.zip'
    with ZipFile(archive) as bundle:
        assert sorted(bundle.namelist()) == sorted(scripts)
        for name, download in downloads.items():
            assert bundle.read(name) == download.read_bytes(), name
    studies = html / 'tiger-studies.zip'
    with ZipFile(studies) as bundle:
        for filename in ['studies.py', 'seattle.csv', 'contacts.csv', 'settings.json', 'sources.txt', 'junctions.svg']:
            assert bundle.read(filename) == (root / 'docs/source/_extra/study-results' / filename).read_bytes()
        for name, page in pages.items():
            if not name.startswith('study-'):
                continue
            study = Path(name).stem[6:]
            assert page.find('a', href='tiger-studies.zip')
            comparisons = {Path(a['href']).name for a in page.select('a[href^="study-results/"][href$=".csv"]')}
            assert len(comparisons) == 2, name
            for filename in comparisons:
                assert bundle.read(filename) == (html / 'study-results' / filename).read_bytes()
            for suffix in ['.csv', '.svg']:
                filename = study + suffix
                assert page.find('a', href='study-results/' + filename)
                assert bundle.read(filename) == (html / 'study-results' / filename).read_bytes()
    experiments = html / 'tiger-experiments.zip'
    expected = json.loads((html / 'guide-results/manifest.json').read_text(encoding='utf8'))['scripts']
    with ZipFile(experiments) as bundle:
        actual = {name: hashlib.sha256(bundle.read(name)).hexdigest()
                  for name in bundle.namelist() if name.endswith('.py')}
    changed = sorted(name for name in expected.keys() | actual.keys() if expected.get(name) != actual.get(name))
    assert not changed, f'Experiment scripts differ from the results manifest: {changed}'
    checksums = (html / 'checksums.txt').read_text(encoding='utf8').splitlines()
    for path in [archive, studies, experiments, *html.glob('*-results/*.csv'), *html.glob('*-results/*.py')]:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest + '  ' + path.relative_to(html).as_posix() in checksums, path
    snippets = {code.strip() for name, code in examples if name.startswith('tutorial-')}
    for name, script in scripts.items():
        source = script.read_text(encoding='utf8')
        assert source == downloads[name].read_text(encoding='utf8'), name
        assert source.strip() in snippets, name
    print(len(scripts), 'tutorial scripts match the displayed and downloadable code')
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
