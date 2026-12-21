"""Build the API, search index, bookmarks and downloadable examples."""

import csv
import hashlib
from html import escape
from itertools import groupby
import json
from pathlib import Path
from textwrap import dedent
from zipfile import ZIP_DEFLATED, ZipFile

from bs4 import BeautifulSoup
from docutils import nodes
from docutils.parsers.rst import Directive
from docutils.utils.math.latex2mathml import tex2mathml

from api_reference import ApiEntries
from graph_tiger import get_simulations
from graph_tiger._metrics import EDGE_MONOTONICITY
from graph_tiger.measures import measures


redirects = json.loads(Path(__file__).with_name('redirects.json').read_text(encoding='utf8'))


class SimulationTable(Directive):
    """Group model names by the entry points that accept them."""

    def run(self):
        models = get_simulations(details=True)
        models.update(get_simulations(timeline=True, details=True))
        html = ['<table class="support-table" id="simulation-models">',
                '<thead><tr><th>Where to run</th><th>Model</th><th>Default standalone score</th>'
                '<th>Edge roles</th></tr></thead><tbody>']
        for key, info in sorted(models.items()):
            label = 'Either' if info['timeline'] else 'Standalone only'
            if not info['standalone']:
                label = 'Timeline only'
            score = escape(info['default_output'] or '—')
            roles = ', '.join(info['edge_roles']) or '—'
            html.append(f'<tr><td>{label}</td><td><code>{escape(key)}</code></td>'
                        f'<td><code>{score}</code></td><td>{roles}</td></tr>')
        html.append('</tbody></table>')
        return [nodes.raw('', ''.join(html), format='html')]


class MeasureTable(Directive):
    """Link each measure to its public function, using the dispatcher for registered scores."""

    def run(self):
        env = self.state.document.settings.env
        path = Path(env.srcdir) / 'measure_tables.csv'
        env.note_dependency(str(path))
        with path.open(encoding='utf8', newline='') as source:
            rows = [r for r in csv.DictReader(source) if r['page'] == env.docname]

        html = ['<div class="table-scroll"><table class="measure-table"><thead><tr>',
                '<th>Measure</th><th>Definition</th><th>Interpretation</th><th>Edge weight</th>',
                '<th>Edge monotonicity</th></tr></thead>']
        for group, members in groupby(rows, key=lambda r: r['group']):
            html.append('<tbody>')
            if group:
                html.append(f'<tr id="{nodes.make_id(group)}"><th scope="rowgroup" colspan="5">'
                            f'{escape(group)}</th></tr>')
            for row in members:
                key, module = row['key'], row['module']
                page = 'plans' if module == 'indices' else module
                anchor = ('api-measures-' + measures[key].__name__ if module == 'measures'
                          else f'graph_tiger.{module}.{key}')
                html.append(f'<tr id="{nodes.make_id(key)}" data-key="{escape(key)}">'
                            f'<td><a href="api-{page}.html#{anchor}" title="{escape(key)}">'
                            f'{escape(row["name"])}</a></td>')
                for column in ('definition', 'interpretation', 'weight'):
                    html.append(f'<td>{escape(row[column])}</td>')
                rule = {1: 'Nondecreasing', -1: 'Nonincreasing'}.get(EDGE_MONOTONICITY.get(key), '—')
                html.append(f'<td>{rule}</td></tr>')
            html.append('</tbody>')
        html.append('</table></div>')
        return [nodes.raw('', ''.join(html), format='html')]


def write_redirects(app, exception):
    """Keep retired page URLs out of navigation and search while preserving bookmarks."""

    if exception or app.builder.name != 'html':
        return
    for name, links in redirects.items():
        if '' not in links:
            continue
        page = Path(app.outdir) / (name + '.html')
        body = ['<!doctype html><html lang="en"><meta charset="utf-8">',
                '<meta name="robots" content="noindex"><title>Page moved</title>',
                f'<a href="{escape(links[""])}">Open the revised guide</a>',
                '<script>const links = ' + json.dumps(links) + ';',
                'location.replace(links[location.hash.slice(1)] || links[""]);</script></html>']
        page.write_text(''.join(body), encoding='utf8')


def preserve_bookmarks(app, name, template, context, doctree):
    """Keep old fragments usable, including when JavaScript is disabled."""

    for anchor, target in redirects.get(name, {}).items():
        context['body'] += '<a class="moved" id="{}" href="{}">Open this section on its new page</a>'.format(
            escape(anchor), escape(target))


def render_math(translator, node):
    """Typeset Sphinx equations at build time so the guide also works offline."""

    block = isinstance(node, nodes.math_block)
    if block:
        translator.body.append(translator.starttag(node, 'div', CLASS='equation'))
    translator.body.append(tex2mathml(node.astext(), as_block=block))
    if block:
        translator.body.append('</div>\n')
    raise nodes.SkipNode


def write_search(app, exception):
    if exception or app.builder.name != 'html':
        return
    folder = Path(app.outdir)
    entries = []
    for name in sorted(app.env.found_docs):
        path = folder / (name + '.html')
        html = BeautifulSoup(path.read_text(encoding='utf8'), 'html.parser')
        body = html.select_one('[itemprop="articleBody"]') or html.find('main')
        for tag in body.select('.source-code, .headerlink, .toctree-wrapper, .moved, script, style'):
            tag.decompose()
        title = body.find('h1').extract().get_text(' ', strip=True)
        # Point a search hit at the definition or section that contains it.
        # Remove children first so their text cannot match a parent as well.
        for definition in body.select('details.api-entry'):
            anchor = definition['id']
            label = definition['data-name']
            signature = definition.summary.extract().get_text(strip=True)
            # Keep parameters searchable, but show the explanation first.
            description = definition.find('p')
            entries.append({'title': label, 'url': path.name + '#' + anchor,
                            'summary': description.get_text(' ', strip=True) if description else '',
                            'text': definition.get_text(' ', strip=True) + ' ' + signature})
            for option in definition.select('.measure-options li'):
                entries.append({'title': option['data-name'] + ' — ' + label.split('.')[-1],
                                'url': path.name + '#' + anchor,
                                'alias': option.code.get_text(strip=True),
                                'text': option.get_text(' ', strip=True)})
            definition.decompose()
        for row in body.select('.measure-table tr[id]'):
            label = row.find(['a', 'th'])
            summary = ' '.join(c.get_text(strip=True) for c in row.select('td')[1:3])
            entries.append({'title': label.get_text(strip=True) + ' — ' + title,
                            'url': path.name + '#' + row['id'], 'summary': summary,
                            'text': label.get('title', '')})
            row.decompose()
        # Cards and figures can have a heading with its own anchor.
        for heading in body.select('h2[id], h3[id], h4[id], h5[id], h6[id]'):
            entries.append({'title': heading.get_text(' ', strip=True) + ' — ' + title,
                            'url': path.name + '#' + heading['id'],
                            'text': heading.parent.get_text(' ', strip=True)})
        # Extract children first, then keep reading order for equally ranked search results.
        sections = []
        for section in reversed(body.select('section[id]')):
            heading = section.find(['h2', 'h3', 'h4', 'h5', 'h6'], recursive=False)
            if heading is None:
                continue
            sections.append({'title': heading.extract().get_text(' ', strip=True) + ' — ' + title,
                             'url': path.name + '#' + section['id'],
                             'text': section.get_text(' ', strip=True)})
            alias = section.select_one(':scope > span[id^="search-alias-"]')
            if alias:
                sections[-1]['alias'] = alias['id'][len('search-alias-'):]
            section.decompose()
        entries.extend(reversed(sections))
        entries.append({'title': title, 'url': path.name, 'text': body.get_text(' ', strip=True)})
    target = folder / '_static' / 'search-index.js'
    target.write_text('window.DOC_SEARCH=' + json.dumps(entries) + ';\n', encoding='utf8')


def experiment_bundle(source, target):
    """Pack the public inputs and scripts, without any reference outputs."""
    repo = source.parents[1]
    extra = source / '_extra'
    with ZipFile(target, 'w', compression=ZIP_DEFLATED) as bundle:
        def add(path, name):
            bundle.writestr(str(name).replace('\\', '/'), path.read_bytes().replace(b'\r\n', b'\n'))

        for name in ['ky2.txt', 'power.gml', 'as-oregon1.txt', 'ca-GrQc.txt']:
            add(repo / 'datasets' / name, 'datasets/' + name)
        for path in sorted((repo / 'examples').glob('*.py')):
            add(path, 'examples/' + path.name)
        for path in sorted(extra.glob('*-results/*.py')):
            if path.name in {'reproduce.py', 'diagrams.py'}:
                continue
            add(path, path.relative_to(extra))
        for name in ['seattle.csv', 'contacts.csv', 'sources.txt']:
            add(extra / 'study-results' / name, 'study-results/' + name)
        for name in ['reproduce.py', 'diagrams.py', 'requirements-lock.txt']:
            add(extra / 'guide-results' / name, name)
        add(repo / 'tests/experiments/optimization/plan_figures.py', 'plan_figures.py')
        for page in ['drawing-networks', 'snapshots', 'results-plots']:
            text = (source / (page + '.rst')).read_text(encoding='utf8')
            code = text.split('.. code-block:: python\n\n', 1)[1].split('\n\n.. ', 1)[0]
            bundle.writestr('examples/' + page + '.py', dedent(code) + '\n')


def write_downloads(app, exception):
    """Bundle the tutorials and fingerprint the actual files served by this build."""

    if exception or app.builder.name != 'html':
        return
    folder = Path(app.outdir)
    archive = folder / 'tiger-tutorials.zip'
    with ZipFile(archive, 'w') as bundle:
        for script in sorted((Path(app.srcdir).parents[1] / 'examples').glob('*.py')):
            bundle.write(script, script.name)

    studies = folder / 'tiger-studies.zip'
    with ZipFile(studies, 'w') as bundle:
        for path in sorted((folder / 'study-results').iterdir()):
            if path.is_file() and path.suffix in {'.py', '.csv', '.txt', '.json', '.svg'}:
                bundle.write(path, path.name)

    experiments = folder / 'tiger-experiments.zip'
    experiment_bundle(Path(app.srcdir), experiments)
    files = {archive, studies, experiments, *folder.glob('*-results/*.*'),
             *folder.glob('_static/lessons/*.*')}
    lines = []
    for path in sorted(files):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(digest + '  ' + path.relative_to(folder).as_posix())
    (folder / 'checksums.txt').write_text('\n'.join(lines) + '\n', encoding='utf8')


def setup(app):
    app.add_html_math_renderer('mathml', inline_renderers=(render_math, None),
                               block_renderers=(render_math, None))
    app.add_directive('measure-table', MeasureTable)
    app.add_directive('simulation-table', SimulationTable)
    app.add_directive('tiger-api', ApiEntries)
    app.connect('html-page-context', preserve_bookmarks)
    app.connect('build-finished', write_redirects)
    app.connect('build-finished', write_search)
    app.connect('build-finished', write_downloads)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
