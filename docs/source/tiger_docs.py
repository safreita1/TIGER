"""Build the API, search index, bookmarks and downloadable examples."""

import hashlib
from html import escape
import json
from pathlib import Path
from textwrap import dedent
from zipfile import ZIP_DEFLATED, ZipFile

from bs4 import BeautifulSoup
from docutils import nodes
from docutils.utils.math.latex2mathml import tex2mathml

from api_reference import ApiEntries


redirects = json.loads(Path(__file__).with_name('redirects.json').read_text(encoding='utf8'))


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
            definition.decompose()
        # Cards and figures can have a heading with its own anchor.
        for heading in body.select('h2[id], h3[id], h4[id], h5[id], h6[id]'):
            entries.append({'title': heading.get_text(' ', strip=True) + ' — ' + title,
                            'url': path.name + '#' + heading['id'],
                            'text': heading.parent.get_text(' ', strip=True)})
        for section in reversed(body.select('section[id]')):
            heading = section.find(['h2', 'h3', 'h4', 'h5', 'h6'], recursive=False)
            if heading is None:
                continue
            entries.append({'title': heading.extract().get_text(' ', strip=True) + ' — ' + title,
                            'url': path.name + '#' + section['id'],
                            'text': section.get_text(' ', strip=True)})
            section.decompose()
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
    app.add_directive('tiger-api', ApiEntries)
    app.connect('html-page-context', preserve_bookmarks)
    app.connect('build-finished', write_search)
    app.connect('build-finished', write_downloads)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
