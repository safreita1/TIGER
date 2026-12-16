"""Keep existing collapsible API pages and guide search aligned with the build."""

from functools import cached_property
import hashlib
from importlib import import_module
import inspect
import json
from pathlib import Path
from textwrap import dedent
from zipfile import ZipFile

from bs4 import BeautifulSoup
from docutils import nodes
from docutils.utils.math.latex2mathml import tex2mathml


def render_math(translator, node):
    """Typeset Sphinx equations at build time so the guide also works offline."""

    block = isinstance(node, nodes.math_block)
    if block:
        translator.body.append(translator.starttag(node, 'div', CLASS='equation'))
    translator.body.append(tex2mathml(node.astext(), as_block=block))
    if block:
        translator.body.append('</div>\n')
    raise nodes.SkipNode


def update_api(app, name, template, context, doctree):
    if name not in ['api-measures', 'api-attacks', 'api-defenses', 'api-cascading',
                    'api-diffusion', 'api-influence', 'api-simulations', 'api-graphs']:
        return
    module = import_module('graph_tiger.' + name[4:])
    page = BeautifulSoup(context['body'], 'html.parser')
    for entry in page.select('details.api-entry'):
        obj = module
        for part in entry['id'][len(name) + 1:].split('-'):
            obj = getattr(obj, part)
        if isinstance(obj, property):
            obj = obj.fget
        if isinstance(obj, cached_property):
            entry.select_one('.source-code pre code').string = dedent(inspect.getsource(obj.func))
            continue
        # Keep shared edge options beside the method-specific parameters.
        parameters = set(inspect.signature(obj).parameters)
        if inspect.isclass(obj):
            parameters.add('edge_fields')
            if obj.__name__ not in ['Influence', 'Simulation']:
                parameters.add('edge_attributes')
        descriptions = {
            'simple': 'Collapse parallel links and record their count in multiplicity. Default False.',
            'trips': 'Optional (source, target, demand) triples for exact CPU Motter–Lai or Crucitti routing.',
            'edge_fields': 'Map roles such as distance or strength to edge attribute names.',
            'weight_bound': 'Fixed positive upper bound on lengths, strengths or conductances for normalization.',
            'ideal_efficiency': 'Positive mean reciprocal ideal distance over the same pairs.',
            'normalized': 'Scale a supported score before rounding. Default False. See the measure guide for divisors.',
            'edge_attributes': 'Supply a dictionary or a function of two endpoints for new links.'
        }
        listed = {cell.get_text(strip=True) for cell in entry.select('tbody tr td:first-child')}
        for key, description in descriptions.items():
            if key in parameters and key not in listed:
                row = '<tr><td><code>{}</code></td><td>{}</td></tr>'.format(key, description)
                entry.select_one('tbody').append(BeautifulSoup(row, 'html.parser').tr)
        signature = entry.select_one('summary code')
        signature.string = obj.__name__ + str(inspect.signature(obj))
        code = entry.select_one('.source-code pre code')
        code.string = dedent(inspect.getsource(obj.__init__ if inspect.isclass(obj) else obj))
    context['body'] = str(page)


def write_search(app, exception):
    if exception or app.builder.name != 'html':
        return
    folder = Path(app.outdir)
    entries = []
    for name in sorted(app.env.found_docs):
        path = folder / (name + '.html')
        html = BeautifulSoup(path.read_text(encoding='utf8'), 'html.parser')
        body = html.select_one('[itemprop="articleBody"]') or html.find('main')
        for tag in body.select('.source-code, .headerlink, .toctree-wrapper, script, style'):
            tag.decompose()
        title = body.find('h1').extract().get_text(' ', strip=True)
        # Point a search hit at the definition or section that contains it.
        # Remove children first so their text cannot match a parent as well.
        for definition in body.select('details.api-entry, dt.sig[id]'):
            anchor = definition['id']
            if definition.name == 'dt':
                entry = definition.parent
                label = anchor
                signature = definition.extract().get_text(strip=True)
            else:
                entry = definition
                label = 'graph_tiger.' + anchor[4:].replace('-', '.')
                signature = definition.summary.extract().get_text(strip=True)
            # Keep parameters searchable, but show the explanation first.
            description = entry.find('p')
            entries.append({'title': label, 'url': path.name + '#' + anchor,
                            'summary': description.get_text(' ', strip=True) if description else '',
                            'text': entry.get_text(' ', strip=True) + ' ' + signature})
            entry.decompose()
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


def write_downloads(app, exception):
    """Bundle the tutorials and fingerprint the actual files served by this build."""

    if exception or app.builder.name != 'html':
        return
    folder = Path(app.outdir)
    archive = folder / 'tiger-tutorials.zip'
    with ZipFile(archive, 'w') as bundle:
        for script in sorted((Path(app.srcdir).parents[1] / 'examples').glob('*.py')):
            bundle.write(script, script.name)

    files = [archive, *folder.glob('*-results/*.csv'), *folder.glob('*-results/*.py')]
    lines = []
    for path in sorted(files):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(digest + '  ' + path.relative_to(folder).as_posix())
    (folder / 'checksums.txt').write_text('\n'.join(lines) + '\n', encoding='utf8')


def setup(app):
    app.add_html_math_renderer('mathml', inline_renderers=(render_math, None),
                               block_renderers=(render_math, None))
    app.connect('html-page-context', update_api)
    app.connect('build-finished', write_search)
    app.connect('build-finished', write_downloads)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
