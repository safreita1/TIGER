"""Keep existing collapsible API pages and guide search aligned with the build."""

from importlib import import_module
import inspect
import json
from pathlib import Path
from textwrap import dedent

from bs4 import BeautifulSoup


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
        title = html.find('h1').get_text(' ', strip=True).rstrip(' ¶')
        for tag in body.select('.source-code, .headerlink, script, style'):
            tag.decompose()
        for api in body.select('details.api-entry'):
            entries.append({'title': api.summary.get_text(strip=True),
                            'url': path.name + '#' + api['id'],
                            'text': api.get_text(' ', strip=True)})
            api.decompose()
        entries.append({'title': title, 'url': path.name, 'text': body.get_text(' ', strip=True)})
    target = folder / '_static' / 'search-index.js'
    target.write_text('window.DOC_SEARCH=' + json.dumps(entries) + ';\n', encoding='utf8')


def setup(app):
    app.connect('html-page-context', update_api)
    app.connect('build-finished', write_search)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
