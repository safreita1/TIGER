"""Exercise the built guide in a headless browser without external services."""

import argparse
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from zipfile import ZipFile

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright


root = Path(__file__).resolve().parents[2]
redirects = json.loads((root / 'docs/source/redirects.json').read_text(encoding='utf8'))
retired = {name: links for name, links in redirects.items() if '' in links}


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def check_search(page, url):
    topics = {
        'fundamentals': ['getting started'],
        'capability-discovery': ['capability discovery'],
        'robustness': ['robustness measures'],
        'processes': ['network simulations'],
        'network-design': ['network defense'],
        'experiment-design': ['experiment design'],
        'research': ['research validation'],
        'timelines': ['node failures'],
        'acceleration': ['low rank'],
        'dependencies': ['coupled'],
        'case-studies': ['case studies'],
        'study-roads': ['Seattle'],
        'study-monitoring': ['network monitoring'],
        'api-visualization': ['plot_timeline'],
        'network-inputs': ['real-world networks', 'edge weights', 'weighted graph', 'using edge weights',
                           'edge_fields', 'weighted edges', 'read csv', 'file input'],
        'generating-networks': ['synthetic networks'],
        'tutorial-investments': ['travel time'],
        'tutorial-measure': ['count reachable pairs'],
        'tutorial-swaps': ['degree preserving', 'edge rewiring'],
        'research-edgerewire': ['EdgeRewire'],
        'monitoring': ['monitoring'],
        'plans': ['tutorials'],
        'search-methods': ['beam search'],
        'tutorial-response': ['detection delay', 'reduce detection delay'],
        'measures': ['global efficiency', 'node centrality'],
        'api-structure': ['reachable pairs', 'node betweenness'],
        'adjacency': ['spectral radius'],
        'approximation': ['sampling', 'spectral truncation', 'random probes', 'first-order approximations'],
        'laplacian': ['laplacian spectral measures'],
        'service': ['demand delivery', 'service between node pairs'],
        'api-service': ['detour fraction', 'service over time'],
        'study-households': ['node vaccination'],
        'epidemics': ['SIR', 'SIR prevalence'],
        'influence': ['independent cascade', 'competitive cascade', 'voter'],
        'cascades': ['cascading failures', 'local load sharing', 'overload', 'beta'],
        'parallelism': ['parallelization', 'parallel simulations', 'parallel processing',
                        'multiprocessing', 'n_jobs', 'GPU support'],
        'installation': ['install', 'installation', 'checking the installation'],
        'testing': ['testing an installed package'],
        'reproducibility': ['confidence interval'],
        'export': ['save plots'],
        'research-miobi': ['MIOBI'],
        'lateral': ['lateral movement'],
        'api-lateral': ['place_credentials', 'LateralMovement'],
        'research-netshield': ['NetShield'],
        'api-graphs': ['load graph'],
        'api-measures': ['effective resistance', 'normalization', 'disconnected networks',
                         'log spanning tree count', 'normalized Laplacian connectivity', 'available capacity fraction',
                         'disconnected graphs', 'singletons'],
        'api-attacks': ['NetMelt'],
        'api-defenses': ['NetGel', 'edge rewire', 'add edge'],
        'api-failures': ['sample_failures'],
        'api-plans': ['optimize', 'evaluate']
    }
    page.goto(url + 'search.html')
    first = page.locator('#search-results article a').first
    for name, queries in topics.items():
        for query in queries:
            page.locator('#doc-search').fill(query)
            link = first.get_attribute('href')
            assert link.split('#')[0] == name + '.html', (query, link)
    page.locator('#doc-search').fill('effective resistance')
    guide = page.locator('#search-results a[href="laplacian.html#effective-resistance"]')
    assert guide.inner_text().split(' — ')[0] == 'Effective resistance'
    page.locator('#doc-search').fill('edge weights')
    assert first.get_attribute('href') == 'network-inputs.html#using-edge-weights'
    page.locator('#doc-search').fill('global efficiency')
    assert first.get_attribute('href') == 'measures.html#average-inverse-distance'
    first.click()
    page.locator('tr:target a').click()
    assert page.locator('#api-measures-avg_inverse_distance[open]').is_visible()
    page.goto(url + 'search.html')
    page.locator('#doc-search').fill('log_spanning_trees')
    assert first.get_attribute('href') == 'api-measures.html#api-measures-num_spanning_trees'
    assert page.locator('#search-results a[href="api-measures.html#api-measures-num_spanning_trees"]').count() == 1
    first.click()
    page.locator('#api-filter').fill('log_spanning_trees')
    option = page.locator('details.api-entry:target[open] .measure-options')
    assert option.is_visible() and 'log_spanning_trees' in option.inner_text()
    page.goto(url + 'search.html')
    page.locator('#doc-search').fill('get_node_ns')
    first.focus()
    page.keyboard.press('Enter')
    page.locator('details.api-entry:target[open]').wait_for()
    print(sum(map(len, topics.values())), 'searches and an API deep link passed')


def check_installation(page, url):
    page.goto(url + 'installation.html')
    command = 'python -m graph_tiger.tests'
    assert page.locator('#checking-the-installation pre').inner_text().strip() == command
    page.locator('#checking-the-installation a[href="fundamentals.html"]').click()
    assert page.url == url + 'fundamentals.html'
    page.goto(url + 'testing.html')
    assert page.locator('#testing-an-installed-package pre').inner_text().strip() == command + ' --full'


def check_navigation(page, url):
    source = BeautifulSoup(page.goto(url + 'index.html').body(), 'html.parser')
    body = page.locator('#core-features .card p:last-child:has(a)').first
    font_size = 'element => getComputedStyle(element).fontSize'
    size = body.evaluate(font_size)
    links = body.locator('a').all()
    assert links and all(link.evaluate(font_size) == size for link in links)
    lead = page.locator('#introduction .lead')
    assert lead.evaluate('p => p.clientWidth === p.parentElement.clientWidth')
    menu = page.locator('.wy-menu-vertical')
    controls = menu.locator('.toctree-l1 > .tree-toggle')
    assert controls.all_inner_texts() == ['+'] * 6
    # Every branch in the original sidebar should be expandable before visiting its page.
    branches = source.select('.wy-menu-vertical li > a:has(+ ul)')
    toggles = menu.locator('.tree-toggle')
    assert toggles.all_text_contents() == ['+'] * len(branches)
    assert toggles.evaluate_all('buttons => buttons.map(b => b.nextElementSibling.getAttribute("href"))') == [
        link['href'] for link in branches]
    assert not menu.locator('.toctree-expand:visible').count()
    guide = menu.get_by_role('button', name='Toggle User guide')
    guide.focus()
    page.keyboard.press('Enter')
    menu.get_by_role('button', name='Toggle Getting started').click()
    for title in ['Capability discovery', 'Real-world networks', 'Synthetic networks']:
        assert menu.get_by_role('link', name=title, exact=True).is_visible()
    menu.get_by_role('button', name='Toggle Robustness measures', exact=True).click()
    assert menu.locator('.tree-toggle:visible').evaluate_all("""buttons => buttons.every(button => {
        const control = button.getBoundingClientRect(), link = button.nextElementSibling.getBoundingClientRect();
        return control.top >= link.top && control.bottom <= link.bottom;
    })""")
    measure = menu.get_by_role('button', name='Toggle Approximating robustness measures')
    sections = menu.locator('a[href^="approximation.html#"]:visible')
    measure.click()
    assert measure.inner_text() == '−'
    for title in ['Sampling', 'Spectral truncation', 'Random probes', 'First-order approximations']:
        assert title in sections.all_inner_texts()
    measure.click()
    assert measure.inner_text() == '+' and not sections.count()
    menu.get_by_role('button', name='Toggle Installation').click()
    assert menu.locator('a[href="installation.html#checking-the-installation"]').is_visible()
    assert guide.get_attribute('aria-expanded') == 'true'
    guide.click()
    assert not menu.locator('a[href="network-inputs.html"]').is_visible()
    menu.get_by_role('button', name='Toggle Reference', exact=True).click()
    assert menu.get_by_role('link', name='Bibliography').is_visible()
    menu.get_by_role('button', name='Toggle API', exact=True).click()
    assert menu.locator('a[href^="api-"]:visible').count() == len(list((root / 'docs/source').glob('api-*.rst')))
    menu.locator('a[href="installation.html"]').click()
    assert menu.locator('.toctree-l1.current > .tree-toggle').inner_text() == '−'
    assert menu.locator('a[href="api-measures.html"]').is_visible()
    menu.locator('a[href="api-measures.html"]').click()
    page.locator('#api-filter').fill('normalized')
    assert page.locator('#api-measures-effective_resistance').is_visible()
    assert page.locator('#api-measures-spectral_gap').is_visible()
    assert page.locator('#api-measures-num_spanning_trees').is_visible()
    assert not page.locator('#api-measures-spectral_scaling').is_visible()

    for bookmark, target in [('plans.html#plan-01', 'tutorial-measure.html#plan-01'),
                             ('index.html#getting-started', 'installation.html#installing-tiger'),
                             ('api-plans.html#graph_tiger.failures.sample_failures',
                              'api-failures.html#graph_tiger.failures.sample_failures'),
                             ('api-simulations.html#graph_tiger.simulations.plot_timeline',
                              'api-visualization.html#graph_tiger.simulations.plot_timeline'),
                             ('combinations.html#edge-weight-roles', 'network-inputs.html#edge-weight-roles'),
                             ('measures.html#when-a-link-closes', 'api-measures.html#disconnected-graphs-and-singletons'),
                             ('measures.html#measuring-delays-on-a-weighted-graph', 'network-inputs.html#one-weight-per-edge'),
                             ('measures.html#measure-normalization', 'api-measures.html#measure-normalization'),
                             ('laplacian.html#log-spanning-trees', 'api-measures.html#api-measures-num_spanning_trees'),
                             ('measures.html#vertex-score-degree', 'api-structure.html#graph_tiger.structure.vertex_score'),
                             ('service.html#detour-fraction', 'api-service.html#graph_tiger.service.pair_service'),
                             ('plans.html#migration-and-compatibility', 'configuration.html#migration-and-compatibility'),
                             ('visualization.html#visualization-export', 'export.html#visualization-export')]:
        page.goto(url + bookmark)
        page.wait_for_url(url + target)

    for name, links in retired.items():
        for anchor, target in links.items():
            page.goto(url + name + '.html' + ('#' + anchor if anchor else ''))
            page.wait_for_url(url + target)
            assert page.locator(':target').count() == 1, (name, anchor)

    # A 1280-pixel display at double browser zoom has a 640 CSS-pixel viewport.
    page.set_viewport_size({'width': 640, 'height': 450})
    page.goto(url + 'cascades.html')
    assert page.locator('.equation math').first.is_visible()
    page.locator('.wy-nav-top [data-toggle="wy-nav-top"]').click()
    link = page.locator('.wy-menu-vertical a[href="dependencies.html"]').first
    link.focus()
    page.keyboard.press('Enter')
    page.wait_for_url(url + 'dependencies.html')
    page.set_viewport_size({'width': 1280, 'height': 880})


def check_downloads(page, url):
    page.goto(url + 'index.html')
    page.locator('.wy-menu-vertical a[href="plans.html"]').click()
    assert page.url == url + 'plans.html'
    scripts = sorted((root / 'examples').glob('*.py'))
    urls = page.locator('.toctree-wrapper a[href^="tutorial-"]').evaluate_all('links => links.map(a => a.href)')
    assert len(urls) == 20
    seen = set()
    for lesson in urls:
        page.goto(lesson)
        for link in page.locator('a.download[href$=".py"]').all():
            script = root / 'examples' / Path(link.get_attribute('href')).name
            seen.add(script)
            section = link.locator('xpath=ancestor::section[1]')
            section.locator('.copy-code').first.click()
            assert page.evaluate('window.copied').strip() == script.read_text(encoding='utf8').strip(), script
            assert link.get_attribute('download') is not None
            response = page.request.get(link.evaluate('link => link.href'))
            assert response.ok and response.body() == script.read_bytes(), script
    assert seen == set(scripts)
    page.goto(url + 'plans.html')
    with page.expect_download() as event:
        page.locator('a[href="tiger-tutorials.zip"]').click()
    with ZipFile(event.value.path()) as bundle:
        for script in scripts:
            assert bundle.read(script.name) == script.read_bytes(), script


def check_page(page, url, name, widths):
    page.goto(url + name + '.html')
    article = page.locator('[itemprop="articleBody"]')
    assert article.locator('h1').is_visible(), name
    if name in ('measures', 'adjacency', 'laplacian', 'service'):
        assert article.locator('table.measure-table').count() == 1, name
        assert not article.locator('h2, pre, figure').count(), name
        assert article.locator('table.measure-table tr[data-key]').first.is_visible()
    missing = article.locator('img').evaluate_all("""async images => {
        for (const image of images) image.loading = 'eager';
        await Promise.allSettled(images.map(image => image.decode()));
        return images.filter(i => !i.complete || !i.naturalWidth || !i.alt).map(i => i.src);
    }""")
    assert not missing, (name, missing)
    entries = article.locator('details.api-entry')
    if entries.count():
        search = article.locator('#api-filter')
        search.fill('no_such_tiger_method')
        assert not entries.first.is_visible(), name
        search.fill(entries.first.locator(':scope > summary').inner_text().split('(')[0])
        assert entries.first.is_visible(), name
        search.fill('')
        entries.evaluate_all('items => items.forEach(item => item.open = true)')

    # Long code may scroll, but the copy button must never cover the text.
    for width in widths:
        page.set_viewport_size({'width': width, 'height': 880})
        problem = article.evaluate("""article => {
            if (document.documentElement.scrollWidth > innerWidth + 1) return 'page overflow';
            for (const pre of article.querySelectorAll('pre')) {
                if (!pre.offsetWidth) continue;
                const button = pre.parentElement.querySelector('.copy-code');
                if (pre.getBoundingClientRect().right > button.getBoundingClientRect().left)
                    return 'copy button overlaps code';
            }
            for (const table of article.querySelectorAll('table')) {
                if (!table.offsetWidth) continue;
                if (table.scrollWidth > table.parentElement.clientWidth + 2)
                    return 'table overflow';
                if (getComputedStyle(table).display !== 'block' || !table.tHead) continue;
                const headers = table.tHead.rows[0].cells;
                for (const cell of table.querySelectorAll('tbody tr > *')) {
                    if (cell.dataset.label !== headers[cell.cellIndex].textContent.trim() ||
                        getComputedStyle(cell, '::before').content === 'none')
                        return 'missing column label';
                }
            }
        }""")
        assert not problem, (name, width, problem)

    copied = article.locator('pre').evaluate_all("""async blocks => {
        for (const block of blocks) {
            window.copied = null;
            block.parentElement.querySelector('.copy-code').click();
            await Promise.resolve();
            if (window.copied !== block.textContent) return false;
        }
        return true;
    }""")
    assert copied, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    parser.add_argument('--full', action='store_true', help='check all viewport widths')
    args = parser.parse_args()
    widths = [360, 768, 769, 1024, 1440]
    if args.full:
        widths = sorted(widths + [320, 390, 412, 414, 1200, 1280, 1366, 1536, 1920])

    handler = partial(Handler, directory=str(args.html.resolve()))
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server, sync_playwright() as playwright:
        url = 'http://127.0.0.1:{}/'.format(server.server_port)
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            browser = playwright.chromium.launch()
            page = browser.new_page(accept_downloads=True)
            page.set_default_timeout(8000)
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            # Check the exact clipboard payload without writing to a user's clipboard.
            page.add_init_script("""Object.defineProperty(navigator, 'clipboard', {
                value: {writeText: async text => { window.copied = text; }}
            })""")
            check_search(page, url)
            check_installation(page, url)
            check_navigation(page, url)
            check_downloads(page, url)
            pages = sorted(p for p in args.html.glob('*.html') if p.stem not in retired)
            for path in pages:
                check_page(page, url, path.stem, widths)
            assert not errors, errors
            print(len(pages), 'pages passed at', len(widths), 'widths')
            browser.close()
        finally:
            server.shutdown()


if __name__ == '__main__':
    main()
