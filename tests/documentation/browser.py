"""Exercise the built guide in a headless browser without external services."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from zipfile import ZipFile

from playwright.sync_api import sync_playwright


root = Path(__file__).resolve().parents[2]


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def check_search(page, url):
    topics = {
        'fundamentals': ['working with networks'],
        'processes': ['network simulations'],
        'network-design': ['network defense and optimization'],
        'experiment-design': ['experiment design'],
        'research': ['research validation'],
        'timelines': ['node failures'],
        'acceleration': ['low rank'],
        'dependencies': ['coupled'],
        'case-studies': ['case studies'],
        'study-roads': ['Seattle'],
        'study-monitoring': ['network monitoring'],
        'api-visualization': ['plot_timeline'],
        'network-inputs': ['edge weights', 'edge_fields', 'weighted edges', 'read csv', 'file input'],
        'tutorial-investments': ['travel time'],
        'tutorial-measure': ['reachable pairs'],
        'tutorial-swaps': ['degree preserving', 'edge rewiring'],
        'research-edgerewire': ['EdgeRewire'],
        'monitoring': ['monitoring'],
        'plans': ['tutorials'],
        'search-methods': ['beam search'],
        'tutorial-response': ['detection delay'],
        'measures': ['disconnected graphs', 'singletons', 'weighted graph'],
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
        'research-netshield': ['NetShield'],
        'api-graphs': ['load graph'],
        'api-measures': ['effective resistance'],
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
    page.locator('#doc-search').fill('get_node_ns')
    first.focus()
    page.keyboard.press('Enter')
    page.locator('details.api-entry:target[open]').wait_for()
    print(sum(map(len, topics.values())), 'searches and an API deep link passed')


def check_installation(page, url):
    page.goto(url + 'installation.html')
    command = 'python -m graph_tiger.tests'
    assert page.locator('#checking-the-installation pre').inner_text().strip() == command
    page.locator('a[href="testing.html#installed-package-checks"]').click()
    assert page.locator('#testing-an-installed-package pre').inner_text().strip() == command + ' --full'


def check_navigation(page, url):
    page.goto(url + 'index.html')
    note = page.locator('.lead + p')
    body = page.locator('#getting-started p').first
    font_size = 'element => getComputedStyle(element).fontSize'
    size = body.evaluate(font_size)
    assert note.evaluate(font_size) == size
    links = note.locator('a').all()
    assert links and all(link.evaluate(font_size) == size for link in links)
    assert body.evaluate('p => p.clientWidth === p.parentElement.clientWidth')
    menu = page.locator('.wy-menu-vertical')
    controls = menu.locator('.toctree-l1 > .tree-toggle')
    assert controls.all_inner_texts() == ['+'] * 6
    assert not menu.locator('.toctree-expand:visible').count()
    guide = menu.get_by_role('button', name='Toggle User guide')
    guide.focus()
    page.keyboard.press('Enter')
    menu.get_by_role('button', name='Toggle Working with networks').click()
    assert menu.locator('a[href="first-analysis.html"]').is_visible()
    menu.get_by_role('button', name='Toggle Installation').click()
    assert menu.locator('a[href="installation.html#checking-the-installation"]').is_visible()
    assert guide.get_attribute('aria-expanded') == 'true'
    guide.click()
    assert not menu.locator('a[href="first-analysis.html"]').is_visible()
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
    assert not page.locator('#api-measures-spectral_gap').is_visible()

    for bookmark, target in [('plans.html#plan-01', 'tutorial-measure.html#plan-01'),
                             ('api-plans.html#graph_tiger.failures.sample_failures',
                              'api-failures.html#graph_tiger.failures.sample_failures'),
                             ('api-simulations.html#graph_tiger.simulations.plot_timeline',
                              'api-visualization.html#graph_tiger.simulations.plot_timeline'),
                             ('combinations.html#edge-weight-roles', 'network-inputs.html#edge-weight-roles'),
                             ('measures.html#measure-normalization', 'api-measures.html#measure-normalization'),
                             ('plans.html#migration-and-compatibility', 'configuration.html#migration-and-compatibility'),
                             ('visualization.html#visualization-export', 'export.html#visualization-export')]:
        page.goto(url + bookmark)
        page.wait_for_url(url + target)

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
            pages = sorted(args.html.glob('*.html'))
            for path in pages:
                check_page(page, url, path.stem, widths)
            assert not errors, errors
            print(len(pages), 'pages passed at', len(widths), 'widths')
            browser.close()
        finally:
            server.shutdown()


if __name__ == '__main__':
    main()
