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
        'combinations': ['edge weights', 'edge_fields', 'node failures', 'low rank', 'coupled'],
        'network-inputs': ['weighted edges', 'read csv', 'file input'],
        'plans': ['travel time', 'reachable pairs', 'degree preserving', 'edge rewiring',
                  'EdgeRewire', 'monitoring', 'tutorials', 'beam search', 'detection delay'],
        'measures': ['disconnected graphs', 'singletons'],
        'epidemics': ['node vaccination', 'SIR', 'SIR prevalence'],
        'influence': ['independent cascade', 'competitive cascade', 'voter'],
        'cascades': ['cascading failures', 'local load sharing', 'overload', 'beta'],
        'parallelism': ['parallelization', 'parallel simulations', 'parallel processing',
                        'multiprocessing', 'n_jobs', 'GPU support'],
        'installation': ['install', 'installation', 'copy code'],
        'reproducibility': ['confidence interval', 'MIOBI'],
        'visualization': ['save plots'],
        'api-graphs': ['load graph'],
        'api-measures': ['effective resistance'],
        'api-attacks': ['NetShield', 'NetMelt'],
        'api-defenses': ['NetGel', 'edge rewire', 'add edge'],
        'api-plans': ['sample_failures', 'optimize', 'evaluate']
    }
    page.goto(url + 'search.html')
    first = page.locator('#search-results article a').first
    for name, queries in topics.items():
        for query in queries:
            page.locator('#doc-search').fill(query)
            link = first.get_attribute('href')
            assert link.split('#')[0] == name + '.html', (query, link)
    page.locator('#doc-search').fill('NetShield')
    first.click()
    page.locator('details.api-entry:target[open]').wait_for()
    print(sum(map(len, topics.values())), 'searches and an API deep link passed')


def check_downloads(page, url):
    page.goto(url + 'index.html')
    page.get_by_role('link', name='Try the example', exact=True).click()
    page.locator('#choosing-two-rail-links:target').wait_for()
    assert page.url == url + 'plans.html#choosing-two-rail-links'
    scripts = sorted((root / 'examples').glob('*.py'))
    links = page.locator('a.download[href$=".py"]')
    assert links.count() == len(scripts) > 0
    for link, script in zip(links.all(), scripts):
        section = link.locator('xpath=ancestor::section[1]')
        section.locator('.copy-code').first.click()
        assert page.evaluate('window.copied').strip() == script.read_text(encoding='utf8').strip(), script
        # Chromium throttles repeated downloads. Fetch each individual link
        # through the browser context and use the download UI for the bundle.
        assert link.get_attribute('download') is not None
        response = page.request.get(link.evaluate('link => link.href'))
        assert response.ok and response.body() == script.read_bytes(), script
    with page.expect_download() as event:
        page.locator('a[href="tiger-tutorials.zip"]').click()
    with ZipFile(event.value.path()) as bundle:
        for script in scripts:
            assert bundle.read(script.name) == script.read_bytes(), script


def check_page(page, url, name, widths):
    page.goto(url + name + '.html')
    article = page.locator('[itemprop="articleBody"]')
    assert article.locator('h1').is_visible(), name
    entries = article.locator('details.api-entry')
    if entries.count():
        search = article.locator('#api-filter')
        search.fill('no_such_tiger_method')
        assert not entries.first.is_visible(), name
        search.fill(entries.first.locator(':scope > summary').inner_text().split('(')[0])
        assert entries.first.is_visible(), name
        search.fill('')
        entries.evaluate_all('items => items.forEach(item => item.open = true)')

    # The page should fit even with every API entry expanded. Tables and code
    # blocks may scroll inside their own containers.
    for width in widths:
        page.set_viewport_size({'width': width, 'height': 880})
        actual = page.evaluate('document.documentElement.scrollWidth')
        assert actual <= width + 1, (name, width, actual)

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
    parser.add_argument('--full', action='store_true', help='check all twelve viewport widths')
    args = parser.parse_args()
    widths = [360, 768, 1024, 1440]
    if args.full:
        widths = [360, 390, 412, 414, 768, 1024, 1200, 1280, 1366, 1440, 1536, 1920]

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
            check_downloads(page, url)
            pages = sorted((root / 'docs/source').glob('*.rst'))
            for path in pages:
                check_page(page, url, path.stem, widths)
            assert not errors, errors
            print(len(pages), 'pages passed at', len(widths), 'widths')
            browser.close()
        finally:
            server.shutdown()


if __name__ == '__main__':
    main()
