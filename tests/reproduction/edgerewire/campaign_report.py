"""Summarize local edited graphs as aggregate scores and a reproducible SVG."""

import argparse
import csv
from pathlib import Path

# Chan and Akoglu (2016), Tables 3 and 5. Only the mu_2 rows are comparable.
PUBLISHED = {
    'O-A': (95.90, .55), 'O-B': (61.09, .34), 'O-C': (53.33, .33),
    'O-D': (58.01, .22), 'O-E': (55.37, .21), 'O-F': (299.16, .15),
    'O-G': (86.01, .17), 'O-H': (51.35, .14), 'O-I': (27.57, .13),
    'P-A': (185.59, .32), 'P-B': (119.71, .22), 'P-C': (69.83, .46),
    'Airport': (17.33, .39), 'Flight': (140.44, .20)
}


def summarize(folder, output):
    with output.open('w', encoding='utf8', newline='') as target:
        writer = csv.writer(target, lineterminator='\n')
        writer.writerow(['graph', 'nodes', 'edges', 'baseline', 'paper_gain40_pct', 'gain40_pct', 'delta_pp',
                         'mu40', 'mu99', 'mu100', 'mu199', 'mu200', 'paper_mu200', 'elapsed_s', 'checkpoint_error'])
        for graph, (paper40, paper200) in PUBLISHED.items():
            with (folder / (graph + '.csv')).open(encoding='utf8') as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 201 and all(int(r['step']) == i and r['graph'] == graph for i, r in enumerate(rows))
            values = [float(r['score']) for r in rows]
            assert all(x + 1e-10 < y for x, y in zip(values, values[1:]))
            errors = [abs(values[i] - float(rows[i]['independent'])) for i in [0, 40, 99, 100, 199, 200]]
            assert all(error < 1e-8 for error in errors)
            gain = 100 * (values[40] / values[0] - 1)
            writer.writerow([graph, rows[0]['n'], rows[0]['m'], values[0], paper40, round(gain, 6),
                             round(gain - paper40, 6), *(values[i] for i in [40, 99, 100, 199, 200]),
                             paper200, round(float(rows[-1]['seconds']), 3), max(errors)])


def draw(source):
    with source.open(encoding='utf8') as stream:
        rows = list(csv.DictReader(stream))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="600" viewBox="0 0 960 600">',
           '<title>Algebraic connectivity gains after forty verified swaps</title>',
           '<desc>Comparison with the published percentages on fourteen graphs. Each swap replaces two edges.</desc>',
           '<rect width="960" height="600" fill="#ffffff"/>',
           '<g font-family="Arial,sans-serif" fill="#17314a" font-size="16">',
           '<text x="30" y="38" font-size="24" font-weight="bold">Algebraic connectivity after 40 swaps</text>',
           '<text x="30" y="68">Percent increase from each graph’s initial value</text>',
           '<circle cx="590" cy="61" r="6" fill="#9b552a"/><text x="606" y="67">Published</text>',
           '<circle cx="753" cy="61" r="6" fill="#00766e"/><text x="769" y="67">Verified search</text>']
    for k in range(0, 501, 100):
        x = 134 + 1.45 * k
        svg.append(f'<path d="M{x} 101 V550" stroke="#d8e0e7"/>')
        svg.append(f'<text x="{x}" y="578" text-anchor="middle">{k}%</text>')
    for i, row in enumerate(rows):
        y = 116 + 32 * i
        svg.append(f'<text x="30" y="{y + 6}">{row["graph"]}</text>')
        a, b = [134 + 1.45 * float(row[key]) for key in ['paper_gain40_pct', 'gain40_pct']]
        svg.append(f'<path d="M{a} {y} H{b}" stroke="#b7c6cc" stroke-width="3"/>')
        for x, color in [(a, '#9b552a'), (b, '#00766e')]:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>')
        svg.append(f'<text x="{b + 13}" y="{y + 5}" fill="#00645d">{float(row["gain40_pct"]):.1f}%</text>')
    svg.append('</g></svg>')
    source.with_suffix('.svg').write_bytes(('\n'.join(svg) + '\n').encode('utf8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, help='local selection traces, optional for figure regeneration')
    args = parser.parse_args()
    source = Path('docs/source/_extra/plan-results/campaign.csv')
    if args.folder:
        summarize(args.folder, source)
    draw(source)


if __name__ == '__main__':
    main()
