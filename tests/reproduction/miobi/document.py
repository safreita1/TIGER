"""Typeset the summary, paired comparisons and plots with ReportLab."""

import json
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .data import GRAPHS, METHODS, PAPER, TARGETS
from .report import BLUE, GRAY, LIGHT, NAMES, NAVY, ORANGE, SHORT, TEAL

W, H = 612, 792
M, RIGHT = 38, W - 38
PALE, SOFT = '#EDF7F5', '#F3F6F9'


class Pages:
    def __init__(self, path):
        fonts = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
        for family, file in [('Reg', 'DejaVuSans'), ('Bold', 'DejaVuSans-Bold'),
                             ('Title', 'DejaVuSerif')]:
            pdfmetrics.registerFont(TTFont(family, str(fonts / (file + '.ttf'))))
        path.parent.mkdir(parents=True, exist_ok=True)
        self.c = Canvas(str(path), pagesize=(W, H), pageCompression=1)
        self.c.setTitle('MIOBI | Reproducing the 2014 results')
        self.c.setAuthor('Graph robustness experiments')

    def text(self, x, y, text, size=9, font='Reg', color=NAVY, right=False):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        draw = self.c.drawRightString if right else self.c.drawString
        draw(x, H - y, str(text))

    def para(self, y, body, x=M, width=RIGHT-M, size=9.3, color=GRAY):
        for line in simpleSplit(body, 'Reg', size, width):
            self.text(x, y, line, size, color=color)
            y += size * 1.48
        return y

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H-y-h, w, h, stroke=0, fill=1)

    def head(self, page, section, title):
        self.rect(M, 30, 20, 3, TEAL)
        self.text(M+29, 35, 'MIOBI     /     SDM 2014', 8.4, 'Bold', TEAL)
        self.text(RIGHT, 35, section.upper(), 8.4, 'Bold', GRAY, True)
        self.text(M, 76, title, 23, 'Title')
        self.rect(M, 749, RIGHT-M, .65, LIGHT)
        self.text(M, 766, 'Chan, Akoglu & Tong   /   Make It or Break It', 8, 'Bold', GRAY)
        self.c.linkURL(PAPER, (M, 22, 259, 40), relative=0)
        self.text(RIGHT, 766, f'REPRODUCTION     {page:02d} / 06', 8, 'Bold', TEAL, True)

    def sub(self, y, title):
        self.text(M, y, title, 12, 'Bold')

    def label(self, x, y, text, right=False):
        self.text(x, y, text, 8, 'Bold', GRAY, right)

    def metric(self, x, value, label):
        self.text(x, 177, value, 21, 'Bold', TEAL)
        self.text(x, 196, label, 8.1, 'Bold', GRAY)


def overview(p, results, out):
    main = results[results.method.isin(METHODS)]
    other = results[~results.method.isin(METHODS)]
    groups = ['table', 'graph']
    margins = (main[main.method == METHODS[1]].set_index(groups).measured_pct
               - other.groupby(groups).measured_pct.max())
    p.head(1, 'Experimental results', 'Reproducing MIOBI')
    largest = main.loc[main.abs_gap_pp.idxmax()]
    added = main[main.table == 4]
    p.para(101, f'The rerun matched {added.same_2dp.sum()} of {len(added)} MIOBI edge-addition values '
           f'in Table 4. The largest gap across all three tables was {largest.abs_gap_pp:.2f} percentage '
           f'points for {SHORT[largest.method]} on {largest.graph} in the '
           f'{NAMES[largest.table].lower()} experiment.', size=10.2)
    p.rect(M, 145, RIGHT-M, 65, PALE)
    p.metric(M+12, f'{main.same_2dp.sum()} / {len(main)}', 'Match at two decimals')
    p.metric(229, f'{main.within_0_1_pp.sum()} / {len(main)}', 'Within 0.10 points')
    p.metric(407, f'{main.abs_gap_pp.mean():.3f} pp', 'Mean absolute gap')
    p.sub(241, 'Agreement with the printed tables')
    cols = [251, 350, 456, 565]
    p.rect(M, 255, RIGHT-M, 22, SOFT)
    p.label(M+6, 269, 'MIOBI results')
    for x, label in zip(cols, ['Values', 'Match', 'Within 0.10 pp', 'Max gap (pp)']):
        p.label(x, 269, label, True)
    for i, (t, name) in enumerate(NAMES.items()):
        part = main[main.table == t]
        y = 295 + 24*i
        p.text(M+6, y, f'{t}    {name}', 9.2, 'Bold')
        for x, val in zip(cols, [len(part), part.same_2dp.sum(), part.within_0_1_pp.sum(),
                                 f'{part.abs_gap_pp.max():.3f}']):
            p.text(x, y, val, 9.3, right=True)
        p.rect(M, y+7, RIGHT-M, .6, LIGHT)
    p.para(369, f'Of {len(other)} values from the comparison methods, {other.same_2dp.sum()} match at two '
           f'decimals and {other.within_0_1_pp.sum()} are within 0.10 percentage points (pp). In this rerun, '
           f'RC@50 beat the best comparator in {(margins > 1e-9).sum()} of {len(margins)} settings, '
           f'tied in {(margins.abs() <= 1e-9).sum()} and trailed in {(margins < -1e-9).sum()}.')
    p.sub(420, 'The edge budget changes the NetGel comparison')
    check = pd.read_csv(out / 'netgel_check.csv').dropna(subset=['paper_pct'])
    if len(check) != 14 or (check.gap_pp.abs() >= .005).any():
        raise ValueError('Recheck NetGel interpretation')
    p.para(442, 'On Oregon-G, adding 74 distinct edges gave NetGel and MIOBI-Naive the same 6.59% increase. '
           'NetGel reached the printed 4.20% with 37 edges. The same pattern held on all 14 graphs when '
           'the printed count was halved and rounded up. Counting both orientations could explain this '
           'pattern. The original NetGel experiment script was unavailable.')
    p.sub(519, 'What was reproduced')
    p.para(541, 'The Python implementation follows the released MATLAB code. Selection uses 50 eigenpairs. '
           'The reported score is the log of the mean exponential of the 25 eigenvalues of largest magnitude. '
           'This differs from the full spectrum in Equation 3.1. Each percentage uses a fresh solve before '
           'and after the edits.')
    p.para(609, 'The MATLAB index assignment zeros the eigenvector correction. The port updates eigenvalues '
           'and holds vectors fixed between solves. RC@50 refreshes after 50 edge edits. For node deletion, '
           'the code counts both entries for each removed edge and perturbs a full row and column.')
    p.rect(M, 675, RIGHT-M, .7, LIGHT)
    p.text(M, 694, 'Sources', 8.4, 'Bold', TEAL)
    p.para(694, 'Chan, Akoglu & Tong (2014), Tables 1-4 and Figures 1-2. The supplied MIOBI archive '
           'provides the MATLAB code and the nine Oregon graphs. Stanford SNAP supplies the five '
           'Gnutella snapshots. Graph fingerprints and run settings accompany the CSV files.',
           x=M+57, width=RIGHT-M-57, size=8.2)
    p.c.linkURL('https://snap.stanford.edu/data/index.html', (M+57, 65, RIGHT, 89), relative=0)
    p.c.showPage()


def table_page(p, t, results, stats, out):
    direction = 'increase' if t == 4 else 'decrease'
    unit = 'nodes' if t == 3 else 'edges'
    p.head(t, f'Table {t}   /   Both variants', NAMES[t])
    action = 'adding' if t == 4 else 'removing'
    p.para(100, f'Robustness {direction} (%) after {action} k {unit}. The signed gap is the measured percentage '
           'minus the published percentage. Orange marks differences above 0.10 percentage points in either direction.')
    p.rect(M, 134, RIGHT-M, 21, NAVY)
    p.text(M+6, 148, 'Input', 9, 'Bold', '#FFFFFF')
    p.text(171, 148, 'MIOBI-Naive', 9, 'Bold', '#FFFFFF')
    p.text(386, 148, 'MIOBI-RC@50', 9, 'Bold', '#FFFFFF')
    p.rect(M, 155, RIGHT-M, 19, SOFT)
    p.label(M+6, 168, 'Graph')
    p.label(134, 168, 'k', True)
    offsets = [207, 276, 345, 424, 493, 565]
    for x, label in zip(offsets, ['Paper', 'Rerun', 'Gap (pp)'] * 2):
        p.label(x, 168, label, True)
    subset = results[results.table == t].set_index(['graph', 'method'])
    for i, name in enumerate(GRAPHS):
        y = 188 + 17*i + (5 if i >= 9 else 0)
        if i % 2 == 1:
            p.rect(M, y-12, RIGHT-M, 17, '#F6F9FA')
        if i == 9:
            p.rect(M, y-15, RIGHT-M, .75, LIGHT)
        p.text(M+6, y, name, 8.7, 'Bold')
        p.text(134, y, f"{TARGETS[t]['budget'][name]:,}", 8.7, right=True)
        for j, method in enumerate(METHODS):
            r = subset.loc[name, method]
            a, b, c = offsets[3*j:3*j+3]
            p.text(a, y, f'{r.paper_pct:.2f}', 8.6, color=GRAY, right=True)
            p.text(b, y, f'{r.measured_pct:.2f}', 8.6, 'Bold', BLUE if not j else TEAL, True)
            text = f'{r.gap_pp:+.3f}' if abs(r.gap_pp) >= .0005 else '0.000'
            p.text(c, y, text, 8.6, 'Bold' if r.abs_gap_pp > .1 else 'Reg',
                   ORANGE if r.abs_gap_pp > .1 else GRAY, True)
    p.rect(M, 424, RIGHT-M, .7, LIGHT)
    p.para(441, 'O = Oregon. G = Gnutella. Gaps use unrounded rerun values.', size=8.3)
    p.sub(470, 'Comparator results across 14 graphs')
    labels = list(TARGETS[t])[1:-2]
    for col in range(2):
        left = M + col * 276
        p.rect(left, 482, 260, 18, SOFT)
        p.label(left+5, 495, 'Method')
        for x, text in zip([140, 200, 254], ['Match', 'Mean', 'Max']):
            p.label(left+x, 495, text, True)
        for i, m in enumerate(labels[col::2]):
            y = 515 + i*15
            s = stats.loc[t, m]
            p.text(left+5, y, SHORT.get(m, m), 8.3)
            for x, v in zip([140, 200, 254], [f'{int(s.same_2dp)} / 14', f'{s.mae:.3f}', f'{s.worst:.3f}']):
                p.text(left+x, y, v, 8.3, right=True)
    y = 612 if t == 2 else 570
    p.para(y, 'Matches agree at two decimals. Mean and max refer to absolute gaps in percentage points.',
           size=8.1)
    notes = {
        2: ('The printed counts resolve a budget conflict',
            'Table 2 labels k as 25% of the edge count. Its rows instead use half of the undirected edges '
            'for Oregon and one quarter for Gnutella, rounded to integers. The archive example confirms 543 '
            'of 1,086 edges for Oregon-A. We used the printed counts. Betweenness and the three line graph '
            'rankings show substantial differences with the paper.'),
        3: ('Oregon-I remains unexplained',
            'A second sparse implementation with a different starting vector and search space returned '
            f"the same {pd.read_csv(out / 'oregon_i_check.csv').change_pct.iloc[0]:.2f}% drop on Oregon-I. "
            'The paper reports 92.08%. On Oregon-A, 18 eigenvalues share '
            'the magnitude at the cutoff and only 10 fit. Different sign choices can change the score. '
            'The Naive value in the paper is attainable with four positive and six negative terms among these ten.'),
        4: ('Compare like budgets',
            'The table uses distinct undirected additions. NetGel ranks all nonedges by the product of the '
            'two principal eigenvector entries. At the full budget it ties MIOBI-Naive to two decimals '
            'on all 14 graphs. The separate half-budget check reproduces all 14 printed NetGel values. '
            'RC@50 agrees with Naive below 50 additions, before its first refresh.'),
    }
    title, body = notes[t]
    p.sub(y+32, title)
    p.para(y+52, body, size=9.1)
    p.c.showPage()


def make_pdf(out, path, results, stats):
    p = Pages(path)
    overview(p, results, out)
    for t in NAMES:
        table_page(p, t, results, stats, out)
    p.head(5, 'Figure 1   /   Effectiveness', 'Robustness across budgets')
    p.para(99, 'Each line follows one method on the same graph. The vertical axis shows the change from '
           'the original score. Random is the mean of ten draws per graph and task.')
    p.c.drawImage(str(out / 'figure1.png'), M-7, H-126-573, width=546, height=573)
    p.para(707, 'The paper gives exact table budgets. Other points use fractions inferred from the axes. '
           'Some curves overlap, especially NetGel and Naive for edge addition. The CSV retains every point.',
           size=8.5)
    p.c.showPage()
    p.head(6, 'Figure 2   /   Local timing', 'Selection time on Oregon graphs')
    p.para(99, 'Wall time includes the initial eigensolve and selection through k edits. The horizontal axis '
           'counts undirected edges once. The original figure appears to count both adjacency entries.')
    p.c.drawImage(str(out / 'figure2.png'), M-7, H-134-464, width=546, height=464)
    p.sub(624, 'How to read these timings')
    workers = json.loads((out / 'timing.json').read_text())['workers']
    p.para(646, f'These are single local measurements in Python with {workers} concurrent workers and one BLAS thread '
           'per worker. They exclude graph loading and final scoring. They cannot be compared directly '
           'with the original MATLAB seconds on an Intel i5.')
    p.para(699, 'Deletion time generally rises with graph size. Addition peaks on Oregon-D. The port can skip '
           'candidate pairs using a score bound, so time depends on the spectrum as well as size. These runs '
           'do not establish near-linear scaling for all three tasks.')
    p.c.showPage()
    p.c.save()
