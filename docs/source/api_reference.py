"""Render collapsible API entries from the package signatures and docstrings."""

import csv
from functools import cached_property
from html import escape
from importlib import import_module
import inspect
from pathlib import Path
import re
from textwrap import dedent

from docutils import nodes
from docutils.parsers.rst import Directive
from sphinx import addnodes

from graph_tiger.measures import measures


MEASURE_KEYS = {fn.__name__: key for key, fn in measures.items()}


# The same keyword has the same meaning across modules unless its docstring
# gives a more specific definition. Missing descriptions fail the build.
COMMON = {
    'direction': 'Degree and strength use total, in or out. PageRank and eigenvector rankings use in or out. Transfers follow the original arcs.',
    'connectivity_kind': 'Weak ignores arc direction for grouping. Strong requires mutual reachability on a directed graph.',
    'graph': 'NetworkX graph to analyze. See Graph support by operation for direction and connectivity.',
    'backend': 'Use cpu, gpu or auto for supported operations. Explicit GPU requests require a compatible device.',
    'min_gpu_nodes': 'Minimum graph order for automatic GPU selection. None uses the threshold for the operation.',
    'operation': 'Operation name used to look up the automatic GPU threshold.',
    'exact': 'Choose the threshold for a full calculation instead of a sampled or partial one.',
    'block_size': 'Number of source vertices per distance batch.',
    'distance_block_size': 'Number of sources per GPU distance batch.',
    'edge_fields': 'Map each role to the name of the edge attribute that stores its values.',
    'edge_attributes': 'Attributes for new links, or a function of two endpoints returning an attribute dictionary.',
    'excluded': 'Unavailable endpoint pairs to omit from candidate links.',
    'seed': 'Seed for local random draws. Reuse it with the same graph order to repeat a sample.',
    'rng': 'NumPy random stream for selection. None uses the global NumPy stream.',
    'approximation': 'Select spectral, hutchinson, deflation or hutch++. Omit to infer the method from k and probes.',
    'probes': 'Positive CPU probe budget. Hutch++ needs at least three and includes its sketch in this budget.',
    'rtol': 'Target relative error in the positive sum before any logarithm. Choose a value between zero and one.',
    'confidence': 'Probability between zero and one for a sampling bound under exact matrix actions.',
    'diagnostics': 'Return a dictionary with value, work counts and uncertainty. Direct measure calls only.',
    'lanczos_steps': 'Maximum Krylov dimension per probe. Increase it to check numerical accuracy.',
    'source': 'Starting vertex of the route.',
    'target': 'Destination vertex of the route.',
    'step': 'Zero-based index of a stored observation.',
    'raw': 'Keep full precision instead of rounding to two decimal places.',
    'kwargs': 'Additional keyword arguments accepted by this calculation are listed below.',
    'use_gpu': 'Legacy Boolean alias for backend.',
    'n_jobs': 'CPU workers for independent runs. Use 1 for serial, −1 for all CPUs or auto for a size-based choice.',
    'plot_transition': 'Save selected snapshots of the first realization.',
    'gif_animation': 'Write an MP4 using FFmpeg.',
    'gif_snaps': 'Save PDF frames when animation is enabled.',
    'fa_iter': 'Iteration count for the ForceAtlas2 layout.',
    'node_style': 'Use supplied positions or the default layout. Choose force_atlas for ForceAtlas2.',
    'edge_style': 'Draw straight edges or use bundled for edge bundling.',
    'max_val': 'Upper reference value for scaling vertex colors and sizes.',
    'robust_measure': 'Measure name or a single name mapped to its options. Records one score per step.',
    'recalculate': 'Recompute a degree or betweenness ranking after each selection.',
    'normalized': 'Use the selected score reference or the initial population for process counts.',
    'measure_options': 'A dictionary of options keyed by the selected robust_measure.',
    'weight_bound': 'Fixed upper bound for the mapped edge role used by a normalized score.',
    'ideal_efficiency': 'Positive reference for normalized mean inverse distance or Crucitti efficiency.',
    'attack': 'Attack policy key for the initial disruption.',
    'attack_approx': 'Number of betweenness source vertices for attack selection. None uses all sources.',
    'defense': 'Defense policy key. In cascades a node defense doubles selected capacities.',
    'k_a': 'Nonnegative initial attack budget.',
    'k_d': 'Nonnegative defense budget.',
    'c': 'Number of sources for estimating load. The default n uses every node for exact load.',
    'diffusion': 'Choose min for vaccination or link removal, max for adding or rewiring links.',
    'method': 'Use an attack key for min or an edge defense key for max when k is positive.',
    'k': 'Nonnegative intervention budget when diffusion is set.'
}

# The package supports Python versions without type hints on these functions.
TYPES = {
    'NetworkX graph': 'graph reference',
    'int': ('n m k q dim size count runs steps step seed trial_seed load_seed i block_size distance_block_size '
            'min_gpu_nodes max_tries swaps limit k_a k_d attack_approx hops failures budget '
            'hubs peers beam_width trials trial max_evaluations probes modes minimum_degree per_end '
            'retirement_cap case offset fa_iter lanczos_steps'),
    'number': ('radius p b c d beta r l tol rtol confidence timeout intensity stretch overload_tolerance max_val '
               'weight_bound weight_unit ideal_efficiency deadline servers steal detection'),
    'bool': ('raw diagnostics normalized relative log include_options directed use_gpu exact eigvals_only simple largest_component remove_self_loops shared_capacity '
             'gif_snaps gif_animation plot_transition recalculate'),
    'str': ('approximation laplacian errors action aggregate allocation asset at attack backend budget_unit dataset defense direction disconnected '
            'edge_location graph_type kind measure method mode model node_capacity operation solver spend tie_break '
            'which connectivity connectivity_kind edge_style node_style diffusion'),
    'mapping': ('capacities credentials edge_fields floors initial_load initial_state measure_options message_seeds numerics '
                'positions reducers report sim_info plan kwargs options'),
    'iterable': ('args blocked_edges blocked_nodes candidates centers communities edges excluded group groups protected '
                 'initial_failures order pairs polygon priority regimes results seeds sizes theta trips weights '
                 'demand served durations targets timeline infected'),
    'node label': 'source target node root',
    'array': 'lam u',
    'callable': 'fragility hazard',
    'str or mapping': 'hygiene robust_measure',
    'str, mapping or callable': 'objective maximize minimize',
    'str, mapping, callable or iterable': 'metrics',
    'int or str': 'n_jobs',
    'int or ∞': 'approx',
    'endpoint pair': 'edge',
    'bool or str': 'trace',
    'mapping or callable': 'edge_attributes',
    'NumPy stream': 'rng',
    'number, str or mapping': 'threshold',
    'number or mapping': 'probability',
    'mapping or iterable of cases': 'scenarios',
    'path or str': 'path',
    'hashable label': 'tracked_state',
    'module': 'xp',
    'sequence or mapping': 'routes',
}
TYPE = {name: kind for kind, names in TYPES.items() for name in names.split()}


def parameter_type(module, name, key):
    if key == 'target' and name in ('get_measures', 'get_attack_methods', 'get_defense_methods'):
        return 'str'
    if key == 'n_jobs' and name not in SIMULATIONS and name != 'Simulation.run_simulation':
        return 'int'
    if key == 'routes' and module == 'failures':
        return 'mapping'
    if name == 'service_over_time' and key == 'target':
        return 'number'
    if module == 'graphs' and key == 'p' and 'block' in name:
        return 'matrix'
    if (module, key) in (('graphs', 'd'), ('cascading', 'c')):
        return 'int'
    if key == 'k' and module in ('measures', 'utils'):
        return 'int or ∞'
    if key == 'probability' and module == 'failures':
        return 'number or sequence'
    if key == 'steps' and name == 'plot_timeline':
        return 'sequence of indices'
    if key == 'graph' and name in SIMULATIONS:
        return 'graph or prepared graph'
    return TYPE[key]


SIMULATIONS = ('Simulation', 'Attack', 'Defense', 'Cascading', 'Diffusion', 'Influence', 'LateralMovement')


def keyword_defaults(module, name):
    """Expose keyword options consumed through **kwargs, including inherited options."""

    if name in SIMULATIONS:
        options = dict(seed=1, n_jobs=1, edge_fields=None, backend='cpu', min_gpu_nodes=None,
                       plot_transition=False, gif_animation=False, gif_snaps=False,
                       node_style=None, edge_style=None, fa_iter=200, max_val=1)
        if name == 'LateralMovement':
            for key in ('edge_fields', 'backend', 'min_gpu_nodes'):
                del options[key]
        elif name != 'Simulation':
            options.update(normalized=False)
        if name in ('Attack', 'Defense', 'Cascading', 'Diffusion'):
            options.update(recalculate=False)
        if name in ('Attack', 'Defense', 'Cascading'):
            options.update(robust_measure='largest_connected_component', attack_approx=None, connectivity_kind='weak',
                           measure_options=None, weight_bound=None, ideal_efficiency=None, raw=False)
        if name in ('Attack', 'Defense', 'Cascading', 'Diffusion'):
            options.update(edge_attributes=None, direction=None)
        if name == 'Defense':
            options.update(k_a=0)
        if name == 'Cascading':
            options.update(attack='id_node', k_a=10, defense=None, k_d=0, c='n', min_gpu_nodes=1000)
        if name == 'Diffusion':
            options.update(diffusion=None, method=None, k=None)
        return options
    if module != 'measures' or name not in SCALES or name == 'odd_subgraph_centrality':
        return {}
    if name in ('node_connectivity', 'edge_connectivity'):
        return dict(raw=False)
    options = dict(backend='cpu', min_gpu_nodes=None)
    if name == 'largest_connected_component':
        return dict(backend='cpu', min_gpu_nodes=1000, raw=False, connectivity_kind='weak')
    options.update(edge_fields=None)
    if name in ('avg_distance', 'avg_inverse_distance', 'diameter'):
        options.update(distance_block_size=1024)
    if name in ('avg_vertex_betweenness', 'avg_edge_betweenness'):
        options.update(seed=None)
    if name in ('algebraic_connectivity', 'effective_resistance', 'num_spanning_trees'):
        options.update(use_gpu=None)
    if name in ('spectral_scaling', 'generalized_robustness_index'):
        options.update(approximation='spectral')
    if name in ('natural_connectivity', 'effective_resistance', 'num_spanning_trees'):
        options.update(approximation=None, probes=None, seed=None, diagnostics=False)
        if name != 'num_spanning_trees':
            options.update(rtol=None, confidence=.95)
        if name != 'effective_resistance':
            options.update(lanczos_steps=30)
    if name == 'num_spanning_trees':
        options.update(root=None, direction=None)
    if name not in ('spectral_scaling', 'generalized_robustness_index'):
        options.update(raw=False)
    return options


# Bounds apply to the exact value on a simple, unweighted, undirected graph.
# Keep the scale of the returned value separate from optional rescaling by hand.
CUT = ('[0, n − 1]. Disconnected graphs and singletons give 0. Empty graphs give None.',
       'Divide by n − 1 for [0, 1]. Returns zero for fewer than two vertices. Weights do not affect cuts.')
DISTANCE = ('A singleton gives 0. Empty gives None. Disconnected inputs raise NetworkXError on direct calls. '
            'Mapped distances have no fixed upper bound. For normalization, supply a common weight_bound b. '
            'For hop counts b = 1.')
SCALING = ('Nonnegative with no fixed upper bound. Empty, disconnected or bipartite positive-strength graphs '
           'give None. Truncation can also make a logarithm undefined.',
           'Already a root-mean-square log residual. No unit-interval normalization.')
SCALES = {
    'node_connectivity': CUT,
    'edge_connectivity': CUT,
    'avg_distance': (
        'For n ≥ 2, [1, (n + 1)/3] on connected undirected graphs and [1, n/2] on strongly connected digraphs. '
        + DISTANCE,
        'divide by b(n + 1)/3 for undirected graphs and bn/2 for digraphs. For n ≥ 2 the hop ranges are '
        '[3/(n + 1), 1] and [2/n, 1] respectively. Bounded lengths give (0, 1] in both cases.'),
    'diameter': (
        '[1, n − 1] for connected graphs with n ≥ 2. ' + DISTANCE,
        'Divide by b(n − 1). For n ≥ 2 the range is [1/(n − 1), 1] for hops and (0, 1] for bounded lengths.'),
    'avg_inverse_distance': (
        '[0, 1]. Returns 0 for fewer than two vertices. Distances below one can produce values above one.',
        'Divide by ideal_efficiency. The ratio is nonnegative and can exceed one if the supplied ideal '
        'underestimates achievable efficiency. Unreachable pairs contribute zero.'),
    'avg_vertex_betweenness': (
        '[0, (n − 1)(n − 2)/2] for n ≥ 3. Zero otherwise. Shortest paths may use distance weights.',
        'divide the mean by (n − 1)(n − 2)/2 for n ≥ 3. On digraphs the upper bound and divisor double. The range is [0, 1]. Sampling estimates the mean.'),
    'avg_edge_betweenness': (
        '[0, n(n − 1)/2]. Zero with no edges. Shortest paths may use distance weights.',
        'divide the mean by n(n − 1)/2 for n ≥ 2. On digraphs the upper bound and divisor double. The range is [0, 1]. Sampling estimates the mean.'),
    'average_clustering_coefficient': (
        '[0, 1]. Empty graphs and graphs with no positive strength give 0.',
        'Scale weighted triangles by weight_bound instead of the largest observed strength. '
        'Requires a strength mapping and a positive ceiling. The range remains [0, 1].'),
    'largest_connected_component': (
        '[1, n] for a nonempty graph, otherwise 0. Counts vertices in the largest component, weak by default on digraphs.',
        'Divide by the observed order n for [1/n, 1] when n > 0. Empty graphs give 0.'),
    'spectral_radius': (
        '[0, n − 1] for n ≥ 1. Empty gives 0. Strength weights remove the fixed upper bound.',
        'Divide by b(n − 1) for [0, 1] when n ≥ 2. Smaller graphs give zero. '
        'Use weight_bound b for mapped strengths, '
        'with b = 1 for unit strengths.'),
    'spectral_gap': (
        '[0, n] for n ≥ 2 with unit strengths or [0, nb] for strengths bounded by b. Zero for fewer than two nodes.',
        'Divide the gap by the spectral radius and multiply by (n − 1)/n for [0, 1]. '
        'Returns None for fewer than two nodes or zero radius. No strength bound is needed.'),
    'natural_connectivity': (
        '[0, n − 1] for the full spectrum and n ≥ 1. Empty gives 0. A partial sum can be negative after taking '
        'the logarithm. Strength weights remove the fixed upper bound.',
        'Divide by the complete graph score log((exp((n − 1)b) + (n − 1)exp(−b))/n). '
        'Use weight_bound b for mapped strengths and b = 1 for unit strengths. The full spectrum gives '
        '[0, 1] for n ≥ 2. Smaller graphs give zero.'),
    'odd_subgraph_centrality': (
        'Nonnegative for the full spectrum with nonnegative strength. A partial sum may be negative.',
        'No unit-interval scale. Eigenvectors must be orthonormal.'),
    'spectral_scaling': SCALING,
    'generalized_robustness_index': SCALING,
    'algebraic_connectivity': (
        '[0, n]. Zero for disconnected graphs and n < 2. Multiplying all conductances by a factor multiplies the score by it.',
        'Divide by nb for [0, 1], with b = 1 for unit conductances. Mapped conductances require '
        'weight_bound b. This still uses the combinatorial Laplacian.'),
    'num_spanning_trees': (
        '[0, n^(n − 2)] for n ≥ 2. Zero for empty or disconnected graphs and one for a singleton. '
        'On a digraph, count trees growing out of the root by default. A partial product has no such guarantee. Conductance weights can exceed the unweighted bound.',
        'divide the natural logarithm by n. This requires <code>log=True</code>. The count itself has no normalized scale.'),
    'effective_resistance': (
        '[n − 1, (n³ − n)/6] when connected with n ≥ 2. Zero for n < 2 and infinity when disconnected. '
        'A partial sum omits positive terms. Scaling all conductances by a factor divides resistance by it.',
        'Divide by n(n − 1)/2 for the mean resistance per pair. Exact range [2/n, (n + 1)/3] for connected '
        'unit-conductance graphs with n ≥ 2. Returns None without pairs and infinity when disconnected.'),
    'alternative_betweenness': (
        'Exact unnormalized credit is in [0, (n − 1)(n − 2)/2] per vertex and [0, n(n − 1)/2] per edge. '
        'Missing targets give None. With no eligible pairs the score is zero.',
        'normalized=True divides by the corresponding pair count for [0, 1]. A sampled vertex estimate can '
        'exceed one because q draws from all pairs, including endpoints.'),
}


def inline(text):
    """Support literal names, paper citations and dataset sources in docstrings."""

    def citation(match):
        papers = []
        for key in match[1].split(','):
            key = key.strip()
            label = re.sub(r'([a-z]+)(\d{4}).*', r'\1 \2', key).capitalize()
            papers.append(f'<a href="references.html#ref-{key}">{label}</a>')
        return '(' + ', '.join(papers) + ')'

    text = re.sub(r'``(.+?)``', r'<code>\1</code>', escape(text, quote=False))
    text = re.sub(r':cite:`([\w, ]+)`', citation, text)
    return re.sub(r'(?:Source: )?(https?://[^\s,]+)', r'<a href="\1">Dataset source</a>', text)


def parameters(module, name, signature, fields):
    rows = []
    defaults = {}
    for key, param in signature.parameters.items():
        if param.kind == param.VAR_KEYWORD:
            defaults[key] = '—'
        elif param.default is param.empty:
            defaults[key] = 'required'
        elif param.default is Ellipsis:
            defaults[key] = {'probability': '0.1', 'b': '0.00208', 'c': '1', 'steps': 'up to 50',
                             'scenarios': 'saved scenarios', 'beam_width': '10'}[key]
        else:
            defaults[key] = repr(param.default)
    if 'kwargs' in defaults:
        for key, default in [('normalized', 'False'), ('weight_bound', 'None'), ('ideal_efficiency', 'None')]:
            if 'param ' + key in fields:
                defaults[key] = default
        for key, value in keyword_defaults(module, name).items():
            defaults.setdefault(key, 'n' if value == 'n' else repr(value))
    for key, default in defaults.items():
        if name == 'Cascading' and key == 'k_a':
            default = 'up to 10'
        text = fields.get('param ' + key) or COMMON[key]
        if key == 'kwargs' and name in SIMULATIONS:
            text = 'Optional simulation settings listed below. Pass each by name.'
        if key == 'approximation' and name in ('spectral_scaling', 'generalized_robustness_index'):
            text = 'Only spectral truncation with a finite k is supported when selecting a method explicitly.'
        if key == 'seed' and name in SIMULATIONS:
            text = 'Initial seed for independent, repeatable runs. Each reset advances the stream.'
        row = '<tr>' if default in ('required', '—') else '<tr class="has-default">'
        rows.append(f'{row}<td><code>{key}</code></td><td>{parameter_type(module, name, key)}</td>'
                    f'<td><code>{escape(default, quote=False)}</code></td><td>{inline(text)}</td></tr>')
    if not rows:
        return '<p class="no-parameters">Takes no arguments.</p>'
    return (f'<div class="table-scroll"><table class="api-parameters" aria-label="{name} parameters"><thead><tr>'
            '<th>Parameter</th><th>Type</th><th>Default</th><th>Meaning</th></tr></thead>'
            '<tbody>' + ''.join(rows) + '</tbody></table></div>')


def measure_options(rows):
    """Distinguish selector values, return fields and related scores in the API."""

    if not rows:
        return ''
    heading = {
        'kind': 'Choices for <code>kind</code>',
        'field': 'Returned fields',
        'metric': 'Related scores and options'
    }[rows[0]['group']]
    items = ''.join(f'<li data-name="{escape(row["name"])}"><code>{escape(row["key"])}</code> '
                    f'{inline(row["description"])}</li>' for row in rows)
    return f'<p><strong>{heading}</strong></p><ul class="measure-options">{items}</ul>'


def render_entry(key, env, index, options):
    # Retain both original anchor styles so existing deep links keep working.
    if key.startswith('graph_tiger.'):
        anchor = key
        key = key[len('graph_tiger.'):]
    else:
        anchor = 'api-' + key.replace('.', '-')
    module, name = key.split('.', 1)
    obj = import_module('graph_tiger.' + module)
    for attr in name.split('.'):
        obj = getattr(obj, attr)
    attribute = isinstance(obj, (property, cached_property))
    if attribute:
        obj = obj.fget if isinstance(obj, property) else obj.func
    obj = inspect.unwrap(obj)
    env.note_dependency(inspect.getsourcefile(obj))
    # Preserve Sphinx's Python inventory and alphabetical index for deep links.
    kind = 'class' if inspect.isclass(obj) else 'function'
    if '.' in name:
        kind = 'attribute' if attribute else 'method'
    env.get_domain('py').note_object('graph_tiger.' + key, kind, anchor)
    index.append(('single', f'{name} (graph_tiger.{module})', anchor, '', None))
    signature = inspect.signature(obj)
    signature = signature.replace(parameters=[p for p in signature.parameters.values() if p.name != 'self'])
    label = name if attribute else name + str(signature)
    doc = inspect.getdoc(obj)
    fields = dict(re.findall(r'^:(param \w+|return):[ \t]*(.*(?:\n[ \t]+.*)*)', doc, re.M))
    intro = re.split(r'^:(?:param |return:)', doc, maxsplit=1, flags=re.M)[0].strip()
    description = ''.join('<p>' + inline(p) + '</p>' for p in intro.split('\n\n'))
    path = f'<p class="api-path"><code>graph_tiger.{module}.<wbr>{name}</code></p>'
    if module == 'measures' and name in MEASURE_KEYS:
        path += f'<p>Use <code>run_measure(graph, "{MEASURE_KEYS[name]}")</code> for this score.</p>'
    if inspect.isclass(obj):
        result = 'Configured ' + name + ' instance. Call run_simulation() to average trajectories.'
        if name == 'Simulation':
            result = 'Base simulation instance. Use a subclass to run a specific process.'
        obj = obj.__init__
    else:
        result = inline(fields['return'])
    table = '<p class="no-parameters">Read this attribute without parentheses.</p>' if attribute else parameters(
        module, name, signature, fields)
    body = f'{description}{path}{table}<p class="api-return"><strong>Returns</strong> {result.rstrip(".")}.</p>'
    if name in SCALES:
        bounds, scale = SCALES[name]
        if module == 'measures' and name != 'odd_subgraph_centrality':
            if 'param normalized' in fields:
                scale = 'With <code>normalized=True</code>, ' + scale[0].lower() + scale[1:]
            else:
                scale += ' Passing <code>normalized=True</code> raises ValueError.'
        body += (f'<p class="api-range"><strong>Bounds</strong> {escape(bounds)}</p>'
                 f'<p class="api-scale"><strong>Normalization</strong> {scale}</p>')
    body += measure_options(options.get(key))
    if 'edge_fields' in signature.parameters or 'edge_fields' in keyword_defaults(module, name):
        body += '<a href="network-inputs.html#edge-weight-roles">Edge weight options</a> · '
    if name in SIMULATIONS:
        body += '<a href="simulations.html#outputs-and-history">Trajectories and run history</a> · '
    body += f'<a href="#{anchor}">Link to this entry</a>'
    source = escape(dedent(inspect.getsource(obj)), quote=False)
    return (f'<details class="api-entry" id="{anchor}" data-name="graph_tiger.{key}">'
            f'<summary><code>{escape(label, quote=False)}</code></summary>'
            f'<div class="api-body">{body}<details class="source-code"><summary>Source code</summary>'
            f'<pre><code>{source}</code></pre></details></div></details>')


def method_table(module):
    """Show the accepted dispatcher keys next to their Python function names."""

    obj = import_module('graph_tiger.' + module)
    methods = obj.measures if module == 'measures' else obj.methods
    rows = []
    for key, function in methods.items():
        name = function.__name__
        anchor = f'api-{module}-{name}'
        if name in ('add_edge_netgel', 'get_edge_netmelt'):
            anchor = f'graph_tiger.{module}.{name}'
        rows.append(f'<tr><td><code>{key}</code></td><td><a href="#{anchor}">{name}</a></td></tr>')
    return (f'<details class="method-keys"><summary>Accepted method names ({len(rows)})</summary>'
            '<div class="table-scroll"><table><thead><tr><th>Method key</th><th>Function</th></tr></thead>'
            '<tbody>' + ''.join(rows) + '</tbody></table></div></details>')


class ApiEntries(Directive):
    """Insert a group of public functions in reading order, with one filter per page."""

    has_content = True

    def run(self):
        document = self.state.document
        index = []
        html = ''
        if 'api-filter' not in document:
            document['api-filter'] = True
            module = self.content[0].split('.')[0]
            if module in ('attacks', 'defenses', 'measures'):
                html = method_table(module)
            html += ('<div class="api-tools"><label for="api-filter">Filter entries</label>'
                     '<input id="api-filter" type="search" placeholder="Name or parameter">'
                     '<span id="api-count" role="status"></span></div>')
        path = Path(document.settings.env.srcdir) / 'measure_options.csv'
        document.settings.env.note_dependency(str(path))
        options = {}
        with path.open(encoding='utf8', newline='') as source:
            for row in csv.DictReader(source):
                options.setdefault(row['function'], []).append(row)
        for key in self.content:
            if key.strip():
                html += render_entry(key.strip(), document.settings.env, index, options)
        # A pending py:module target needs an HTML element for its anchor.
        group = nodes.container('', nodes.raw('', html, format='html'))
        return [addnodes.index(entries=index), group]
