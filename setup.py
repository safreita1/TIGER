import os
import re
from setuptools import find_packages, setup
from setuptools.command.build_py import build_py


class BuildExperiments(build_py):
    """Keep colocated scientific tests out of installed experiment packages."""

    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        if package not in experiments:
            return modules
        return [entry for entry in modules if not entry[1].startswith('test_')]


version = "0.9.0"

keywords = ["data-science",
            "machine-learning",
            "networkx",
            "graph",
            "data-mining",
            "attack",
            "simulation",
            "vulnerability",
            "networks",
            "epidemics",
            "defense",
            "graph-mining",
            "diffusion",
            "influence",
            "voter-model",
            "independent-cascade",
            "robustness",
            "graph-attack",
            "adversarial-attacks",
            "network-attack",
            "cascading-failures",
            "lateral-movement",
            "netshield"]

cwd = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(cwd, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()


def project_link(match):
    """Resolve local README links against the release tag for PyPI."""
    label, path = match.groups()
    if '://' in path or path.startswith('#'):
        return match.group(0)
    if label.startswith('!'):
        base = 'https://raw.githubusercontent.com/safreita1/TIGER/' + version
    else:
        kind = 'tree' if path.endswith('/') else 'blob'
        base = 'https://github.com/safreita1/TIGER/{}/{}'.format(kind, version)
    return '{}{}/{})'.format(label, base, path)


long_description = re.sub(r'(!?\[[^\]\n]*\]\()([^)\n]+)\)', project_link, long_description)

experiments = {
    'experiments': 'tests/experiments',
    'experiments.attack': 'tests/experiments/attacks',
    'experiments.defense': 'tests/experiments/defenses',
    'experiments.cascading': 'tests/experiments/simulations/cascading',
    'experiments.diffusion': 'tests/experiments/simulations/diffusion',
    'experiments.robustness': 'tests/experiments/robustness',
    'experiments.robustness.miobi': 'tests/reproduction/miobi',
}

# Keep the repository suite private to TIGER so it cannot shadow another project's tests.
tests = ['graph_tiger._' + name for name in find_packages(
    include=['tests', 'tests.*'], exclude=['tests.documentation*'])]

setup(
    name="graph-tiger",
    packages=find_packages(include=['graph_tiger', 'graph_tiger.*']) + list(experiments)
             + tests + ['graph_tiger.datasets'],
    package_dir={**experiments, 'graph_tiger._tests': 'tests', 'graph_tiger.datasets': 'datasets'},
    cmdclass={'build_py': BuildExperiments},
    package_data={
        'experiments.robustness.miobi': ['published.csv'],
        'graph_tiger._tests.reproduction.miobi': ['published.csv'],
        'graph_tiger._tests.fixtures': ['dataset-baselines.csv', 'counterexamples/*.json'],
        'graph_tiger.datasets': ['as-oregon1.txt', 'p2p-Gnutella08.txt', 'ky2.txt', 'as19971108.txt', 'power.gml'],
    },
    version=version,
    license="MIT",
    description="A general purpose library for graph vulnerability and robustness analysis.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Scott Freitas",
    author_email="safreita1@gmail.com",
    url="https://github.com/safreita1/TIGER",
    download_url="https://github.com/safreita1/TIGER/archive/{}.tar.gz".format(version),
    keywords=keywords,
    python_requires=">=3.8",
    install_requires=[
        "joblib>=1.3",
        "matplotlib>=3.4",
        "networkx>=2.6",
        "numpy>=1.20",
        "pandas>=1.3",
        "pytest>=7",
        "scipy>=1.7",
        "threadpoolctl>=3.5"
    ],
    extras_require={
        "test": ["pytest-cov>=4"],
        "visualization": ["dask>=2022", "datashader>=0.13", "fa2", "pillow>=8", "scikit-image>=0.19",
                          "imageio-ffmpeg>=0.4; platform_system == 'Windows'"],
        "gpu-cu12": [
            "cupy-cuda12x[ctk]>=14; python_version >= '3.10' and (platform_system == 'Linux' or platform_system == 'Windows')",
            "networkx>=3.4; python_version >= '3.11' and platform_system == 'Linux'",
            "nx-cugraph-cu12>=26.8; python_version >= '3.11' and platform_system == 'Linux'"
        ],
        "gpu-cu13": [
            "cupy-cuda13x[ctk]>=14; python_version >= '3.10' and (platform_system == 'Linux' or platform_system == 'Windows')",
            "networkx>=3.4; python_version >= '3.11' and platform_system == 'Linux'",
            "nx-cugraph-cu13>=26.8; python_version >= '3.11' and platform_system == 'Linux'"
        ]
    },
    entry_points={
        "console_scripts": ["tiger-gpu-status=graph_tiger.gpu:main"]
    },
    classifiers=["Development Status :: 3 - Alpha",
                 "Intended Audience :: Developers",
                 "Programming Language :: Python :: 3",
                 "Programming Language :: Python :: 3.8",
                 "Programming Language :: Python :: 3.9",
                 "Programming Language :: Python :: 3.10",
                 "Programming Language :: Python :: 3.11",
                 "Programming Language :: Python :: 3.12",
                 "Programming Language :: Python :: 3.13",
                 "Programming Language :: Python :: 3.14"]
)
