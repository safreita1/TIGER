"""Sphinx configuration for the TIGER documentation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
project = 'TIGER'
author = 'Scott Freitas'
copyright = '2020 Scott Freitas'
release = '0.9.0'
version = release
extensions = ['tiger_docs']
root_doc = 'index'
html_theme = 'sphinx_rtd_theme'
html_math_renderer = 'mathml'
html_theme_options = {'collapse_navigation': False, 'navigation_depth': 4, 'includehidden': True}
templates_path = ['_templates']
html_static_path = ['_static']
html_extra_path = ['_extra']
html_css_files = ['content.css', 'guide.css']
html_js_files = ['search-index.js', 'site-controls.js']
exclude_patterns = ['_extra', '_static', '_templates', '**/__pycache__', '**/*.pyc']
nitpicky = True
html_show_sourcelink = False
