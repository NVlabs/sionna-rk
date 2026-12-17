#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath('../..'))

import sphinx_rtd_theme

# -- Project information -----------------------------------------------------

project = "NVIDIA Sionna Research Kit"
copyright = "2025-2026 NVIDIA CORPORATION"

release = (Path(__file__).resolve().parents[2] / "VERSION").read_text().strip()

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "nbsphinx",
    "sphinx.ext.mathjax",
    "sphinx_rtd_theme",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

# nbsphinx configuration - map ipython3 to python for syntax highlighting
nbsphinx_codecell_lexer = 'python3'

# Suppress specific warnings that are harmless
suppress_warnings = [
    'misc.highlighting_failure',  # Suppress Pygments lexer warnings for ipython3
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"

html_theme_options = {
    'collapse_navigation': False,
    'sticky_navigation': False,
    'display_version': True,
     'navigation_depth': 4,
    }
html_show_sourcelink = False
pygments_style = "default"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]
html_css_files = ['css/wltk.css']

autodoc_default_options = {
    "exclude-members": "build"
    }

autodoc_docstring_signature = True

napoleon_custom_sections = [("Input shape", "params_style"),
                            ("Output shape", "params_style"),
                            ("Attributes", "params_style"),
                            ("Input", "params_style"),
                            ("Output", "params_style")
                            ]
napoleon_google_docstring = True
napoleon_numpy_docstring = True

numfig = True

# do not re-execute jupyter notebooks when building the docs
nbsphinx_execute = 'never'
exclude_patterns = ['_build', '**.ipynb_checkpoints']

# Add a custom prolog to each notebook to automatically add github/colab/download links
nbsphinx_prolog = ''

# Make sure that nbsphinx picks the HTML output rather
# than trying to auto-expose the widgets (too complicated).
import nbsphinx
nbsphinx.DISPLAY_DATA_PRIORITY_HTML = tuple(
    m for m in nbsphinx.DISPLAY_DATA_PRIORITY_HTML
    if not m.startswith('application/')
)
# Avoid duplicate display of widgets, see: https://github.com/spatialaudio/nbsphinx/issues/378#issuecomment-573599835
nbsphinx_widgets_path = ''

from docutils import nodes
from sphinx.transforms.post_transforms import SphinxPostTransform


class NotebookAdmonitions(SphinxPostTransform):
    """Render <div class="alert alert-info|warning"> boxes of notebooks like the
    note and warning directives of the rst pages.

    In the notebook, the box starts with "**Note:**" or "**Warning:**" as it has
    no title there; here, the title comes from Sphinx and the lead-in is dropped.
    """
    default_priority = 5

    def run(self):
        for box in list(self.document.findall(nbsphinx.AdmonitionNode)):
            kind = nodes.warning if "warning" in box["classes"] else nodes.note
            first = box.children[0] if box.children else None
            if isinstance(first, nodes.paragraph) and first.children and isinstance(first[0], nodes.strong) \
                    and first[0].astext().rstrip(":").lower() == kind.__name__:
                first.remove(first[0])
                if first.children and isinstance(first[0], nodes.Text):
                    first.replace(first[0], nodes.Text(first[0].astext().lstrip()))
                if not first.astext().strip():
                    box.remove(first)
            box.replace_self(kind("", *box.children))


def setup(app):
    app.add_post_transform(NotebookAdmonitions)
