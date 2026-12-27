"""Sphinx configuration for the PyPhi documentation."""

import inspect
import os
import sys
from importlib import import_module
from importlib.metadata import metadata
from operator import attrgetter
from pathlib import Path

from sphinx.util import logging

# Keep the import-time welcome banner out of autodoc's import of pyphi.
os.environ["PYPHI_WELCOME_OFF"] = "1"

# The Selenized code-block styles live in _ext; register them under the names
# the theme options use.
sys.path.insert(0, str(Path(__file__).parent / "_ext"))
from pygments import styles as _pygments_styles

for _cls, _name in (
    ("SelenizedLightStyle", "selenized-light"),
    ("SelenizedDarkStyle", "selenized-dark"),
):
    # Both maps: get_style_by_name reads the first, get_all_styles the second.
    _pygments_styles._STYLE_NAME_TO_MODULE_MAP[_name] = ("selenized", _cls)
    _pygments_styles.STYLES[_cls] = ("selenized", _name, ())

project = "PyPhi"
author = "Will Mayner"
copyright = "2014–2026, Will Mayner and contributors"
release = metadata("pyphi")["Version"]
version = release

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_tippy",
    "sphinx_llms_txt",
    "sphinx_sitemap",
    "sphinxext.opengraph",
]

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "**/.ipynb_checkpoints",
    # Paired notebooks are download artifacts; the .md is the rendered source.
    # Exclude the .ipynb so Sphinx does not see two files per document.
    "getting-started/*.ipynb",
    "tutorials/*.ipynb",
]

# --- MyST / executable pages ------------------------------------------------

# Figures drawn while executing pages use the site's matplotlib settings; the
# kernel inherits this environment.
os.environ.setdefault("MATPLOTLIBRC", str(Path(__file__).parent / "matplotlib.rc"))

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "substitution",
]
nb_execution_mode = "cache"
# The demo notebook is committed with its outputs (refresh with
# ``just notebook-outputs``); the build renders them without executing.
nb_execution_excludepatterns = ["examples/IIT_4.0_demo.ipynb"]
nb_execution_timeout = 300
nb_execution_raise_on_error = True
# Drop stderr stream output (e.g. the tqdm/ipywidgets notice) from rendered
# pages; genuine cell errors still fail the build via raise_on_error above.
nb_output_stderr = "remove"

# --- Hover tooltips ----------------------------------------------------------

# Cross-references in the article body (glossary terms, API objects, other
# pages) show their target's first paragraph on hover.
tippy_anchor_parent_selector = "article.bd-article"
tippy_skip_anchor_classes = ("headerlink", "sd-stretched-link", "download")
# MathJax is not loaded on pages without math, and the tooltip code would
# call it there.
tippy_enable_mathjax = False
# No network fetches at build time: no Wikipedia or DOI tooltips.
tippy_enable_wikitips = False
tippy_enable_doitips = False
tippy_props = {
    "placement": "auto-start",
    "maxWidth": 480,
    "interactive": True,
    "delay": [200, 100],
}

# --- API reference ----------------------------------------------------------

autosummary_generate = True
# A module can be documented under both its public aliases and its defining
# name. Keep source links on the definitions so viewcode uses one namespace
# for the return links on each source page.
viewcode_follow_imported_members = False
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_use_rtype = False
napoleon_use_ivar = True
napoleon_google_docstring = False

# pyphi.relations defines both a function and a class whose names differ
# only in case (relation/Relation, relations/Relations), and the top-level
# class pyphi.Analysis differs only in case from the module pyphi.analysis.
# On case-insensitive filesystems the default per-object stub filenames
# collide, so remap one of each pair to a distinct filename.
autosummary_filename_map = {
    "pyphi.relations.relation": "pyphi.relations.relation-function",
    "pyphi.relations.relations": "pyphi.relations.relations-function",
    "pyphi.mcp.content.TOPICS": "pyphi.mcp.content.TOPICS-attribute",
    "pyphi.mcp.content.topics": "pyphi.mcp.content.topics-function",
    "pyphi.Analysis": "pyphi.Analysis-class",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
}

# --- HTML output ------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "PyPhi"
html_static_path = ["_static"]
# The first script is tiny and blocking so a remembered sidebar state applies
# before the first paint; the second is the site behaviour.
html_js_files = [("sidebar-early.js", {"priority": 100}), "site.js"]
html_css_files = [
    "plex.css",
    "custom.css",
]
html_favicon = "_static/phi-favicon.svg"
html_theme_options = {
    "github_url": "https://github.com/wmayner/pyphi",
    "navbar_align": "left",
    "header_links_before_dropdown": 6,
    "pygments_light_style": "selenized-light",
    "pygments_dark_style": "selenized-dark",
    "logo": {
        "image_light": "_static/pyphi-logo-text-noborder-776x196.png",
        "image_dark": "_static/pyphi-logo-text-white-noborder-776x196.png",
    },
    # The banner itself is rendered by _templates/sections/announcement.html
    # so its links resolve within the version being read; this value only
    # tells the theme that there is an announcement.
    "announcement": "Upgrading to PyPhi 2.0?",
    "switcher": {
        "json_url": "https://pyphi.readthedocs.io/en/latest/_static/switcher.json",
        "version_match": os.environ.get("READTHEDOCS_VERSION", "latest"),
    },
    "check_switcher": False,
    "navbar_end": ["version-switcher", "theme-switcher", "navbar-icon-links"],
    # An icon instead of the search field: the header has six sections and
    # three controls to fit on one row.
    "navbar_persistent": ["search-button"],
    "primary_sidebar_end": ["sidebar-cite"],
    # The sidebar shows the whole site: sections, their pages, and under the
    # API reference the curated modules (depth 3); module members stay behind
    # each module's page.
    "navigation_depth": 3,
    "show_nav_level": 1,
    "footer_start": ["copyright"],
    "footer_end": [],
}
html_show_sphinx = False
html_sidebars = {"**": ["sidebar-collapse", "search-field", "sidebar-nav-all"]}

# --- Machine-readable copies of the site --------------------------------------
# Hosted builds supply their canonical version. Local builds resolve the
# sitemap and llms.txt against the development documentation.
html_baseurl = os.environ.get(
    "READTHEDOCS_CANONICAL_URL", "https://pyphi.readthedocs.io/en/latest/"
)
sitemap_url_scheme = "{link}"
# Link previews (Open Graph) for pages shared in chat and social clients.
ogp_site_url = html_baseurl
ogp_site_name = "PyPhi"
# A 1200x630 card with an opaque background: the bare logo PNG has a
# transparent background, which renders as black-on-black in dark-mode
# chat clients.
ogp_image = html_baseurl + "_static/pyphi-social-card.png"
ogp_description_length = 200
llms_txt_title = "PyPhi"
llms_txt_summary = (
    "PyPhi computes the quantities of Integrated Information Theory (IIT): "
    "system integrated information, cause-effect structures, and related "
    "measures, for discrete dynamical systems given as transition probability "
    "matrices."
)
# The narrative pages only: the generated API stubs would triple the size of
# llms-full.txt (the intersphinx inventory, objects.inv, resolves API names),
# and the demo notebook's source is JSON with embedded outputs.
llms_txt_exclude = ["reference/_autosummary/*", "examples/IIT_4.0_demo"]

# --- Redirects for moved pages ------------------------------------------------
# Old page path -> new page path, both relative to the docs root and without a
# suffix. Each old path gets a stub HTML page that forwards to the new one, so
# published links keep working after a page moves.
redirects = {
    "theory/formalism-versions": "howto/earlier-versions",
    "theory/iit-3.0": "howto/earlier-versions",
}


def _write_redirects(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    for old, new in redirects.items():
        stub = Path(app.outdir, old + ".html")
        stub.parent.mkdir(parents=True, exist_ok=True)
        target = os.path.relpath(new + ".html", Path(old).parent)
        stub.write_text(
            f'<!DOCTYPE html><html><head><meta charset="utf-8">'
            f'<meta http-equiv="refresh" content="0; url={target}">'
            f'<link rel="canonical" href="{html_baseurl}{new}.html">'
            f'</head><body><a href="{target}">This page has moved.</a>'
            f"</body></html>\n"
        )


def _definition(obj):
    return f"{obj.__module__}.{obj.__qualname__}"


def _check_public_exports(_app, env):
    """Require API entries for public classes and functions in indexed modules."""
    entries = {
        name: kind
        for name, _, kind, *_ in env.get_domain("py").get_objects()
        if name == "pyphi" or name.startswith("pyphi.")
    }
    for name, kind in entries.items():
        if kind != "module":
            continue
        module = import_module(name)
        for alias in getattr(module, "__all__", ()):
            public = f"{name}.{alias}"
            if alias.startswith("_") or public in entries:
                continue
            obj = getattr(module, alias)
            if not (inspect.isfunction(obj) or inspect.isclass(obj)):
                continue
            if _definition(obj) not in entries:
                logging.getLogger(__name__).warning("Missing API entry for %s", public)


def _resolve_reexport(app, env, node, contnode):
    """Link a public Python alias to the documented definition, keeping its label."""
    if node.get("refdomain") != "py":
        return None
    target = node["reftarget"]
    if not target.startswith("pyphi."):
        return None
    try:
        obj = attrgetter(target.removeprefix("pyphi."))(sys.modules["pyphi"])
        definition = _definition(obj)
    except (AttributeError, KeyError):
        return None
    if definition == target or not definition.startswith("pyphi."):
        return None
    return env.get_domain("py").resolve_xref(
        env, node["refdoc"], app.builder, node["reftype"], definition, node, contnode
    )


def setup(app):
    app.connect("env-updated", _check_public_exports)
    app.connect("missing-reference", _resolve_reexport, priority=400)
    app.connect("build-finished", _write_redirects)
