# Configuration file for the Sphinx documentation builder.
project = "MatRA"
author = "MatRA contributors"
release = "0.1.0"
copyright = "2026, MatRA contributors"

extensions = []

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": False,
}
