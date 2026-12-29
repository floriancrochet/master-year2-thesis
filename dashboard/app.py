"""
Dashboard — Forecasting U.S. Natural Gas Realized Volatility
=============================================================

Main entry point for the Plotly Dash application.
Built with Dash Mantine Components (DMC) and a Finance Quantitative dark theme.

Launch:
    $ cd Dissertation
    $ dashboard/.venv/bin/python dashboard/app.py
"""

import sys
import os
from typing import Callable

# Ensure the dashboard package is importable
sys.path.insert(0, os.path.dirname(__file__))

import dash
from dash import html, callback, clientside_callback, Input, Output, State, ALL, ctx
import dash_mantine_components as dmc

from components.theme import MANTINE_THEME
from components.sidebar import create_sidebar
from pages import eda, models, shap_tab, linear_tab, simulator


# ── App Initialization ─────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    suppress_callback_exceptions=True,
    title="NG Volatility Dashboard",
    update_title="Chargement...",
)

server = app.server


# ── Layout ─────────────────────────────────────────────────────────────────────

app.layout = dmc.MantineProvider(
    theme=MANTINE_THEME,  # type: ignore[arg-type]  # Theme TypedDict est total=True dans les stubs ; MANTINE_THEME est partial by design
    forceColorScheme="dark",
    children=html.Div([
        # Sidebar toggle button
        html.Button(
            "☰",
            id="sidebar-toggle",
            className="sidebar-toggle",
            n_clicks=0,
        ),

        # Sidebar
        html.Div(id="sidebar-container", children=create_sidebar("eda")),

        # Main content area
        html.Div(
            id="page-content",
            className="main-content",
            children=eda.layout(),
        ),
    ]),
)


# ── Sidebar Toggle (clientside) ───────────────────────────────────────────────

clientside_callback(
    """
    function(n_clicks) {
        if (!n_clicks) return [window.dash_clientside.no_update, window.dash_clientside.no_update, window.dash_clientside.no_update];

        const sidebar = document.querySelector('.sidebar');
        const mainContent = document.getElementById('page-content');
        const toggleBtn = document.getElementById('sidebar-toggle');

        if (sidebar) sidebar.classList.toggle('collapsed');
        if (mainContent) mainContent.classList.toggle('sidebar-collapsed');
        if (toggleBtn) toggleBtn.classList.toggle('collapsed');

        return [window.dash_clientside.no_update, window.dash_clientside.no_update, window.dash_clientside.no_update];
    }
    """,
    Output("sidebar-toggle", "className", allow_duplicate=True),
    Output("sidebar-container", "className", allow_duplicate=True),
    Output("page-content", "className", allow_duplicate=True),
    Input("sidebar-toggle", "n_clicks"),
    prevent_initial_call=True,
)


# ── Navigation Callback ───────────────────────────────────────────────────────

# Map tab IDs to page layout functions
_PAGES: dict[str, Callable[[], html.Div]] = {
    "eda": eda.layout,
    "models": models.layout,
    "shap": shap_tab.layout,
    "linear": linear_tab.layout,
    "simulator": simulator.layout,
}


@callback(
    Output("page-content", "children"),
    Output("sidebar-container", "children"),
    Input({"type": "nav-link", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def navigate(n_clicks_list):
    """Switch between pages when a sidebar nav-link is clicked."""
    if not ctx.triggered_id:
        return dash.no_update, dash.no_update

    # Narrowing pour Pyright : triggered_id peut être str ou dict selon le pattern d'Input
    triggered = ctx.triggered_id
    if not isinstance(triggered, dict):
        return dash.no_update, dash.no_update

    tab_id = triggered["index"]
    page_fn = _PAGES.get(tab_id, eda.layout)
    assert page_fn is not None  # .get() avec default non-None ne peut pas retourner None

    return page_fn(), create_sidebar(tab_id)


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)

