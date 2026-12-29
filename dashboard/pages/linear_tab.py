"""
Onglet 5 — Coefficients Linéaires

Visualisation interactive des coefficients estimés pour les 10 modèles linéaires
(AR, HAR, LASSO, Elastic Net, MIDAS) via un graphique Plotly horizontal.
"""

import pandas as pd
from dash import html, dcc, callback, Input, Output
import dash_mantine_components as dmc
import plotly.graph_objects as go

from utils.data_loader import load_all_linear_fits, format_model_display_name
from components.theme import (
    FIN_TEXT_DIM, FIN_CARD_BG, FIN_TEXT, FIN_BORDER, FIN_GOLD,
)


# ── Plotly chart builder ───────────────────────────────────────────────────────

def _build_coefficient_chart(df: pd.DataFrame, display_name: str) -> go.Figure:
    """Build a horizontal bar chart of linear model coefficients.

    Positive coefficients are shown in blue, negative in red.
    The intercept is excluded for readability.
    """
    df = df[df["Feature"] != "(Intercept)"].copy()
    df = df.sort_values(by="Coefficient", key=abs, ascending=True)

    colors = ["#5B9BD5" if c > 0 else "#E74C3C" for c in df["Coefficient"]]

    fig = go.Figure(
        go.Bar(
            x=df["Coefficient"],
            y=df["Feature"],
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>Coefficient: %{x:.6f}<extra></extra>",
        )
    )

    fig.add_vline(x=0, line_width=1, line_color=FIN_TEXT_DIM)

    fig.update_layout(
        title=dict(text=f"Coefficients — {display_name}", font=dict(size=16)),
        xaxis_title="Valeur du coefficient",
        yaxis_title="",
        height=max(420, len(df) * 32),
        margin=dict(l=180, r=30, t=60, b=50),
    )

    return fig


# ── Layout ─────────────────────────────────────────────────────────────────────

def layout() -> html.Div:
    """Return the full Linear Coefficients page layout."""
    fits = load_all_linear_fits()
    model_slugs = list(fits.keys())

    # Build dropdown options with human-readable names
    options = [
        {"value": slug, "label": format_model_display_name(slug)}
        for slug in model_slugs
    ]

    # Default to midas_en_harx if available, else first
    default = "midas_en_harx" if "midas_en_harx" in model_slugs else (model_slugs[0] if model_slugs else None)

    return html.Div([
        html.H2("Coefficients des Modèles Linéaires", className="page-title"),
        html.P(
            "Coefficients estimés par les 10 régressions linéaires régularisées — "
            "AR, HAR, LASSO, Elastic Net, et leurs extensions MIDAS.",
            className="page-subtitle",
        ),

        # Card — Coefficient chart
        html.Div([
            html.Div([
                html.Span("📐 ", className="accent"),
                "Coefficients Estimés",
            ], className="card-title"),

            dmc.Select(
                id="linear-model-selector",
                data=options,
                value=default,
                label="Sélectionner le modèle linéaire",
                placeholder="Choisir un modèle...",
                searchable=True,
                clearable=False,
                style={"marginBottom": "1rem", "maxWidth": "500px"},
            ),

            dcc.Loading(
                id="linear-chart-loading",
                type="circle",
                children=dcc.Graph(
                    id="linear-coeff-chart",
                    config={"displayModeBar": True, "displaylogo": False},  # type: ignore[arg-type]
                ),
            ),

            html.P(
                id="linear-chart-caption",
                style={
                    "color": FIN_TEXT_DIM,
                    "fontSize": "0.82rem",
                    "textAlign": "center",
                    "marginTop": "0.8rem",
                },
            ),
        ], className="card"),

        # Info card
        html.Div([
            html.Div([
                html.Span("💡 ", className="accent"),
                "Guide de lecture",
            ], className="card-title"),
            html.Ul([
                html.Li("Les barres bleues indiquent des coefficients positifs (effet haussier sur log-RV)."),
                html.Li("Les barres rouges indiquent des coefficients négatifs (effet baissier sur log-RV)."),
                html.Li("L'intercept est exclu pour améliorer la lisibilité."),
                html.Li("Les coefficients sont triés par valeur absolue décroissante (du plus important au moins important)."),
            ], style={"color": FIN_TEXT_DIM, "fontSize": "0.88rem", "lineHeight": "1.7"}),
        ], className="card"),
    ])


# ── Callbacks ──────────────────────────────────────────────────────────────────

@callback(
    Output("linear-coeff-chart", "figure"),
    Output("linear-chart-caption", "children"),
    Input("linear-model-selector", "value"),
)
def update_linear_chart(selected_slug: str):
    """Update the coefficient bar chart when a model is selected."""
    fits = load_all_linear_fits()

    if not selected_slug or selected_slug not in fits:
        empty = go.Figure()
        empty.update_layout(
            annotations=[dict(text="Sélectionnez un modèle.", showarrow=False, font=dict(size=16))],
        )
        return empty, ""

    df = fits[selected_slug]
    display_name = format_model_display_name(selected_slug)
    fig = _build_coefficient_chart(df, display_name)

    # Count features
    n_features = len(df[df["Feature"] != "(Intercept)"])
    has_intercept = "(Intercept)" in df["Feature"].values
    intercept_val = df.loc[df["Feature"] == "(Intercept)", "Coefficient"].values[0] if has_intercept else None

    caption = f"📊 {display_name} — {n_features} variables"
    if intercept_val is not None:
        caption += f" | Intercept = {intercept_val:.6f}"

    return fig, caption
