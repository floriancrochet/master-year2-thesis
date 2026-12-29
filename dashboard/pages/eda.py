"""
Onglet 1 — Analyse Exploratoire des Données (EDA)

Components:
    1. Graphique dynamique de la volatilité (RV & log-RV) avec séparateur OOS
    2. Heatmap interactive des corrélations (Mensuelle / Business / Calendaire)
"""

from dash import html, dcc, callback, Input, Output
import dash_mantine_components as dmc
import plotly.graph_objects as go

from utils.data_loader import load_target, load_correlation_matrix
from components.theme import (
    FIN_GOLD, FIN_NAVY, FIN_TEXT, FIN_TEXT_DIM, FIN_CARD_BG,
    FIN_BORDER, TRACE_COLORS,
)


# ── Volatility Chart ──────────────────────────────────────────────────────────

def _build_volatility_figure() -> go.Figure:
    """Create the interactive RV / log-RV time series figure."""
    df = load_target()

    fig = go.Figure()

    # log-RV trace (default visible)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["HH_Spot_RV_log"],
        mode="lines",
        name="log(RV)",
        line=dict(color=FIN_GOLD, width=1.5),
        visible=True,
    ))

    # RV level trace (hidden by default)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["RV"],
        mode="lines",
        name="RV (niveau)",
        line=dict(color=TRACE_COLORS[1], width=1.5),
        visible="legendonly",
    ))

    # OOS vertical separator
    fig.add_vline(
        x="2012-02-01", line_width=2, line_dash="dash",
        line_color="#E74C3C", annotation_text="  OOS split",
        annotation_position="top left",
        annotation=dict(font_color="#E74C3C", font_size=11),
    )

    fig.update_layout(
        title="Volatilité Réalisée Mensuelle — Henry Hub (1998–2024)",
        xaxis_title="Date",
        yaxis_title="Valeur",
        xaxis=dict(rangeslider=dict(visible=True), type="date"),
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


# ── Correlation Heatmap ────────────────────────────────────────────────────────

def _build_heatmap(freq_label: str = "Mensuelle") -> go.Figure:
    """Build a correlation heatmap for the selected frequency."""
    corr = load_correlation_matrix(freq_label)

    # Use lower triangle only for cleanliness
    import numpy as np
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    corr_masked = corr.where(~mask)

    fig = go.Figure(data=go.Heatmap(
        z=corr_masked.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale=[
            [0.0, "#1a3a5c"],
            [0.5, FIN_CARD_BG],
            [1.0, FIN_GOLD],
        ],
        zmin=-1, zmax=1,
        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>ρ = %{z:.3f}<extra></extra>",
        colorbar=dict(title="ρ", tickfont=dict(color=FIN_TEXT_DIM)),
    ))

    fig.update_layout(
        title=f"Matrice de Corrélation — Fréquence {freq_label}",
        height=550,
        xaxis=dict(tickangle=45, tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=9), autorange="reversed"),
    )

    return fig


# ── Layout ─────────────────────────────────────────────────────────────────────

def layout() -> html.Div:
    """Return the full EDA page layout."""
    return html.Div([
        html.H2("Analyse Exploratoire des Données", className="page-title"),
        html.P("Exploration interactive de la matière première du mémoire.", className="page-subtitle"),

        # Card 1 — Volatility
        html.Div([
            html.Div([
                html.Span("📈 ", className="accent"),
                "Dynamique de la Volatilité Réalisée",
            ], className="card-title"),
            dcc.Graph(id="volatility-chart", figure=_build_volatility_figure()),
        ], className="card"),

        # Card 2 — Heatmap
        html.Div([
            html.Div([
                html.Span("🔥 ", className="accent"),
                "Matrice de Corrélation Interactive",
            ], className="card-title"),
            dmc.SegmentedControl(
                id="corr-freq-selector",
                data=["Mensuelle", "Business", "Calendaire"],
                value="Mensuelle",
                color="yellow",
                size="sm",
                style={"marginBottom": "1rem"},
            ),
            dcc.Graph(id="corr-heatmap"),
        ], className="card"),
    ])


# ── Callbacks ──────────────────────────────────────────────────────────────────

@callback(
    Output("corr-heatmap", "figure"),
    Input("corr-freq-selector", "value"),
)
def update_heatmap(freq_label: str) -> go.Figure:
    return _build_heatmap(freq_label)
