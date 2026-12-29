"""
Onglet 2 — Évaluation & Comparaison des Modèles

Components:
    1. Tableau de classement interactif (40 modèles, triable par métrique)
    2. Graphique Plotly des prévisions vs réalité (multi-sélection de modèles)
"""

from dash import html, dcc, callback, Input, Output, dash_table
from typing import Any
import dash_mantine_components as dmc
import plotly.graph_objects as go
import pandas as pd

from utils.data_loader import load_metrics, load_all_forecast_models, load_forecast
from components.theme import (
    FIN_GOLD, FIN_NAVY, FIN_TEXT, FIN_TEXT_DIM, FIN_CARD_BG,
    FIN_BORDER, TRACE_COLORS,
)


# ── Metrics Table ──────────────────────────────────────────────────────────────

def _build_metrics_table() -> dash_table.DataTable:
    """Build a sortable DataTable from the merged metrics."""
    df = load_metrics()

    # Round numeric columns
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    for c in numeric_cols:
        df[c] = df[c].round(4)

    return dash_table.DataTable(
        id="metrics-table",
        data=df.to_dict("records"),
        columns=[{"name": c, "id": c, "type": "numeric" if c != "Model" else "text"} for c in df.columns],  # type: ignore[arg-type]
        sort_action="native",
        sort_mode="multi",
        filter_action="native",
        page_size=40,
        style_table={"overflowX": "auto"},
        style_header={
            "backgroundColor": FIN_NAVY,
            "color": FIN_GOLD,
            "fontWeight": "600",
            "fontSize": "0.82rem",
            "border": f"1px solid {FIN_BORDER}",
        },
        style_cell={
            "backgroundColor": FIN_CARD_BG,
            "color": FIN_TEXT,
            "border": f"1px solid {FIN_BORDER}",
            "fontSize": "0.82rem",
            "padding": "8px 12px",
            "textAlign": "center",
            "fontFamily": "Inter, system-ui, sans-serif",
        },
        style_cell_conditional=[
            {"if": {"column_id": "Model"}, "textAlign": "left", "fontWeight": "500"},
        ],
        style_data_conditional=[
            {
                "if": {"filter_query": "{Model} = midas_en_harx_xgboost"},
                "backgroundColor": "rgba(201, 168, 76, 0.12)",
                "fontWeight": "600",
            },
            {
                "if": {"filter_query": "{Model} = midas_en_harx"},
                "backgroundColor": "rgba(91, 155, 213, 0.10)",
            },
        ],
        style_as_list_view=True,
    )


# ── Forecast Plot ──────────────────────────────────────────────────────────────

def _build_forecast_figure(model_names: list) -> go.Figure:
    """Build the forecast vs reality time series plot."""
    fig = go.Figure()

    # Plot truth from the first available model
    truth_plotted = False
    for i, name in enumerate(model_names):
        df = load_forecast(name)
        if df is None:
            continue

        if not truth_plotted:
            fig.add_trace(go.Scatter(
                x=df["date"], y=df["True_Value"],
                mode="lines", name="Réalité (log-RV)",
                line=dict(color=FIN_TEXT, width=2),
            ))
            truth_plotted = True

        fig.add_trace(go.Scatter(
            x=df["date"], y=df["Forecast_Value"],
            mode="lines", name=name,
            line=dict(color=TRACE_COLORS[i % len(TRACE_COLORS)], width=1.5),
        ))

    fig.add_vline(
        x="2012-02-01", line_width=2, line_dash="dash",
        line_color="#E74C3C",
    )

    fig.update_layout(
        title="Prévisions Hors-Échantillon vs Réalité",
        xaxis_title="Date", yaxis_title="log(RV)",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


# ── Layout ─────────────────────────────────────────────────────────────────────

def layout() -> html.Div:
    """Return the full Models Evaluation page layout."""
    all_models = load_all_forecast_models()
    default_selection = ["ar", "midas_en_harx_xgboost"]
    default_selection = [m for m in default_selection if m in all_models]

    return html.Div([
        html.H2("Évaluation & Comparaison des Modèles", className="page-title"),
        html.P("40 spécifications comparées sur 5 métriques — triez pour identifier le champion.", className="page-subtitle"),

        # Card 1 — Metrics Table
        html.Div([
            html.Div([
                html.Span("🏆 ", className="accent"),
                "Classement des 40 Modèles",
            ], className="card-title"),
            _build_metrics_table(),
        ], className="card"),

        # Card 2 — Forecast Plot
        html.Div([
            html.Div([
                html.Span("📉 ", className="accent"),
                "Prévisions vs Réalité (Hors-Échantillon)",
            ], className="card-title"),
            dmc.MultiSelect(
                id="forecast-model-selector",
                data=[{"value": m, "label": m} for m in all_models],
                value=default_selection,
                label="Sélectionner les modèles à comparer",
                placeholder="Choisir un ou plusieurs modèles...",
                searchable=True,
                clearable=True,
                maxDropdownHeight=300,
                style={"marginBottom": "1rem"},
            ),
            dcc.Graph(id="forecast-chart"),
        ], className="card"),
    ])


# ── Callbacks ──────────────────────────────────────────────────────────────────

@callback(
    Output("forecast-chart", "figure"),
    Input("forecast-model-selector", "value"),
)
def update_forecast_chart(selected_models: list) -> go.Figure:
    if not selected_models:
        selected_models = ["ar", "midas_en_harx_xgboost"]
    return _build_forecast_figure(selected_models)
