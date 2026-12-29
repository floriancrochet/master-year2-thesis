"""
Onglet 4 — Simulateur "What-If"

Components:
    1. Sliders & NumberInputs for key features (WTI, HDD, Storage, OVX)
    2. Month selector for deterministic variables
    3. Prediction card with hybrid decomposition (Linear + XGBoost)
"""

from dash import html, dcc, callback, Input, Output, State
import dash_mantine_components as dmc
import plotly.graph_objects as go
import numpy as np

from utils.prediction import SLIDER_FEATURES, get_slider_defaults, predict_hybrid
from components.theme import (
    FIN_GOLD, FIN_NAVY, FIN_TEXT, FIN_TEXT_DIM, FIN_CARD_BG,
    FIN_BORDER, FIN_SUCCESS, FIN_DANGER,
)

MONTHS_FR = [
    "Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
    "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre",
]


# ── Layout ─────────────────────────────────────────────────────────────────────

def layout() -> html.Div:
    """Return the full Simulator page layout."""
    defaults = get_slider_defaults()

    # Build slider controls
    slider_controls = []
    for feat_key, meta in SLIDER_FEATURES.items():
        default_val = defaults.get(feat_key, meta.get("default", 0.0))
        if default_val is None:
            default_val = 0.0

        slider_controls.append(
            html.Div([
                html.Label(
                    meta["label"],
                    style={"color": FIN_TEXT, "fontWeight": "500", "fontSize": "0.85rem", "marginBottom": "0.3rem"},
                ),
                html.P(
                    meta["description"],
                    style={"color": FIN_TEXT_DIM, "fontSize": "0.72rem", "margin": "0 0 0.5rem"},
                ),
                html.Div([
                    dmc.Slider(
                        id={"type": "sim-slider", "index": feat_key},
                        min=meta["min"],
                        max=meta["max"],
                        step=meta["step"],
                        value=default_val,
                        color="yellow",
                        size="sm",
                        marks=[
                            {"value": meta["min"], "label": str(meta["min"])},
                            {"value": 0 if meta["min"] < 0 else meta["min"], "label": "0" if meta["min"] < 0 else ""},
                            {"value": meta["max"], "label": str(meta["max"])},
                        ],
                        style={"flex": "1"},
                    ),
                    dmc.NumberInput(
                        id={"type": "sim-number", "index": feat_key},
                        value=default_val,
                        min=meta["min"],
                        max=meta["max"],
                        step=meta["step"],
                        decimalScale=2 if isinstance(meta["step"], float) and meta["step"] < 1 else 0,
                        size="xs",
                        style={"width": "100px", "marginLeft": "1rem"},
                    ),
                ], style={"display": "flex", "alignItems": "center"}),
            ], style={"marginBottom": "1.5rem"})
        )

    return html.Div([
        html.H2("Simulateur What-If", className="page-title"),
        html.P(
            "Simulez un choc externe et observez la prévision de volatilité recalculée en temps réel.",
            className="page-subtitle",
        ),

        html.Div([
            # Left column — Controls
            html.Div([
                html.Div([
                    html.Div([
                        html.Span("⚡ ", className="accent"),
                        "Variables Modifiables",
                    ], className="card-title"),

                    # Month selector
                    html.Div([
                        html.Label(
                            "Mois cible de la simulation",
                            style={"color": FIN_TEXT, "fontWeight": "500", "fontSize": "0.85rem"},
                        ),
                        dmc.Select(
                            id="sim-month-selector",
                            data=[{"value": str(i+1), "label": m} for i, m in enumerate(MONTHS_FR)],
                            value="1",
                            size="sm",
                            style={"marginBottom": "1.5rem", "marginTop": "0.5rem"},
                        ),
                    ]),

                    *slider_controls,

                    dmc.Button(
                        "Calculer la Prévision",
                        id="sim-predict-btn",
                        color="yellow",
                        variant="filled",
                        size="md",
                        fullWidth=True,
                        n_clicks=0,
                        style={"marginTop": "1rem"},
                    ),
                ], className="card"),
            ], style={"flex": "1", "minWidth": "350px"}),

            # Right column — Prediction Results
            html.Div([
                # Main prediction card
                html.Div([
                    html.Div("PRÉVISION HYBRIDE", className="sim-prediction-label"),
                    html.Div(id="sim-log-rv-value", children="—", className="sim-prediction-value"),
                    html.P("log(RV) prédite", style={"color": FIN_TEXT_DIM, "fontSize": "0.85rem", "margin": "0.3rem 0"}),
                    html.Hr(style={"borderColor": FIN_BORDER, "margin": "1rem 0"}),
                    html.Div(
                        id="sim-rv-value",
                        children="—",
                        style={"fontSize": "1.8rem", "fontWeight": "600", "color": FIN_TEXT},
                    ),
                    html.P("RV en niveau", style={"color": FIN_TEXT_DIM, "fontSize": "0.82rem", "margin": "0"}),
                ], className="sim-prediction-card"),

                # Decomposition card
                html.Div([
                    html.Div([
                        html.Span("📊 ", className="accent"),
                        "Décomposition Linéaire vs Non-Linéaire",
                    ], className="card-title"),
                    dcc.Graph(id="sim-decomposition-chart", config={"displayModeBar": False}),  # type: ignore[arg-type]
                ], className="card", style={"marginTop": "1.2rem"}),

                # Comparison card
                html.Div([
                    html.Div([
                        html.Span("📏 ", className="accent"),
                        "Comparaison",
                    ], className="card-title"),
                    html.Div(id="sim-comparison-text", style={"fontSize": "0.85rem"}),
                ], className="card", style={"marginTop": "1.2rem"}),

            ], style={"flex": "1", "minWidth": "350px"}),
        ], className="row"),
    ])


# ── Callbacks ──────────────────────────────────────────────────────────────────

@callback(
    Output("sim-log-rv-value", "children"),
    Output("sim-rv-value", "children"),
    Output("sim-decomposition-chart", "figure"),
    Output("sim-comparison-text", "children"),
    Input("sim-predict-btn", "n_clicks"),
    [State({"type": "sim-slider", "index": feat}, "value") for feat in SLIDER_FEATURES.keys()],
    State("sim-month-selector", "value"),
    prevent_initial_call=False,
)
def run_prediction(n_clicks, *args):
    """Run the hybrid prediction on button click."""
    feat_keys = list(SLIDER_FEATURES.keys())
    slider_values = {}
    for i, key in enumerate(feat_keys):
        val = args[i]
        if val is not None:
            slider_values[key] = float(val)

    target_month = int(args[-1]) if args[-1] else 1

    try:
        result = predict_hybrid(slider_values, target_month)
    except Exception as e:
        return f"Erreur", str(e), go.Figure(), str(e)

    log_rv = result["log_rv"]
    rv = result["rv"]
    linear = result["linear_component"]
    nonlinear = result["nonlinear_component"]

    # Decomposition bar chart
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["Composante\nLinéaire (EN)", "Composante\nNon-Linéaire (XGB)", "Total\nHybride"],
        y=[linear, nonlinear, log_rv],
        marker_color=[FIN_TEXT_DIM, FIN_GOLD, FIN_SUCCESS],
        text=[f"{linear:.3f}", f"{nonlinear:.3f}", f"{log_rv:.3f}"],
        textposition="outside",
        textfont=dict(color=FIN_TEXT, size=13),
    ))
    fig.update_layout(
        height=250,
        yaxis_title="log(RV)",
        showlegend=False,
        margin=dict(l=50, r=20, t=20, b=50),
    )

    # Comparison text
    last_known = result["last_known_log_rv"]
    delta = log_rv - last_known
    direction = "↑" if delta > 0 else "↓"
    color = FIN_DANGER if delta > 0 else FIN_SUCCESS

    comparison = html.Div([
        html.P([
            "Dernière observation (déc. 2024) : ",
            html.Strong(f"{last_known:.4f}", style={"color": FIN_TEXT}),
        ]),
        html.P([
            f"Delta par rapport à l'observation : ",
            html.Strong(
                f"{direction} {abs(delta):.4f}",
                style={"color": color, "fontSize": "1.1rem"},
            ),
        ]),
    ])

    return f"{log_rv:.4f}", f"{rv:.6f}", fig, comparison
