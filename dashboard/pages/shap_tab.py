"""
Onglet 3 — Explicabilité & XAI (TreeSHAP)

Components:
    1. Category filter (SegmentedControl) — Summary / Dependence / Tous
    2. SHAP Image Viewer — Image HD zoomable with improved display names
"""

import os
import base64
from dash import html, dcc, callback, Input, Output
import dash_mantine_components as dmc

from utils.data_loader import load_shap_images
from components.theme import FIN_GOLD, FIN_TEXT_DIM


def _image_to_base64(path: str) -> str:
    """Read an image file and return its base64-encoded data URI."""
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    ext = os.path.splitext(path)[1].lstrip(".")
    if ext == "pdf":
        return ""  # PDF cannot be embedded as img src
    return f"data:image/{ext};base64,{encoded}"


# ── Layout ─────────────────────────────────────────────────────────────────────

def layout() -> html.Div:
    """Return the full SHAP Explainability page layout."""
    images = load_shap_images()
    image_names = list(images.keys())

    # Identify default image (midas_en summary plot if available)
    default_img = image_names[0] if image_names else None
    for name in image_names:
        if "midas-en-har-x + xgboost" in name.lower() and "summary" in name.lower():
            default_img = name
            break

    return html.Div([
        html.H2("Explicabilité & XAI (TreeSHAP)", className="page-title"),
        html.P(
            "Attributions exactes des variables via TreeSHAP pour les modèles "
            "non linéaires (RF, XGBoost) et hybrides.",
            className="page-subtitle",
        ),

        # Card — Image Viewer
        html.Div([
            html.Div([
                html.Span("🔍 ", className="accent"),
                "Visualisation SHAP Haute Définition",
            ], className="card-title"),

            # Category filter
            dmc.SegmentedControl(
                id="shap-category-selector",
                data=[
                    {"value": "all", "label": "📊 Tous"},
                    {"value": "summary", "label": "🟣 Summary Plots"},
                    {"value": "dependence", "label": "🔵 Dependence Plots"},
                ],
                value="all",
                style={"marginBottom": "1rem"},
            ),

            dmc.Select(
                id="shap-image-selector",
                data=[{"value": name, "label": name} for name in image_names],
                value=default_img,
                label="Sélectionner le graphique SHAP",
                placeholder="Choisir un graphique...",
                searchable=True,
                clearable=False,
                style={"marginBottom": "1rem", "maxWidth": "600px"},
            ),

            html.Div(
                id="shap-image-container",
                className="shap-image-container",
                children=[
                    html.P(
                        "Aucune image SHAP disponible. Exécutez step8 avec l'export PNG.",
                        style={"color": FIN_TEXT_DIM},
                    )
                ] if not image_names else [],
            ),

            html.P(
                id="shap-image-caption",
                style={"color": FIN_TEXT_DIM, "fontSize": "0.82rem", "textAlign": "center", "marginTop": "0.8rem"},
            ),

            html.P(
                "💡 Cliquez sur l'image pour zoomer / dézoomer.",
                style={"color": FIN_TEXT_DIM, "fontSize": "0.75rem", "textAlign": "center", "marginTop": "0.5rem"},
            ),
        ], className="card"),
    ])


# ── Callbacks ──────────────────────────────────────────────────────────────────

@callback(
    Output("shap-image-selector", "data"),
    Output("shap-image-selector", "value"),
    Input("shap-category-selector", "value"),
)
def filter_shap_dropdown(category: str):
    """Filter the dropdown options based on the selected category."""
    images = load_shap_images()

    if category == "summary":
        filtered = {k: v for k, v in images.items() if "Summary Plot" in k}
    elif category == "dependence":
        filtered = {k: v for k, v in images.items() if "Dependence Plot" in k}
    else:
        filtered = images

    options = [{"value": name, "label": name} for name in filtered.keys()]

    # Default value: first matching option
    default = list(filtered.keys())[0] if filtered else None

    return options, default


@callback(
    Output("shap-image-container", "children"),
    Output("shap-image-caption", "children"),
    Input("shap-image-selector", "value"),
)
def update_shap_image(selected_name: str):
    images = load_shap_images()

    if not selected_name or selected_name not in images:
        return html.P("Sélectionnez un graphique.", style={"color": FIN_TEXT_DIM}), ""

    path = images[selected_name]

    if path.endswith(".pdf"):
        # PDF fallback: embed in an iframe
        return html.Iframe(
            src=f"/assets/{os.path.basename(path)}",
            style={"width": "100%", "height": "70vh", "border": "none"},
        ), f"📄 {selected_name} (format PDF)"

    # PNG: embed as base64 image with zoom toggle
    src = _image_to_base64(path)
    img = html.Img(
        id="shap-zoomable-img",
        src=src,
        style={"maxWidth": "100%", "cursor": "zoom-in", "transition": "transform 0.3s ease"},
        n_clicks=0,
    )

    caption = f"📊 {selected_name}"
    if "summary" in selected_name.lower():
        caption += " — Chaque point = 1 observation OOS. Couleur = valeur de la variable."
    elif "dependence" in selected_name.lower():
        caption += " — Effet partiel non-linéaire capturé par le modèle."

    return img, caption


# Client-side callback for zoom toggle
from dash import clientside_callback

clientside_callback(
    """
    function(n_clicks) {
        const img = document.getElementById('shap-zoomable-img');
        if (img) {
            if (img.style.transform === 'scale(1.6)') {
                img.style.transform = 'scale(1)';
                img.style.cursor = 'zoom-in';
            } else {
                img.style.transform = 'scale(1.6)';
                img.style.cursor = 'zoom-out';
            }
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output("shap-zoomable-img", "style", allow_duplicate=True),
    Input("shap-zoomable-img", "n_clicks"),
    prevent_initial_call=True,
)
