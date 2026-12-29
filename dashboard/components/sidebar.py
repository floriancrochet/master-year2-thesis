"""
Sidebar navigation component with institutional information.
"""

from dash import html


def create_sidebar(active_tab: str = "eda") -> html.Div:
    """Build the fixed sidebar layout.

    Args:
        active_tab: ID of the currently active tab.

    Returns:
        html.Div containing the sidebar markup.
    """
    tabs = [
        {"id": "eda",       "icon": "📊", "label": "Analyse Exploratoire"},
        {"id": "models",    "icon": "🏆", "label": "Évaluation Modèles"},
        {"id": "linear",    "icon": "📐", "label": "Coefficients Linéaires"},
        {"id": "shap",      "icon": "🔍", "label": "Explicabilité SHAP"},
        {"id": "simulator", "icon": "⚡", "label": "Simulateur What-If"},
    ]

    nav_links = []
    for tab in tabs:
        cls = "nav-link active" if tab["id"] == active_tab else "nav-link"
        nav_links.append(
            html.Div(
                [
                    html.Span(tab["icon"], className="nav-icon"),
                    html.Span(tab["label"]),
                ],
                className=cls,
                id={"type": "nav-link", "index": tab["id"]},
                n_clicks=0,
            )
        )

    return html.Div(
        [
            # Logos
            html.Div(
                [
                    html.Img(
                        src="/assets/nu_logo.png",
                        style={"height": "40px", "marginRight": "0.8rem"},
                    ),
                    html.Img(
                        src="/assets/iae_logo.png",
                        style={"height": "40px"},
                    ),
                ],
                style={
                    "display": "flex",
                    "justifyContent": "center",
                    "alignItems": "center",
                    "marginBottom": "0.8rem",
                },
            ),
            # Header
            html.Div(
                [
                    html.H3("Florian Crochet"),
                    html.P(
                        "Forecasting U.S. Natural Gas Realized Volatility",
                        style={"fontStyle": "italic"},
                    ),
                    html.P(
                        "Master 2 Économétrie — IAE Nantes",
                        style={"marginTop": "0.3rem"},
                    ),
                    html.P(
                        "Sous la direction du Pr. Olivier Darné",
                        style={"marginTop": "0.2rem", "fontSize": "0.82rem", "opacity": "0.75"},
                    ),
                ],
                className="sidebar-header",
            ),
            # Navigation
            html.Div(nav_links, className="sidebar-nav"),
            # Footer
            html.Div(
                html.A(
                    "github.com/floriancrochet",
                    href="https://github.com/floriancrochet",
                    target="_blank",
                ),
                className="sidebar-footer",
            ),
        ],
        className="sidebar",
    )

