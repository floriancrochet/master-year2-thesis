"""
Design tokens for the Dashboard — Finance Quantitative palette.

Provides color constants, the Plotly template, and the Mantine theme
configuration to ensure visual consistency with the LaTeX presentation.
"""

# ── Color Palette ──────────────────────────────────────────────────────────────
FIN_NAVY     = "#0B1D3A"
FIN_SLATE    = "#3D4F5F"
FIN_GOLD     = "#C9A84C"
FIN_BG_DARK  = "#060F1E"
FIN_CARD_BG  = "#0E1E36"
FIN_TEXT     = "#E6EDF3"
FIN_TEXT_DIM = "#8B9DB6"
FIN_SUCCESS  = "#2ECC71"
FIN_DANGER   = "#E74C3C"
FIN_BORDER   = "#1A3050"

# Accent palette for chart traces
TRACE_COLORS = [
    FIN_GOLD,      # Gold (primary)
    "#5B9BD5",     # Soft blue
    "#E74C3C",     # Red
    "#2ECC71",     # Green
    "#AB7DF6",     # Purple
    "#F39C12",     # Orange
    "#1ABC9C",     # Teal
    "#E91E8C",     # Pink
    "#3498DB",     # Blue
    "#95A5A6",     # Grey
]

# ── Plotly Template ────────────────────────────────────────────────────────────
import plotly.graph_objects as go
import plotly.io as pio

_fin_template = go.layout.Template()
_fin_template.layout = go.Layout(
    paper_bgcolor=FIN_CARD_BG,
    plot_bgcolor=FIN_CARD_BG,
    font=dict(family="Inter, system-ui, sans-serif", color=FIN_TEXT, size=13),
    title=dict(font=dict(size=18, color=FIN_TEXT)),
    xaxis=dict(
        gridcolor=FIN_BORDER,
        zerolinecolor=FIN_BORDER,
        linecolor=FIN_BORDER,
        tickfont=dict(color=FIN_TEXT_DIM),
    ),
    yaxis=dict(
        gridcolor=FIN_BORDER,
        zerolinecolor=FIN_BORDER,
        linecolor=FIN_BORDER,
        tickfont=dict(color=FIN_TEXT_DIM),
    ),
    colorway=TRACE_COLORS,
    hoverlabel=dict(bgcolor=FIN_NAVY, font_color=FIN_TEXT, bordercolor=FIN_GOLD),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=FIN_TEXT_DIM)),
    margin=dict(l=60, r=30, t=50, b=50),
)

pio.templates["fin_quant"] = _fin_template
pio.templates.default = "fin_quant"

# ── Mantine Theme Dict ─────────────────────────────────────────────────────────
MANTINE_THEME = {
    "primaryColor": "yellow",
    "fontFamily": "Inter, system-ui, sans-serif",
    "colors": {
        "dark": [
            "#C1C2C5", "#A6A7AB", "#909296", "#5C5F66",
            "#373A40", "#2C2E33", FIN_NAVY, FIN_BG_DARK,
            "#060F1E", "#040B14",
        ],
    },
    "components": {
        "Paper": {"defaultProps": {"withBorder": True}},
    },
}
