"""Shared design system: colours, CSS, Plotly template and market clock."""
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PALETTES = {
    "dark": {"bg": "#0B1220", "card": "#121C2E", "border": "#24324A",
             "text": "#F1F5F9", "muted": "#94A3B8", "green": "#235C47"},
    "light": {"bg": "#F4F6F9", "card": "#FFFFFF", "border": "#D8DEE9",
              "text": "#0F172A", "muted": "#475569", "green": "#1E4D3B"},
}
NAVY, BLUE = "#1B365D", "#4B7BEC"
# Only for UP / NOT UP / ABSTAIN, never for telling models apart
DECISION_COLOURS = {"UP": "#16A34A", "NOT UP": "#DC2626", "ABSTAIN": "#D97706"}

# Plotly colour cycle. NAVY and dark green are almost invisible on the dark card,
# so dark mode uses lighter tints of the same colours (checked in
# tests/test_style_colours.py).
CHART_COLOURS = {
    "dark": [BLUE, "#94A3B8", "#3FA37E", "#8DA9D9"],
    "light": [BLUE, "#475569", "#1E4D3B", NAVY],
}

# Scheduled regular hours. Holiday list is incomplete: check the CSE calendar.
OPEN_TIME, CLOSE_TIME = time(9, 30), time(14, 30)
KNOWN_HOLIDAYS = {date(2026, 12, 23), date(2026, 12, 25)}


def get_palette() -> dict:
    """Return the colours for the theme the viewer is using."""
    return PALETTES.get(st.context.theme.type, PALETTES["dark"])


def load_css() -> None:
    p = get_palette()
    st.markdown(f"""
    <style>
    .card {{background:{p['card']}; border:1px solid {p['border']};
           border-radius:10px; padding:14px 18px; margin-bottom:12px;}}
    .card-label {{color:{p['muted']}; font-size:0.85rem;}}
    .card-value {{color:{p['text']}; font-size:1.6rem; font-weight:700;}}
    .agent {{border:2px solid {BLUE}; border-left-width:8px;}}
    </style>""", unsafe_allow_html=True)


def set_plotly_template() -> None:
    p = get_palette()
    mode = "light" if p is PALETTES["light"] else "dark"
    pio.templates["agent"] = go.layout.Template(layout=dict(
        paper_bgcolor=p["card"], plot_bgcolor=p["card"],
        font=dict(color=p["text"]),
        xaxis=dict(gridcolor=p["border"]), yaxis=dict(gridcolor=p["border"]),
        colorway=CHART_COLOURS[mode],
    ))
    pio.templates.default = "agent"


def market_status(now: datetime) -> str:
    if now.weekday() >= 5 or now.date() in KNOWN_HOLIDAYS:
        return "Closed"
    return "Open" if OPEN_TIME <= now.time() < CLOSE_TIME else "Closed"


def colombo_now() -> datetime:
    return datetime.now(ZoneInfo("Asia/Colombo"))


def metric_card(label: str, value: str, colour: str | None = None) -> None:
    style = f"color:{colour}" if colour else ""
    st.markdown(
        f'<div class="card"><div class="card-label">{label}</div>'
        f'<div class="card-value" style="{style}">{value}</div></div>',
        unsafe_allow_html=True)