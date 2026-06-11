"""
core/visualization.py
Plotly helpers — Coral Warm theme (AIDEOM-VN)
"""
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

# ── Color Palette ────────────────────────────────────────────
COLORS = {
    "primary":   "#FF6347",
    "hover":     "#FF714C",
    "secondary": "#FF7F50",
    "border":    "#FF9F7C",
    "light":     "#FFBFA8",
    "lightest":  "#FFDFD4",
    "text_dark": "#3A1A14",
    "text_mid":  "#6B3A2A",
    "card_bg":   "rgba(255,223,212,0.92)",
    "white":     "#FFFFFF",
}

# Alternating contrast sequence for charts
CHART_SEQUENCE = [
    "#FF6347",  # Darkest
    "#FFDFD4",  # Lightest
    "#FF7F50",  # Medium Dark
    "#FFBFA8",  # Medium Light
    "#FF714C",  # Dark
    "#FF9F7C",  # Light
    "#FF5533",  # Extra dark
    "#FFD0C0",  # Extra light
]

# Gradient colorscale for heatmaps etc.
GRADIENT_SCALE = [
    [0.0, "#FFDFD4"],
    [0.25, "#FFBFA8"],
    [0.5, "#FF9F7C"],
    [0.75, "#FF7F50"],
    [1.0, "#FF6347"],
]

# ── Base layout ──────────────────────────────────────────────
LAYOUT_BASE = dict(
    paper_bgcolor="rgba(255,245,240,0.0)",
    plot_bgcolor="rgba(255,245,240,0.6)",
    font=dict(family="Inter", color="#3A1A14", size=12),
    xaxis=dict(gridcolor="rgba(255,159,124,0.25)", linecolor="rgba(255,99,71,0.3)"),
    yaxis=dict(gridcolor="rgba(255,159,124,0.25)", linecolor="rgba(255,99,71,0.3)"),
    margin=dict(l=40, r=40, t=50, b=40),
    legend=dict(
        bgcolor="rgba(255,245,240,0.85)",
        bordercolor="rgba(255,159,124,0.4)",
        borderwidth=1,
        font=dict(color="#3A1A14"),
    ),
    hoverlabel=dict(
        bgcolor="rgba(255,245,240,0.95)",
        bordercolor="#FF9F7C",
        font=dict(color="#3A1A14", family="Inter"),
    ),
)


def _apply_base(fig: go.Figure, title: str = "", height: int = 400) -> go.Figure:
    """Apply base layout to a figure."""
    fig.update_layout(**LAYOUT_BASE, title=dict(
        text=title, font=dict(size=16, color="#3A1A14", family="Inter"),
        x=0.01,
    ), height=height)
    return fig


# ── Chart Helpers ─────────────────────────────────────────────

def bar_chart(x, y, labels=None, title="", height=400, horizontal=False,
              colors=None, text=None) -> go.Figure:
    """Simple bar chart."""
    c = colors or CHART_SEQUENCE
    if isinstance(c, list) and len(c) == 1:
        c = c * len(x)
    fig = go.Figure()
    if horizontal:
        fig.add_trace(go.Bar(
            y=x, x=y, orientation="h",
            marker_color=c if isinstance(c, list) else CHART_SEQUENCE[:len(x)],
            text=text, textposition="auto",
            hovertemplate="%{y}: %{x:.2f}<extra></extra>",
        ))
    else:
        fig.add_trace(go.Bar(
            x=x, y=y,
            marker_color=c if isinstance(c, list) else CHART_SEQUENCE[:len(x)],
            text=text, textposition="auto",
            hovertemplate="%{x}: %{y:.2f}<extra></extra>",
        ))
    return _apply_base(fig, title, height)


def line_chart(x, y_dict: dict, title="", height=400, mode="lines+markers") -> go.Figure:
    """Multi-series line chart. y_dict = {name: [values]}"""
    fig = go.Figure()
    for i, (name, vals) in enumerate(y_dict.items()):
        fig.add_trace(go.Scatter(
            x=x, y=vals, name=name, mode=mode,
            line=dict(color=CHART_SEQUENCE[i % len(CHART_SEQUENCE)], width=2.5),
            marker=dict(size=7, color=CHART_SEQUENCE[i % len(CHART_SEQUENCE)]),
            hovertemplate=f"{name}: %{{y:.2f}}<extra></extra>",
        ))
    return _apply_base(fig, title, height)


def area_chart(x, y_dict: dict, title="", height=400) -> go.Figure:
    """Stacked area chart."""
    fig = go.Figure()
    FILL_COLORS = [
        "rgba(255,99,71,0.3)", "rgba(255,223,212,0.3)",
        "rgba(255,127,80,0.3)", "rgba(255,191,168,0.3)",
        "rgba(255,113,76,0.3)", "rgba(255,159,124,0.3)",
        "rgba(255,85,51,0.3)",  "rgba(255,208,192,0.3)",
    ]
    for i, (name, vals) in enumerate(y_dict.items()):
        c = CHART_SEQUENCE[i % len(CHART_SEQUENCE)]
        fc = FILL_COLORS[i % len(FILL_COLORS)]
        fig.add_trace(go.Scatter(
            x=x, y=vals, name=name, mode="lines",
            stackgroup="one",
            line=dict(color=c, width=1.5),
            fillcolor=fc,
            hovertemplate=f"{name}: %{{y:.2f}}<extra></extra>",
        ))
    return _apply_base(fig, title, height)


def radar_chart(categories, values_dict: dict, title="", height=450) -> go.Figure:
    """Radar/polar chart. values_dict = {name: [values]}"""
    fig = go.Figure()
    RADAR_FILL = [
        "rgba(255,99,71,0.2)",  "rgba(255,223,212,0.2)",
        "rgba(255,127,80,0.2)", "rgba(255,191,168,0.2)",
        "rgba(255,113,76,0.2)", "rgba(255,159,124,0.2)",
    ]
    for i, (name, vals) in enumerate(values_dict.items()):
        c = CHART_SEQUENCE[i % len(CHART_SEQUENCE)]
        fc = RADAR_FILL[i % len(RADAR_FILL)]
        v = list(vals) + [vals[0]]
        cat = list(categories) + [categories[0]]
        fig.add_trace(go.Scatterpolar(
            r=v, theta=cat, name=name, fill="toself",
            line=dict(color=c, width=2),
            fillcolor=fc,
        ))
    fig.update_layout(**LAYOUT_BASE,
        polar=dict(
            bgcolor="rgba(255,245,240,0.5)",
            radialaxis=dict(gridcolor="rgba(255,159,124,0.3)", color="#6B3A2A"),
            angularaxis=dict(gridcolor="rgba(255,159,124,0.3)", color="#3A1A14"),
        ),
        title=dict(text=title, font=dict(size=16, color="#3A1A14")),
        height=height,
    )
    return fig


def heatmap(z, x, y, title="", height=450, colorscale=None) -> go.Figure:
    """Heatmap chart."""
    cs = colorscale or GRADIENT_SCALE
    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=y,
        colorscale=cs,
        hovertemplate="%{y} / %{x}: %{z:.3f}<extra></extra>",
        colorbar=dict(title="", tickfont=dict(color="#3A1A14")),
    ))
    return _apply_base(fig, title, height)


def pie_chart(labels, values, title="", height=400, hole=0.4) -> go.Figure:
    """Donut/Pie chart."""
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker_colors=CHART_SEQUENCE[:len(labels)],
        hole=hole,
        hovertemplate="%{label}: %{value:.1f} (%{percent})<extra></extra>",
        textfont=dict(color="#3A1A14"),
    ))
    return _apply_base(fig, title, height)


def scatter_chart(x, y, labels=None, color=None, size=None, title="",
                  xaxis_title="", yaxis_title="", height=450) -> go.Figure:
    """Scatter / bubble chart."""
    fig = go.Figure(go.Scatter(
        x=x, y=y,
        mode="markers+text",
        text=labels,
        textposition="top center",
        marker=dict(
            size=size if size is not None else 12,
            color=color if color is not None else COLORS["primary"],
            colorscale=GRADIENT_SCALE,
            showscale=color is not None,
            line=dict(width=1, color="white"),
        ),
        hovertemplate="%{text}<br>x=%{x:.2f}, y=%{y:.2f}<extra></extra>",
    ))
    fig.update_layout(**LAYOUT_BASE, title=title, height=height)
    fig.update_xaxes(title_text=xaxis_title)
    fig.update_yaxes(title_text=yaxis_title)
    return fig


def waterfall_chart(x, measure, y, title="", height=420) -> go.Figure:
    """Waterfall chart for growth decomposition."""
    fig = go.Figure(go.Waterfall(
        x=x, measure=measure, y=y,
        connector=dict(line=dict(color="rgba(255,99,71,0.3)")),
        increasing=dict(marker_color=COLORS["primary"]),
        decreasing=dict(marker_color=COLORS["light"]),
        totals=dict(marker_color=COLORS["secondary"]),
        hovertemplate="%{x}: %{y:.4f}<extra></extra>",
    ))
    return _apply_base(fig, title, height)


def gauge_chart(value, reference, title="", min_val=0, max_val=100, height=320) -> go.Figure:
    """Gauge chart for single KPI."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        delta=dict(reference=reference, valueformat=".1f"),
        title=dict(text=title, font=dict(color="#3A1A14", size=14)),
        gauge=dict(
            axis=dict(range=[min_val, max_val], tickcolor="#6B3A2A"),
            bar=dict(color=COLORS["primary"]),
            bgcolor="rgba(255,245,240,0.8)",
            borderwidth=2, bordercolor=COLORS["border"],
            steps=[
                dict(range=[min_val, max_val * 0.5], color=COLORS["lightest"]),
                dict(range=[max_val * 0.5, max_val * 0.8], color=COLORS["light"]),
            ],
            threshold=dict(
                line=dict(color=COLORS["primary"], width=3),
                thickness=0.85, value=reference,
            ),
        ),
        number=dict(font=dict(color="#3A1A14", size=28)),
    ))
    fig.update_layout(**LAYOUT_BASE, height=height)
    return fig


def treemap_chart(labels, parents, values, title="", height=450) -> go.Figure:
    """Treemap chart."""
    fig = go.Figure(go.Treemap(
        labels=labels, parents=parents, values=values,
        marker=dict(colorscale=GRADIENT_SCALE, line=dict(width=2, color="white")),
        hovertemplate="%{label}: %{value:.1f}<extra></extra>",
        textfont=dict(color="#3A1A14"),
    ))
    return _apply_base(fig, title, height)


def stacked_bar_chart(x, y_dict: dict, title="", height=420) -> go.Figure:
    """Stacked bar chart."""
    fig = go.Figure()
    for i, (name, vals) in enumerate(y_dict.items()):
        fig.add_trace(go.Bar(
            x=x, y=vals, name=name,
            marker_color=CHART_SEQUENCE[i % len(CHART_SEQUENCE)],
            hovertemplate=f"{name}: %{{y:.1f}}<extra></extra>",
        ))
    fig.update_layout(barmode="stack")
    return _apply_base(fig, title, height)


def parallel_coordinates(df, dimensions, color_col, title="", height=450) -> go.Figure:
    """Parallel coordinates plot."""
    dims = [
        dict(label=col, values=df[col].tolist(),
             range=[df[col].min(), df[col].max()])
        for col in dimensions
    ]
    fig = go.Figure(go.Parcoords(
        line=dict(
            color=df[color_col],
            colorscale=GRADIENT_SCALE,
            showscale=True,
        ),
        dimensions=dims,
    ))
    return _apply_base(fig, title, height)
