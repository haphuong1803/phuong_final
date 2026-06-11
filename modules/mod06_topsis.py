"""
modules/mod06_topsis.py
Module 6 — TOPSIS: Xếp hạng 6 vùng kinh tế theo 8 tiêu chí
"""
import numpy as np
import pandas as pd
import streamlit as st

from core import (
    load_regions, render_ai_panel,
    bar_chart, heatmap, CHART_SEQUENCE, LAYOUT_BASE,
)
import plotly.graph_objects as go

CRITERIA = [
    ("GRDP/người",   "grdp_per_capita_million_VND", "benefit", 0.10),
    ("FDI",          "fdi_registered_billion_USD",  "benefit", 0.10),
    ("Digital Index","digital_index_0_100",          "benefit", 0.15),
    ("AI Readiness", "ai_readiness_0_100",           "benefit", 0.20),
    ("LĐ đào tạo",   "trained_labor_pct",            "benefit", 0.15),
    ("R&D",          "rd_intensity_pct",             "benefit", 0.15),
    ("Internet",     "internet_penetration_pct",     "benefit", 0.05),
    ("Gini (cost)",  "gini_coef",                    "cost",    0.10),
]
CRIT_NAMES   = [c[0] for c in CRITERIA]
CRIT_COLS    = [c[1] for c in CRITERIA]
CRIT_TYPES   = [c[2] for c in CRITERIA]
EXPERT_W     = [c[3] for c in CRITERIA]


def entropy_weights(X: np.ndarray) -> np.ndarray:
    """Compute entropy-based objective weights."""
    X_pos = X + 1e-10
    X_norm = X_pos / X_pos.sum(axis=0)
    k = 1 / np.log(X_norm.shape[0])
    E = -k * (X_norm * np.log(X_norm + 1e-12)).sum(axis=0)
    d = 1 - E
    return d / d.sum()


def topsis(X: np.ndarray, weights: np.ndarray, types: list):
    """TOPSIS 5-step procedure."""
    # Step 1: Vector normalization
    norms = np.sqrt((X**2).sum(axis=0))
    norms[norms == 0] = 1
    R = X / norms

    # Step 2: Weighted matrix
    V = R * weights

    # Step 3: Ideal / Anti-ideal
    A_pos = np.array([V[:, j].max() if t == "benefit" else V[:, j].min()
                       for j, t in enumerate(types)])
    A_neg = np.array([V[:, j].min() if t == "benefit" else V[:, j].max()
                       for j, t in enumerate(types)])

    # Step 4: Distances
    S_pos = np.sqrt(((V - A_pos)**2).sum(axis=1))
    S_neg = np.sqrt(((V - A_neg)**2).sum(axis=1))

    # Step 5: Closeness coefficient
    C_star = S_neg / (S_pos + S_neg + 1e-12)
    return C_star, S_pos, S_neg


def run():
    st.markdown("<h1>⚖️ Module 6 — TOPSIS Xếp Hạng Vùng Kinh Tế</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>Quy trình 5 bước: Chuẩn hóa vector → Ma trận trọng số → "
        "Ideal/Anti-ideal → Khoảng cách → <b>C* = S⁻/(S*+S⁻)</b></p>",
        unsafe_allow_html=True
    )

    regions = load_regions()
    region_names = regions["region_name_vi"].tolist()
    X_raw = regions[CRIT_COLS].values.astype(float)
    n = len(regions)

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 6")
    weight_mode = st.sidebar.radio(
        "Bộ trọng số",
        ["🎓 Chuyên gia", "📊 Entropy (khách quan)", "🎛️ Tùy chỉnh"],
        key="m6_wmode"
    )

    if weight_mode == "🎓 Chuyên gia":
        weights = np.array(EXPERT_W)
    elif weight_mode == "📊 Entropy (khách quan)":
        weights = entropy_weights(X_raw)
    else:
        raw_w = []
        for i, name in enumerate(CRIT_NAMES):
            w = st.sidebar.slider(f"w{i+1} — {name}", 0.0, 1.0, EXPERT_W[i], 0.01,
                                   key=f"m6_w{i}")
            raw_w.append(w)
        s = sum(raw_w)
        weights = np.array([w/s for w in raw_w]) if s > 0 else np.array(EXPERT_W)

    # ── Compute TOPSIS ────────────────────────────────────────
    C_expert  = topsis(X_raw, np.array(EXPERT_W), CRIT_TYPES)[0]
    C_entropy = topsis(X_raw, entropy_weights(X_raw), CRIT_TYPES)[0]
    C_star, S_pos, S_neg = topsis(X_raw, weights, CRIT_TYPES)

    rank_idx = np.argsort(C_star)[::-1]
    ranked_names  = [region_names[i] for i in rank_idx]
    ranked_C      = C_star[rank_idx]

    # Metrics
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("🥇 Vùng xếp hạng 1", ranked_names[0], f"C* = {ranked_C[0]:.4f}")
    with c2:
        st.metric("🥈 Vùng xếp hạng 2", ranked_names[1], f"C* = {ranked_C[1]:.4f}")
    with c3:
        st.metric("📐 Phương pháp trọng số", weight_mode.split(" ")[1],
                  f"Tiêu chí quan trọng: {CRIT_NAMES[int(np.argmax(weights))]}")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "🏅 Xếp hạng & Bubble", "📈 Slope chart (2 bộ trọng số)", "📊 Phân phối trọng số"
    ])

    with tab1:
        col_l, col_r = st.columns([1.2, 1])

        with col_l:
            st.markdown("#### Xếp hạng TOPSIS (C* coefficient)")
            fig = bar_chart(
                ranked_names, ranked_C.tolist(),
                title="Chỉ số C* — Gần lý tưởng nhất = tốt nhất",
                colors=[CHART_SEQUENCE[0] if i == 0 else CHART_SEQUENCE[2] if i == 1
                        else CHART_SEQUENCE[4] if i == 2 else CHART_SEQUENCE[5]
                        for i in range(n)],
                text=[f"{c:.4f}" for c in ranked_C], height=380, horizontal=True,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            st.markdown("#### Bubble Chart: C* vs GRDP/người")
            grdp_pc = regions["grdp_per_capita_million_VND"].values
            fdi_vals = regions["fdi_registered_billion_USD"].values
            # Bubble size = FDI
            size_scaled = [max(15, min(80, v * 2.5)) for v in fdi_vals]

            fig_bubble = go.Figure(go.Scatter(
                x=grdp_pc, y=C_star,
                mode="markers+text",
                text=region_names,
                textposition="top center",
                textfont=dict(size=9, color="#3A1A14"),
                marker=dict(
                    size=size_scaled,
                    color=C_star,
                    colorscale=[[0,"#FFDFD4"],[0.5,"#FF7F50"],[1,"#FF6347"]],
                    showscale=True,
                    colorbar=dict(title="C*"),
                    line=dict(width=1, color="white"),
                ),
                hovertemplate="%{text}<br>GRDP/người=%{x:.0f}M VND<br>C*=%{y:.4f}<extra></extra>",
            ))
            fig_bubble.update_layout(**LAYOUT_BASE,
                                      title="Bubble: C* vs GRDP/người (size=FDI)",
                                      xaxis_title="GRDP/người (Triệu VND)",
                                      yaxis_title="C* (Closeness)",
                                      height=380)
            st.plotly_chart(fig_bubble, use_container_width=True)

        # Ranking table
        df_rank = pd.DataFrame({
            "Xếp hạng": range(1, n+1),
            "Vùng": ranked_names,
            "C* (TOPSIS)": [f"{c:.4f}" for c in ranked_C],
            "S+ (từ ideal)": [f"{S_pos[i]:.4f}" for i in rank_idx],
            "S- (từ anti-ideal)": [f"{S_neg[i]:.4f}" for i in rank_idx],
        })
        st.dataframe(df_rank, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("#### Slope Chart: So sánh xếp hạng Tùy chọn (hiện tại) vs Entropy weights")
        rank_expert  = np.argsort(C_star)[::-1]
        rank_entropy = np.argsort(C_entropy)[::-1]

        pos_expert  = {region_names[i]: r+1 for r, i in enumerate(rank_expert)}
        pos_entropy = {region_names[i]: r+1 for r, i in enumerate(rank_entropy)}

        fig_slope = go.Figure()
        for idx, name in enumerate(region_names):
            c = CHART_SEQUENCE[idx % len(CHART_SEQUENCE)]
            fig_slope.add_trace(go.Scatter(
                x=["Tùy chọn", "Entropy"],
                y=[pos_expert[name], pos_entropy[name]],
                mode="lines+markers+text",
                name=name,
                line=dict(color=c, width=2),
                marker=dict(size=10, color=c),
                text=[f"#{pos_expert[name]}", f"#{pos_entropy[name]}"],
                textposition=["middle left", "middle right"],
                textfont=dict(size=10),
            ))
        fig_slope.update_layout(**LAYOUT_BASE)
        fig_slope.update_layout(
            title="Slope Chart: Thay đổi xếp hạng theo bộ trọng số",
            height=420
        )
        fig_slope.update_yaxes(
            autorange="reversed",
            title_text="Xếp hạng (1=tốt nhất)",
            dtick=1,
            gridcolor="rgba(255,159,124,0.25)"
        )
        st.plotly_chart(fig_slope, use_container_width=True)

    with tab3:
        st.markdown("#### Phân phối trọng số: Tùy chọn (hiện tại) vs Entropy")
        fig_w = go.Figure()
        fig_w.add_trace(go.Bar(
            x=CRIT_NAMES, y=weights.tolist(),
            name="Trọng số tùy chọn",
            marker_color=CHART_SEQUENCE[0],
            text=[f"{w:.2f}" for w in weights], textposition="auto",
        ))
        ew = entropy_weights(X_raw)
        fig_w.add_trace(go.Bar(
            x=CRIT_NAMES, y=ew.tolist(),
            name="Trọng số Entropy",
            marker_color=CHART_SEQUENCE[1],
            text=[f"{w:.2f}" for w in ew], textposition="auto",
        ))
        fig_w.update_layout(**LAYOUT_BASE, barmode="group",
                             title="So sánh phân phối trọng số", height=380)
        st.plotly_chart(fig_w, use_container_width=True)

        df_w = pd.DataFrame({
            "Tiêu chí": CRIT_NAMES,
            "Loại": CRIT_TYPES,
            "Trọng số tùy chọn": [f"{w:.3f}" for w in weights],
            "Trọng số Entropy": [f"{w:.3f}" for w in ew],
            "Chênh lệch": [f"{abs(w1-w2):.3f}" for w1, w2 in zip(weights, ew)],
        })
        st.dataframe(df_w, use_container_width=True, hide_index=True)

    # ── AI Panel ──────────────────────────────────────────────
    ew = entropy_weights(X_raw)
    summary = (
        f"Phương pháp trọng số: {weight_mode}\n"
        f"Top 3 vùng: {ranked_names[0]} (C*={ranked_C[0]:.4f}), "
        f"{ranked_names[1]} (C*={ranked_C[1]:.4f}), {ranked_names[2]} (C*={ranked_C[2]:.4f})\n"
        f"Vùng thấp nhất: {ranked_names[-1]} (C*={ranked_C[-1]:.4f})\n"
        f"Entropy weights top 3: {dict(sorted(dict(zip(CRIT_NAMES, ew.tolist())).items(), key=lambda x: -x[1])[:3])}"
    )
    render_ai_panel("M6 — TOPSIS Xếp hạng vùng", summary)
