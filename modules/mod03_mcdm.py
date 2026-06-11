"""
modules/mod03_mcdm.py
Module 3 — MCDM (WSM): Xếp hạng 10 ngành kinh tế theo 7 tiêu chí
"""
import numpy as np
import pandas as pd
import streamlit as st

from core import (
    load_sectors, render_ai_panel,
    bar_chart, radar_chart, heatmap, CHART_SEQUENCE, LAYOUT_BASE,
)
import plotly.graph_objects as go

CRITERIA = [
    ("Tăng trưởng",  "growth_rate_2024_pct",   "benefit"),
    ("Năng suất",    "gdp_share_2024_pct",      "benefit"),
    ("Lan tỏa",      "spillover_coef_0_1",      "benefit"),
    ("Xuất khẩu",    "export_billion_USD",      "benefit"),
    ("Việc làm",     "labor_million",           "benefit"),
    ("AI Readiness", "ai_readiness_0_100",      "benefit"),
    ("Rủi ro TĐH",   "automation_risk_pct",     "cost"),
]
CRIT_NAMES  = [c[0] for c in CRITERIA]
CRIT_COLS   = [c[1] for c in CRITERIA]
CRIT_TYPES  = [c[2] for c in CRITERIA]

SCENARIOS = {
    "🎛️ Tùy chỉnh": None,
    "📈 Tăng trưởng": [0.30, 0.25, 0.05, 0.30, 0.05, 0.05, 0.00],
    "🤝 Bao trùm":   [0.05, 0.05, 0.30, 0.00, 0.30, 0.00, 0.30],
}
DEFAULT_W = [0.15, 0.15, 0.20, 0.15, 0.10, 0.20, 0.15]


def normalize(X: np.ndarray, types: list) -> np.ndarray:
    """Min-Max normalization."""
    X_norm = np.zeros_like(X)
    for j, t in enumerate(types):
        mn, mx = X[:, j].min(), X[:, j].max()
        if mx == mn:
            X_norm[:, j] = 1.0
        elif t == "benefit":
            X_norm[:, j] = (X[:, j] - mn) / (mx - mn)
        else:  # cost
            X_norm[:, j] = (mx - X[:, j]) / (mx - mn)
    return X_norm


def wsm_score(X_norm: np.ndarray, weights: list) -> np.ndarray:
    w = np.array(weights)
    return X_norm @ w


def run():
    st.markdown("<h1>🏆 Module 3 — MCDM Xếp Hạng Ngành (WSM)</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>Công thức: <b>Priority<sub>i</sub> = Σ<sub>j</sub> w<sub>j</sub> · x̃<sub>ij</sub></b> "
        "| 10 ngành × 7 tiêu chí, chuẩn hóa Min-Max</p>",
        unsafe_allow_html=True
    )

    sectors = load_sectors()
    sector_names = sectors["sector_name_vi"].tolist()
    sector_en    = sectors["sector_name_en"].tolist()
    X_raw = sectors[CRIT_COLS].values.astype(float)

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 3")
    scenario = st.sidebar.radio("Kịch bản", list(SCENARIOS.keys()), key="m3_scenario")

    if SCENARIOS[scenario] is not None:
        weights = SCENARIOS[scenario]
        st.sidebar.info(f"Dùng trọng số kịch bản '{scenario}'")
    else:
        st.sidebar.markdown("**Trọng số tùy chỉnh (tổng tự động chuẩn hóa):**")
        raw_w = []
        for i, name in enumerate(CRIT_NAMES):
            w = st.sidebar.slider(f"w{i+1} — {name}", 0.0, 1.0, DEFAULT_W[i], 0.01, key=f"m3_w{i}")
            raw_w.append(w)
        total_w = sum(raw_w)
        weights = [w/total_w for w in raw_w] if total_w > 0 else DEFAULT_W

    st.sidebar.markdown(f"**Tổng trọng số:** {sum(weights):.3f}")

    # ── Compute ───────────────────────────────────────────────
    X_norm   = normalize(X_raw, CRIT_TYPES)
    scores   = wsm_score(X_norm, weights)
    rank_idx = np.argsort(scores)[::-1]
    ranked_names  = [sector_names[i] for i in rank_idx]
    ranked_scores = scores[rank_idx]

    # Metrics
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("🥇 Ngành xếp hạng 1", ranked_names[0], f"Score: {ranked_scores[0]:.4f}")
    with c2:
        st.metric("🥈 Ngành xếp hạng 2", ranked_names[1], f"Score: {ranked_scores[1]:.4f}")
    with c3:
        st.metric("📊 Tiêu chí quan trọng nhất",
                  CRIT_NAMES[int(np.argmax(weights))],
                  f"Trọng số: {max(weights):.2f}")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🏅 Xếp hạng", "📡 Radar Top 3", "🔥 Heatmap", "📉 Parallel Coordinates"
    ])

    with tab1:
        st.markdown("#### Xếp hạng tổng hợp WSM tất cả 10 ngành")
        colors = [CHART_SEQUENCE[0] if i == 0 else
                  (CHART_SEQUENCE[2] if i == 1 else
                   (CHART_SEQUENCE[4] if i == 2 else CHART_SEQUENCE[5]))
                  for i in range(len(ranked_names))]
        text_labels = [f"{s:.4f}" for s in ranked_scores]
        fig = bar_chart(ranked_names, ranked_scores.tolist(),
                        title="Điểm ưu tiên WSM theo ngành (chuẩn hóa Min-Max)",
                        colors=colors, text=text_labels, height=420, horizontal=True)
        st.plotly_chart(fig, use_container_width=True)

        # Ranking table
        df_rank = pd.DataFrame({
            "Xếp hạng": range(1, len(ranked_names)+1),
            "Ngành": ranked_names,
            "Điểm WSM": [f"{s:.4f}" for s in ranked_scores],
            "Ngành (EN)": [sector_en[i] for i in rank_idx],
        })
        st.dataframe(df_rank, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("#### Radar chart so sánh Top 3 ngành")
        top3_idx = rank_idx[:3]
        radar_data = {}
        for idx in top3_idx:
            radar_data[sector_names[idx]] = X_norm[idx].tolist()
        fig_radar = radar_chart(CRIT_NAMES, radar_data,
                                 title="So sánh đa tiêu chí Top 3 ngành (chuẩn hóa)", height=480)
        st.plotly_chart(fig_radar, use_container_width=True)

    with tab3:
        st.markdown("#### Heatmap ma trận chuẩn hóa (10 ngành × 7 tiêu chí)")
        fig_hm = heatmap(
            z=X_norm[rank_idx].tolist(),
            x=CRIT_NAMES,
            y=ranked_names,
            title="Ma trận chuẩn hóa Min-Max (0=tệ nhất, 1=tốt nhất)",
            height=480,
        )
        # Annotations
        fig_hm.update_traces(
            text=[[f"{X_norm[rank_idx[i], j]:.2f}" for j in range(7)] for i in range(10)],
            texttemplate="%{text}", textfont_size=9,
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with tab4:
        st.markdown("#### Parallel Coordinates — Top 5 ngành")
        top5_idx  = rank_idx[:5]
        top5_df   = pd.DataFrame(X_norm[top5_idx], columns=CRIT_NAMES)
        top5_df["Ngành"]    = [sector_names[i] for i in top5_idx]
        top5_df["Điểm WSM"] = scores[top5_idx]

        dims = [
            dict(label=col, values=top5_df[col].tolist(), range=[0, 1])
            for col in CRIT_NAMES
        ]
        fig_pc = go.Figure(go.Parcoords(
            line=dict(
                color=top5_df["Điểm WSM"].tolist(),
                colorscale=[[0,"#FFDFD4"],[0.5,"#FF7F50"],[1,"#FF6347"]],
                showscale=True,
                colorbar=dict(title="Điểm WSM"),
            ),
            dimensions=dims,
            labelfont=dict(color="#3A1A14", size=11),
            tickfont=dict(color="#6B3A2A"),
        ))
        fig_pc.update_layout(**{k: v for k, v in LAYOUT_BASE.items() if k not in ["xaxis","yaxis"]},
                              title="Parallel Coordinates Top 5 ngành (chuẩn hóa)",
                              height=420)
        st.plotly_chart(fig_pc, use_container_width=True)

        # Weight distribution
        st.markdown("#### Phân phối trọng số hiện tại")
        fig_w = bar_chart(CRIT_NAMES, weights,
                          title="Trọng số w theo tiêu chí",
                          colors=CHART_SEQUENCE[:7], height=280)
        st.plotly_chart(fig_w, use_container_width=True)

    # ── AI Panel ──────────────────────────────────────────────
    summary = (
        f"Kịch bản: {scenario} | Trọng số: {dict(zip(CRIT_NAMES, [f'{w:.2f}' for w in weights]))}\n"
        f"Top 3: 1. {ranked_names[0]} ({ranked_scores[0]:.4f}), "
        f"2. {ranked_names[1]} ({ranked_scores[1]:.4f}), "
        f"3. {ranked_names[2]} ({ranked_scores[2]:.4f})\n"
        f"Ngành xếp cuối: {ranked_names[-1]} ({ranked_scores[-1]:.4f})\n"
        f"Tiêu chí ưu tiên cao nhất: {CRIT_NAMES[int(np.argmax(weights))]} (w={max(weights):.2f})"
    )
    render_ai_panel("M3 — MCDM Xếp hạng ngành (WSM)", summary)
