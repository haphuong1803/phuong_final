"""
modules/mod05_mip_knapsack.py
Module 5 — MIP Knapsack: Chọn danh mục 15 dự án chiến lược
"""
import numpy as np
import pandas as pd
import streamlit as st
import pulp

from core import render_ai_panel, bar_chart, CHART_SEQUENCE, LAYOUT_BASE
import plotly.graph_objects as go

# ── Project Data ──────────────────────────────────────────────
PROJECTS = [
    {"id":1,  "name":"Trung tâm dữ liệu Hòa Lạc",    "sector":"Hạ tầng",    "cost":12000, "benefit":21500, "cost_2y":8500},
    {"id":2,  "name":"Trung tâm dữ liệu phía Nam",   "sector":"Hạ tầng",    "cost":11500, "benefit":20800, "cost_2y":7500},
    {"id":3,  "name":"5G toàn quốc",                  "sector":"Hạ tầng",    "cost":18000, "benefit":32500, "cost_2y":12000},
    {"id":4,  "name":"VNeID 2.0",                      "sector":"CP số",      "cost":4500,  "benefit":9200,  "cost_2y":3500},
    {"id":5,  "name":"Cổng DV công v3",                "sector":"CP số",      "cost":3200,  "benefit":6800,  "cost_2y":2500},
    {"id":6,  "name":"Y tế số",                        "sector":"Y tế",       "cost":5800,  "benefit":11400, "cost_2y":4000},
    {"id":7,  "name":"Giáo dục số K-12",               "sector":"Giáo dục",   "cost":6500,  "benefit":12200, "cost_2y":4500},
    {"id":8,  "name":"AI quốc gia + supercomputing",   "sector":"AI",         "cost":15000, "benefit":28500, "cost_2y":9000},
    {"id":9,  "name":"Fintech sandbox",                "sector":"Tài chính",  "cost":2500,  "benefit":5800,  "cost_2y":1800},
    {"id":10, "name":"Logistics thông minh",            "sector":"Logistics",  "cost":7200,  "benefit":13800, "cost_2y":5000},
    {"id":11, "name":"Nông nghiệp số ĐBSCL",           "sector":"Nông nghiệp","cost":4800,  "benefit":8500,  "cost_2y":3500},
    {"id":12, "name":"Đào tạo 50k kỹ sư AI",           "sector":"Nhân lực",   "cost":8500,  "benefit":16200, "cost_2y":5500},
    {"id":13, "name":"Khu CN bán dẫn BB-BG",           "sector":"Bán dẫn",    "cost":20000, "benefit":35000, "cost_2y":13000},
    {"id":14, "name":"An ninh mạng SOC",               "sector":"An ninh",    "cost":3800,  "benefit":7500,  "cost_2y":2800},
    {"id":15, "name":"Open Data quốc gia",             "sector":"Dữ liệu",    "cost":1500,  "benefit":3800,  "cost_2y":1200},
]

PROB_MAP = {
    "Hạ tầng": 0.85, "CP số": 0.75, "AI": 0.65, "Bán dẫn": 0.65,
    "Y tế": 0.80, "Giáo dục": 0.80, "Tài chính": 0.80,
    "Logistics": 0.80, "Nông nghiệp": 0.80, "Nhân lực": 0.80,
    "An ninh": 0.80, "Dữ liệu": 0.80,
}


def solve_mip(budget_5y, budget_2y, force_p1_p2, force_p14,
              use_expected, min_proj, max_proj):
    """Solve MIP Knapsack and return results."""
    n = len(PROJECTS)
    probs = [PROB_MAP[p["sector"]] for p in PROJECTS]

    prob = pulp.LpProblem("MIP_Knapsack", pulp.LpMaximize)
    y = [pulp.LpVariable(f"y{i+1}", cat="Binary") for i in range(n)]

    # Objective
    if use_expected:
        prob += pulp.lpSum(probs[i] * PROJECTS[i]["benefit"] * y[i] for i in range(n))
    else:
        prob += pulp.lpSum(PROJECTS[i]["benefit"] * y[i] for i in range(n))

    # C1: 5-year budget
    prob += pulp.lpSum(PROJECTS[i]["cost"] * y[i] for i in range(n)) <= budget_5y, "C1_Budget5y"
    # C2: 2-year budget
    prob += pulp.lpSum(PROJECTS[i]["cost_2y"] * y[i] for i in range(n)) <= budget_2y, "C2_Budget2y"
    # C3: P1 XOR P2 (unless force both)
    if force_p1_p2:
        prob += y[0] == 1; prob += y[1] == 1
    else:
        prob += y[0] + y[1] <= 1, "C3_P1xorP2"
    # C4: P8 requires P12 (AI needs training)
    prob += y[7] <= y[11], "C4_AI_needs_HR"
    # C5: P13 requires P12 (Semiconductor needs training)
    prob += y[12] <= y[11], "C5_Semi_needs_HR"
    # C6: At least 1 CP số (P4 or P5)
    prob += y[3] + y[4] >= 1, "C6_CP_so"
    if force_p14:
        prob += y[13] == 1, "C6_P14"
    # C7: min/max number of projects
    prob += pulp.lpSum(y) >= min_proj, "C7_MinProj"
    prob += pulp.lpSum(y) <= max_proj, "C7_MaxProj"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if prob.status != 1:
        return None

    selected = [i for i in range(n) if pulp.value(y[i]) > 0.5]
    obj = pulp.value(prob.objective)
    total_cost = sum(PROJECTS[i]["cost"] for i in selected)
    total_cost_2y = sum(PROJECTS[i]["cost_2y"] for i in selected)

    return {
        "selected": selected,
        "Z": obj,
        "total_cost": total_cost,
        "total_cost_2y": total_cost_2y,
        "n_selected": len(selected),
    }


def run():
    st.markdown("<h1>🎯 Module 5 — MIP Knapsack: Danh Mục Dự Án Chiến Lược</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>Hàm mục tiêu: <b>max Σ B<sub>i</sub>·y<sub>i</sub></b> "
        "| y ∈ {0,1} | 15 dự án | 7 nhóm ràng buộc</p>",
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 5")
    budget_5y   = st.sidebar.number_input("Ngân sách 5 năm (tỷ VND)", 50000, 150000, 80000, 5000, key="m5_b5")
    budget_2y   = st.sidebar.number_input("Ngân sách 2 năm đầu (tỷ VND)", 20000, 80000, 40000, 2000, key="m5_b2")
    min_proj    = st.sidebar.slider("Số dự án tối thiểu", 3, 10, 5, 1, key="m5_mn")
    max_proj    = st.sidebar.slider("Số dự án tối đa", 5, 15, 12, 1, key="m5_mx")
    force_p1_p2 = st.sidebar.checkbox("Bắt buộc cả P1 và P2", value=False, key="m5_p12")
    force_p14   = st.sidebar.checkbox("Bắt buộc P14 (An ninh mạng)", value=False, key="m5_p14")
    use_expected= st.sidebar.checkbox("Dùng NPV kỳ vọng (xác suất)", value=False, key="m5_exp")

    # ── Solve ─────────────────────────────────────────────────
    result = solve_mip(budget_5y, budget_2y, force_p1_p2, force_p14,
                       use_expected, min_proj, max_proj)

    if result is None:
        st.error("❌ Không có nghiệm tối ưu. Vui lòng điều chỉnh tham số.")
        return

    sel = result["selected"]
    sel_projects  = [PROJECTS[i] for i in sel]
    rej_projects  = [PROJECTS[i] for i in range(len(PROJECTS)) if i not in sel]

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("✅ Dự án được chọn", f"{result['n_selected']}/15")
    with c2:
        st.metric("💰 Tổng lợi ích NPV", f"{result['Z']/1000:.0f} nghìn tỷ")
    with c3:
        st.metric("💸 Chi phí 5 năm", f"{result['total_cost']/1000:.0f} nghìn tỷ",
                  f"/{budget_5y/1000:.0f} nghìn tỷ budget")
    with c4:
        roi = (result["Z"] - result["total_cost"]) / result["total_cost"] * 100
        st.metric("📈 ROI tổng danh mục", f"{roi:.1f}%")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Danh mục", "📊 Waterfall lợi ích", "🕸️ Network graph", "📊 ROI theo lĩnh vực"
    ])

    with tab1:
        col_l, col_r = st.columns([1.3, 1])
        with col_l:
            st.markdown(f"#### ✅ Dự án được chọn ({len(sel_projects)})")
            df_sel = pd.DataFrame([{
                "ID": f"P{p['id']}",
                "Dự án": p["name"],
                "Lĩnh vực": p["sector"],
                "Chi phí (tỷ)": f"{p['cost']:,}",
                "NPV (tỷ)": f"{p['benefit']:,}",
                "ROI": f"{(p['benefit']-p['cost'])/p['cost']*100:.0f}%",
            } for p in sel_projects])
            st.dataframe(df_sel, use_container_width=True, hide_index=True)

        with col_r:
            st.markdown(f"#### ❌ Dự án bị loại ({len(rej_projects)})")
            df_rej = pd.DataFrame([{
                "ID": f"P{p['id']}",
                "Dự án": p["name"],
                "Chi phí (tỷ)": f"{p['cost']:,}",
            } for p in rej_projects])
            st.dataframe(df_rej, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("#### Waterfall lợi ích tích lũy theo dự án")
        # Sort selected by benefit desc
        sel_sorted = sorted(sel_projects, key=lambda p: p["benefit"], reverse=True)
        x_wf = [f"P{p['id']}" for p in sel_sorted] + ["TOTAL"]
        y_wf = [p["benefit"] for p in sel_sorted] + [0]
        measure = ["relative"] * len(sel_sorted) + ["total"]

        fig_wf = go.Figure(go.Waterfall(
            x=x_wf, measure=measure, y=y_wf,
            connector=dict(line=dict(color="rgba(255,99,71,0.3)")),
            increasing=dict(marker_color=CHART_SEQUENCE[0]),
            totals=dict(marker_color=CHART_SEQUENCE[2]),
            text=[f"{v/1000:.1f}k" for v in y_wf],
            textposition="outside",
            hovertemplate="%{x}: %{y:,.0f} tỷ<extra></extra>",
        ))
        fig_wf.update_layout(**LAYOUT_BASE,
                              title="Lợi ích NPV tích lũy theo dự án (tỷ VND)", height=420)
        st.plotly_chart(fig_wf, use_container_width=True)

    with tab3:
        st.markdown("#### Network graph quan hệ dự án")
        # Nodes: all projects, color by selected
        node_x, node_y, node_text, node_colors = [], [], [], []
        import math
        n_all = len(PROJECTS)
        for i, p in enumerate(PROJECTS):
            angle = 2 * math.pi * i / n_all
            node_x.append(math.cos(angle))
            node_y.append(math.sin(angle))
            node_text.append(f"P{p['id']}: {p['name'][:20]}")
            node_colors.append(CHART_SEQUENCE[0] if i in sel else CHART_SEQUENCE[1])

        # Edges: precedence constraints
        edges = [(7, 11), (12, 11), (0, 1)]  # P8→P12, P13→P12, P1-P2 mutual
        edge_x, edge_y = [], []
        for (a, b) in edges:
            edge_x += [node_x[a], node_x[b], None]
            edge_y += [node_y[a], node_y[b], None]

        fig_net = go.Figure()
        fig_net.add_trace(go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line=dict(color="#FF9F7C", width=1.5, dash="dot"),
            hoverinfo="none", showlegend=False,
        ))
        fig_net.add_trace(go.Scatter(
            x=node_x, y=node_y, mode="markers+text",
            text=[f"P{p['id']}" for p in PROJECTS],
            textposition="top center",
            marker=dict(size=16, color=node_colors, line=dict(width=2, color="white")),
            hovertext=node_text, hoverinfo="text",
            name="Dự án",
        ))
        # Legend
        fig_net.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                                      marker=dict(size=12, color=CHART_SEQUENCE[0]),
                                      name="✅ Được chọn"))
        fig_net.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                                      marker=dict(size=12, color=CHART_SEQUENCE[1]),
                                      name="❌ Bị loại"))
        fig_net.update_layout(**LAYOUT_BASE)
        fig_net.update_layout(
            title="Network quan hệ & ràng buộc dự án",
            height=500
        )
        fig_net.update_xaxes(showgrid=False, zeroline=False, showticklabels=False)
        fig_net.update_yaxes(showgrid=False, zeroline=False, showticklabels=False)
        st.plotly_chart(fig_net, use_container_width=True)

    with tab4:
        st.markdown("#### ROI theo lĩnh vực")
        sectors_agg = {}
        for p in sel_projects:
            s = p["sector"]
            if s not in sectors_agg:
                sectors_agg[s] = {"cost": 0, "benefit": 0, "n": 0}
            sectors_agg[s]["cost"] += p["cost"]
            sectors_agg[s]["benefit"] += p["benefit"]
            sectors_agg[s]["n"] += 1

        sector_names = list(sectors_agg.keys())
        roi_vals     = [(sectors_agg[s]["benefit"] - sectors_agg[s]["cost"]) /
                         sectors_agg[s]["cost"] * 100 for s in sector_names]
        n_vals       = [sectors_agg[s]["n"] for s in sector_names]

        fig_roi = bar_chart(
            sector_names, roi_vals,
            title="ROI (%) theo lĩnh vực dự án được chọn",
            colors=CHART_SEQUENCE[:len(sector_names)],
            text=[f"{r:.0f}%" for r in roi_vals], height=380
        )
        st.plotly_chart(fig_roi, use_container_width=True)

        df_sector = pd.DataFrame({
            "Lĩnh vực": sector_names,
            "Số dự án": n_vals,
            "Chi phí (tỷ)": [f"{sectors_agg[s]['cost']:,}" for s in sector_names],
            "Lợi ích (tỷ)": [f"{sectors_agg[s]['benefit']:,}" for s in sector_names],
            "ROI": [f"{r:.0f}%" for r in roi_vals],
        })
        st.dataframe(df_sector, use_container_width=True, hide_index=True)

    # ── AI Panel ──────────────────────────────────────────────
    sel_names = [p["name"] for p in sel_projects]
    summary = (
        f"Ngân sách 5Y={budget_5y/1000:.0f}k tỷ, 2Y={budget_2y/1000:.0f}k tỷ\n"
        f"Chọn {len(sel_projects)}/15 dự án: {', '.join(sel_names)}\n"
        f"Tổng lợi ích NPV={result['Z']/1000:.0f}k tỷ, Chi phí={result['total_cost']/1000:.0f}k tỷ\n"
        f"ROI tổng={roi:.1f}%, Mode={'Kỳ vọng' if use_expected else 'Tất định'}\n"
        f"Dự án bị loại: {', '.join([p['name'] for p in rej_projects[:3]])}"
    )
    render_ai_panel("M5 — MIP Knapsack Danh mục dự án", summary)
