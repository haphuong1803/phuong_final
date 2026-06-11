"""
modules/mod09_labor.py
Module 9 — Mô phỏng Lao động (NetJob): LP tối ưu đầu tư AI & đào tạo nhân lực
"""
import numpy as np
import pandas as pd
import streamlit as st
import pulp

from core import render_ai_panel, bar_chart, stacked_bar_chart, CHART_SEQUENCE, LAYOUT_BASE
import plotly.graph_objects as go

# ── 8 Sectors (excluding Mining and Healthcare) ───────────────
SECTORS = [
    {"name": "Nông-Lâm-TS",     "labor": 13.2, "risk": 0.18, "a1": 8.5,  "b1": 45, "c1": 5.2,  "d1": 50},
    {"name": "CN CBCT",          "labor": 11.5, "risk": 0.42, "a1": 32.5, "b1": 28, "c1": 62.4, "d1": 32},
    {"name": "Xây dựng",         "labor": 4.8,  "risk": 0.25, "a1": 12.8, "b1": 35, "c1": 18.5, "d1": 42},
    {"name": "Bán buôn-Bán lẻ",  "labor": 7.8,  "risk": 0.38, "a1": 22.4, "b1": 32, "c1": 48.2, "d1": 38},
    {"name": "Tài chính-NH",     "labor": 0.55, "risk": 0.52, "a1": 45.8, "b1": 22, "c1": 72.5, "d1": 26},
    {"name": "Logistics",        "labor": 1.95, "risk": 0.35, "a1": 28.5, "b1": 30, "c1": 42.8, "d1": 36},
    {"name": "CNTT",             "labor": 0.62, "risk": 0.28, "a1": 62.5, "b1": 20, "c1": 32.5, "d1": 24},
    {"name": "Giáo dục",         "labor": 2.15, "risk": 0.22, "a1": 18.5, "b1": 55, "c1": 12.5, "d1": 62},
]
N = len(SECTORS)
SECTOR_NAMES = [s["name"] for s in SECTORS]


def solve_labor_lp(budget, min_pct=0.03, max_pct=0.25):
    """Solve labor LP: max Σ NetJob_i."""
    prob = pulp.LpProblem("NetJob_LP", pulp.LpMaximize)
    xAI = [pulp.LpVariable(f"xAI{i}", lowBound=0) for i in range(N)]
    xH  = [pulp.LpVariable(f"xH{i}",  lowBound=0) for i in range(N)]

    # NetJob components
    NewJob      = [SECTORS[i]["a1"] * xAI[i] for i in range(N)]
    Upgrade     = [SECTORS[i]["b1"] * xH[i]  for i in range(N)]
    Displaced   = [SECTORS[i]["c1"] * SECTORS[i]["risk"] * xAI[i] for i in range(N)]
    RetrainCap  = [SECTORS[i]["d1"] * xH[i]  for i in range(N)]
    NetJob      = [NewJob[i] + Upgrade[i] - Displaced[i] for i in range(N)]

    # Objective
    prob += pulp.lpSum(NetJob)

    # Budget
    prob += pulp.lpSum([xAI[i] + xH[i] for i in range(N)]) <= budget, "C_Budget"

    for i in range(N):
        # NetJob >= 0
        prob += NetJob[i] >= 0, f"C_NetJob_{i}"
        # Displaced <= RetrainCap
        prob += Displaced[i] <= RetrainCap[i], f"C_Retrain_{i}"
        # Allocation bounds (3%-25% of budget)
        prob += xAI[i] + xH[i] >= min_pct * budget, f"C_Min_{i}"
        prob += xAI[i] + xH[i] <= max_pct * budget, f"C_Max_{i}"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if prob.status != 1:
        return None

    xAI_vals = [pulp.value(xi) for xi in xAI]
    xH_vals  = [pulp.value(xi) for xi in xH]

    results = []
    for i in range(N):
        new  = SECTORS[i]["a1"] * xAI_vals[i]
        upg  = SECTORS[i]["b1"] * xH_vals[i]
        dis  = SECTORS[i]["c1"] * SECTORS[i]["risk"] * xAI_vals[i]
        ret  = SECTORS[i]["d1"] * xH_vals[i]
        net  = new + upg - dis
        results.append({
            "sector":  SECTOR_NAMES[i],
            "xAI":     xAI_vals[i],
            "xH":      xH_vals[i],
            "NewJob":  new,
            "Upgrade": upg,
            "Displaced": dis,
            "RetrainCap": ret,
            "NetJob":  net,
        })

    obj = pulp.value(prob.objective)
    return {"results": results, "Z": obj}


def run():
    st.markdown("<h1>👷 Module 9 — Mô Phỏng Lao Động (NetJob LP)</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>Mô hình: <b>NetJob = NewJob + Upgrade - Displaced</b> "
        "| LP tối đa hóa việc làm ròng trên 8 ngành</p>",
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 9")
    budget  = st.sidebar.number_input("Ngân sách (tỷ VND)", 10000, 60000, 30000, 5000, key="m9_b")
    min_pct = st.sidebar.slider("Sàn / ngành (% budget)", 0.01, 0.10, 0.03, 0.01, key="m9_mn")
    max_pct = st.sidebar.slider("Trần / ngành (% budget)", 0.10, 0.40, 0.25, 0.05, key="m9_mx")

    # ── Solve ─────────────────────────────────────────────────
    result = solve_labor_lp(budget, min_pct, max_pct)
    if result is None:
        st.error("❌ Không có nghiệm tối ưu. Vui lòng điều chỉnh tham số.")
        return

    res_list = result["results"]
    Z_opt    = result["Z"]

    total_new  = sum(r["NewJob"] for r in res_list)
    total_upg  = sum(r["Upgrade"] for r in res_list)
    total_dis  = sum(r["Displaced"] for r in res_list)
    total_net  = sum(r["NetJob"] for r in res_list)

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("✅ NetJob tổng", f"{total_net/1000:.0f}k việc làm")
    with c2:
        st.metric("🆕 NewJob (tạo mới)", f"{total_new/1000:.0f}k")
    with c3:
        st.metric("📉 Displaced (bị thay thế)", f"{total_dis/1000:.0f}k")
    with c4:
        st.metric("🎓 Upgrade (nâng cấp)", f"{total_upg/1000:.0f}k")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 NetJob theo ngành", "🔀 Sankey", "🏭 Phân tích CN CBCT", "📉 Job Polarization"
    ])

    with tab1:
        st.markdown("#### Stacked bar: NewJob, Upgrade, Displaced theo ngành")
        net_vals = [r["NetJob"] for r in res_list]
        new_vals = [r["NewJob"] for r in res_list]
        upg_vals = [r["Upgrade"] for r in res_list]
        dis_vals = [-r["Displaced"] for r in res_list]  # negative for visual

        fig = go.Figure()
        fig.add_trace(go.Bar(x=SECTOR_NAMES, y=new_vals, name="🆕 NewJob (AI)",
                              marker_color=CHART_SEQUENCE[0]))
        fig.add_trace(go.Bar(x=SECTOR_NAMES, y=upg_vals, name="🎓 Upgrade (HR)",
                              marker_color=CHART_SEQUENCE[2]))
        fig.add_trace(go.Bar(x=SECTOR_NAMES, y=dis_vals, name="📉 Displaced (−)",
                              marker_color=CHART_SEQUENCE[1]))
        fig.update_layout(**LAYOUT_BASE, barmode="relative",
                           title="NetJob theo ngành (nghìn việc làm)", height=420)
        st.plotly_chart(fig, use_container_width=True)

        df_res = pd.DataFrame(res_list)
        df_show = df_res[["sector","xAI","xH","NewJob","Upgrade","Displaced","NetJob"]].copy()
        df_show.columns = ["Ngành","x_AI(tỷ)","x_H(tỷ)","NewJob","Upgrade","Displaced","NetJob"]
        for c in ["x_AI(tỷ)","x_H(tỷ)","NewJob","Upgrade","Displaced","NetJob"]:
            df_show[c] = df_show[c].apply(lambda v: f"{v:,.0f}")
        st.dataframe(df_show, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("#### Sankey — Dịch chuyển lao động Top 3 ngành rủi ro cao")
        high_risk_idx = sorted(range(N), key=lambda i: SECTORS[i]["risk"], reverse=True)[:3]
        top3 = [res_list[i] for i in high_risk_idx]
        top3_names = [SECTOR_NAMES[i] for i in high_risk_idx]

        label  = top3_names + ["Việc làm mới", "Đào tạo lại", "Thất nghiệp"]
        source = []
        target = []
        value  = []

        for k, (idx, r) in enumerate(zip(high_risk_idx, top3)):
            source += [k, k, k]
            target += [N, N+1, N+2]
            value  += [r["NewJob"], r["RetrainCap"], max(r["Displaced"]-r["RetrainCap"], 0)]

        fig_sankey = go.Figure(go.Sankey(
            node=dict(
                label=label,
                color=CHART_SEQUENCE[:len(label)],
                pad=15, thickness=20,
            ),
            link=dict(source=source, target=target, value=value,
                       color=[f"rgba({int(CHART_SEQUENCE[i%6].lstrip('#')[0:2],16)}, {int(CHART_SEQUENCE[i%6].lstrip('#')[2:4],16)}, {int(CHART_SEQUENCE[i%6].lstrip('#')[4:6],16)}, 0.5)" for i in range(len(source))]),
        ))
        fig_sankey.update_layout(**{k:v for k,v in LAYOUT_BASE.items() if k not in ["xaxis","yaxis"]},
                                   title="Sankey: Luồng lao động Top 3 ngành rủi ro cao",
                                   height=450)
        st.plotly_chart(fig_sankey, use_container_width=True)

    with tab3:
        st.markdown("#### Phân tích sâu: CN Chế biến chế tạo (CBCT)")
        cbct = res_list[1]  # index 1 = CN CBCT
        s = SECTORS[1]

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div style='background:rgba(255,223,212,0.85); border-radius:12px;
                        padding:1.2rem; border:1px solid #FF9F7C;'>
            <b>🏭 CN Chế biến chế tạo</b><br>
            <ul style='color:#3A1A14; margin:0.5rem 0;'>
            <li>Lao động: {s['labor']}M người</li>
            <li>Rủi ro tự động hóa: {s['risk']*100:.0f}%</li>
            <li>Đầu tư AI: {cbct['xAI']:,.0f} tỷ</li>
            <li>Đầu tư đào tạo: {cbct['xH']:,.0f} tỷ</li>
            <li>Việc làm mới: {cbct['NewJob']:,.0f}</li>
            <li>Nâng cấp: {cbct['Upgrade']:,.0f}</li>
            <li>Bị thay thế: {cbct['Displaced']:,.0f}</li>
            <li>Năng lực đào tạo lại: {cbct['RetrainCap']:,.0f}</li>
            <li><b>NetJob: {cbct['NetJob']:+,.0f}</b></li>
            </ul>
            </div>""", unsafe_allow_html=True)
        with col2:
            fig_cbct = go.Figure(go.Indicator(
                mode="gauge+number",
                value=cbct["NetJob"],
                title=dict(text="NetJob CN CBCT"),
                gauge=dict(
                    axis=dict(range=[cbct["Displaced"]*-1.5, cbct["NewJob"]+cbct["Upgrade"]]),
                    bar=dict(color=CHART_SEQUENCE[0] if cbct["NetJob"]>0 else CHART_SEQUENCE[1]),
                    threshold=dict(value=0, line=dict(color="#3A1A14", width=3), thickness=0.8),
                ),
            ))
            fig_cbct.update_layout(**LAYOUT_BASE, height=300)
            st.plotly_chart(fig_cbct, use_container_width=True)

    with tab4:
        st.markdown("#### Job Polarization Curve")
        # Risk distribution before → after
        risks = sorted([s["risk"] for s in SECTORS])
        jobs_before = sorted([s["labor"] for s in SECTORS], reverse=True)
        net_after   = sorted([r["NetJob"] for r in res_list])

        # Simulate polarization
        x_range = np.linspace(0, 100, 100)
        # Bell curve (before automation)
        bell = np.exp(-((x_range - 50)**2) / (2 * 20**2)) * 10
        
        # Dynamic simulation of polarization based on LP results
        total_upg = sum(r["Upgrade"] for r in res_list)
        total_dis = sum(r["Displaced"] for r in res_list)
        total_new = sum(r["NewJob"] for r in res_list)
        total_jobs_k = sum(s["labor"] * 1000 for s in SECTORS)  # in thousands
        
        upg_ratio = total_upg / max(total_jobs_k, 1) * 200  # amplification
        dis_ratio = total_dis / max(total_jobs_k, 1) * 200
        new_ratio = total_new / max(total_jobs_k, 1) * 200

        # U-shape (after automation + AI) dynamically shifted
        left_tail = np.exp(-((x_range - 15)**2) / (2 * 15**2)) * (8 + dis_ratio)
        right_tail = np.exp(-((x_range - 85)**2) / (2 * 15**2)) * (9 + upg_ratio + new_ratio)
        middle_drop = np.exp(-((x_range - 50)**2) / (2 * 30**2)) * (3 + dis_ratio*0.5)
        
        u_shape = left_tail + right_tail - middle_drop
        u_shape = np.maximum(u_shape, 0)

        fig_polar = go.Figure()
        fig_polar.add_trace(go.Scatter(
            x=x_range, y=bell, mode="lines", name="Trước tự động hóa (hình chuông)",
            line=dict(color=CHART_SEQUENCE[1], width=2.5, dash="dot"),
            fill="tozeroy", fillcolor="rgba(255,191,168,0.2)",
        ))
        fig_polar.add_trace(go.Scatter(
            x=x_range, y=u_shape, mode="lines", name="Sau AI & Đào tạo (chữ U)",
            line=dict(color=CHART_SEQUENCE[0], width=3),
            fill="tozeroy", fillcolor="rgba(255,99,71,0.15)",
        ))
        fig_polar.add_vline(x=50, line_dash="dash", line_color="#9A6050",
                             annotation_text="Kỹ năng trung bình bị thay thế")
        fig_polar.update_layout(**LAYOUT_BASE,
                                  title="Job Polarization: Phân phối việc làm theo mức kỹ năng",
                                  xaxis_title="Mức độ kỹ năng (0=thấp → 100=cao)",
                                  yaxis_title="Tỷ trọng việc làm (%)",
                                  height=400)
        st.plotly_chart(fig_polar, use_container_width=True)

    # ── AI Panel ──────────────────────────────────────────────
    top_sector = max(res_list, key=lambda r: r["NetJob"])
    bottom_sector = min(res_list, key=lambda r: r["NetJob"])
    summary = (
        f"Budget={budget/1000:.0f}k tỷ, NetJob_total={total_net:,.0f}\n"
        f"NewJob={total_new:,.0f}, Upgrade={total_upg:,.0f}, Displaced={total_dis:,.0f}\n"
        f"Ngành có NetJob cao nhất: {top_sector['sector']} ({top_sector['NetJob']:+,.0f})\n"
        f"Ngành có NetJob thấp nhất: {bottom_sector['sector']} ({bottom_sector['NetJob']:+,.0f})\n"
        f"Ngành CBCT: NetJob={res_list[1]['NetJob']:+,.0f}, Rủi ro={SECTORS[1]['risk']*100:.0f}%"
    )
    render_ai_panel("M9 — Mô phỏng lao động NetJob", summary)
