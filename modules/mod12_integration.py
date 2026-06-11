"""
modules/mod12_integration.py
Module 12 — Đồ Án Tổng Hợp: AIDEOM-VN Index, 6 kịch bản, Monte Carlo
"""
import numpy as np
import pandas as pd
import streamlit as st
import pulp

from core import (
    load_macro, render_ai_panel,
    bar_chart, radar_chart, line_chart, CHART_SEQUENCE, LAYOUT_BASE,
)
import plotly.graph_objects as go

# ── Scenario Definitions ─────────────────────────────────────
SCENARIOS = {
    "S1 — Cơ sở":        {"I": 0.40, "D": 0.30, "AI": 0.10, "H": 0.20},
    "S2 — Đột phá AI":   {"I": 0.20, "D": 0.20, "AI": 0.45, "H": 0.15},
    "S4 — Xanh hóa":     {"I": 0.15, "D": 0.25, "AI": 0.25, "H": 0.35},
    "S5 — Khủng hoảng":  {"I": 0.40, "D": 0.30, "AI": 0.10, "H": 0.20},  # S1 + shock
}
TOTAL_BUDGET = 100000  # tỷ VND tổng

# Parameters for production function
ALPHA, BETA_P, GAMMA, DELTA, THETA = 0.33, 0.42, 0.10, 0.08, 0.07
K0, L0, D0, AI0, H0 = 27500, 53.9, 20.3, 86.0, 30.0


def compute_kpi(alloc_ratio: dict, total_budget: float, shock_pct: float = 0.0,
                 years: int = 5) -> dict:
    """Compute 7 KPIs for a given allocation scenario."""
    I_budget  = alloc_ratio["I"]  * total_budget
    D_budget  = alloc_ratio["D"]  * total_budget
    AI_budget = alloc_ratio["AI"] * total_budget
    H_budget  = alloc_ratio["H"]  * total_budget

    # GDP 2030 simulation (simplified Cobb-Douglas growth)
    K = K0 + I_budget  * 0.8
    D = D0 + D_budget  * 0.0015
    AI= AI0 + AI_budget * 0.0008
    H = H0  + H_budget * 0.0003
    from numpy import log, exp
    # Simple annual growth rate
    A0 = 1.0
    Y0 = A0 * (K0**ALPHA) * (L0**BETA_P) * (D0**GAMMA) * (AI0**DELTA) * (H0**THETA)
    Y_fin = A0 * (K**ALPHA) * (L0**BETA_P) * (D**GAMMA) * (AI**DELTA) * (H**THETA)
    if shock_pct > 0:
        Y_fin *= (1 - shock_pct/100)

    gdp_usd = Y_fin * 0.04  # Rough VND→USD conversion (×0.04 billion)
    growth_avg = ((Y_fin / Y0) ** (1/years) - 1) * 100

    # NetJob (simplified from Mod09 parameters)
    net_job = (AI_budget * 22.5 + H_budget * 35) / 1e6  # thousands

    # Green Index (H & D investment driven)
    green_idx = min(100, (H_budget / total_budget * 300 + D_budget / total_budget * 200))

    # Regional equity (inversely related to K concentration)
    equity = max(0, 100 - (I_budget / total_budget * 150))

    # Cyber risk (AI investment risk)
    cyber = min(100, AI_budget / total_budget * 180)

    # Social risk (Displacement from high AI)
    social = min(100, AI_budget / total_budget * 220 - H_budget / total_budget * 100)

    return {
        "GDP 2030 (tỷ USD)": round(gdp_usd, 1),
        "Tăng trưởng TB (%/năm)": round(growth_avg, 2),
        "NetJob (Nghìn)": round(net_job, 0),
        "Chỉ số Xanh": round(green_idx, 1),
        "Bao trùm vùng (Điểm)": round(equity, 1),
        "Rủi ro Cyber": round(cyber, 1),
        "Rủi ro Xã hội": round(social, 1),
    }


def compute_aideom_index(kpi: dict) -> float:
    """
    AIDEOM-VN Index (0-100):
    GDP: 30%, NetJob: 20%, Xanh: 15%, Bao trùm: 15%, Cyber (inv): 10%, XH (inv): 10%
    """
    # Normalize to 0-100 reference ranges
    gdp_norm    = min(100, max(0, (kpi["GDP 2030 (tỷ USD)"] - 400) / 3))       # 400→700 = 0→100
    growth_norm = min(100, max(0, (kpi["Tăng trưởng TB (%/năm)"] - 4) / 0.06)) # 4%→10% = 0→100
    job_norm    = min(100, max(0, kpi["NetJob (Nghìn)"] / 5))                   # 0→500k = 0→100
    green_norm  = kpi["Chỉ số Xanh"]
    equity_norm = kpi["Bao trùm vùng (Điểm)"]
    cyber_inv   = 100 - kpi["Rủi ro Cyber"]
    social_inv  = 100 - kpi["Rủi ro Xã hội"]

    index = (0.30 * gdp_norm + 0.20 * job_norm + 0.15 * green_norm +
              0.15 * equity_norm + 0.10 * cyber_inv + 0.10 * social_inv)
    return round(max(0, min(100, index)), 1)


def solve_s3_lp(total_budget, min_pct=0.20):
    """S3: LP cho phân bổ cân bằng vùng."""
    prob = pulp.LpProblem("S3_Balanced", pulp.LpMaximize)
    x_I  = pulp.LpVariable("x_I",  lowBound=0)
    x_D  = pulp.LpVariable("x_D",  lowBound=0)
    x_AI = pulp.LpVariable("x_AI", lowBound=0)
    x_H  = pulp.LpVariable("x_H",  lowBound=0)

    prob += 0.33*x_I + 0.45*x_D + 0.55*x_AI + 0.40*x_H
    prob += x_I + x_D + x_AI + x_H <= total_budget
    for xv in [x_I, x_D, x_AI, x_H]:
        prob += xv >= min_pct * total_budget

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if prob.status != 1:
        return {"I": 0.25, "D": 0.25, "AI": 0.25, "H": 0.25}
    total = total_budget
    return {
        "I": pulp.value(x_I)/total,
        "D": pulp.value(x_D)/total,
        "AI": pulp.value(x_AI)/total,
        "H": pulp.value(x_H)/total,
    }


def run():
    st.markdown("<h1 style='color:#3A1A14;'>🔗 Module 12 — Đồ Án Tổng Hợp AIDEOM-VN</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#3A1A14;'>Tổng hợp 11 module — Đánh giá 6 kịch bản bằng "
        "<b>AIDEOM-VN Index (0-100)</b> + Monte Carlo phân tích rủi ro</p>",
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 12")
    total_budget = st.sidebar.number_input("Ngân sách tổng (tỷ VND)", 50000, 200000, 100000, 5000, key="m12_budget")
    shock_pct    = st.sidebar.slider("Cú sốc S5 (%)", 0, 30, 15, 1, key="m12_shock")
    mc_runs      = st.sidebar.slider("Monte Carlo runs", 500, 5000, 1000, 500, key="m12_mc")
    mc_seed      = st.sidebar.slider("Random seed (Monte Carlo)", 1, 100, 42, 1, key="m12_seed")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Kịch bản S6 — Tùy chỉnh:**")
    s6_I  = st.sidebar.slider("S6 — Hạ tầng I (%)", 10, 60, 30, 5, key="m12_s6I")
    s6_D  = st.sidebar.slider("S6 — KTS D (%)", 10, 60, 25, 5, key="m12_s6D")
    s6_AI = st.sidebar.slider("S6 — AI (%)", 5, 60, 25, 5, key="m12_s6AI")
    s6_H  = st.sidebar.slider("S6 — Nhân lực H (%)", 5, 60, 20, 5, key="m12_s6H")
    s6_total = s6_I + s6_D + s6_AI + s6_H
    s6_ratio = {"I": s6_I/s6_total, "D": s6_D/s6_total,
                  "AI": s6_AI/s6_total, "H": s6_H/s6_total}

    # ── Build all 6 scenarios ─────────────────────────────────
    s3_ratio = solve_s3_lp(total_budget)
    all_scenarios = {
        **SCENARIOS,
        "S3 — Cân bằng vùng (LP)": s3_ratio,
        "S6 — Custom": s6_ratio,
    }

    results = {}
    for name, ratio in all_scenarios.items():
        shock = shock_pct if "Khủng hoảng" in name else 0.0
        kpi = compute_kpi(ratio, total_budget, shock)
        idx = compute_aideom_index(kpi)
        results[name] = {"kpi": kpi, "index": idx, "ratio": ratio}

    # Sort by AIDEOM Index
    sorted_scenarios = sorted(results.items(), key=lambda x: x[1]["index"], reverse=True)

    # Metrics
    best_name, best_data = sorted_scenarios[0]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🏆 Kịch bản tốt nhất", best_name[:20], f"Index = {best_data['index']:.1f}/100")
    with c2:
        st.metric("💹 GDP 2030 (best)", f"{best_data['kpi']['GDP 2030 (tỷ USD)']:.0f} tỷ USD")
    with c3:
        st.metric("👷 NetJob (best)", f"{best_data['kpi']['NetJob (Nghìn)']:.0f}k")
    with c4:
        st.metric("🌿 Chỉ số Xanh (best)", f"{best_data['kpi']['Chỉ số Xanh']:.1f}/100")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🏗️ Kiến trúc", "📊 KPI Ranking", "💰 Ngân sách",
        "📡 Radar", "⚠️ Risk Matrix", "🌪️ Tornado", "🎲 Monte Carlo"
    ])

    scen_names  = [name[:25] for name, _ in sorted_scenarios]
    scen_indices = [d["index"] for _, d in sorted_scenarios]

    with tab1:
        st.markdown("#### Kiến trúc Hệ thống AIDEOM-VN")
        arch_html = """
        <div style='background:rgba(255,245,240,0.95); border:1.5px solid #FF9F7C;
                    border-radius:14px; padding:1.5rem; font-family:Inter,sans-serif;'>
        <h3 style='color:#FF6347; text-align:center;'>🔗 AIDEOM-VN Architecture</h3>
        <div style='display:grid; grid-template-columns:repeat(4,1fr); gap:0.7rem; margin:1rem 0;'>
        <div style='background:#FF6347; color:white; border-radius:10px; padding:0.7rem; text-align:center;'>
            <b>📊 Dữ liệu</b><br><small>Macro, Sectors,<br>Regions, Priorities</small></div>
        <div style='background:#FFDFD4; color:#3A1A14; border-radius:10px; padding:0.7rem; text-align:center;'>
            <b>🏭 Sản xuất</b><br><small>M1 Cobb-Douglas<br>TFP & Forecast</small></div>
        <div style='background:#FF714C; color:white; border-radius:10px; padding:0.7rem; text-align:center;'>
            <b>📐 Tối ưu</b><br><small>M2 LP | M4 Vùng<br>M5 MIP | M8 NLP</small></div>
        <div style='background:#FFBFA8; color:#3A1A14; border-radius:10px; padding:0.7rem; text-align:center;'>
            <b>🏆 MCDM</b><br><small>M3 WSM<br>M6 TOPSIS</small></div>
        <div style='background:#FF7F50; color:white; border-radius:10px; padding:0.7rem; text-align:center;'>
            <b>🌐 Multi-obj</b><br><small>M7 NSGA-II<br>Pareto Front</small></div>
        <div style='background:#FF9F7C; color:#3A1A14; border-radius:10px; padding:0.7rem; text-align:center;'>
            <b>👷 Lao động</b><br><small>M9 NetJob LP<br>Job Polarization</small></div>
        <div style='background:#FF6347; color:white; border-radius:10px; padding:0.7rem; text-align:center;'>
            <b>🎲 Ngẫu nhiên</b><br><small>M10 Stochastic<br>EVPI & VSS</small></div>
        <div style='background:#FFDFD4; color:#3A1A14; border-radius:10px; padding:0.7rem; text-align:center;'>
            <b>🤖 RL</b><br><small>M11 Q-Learning<br>81 states MDP</small></div>
        </div>
        <div style='background:#FF6347; color:white; border-radius:10px; padding:0.8rem;
                    text-align:center; margin-top:0.5rem;'>
            <b>🔗 M12 AIDEOM-VN INDEX — Tổng hợp toàn diện 0→100</b>
        </div>
        <div style='text-align:center; color:#6B3A2A; margin-top:0.8rem; font-size:0.85rem;'>
            AI Agent (Gemini 2.5 Flash) | Policy: NQ 57 · QĐ 749 · QĐ 127 · QĐ 411 · NQ 81
        </div>
        </div>
        """
        st.markdown(arch_html, unsafe_allow_html=True)

    with tab2:
        st.markdown("#### Xếp hạng AIDEOM-VN Index")
        colors_idx = [CHART_SEQUENCE[0] if i == 0 else CHART_SEQUENCE[2] if i == 1
                       else CHART_SEQUENCE[4] if i == 2 else CHART_SEQUENCE[5]
                       for i in range(len(scen_names))]
        fig_rank = bar_chart(scen_names, scen_indices,
                              title="AIDEOM-VN Index theo kịch bản (0-100)",
                              colors=colors_idx,
                              text=[f"{v:.1f}" for v in scen_indices],
                              horizontal=True, height=380)
        st.plotly_chart(fig_rank, use_container_width=True)

        # KPI Table
        kpi_keys = list(list(results.values())[0]["kpi"].keys())
        df_kpi = pd.DataFrame({
            "Kịch bản": [n[:30] for n, _ in sorted_scenarios],
            "AIDEOM Index": [f"{d['index']:.1f}" for _, d in sorted_scenarios],
            **{k: [f"{d['kpi'][k]:.1f}" for _, d in sorted_scenarios]
               for k in kpi_keys},
        })
        st.dataframe(df_kpi, use_container_width=True, hide_index=True)

    with tab3:
        st.markdown("#### Phân bổ ngân sách theo kịch bản")
        cats = ["I (Hạ tầng)", "D (KTS)", "AI", "H (Nhân lực)"]
        fig_budget = go.Figure()
        for i, (name, data) in enumerate(sorted_scenarios):
            ratio = data["ratio"]
            vals = [ratio["I"]*total_budget, ratio["D"]*total_budget, ratio["AI"]*total_budget, ratio["H"]*total_budget]
            fig_budget.add_trace(go.Bar(
                x=cats, y=vals,
                name=name[:20],
                marker_color=CHART_SEQUENCE[i % 6],
                text=[f"{v:,.0f}" for v in vals], textposition="auto",
            ))
        fig_budget.update_layout(**LAYOUT_BASE, barmode="group",
                                  title="Cơ cấu phân bổ ngân sách (tỷ VND)", height=420)
        st.plotly_chart(fig_budget, use_container_width=True)

    with tab4:
        st.markdown("#### Radar 7 KPI — So sánh 6 kịch bản")
        kpi_keys = list(list(results.values())[0]["kpi"].keys())
        # Normalize KPIs for radar
        kpi_arrays = {k: [results[name]["kpi"][k] for name, _ in sorted_scenarios]
                       for k in kpi_keys}
        kpi_norm = {}
        for k, vals in kpi_arrays.items():
            mn, mx = min(vals), max(vals)
            if "Rủi ro" in k:  # invert cost criteria
                kpi_norm[k] = [(mx - v)/(mx-mn+1e-10)*100 for v in vals]
            else:
                kpi_norm[k] = [(v-mn)/(mx-mn+1e-10)*100 for v in vals]

        radar_data = {}
        for i, (name, _) in enumerate(sorted_scenarios):
            radar_data[name[:20]] = [kpi_norm[k][i] for k in kpi_keys]

        fig_radar = radar_chart(kpi_keys, radar_data,
                                 title="So sánh 7 KPI (chuẩn hóa 0-100)", height=520)
        st.plotly_chart(fig_radar, use_container_width=True)

    with tab5:
        st.markdown("#### Risk Matrix — Cyber Risk vs Social Risk")
        cyber_vals  = [d["kpi"]["Rủi ro Cyber"] for _, d in sorted_scenarios]
        social_vals = [d["kpi"]["Rủi ro Xã hội"] for _, d in sorted_scenarios]
        gdp_vals    = [d["kpi"]["GDP 2030 (tỷ USD)"] for _, d in sorted_scenarios]

        fig_risk = go.Figure(go.Scatter(
            x=cyber_vals, y=social_vals,
            mode="markers+text",
            text=scen_names,
            textposition="top center",
            textfont=dict(size=9),
            marker=dict(
                size=[max(15, min(60, (g-400)/2)) for g in gdp_vals],
                color=scen_indices,
                colorscale=[[0,"#FFDFD4"],[0.5,"#FF7F50"],[1,"#FF6347"]],
                showscale=True,
                colorbar=dict(title="AIDEOM Index"),
                line=dict(width=2, color="white"),
            ),
            hovertemplate="%{text}<br>Cyber=%{x:.1f}<br>Social=%{y:.1f}<extra></extra>",
        ))
        # Quadrant lines
        fig_risk.add_hline(y=np.mean(social_vals), line_dash="dash", line_color="#FF9F7C",
                            annotation_text="TB Rủi ro XH")
        fig_risk.add_vline(x=np.mean(cyber_vals), line_dash="dash", line_color="#FF9F7C",
                            annotation_text="TB Rủi ro Cyber")
        fig_risk.update_layout(**LAYOUT_BASE,
                                title="Risk Matrix: Cyber vs Xã hội (size=GDP, màu=AIDEOM Index)",
                                xaxis_title="Rủi ro Cyber",
                                yaxis_title="Rủi ro Xã hội",
                                height=450)
        st.plotly_chart(fig_risk, use_container_width=True)

    with tab6:
        st.markdown("#### Tornado Chart — Phân tích độ nhạy AIDEOM Index")
        base_ratio = SCENARIOS["S1 — Cơ sở"]
        base_kpi   = compute_kpi(base_ratio, total_budget)
        base_idx   = compute_aideom_index(base_kpi)

        sensitivity = {}
        for param, key in [("I", "I"), ("D", "D"), ("AI", "AI"), ("H", "H")]:
            # +10% shift
            up_ratio = {k: base_ratio[k] for k in base_ratio}
            up_ratio[key] = min(0.6, up_ratio[key] + 0.10)
            total = sum(up_ratio.values())
            up_ratio = {k: v/total for k, v in up_ratio.items()}
            up_kpi = compute_kpi(up_ratio, total_budget)
            up_idx = compute_aideom_index(up_kpi)

            dn_ratio = {k: base_ratio[k] for k in base_ratio}
            dn_ratio[key] = max(0.05, dn_ratio[key] - 0.10)
            total = sum(dn_ratio.values())
            dn_ratio = {k: v/total for k, v in dn_ratio.items()}
            dn_kpi = compute_kpi(dn_ratio, total_budget)
            dn_idx = compute_aideom_index(dn_kpi)

            sensitivity[f"{param} (+10%)"] = up_idx - base_idx
            sensitivity[f"{param} (-10%)"] = dn_idx - base_idx

        params = list(sensitivity.keys())
        deltas = list(sensitivity.values())
        colors = [CHART_SEQUENCE[0] if d > 0 else CHART_SEQUENCE[1] for d in deltas]

        fig_tornado = go.Figure(go.Bar(
            x=deltas, y=params, orientation="h",
            marker_color=colors,
            text=[f"{d:+.2f}" for d in deltas], textposition="auto",
        ))
        fig_tornado.add_vline(x=0, line_color="#3A1A14", line_width=2)
        fig_tornado.update_layout(**LAYOUT_BASE,
                                   title=f"Tornado Chart: Độ nhạy AIDEOM Index (Base={base_idx:.1f})",
                                   xaxis_title="ΔAIDEOM Index",
                                   height=400)
        st.plotly_chart(fig_tornado, use_container_width=True)

    with tab7:
        st.markdown("#### Monte Carlo Fan Chart — Phân phối GDP 2030")
        base_ratio = SCENARIOS["S1 — Cơ sở"]
        rng = np.random.default_rng(mc_seed)

        mc_gdp = []
        for _ in range(mc_runs):
            # Perturb allocation ±15%
            noise = rng.normal(0, 0.07, 4)
            r = {k: max(0.05, base_ratio[k] + n) for k, n in zip(["I","D","AI","H"], noise)}
            t = sum(r.values())
            r = {k: v/t for k, v in r.items()}
            # Perturb budget ±20%
            b = total_budget * rng.uniform(0.8, 1.2)
            kpi = compute_kpi(r, b)
            mc_gdp.append(kpi["GDP 2030 (tỷ USD)"])

        mc_arr = np.array(mc_gdp)
        p10 = np.percentile(mc_arr, 10)
        p50 = np.percentile(mc_arr, 50)
        p90 = np.percentile(mc_arr, 90)

        # Histogram + percentile lines
        fig_mc = go.Figure()
        fig_mc.add_trace(go.Histogram(
            x=mc_arr, nbinsx=40,
            marker_color=CHART_SEQUENCE[2],
            opacity=0.75, name="Monte Carlo runs",
        ))
        for pct, val, c in [(10, p10, CHART_SEQUENCE[0]),
                             (50, p50, CHART_SEQUENCE[4]),
                             (90, p90, CHART_SEQUENCE[2])]:
            fig_mc.add_vline(x=val, line_dash="dash", line_color=c,
                              annotation_text=f"P{pct}={val:.0f}B")
        fig_mc.update_layout(**LAYOUT_BASE,
                              title=f"Monte Carlo GDP 2030 (n={mc_runs}): "
                                    f"P10={p10:.0f} | P50={p50:.0f} | P90={p90:.0f} tỷ USD",
                              xaxis_title="GDP 2030 (tỷ USD)",
                              yaxis_title="Tần suất",
                              height=420)
        st.plotly_chart(fig_mc, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        with col1: st.metric("📉 P10 (Bi quan)", f"{p10:.0f} tỷ USD")
        with col2: st.metric("📊 P50 (Trung vị)", f"{p50:.0f} tỷ USD")
        with col3: st.metric("📈 P90 (Lạc quan)", f"{p90:.0f} tỷ USD")

    # ── AI Panel ──────────────────────────────────────────────
    summary = (
        f"6 kịch bản phân tích | Budget={total_budget/1000:.0f}k tỷ VND\n"
        f"Kịch bản tốt nhất: {sorted_scenarios[0][0]} (AIDEOM={sorted_scenarios[0][1]['index']:.1f})\n"
        f"Kịch bản yếu nhất: {sorted_scenarios[-1][0]} (AIDEOM={sorted_scenarios[-1][1]['index']:.1f})\n"
        f"Monte Carlo GDP 2030: P10={p10:.0f}, P50={p50:.0f}, P90={p90:.0f} tỷ USD\n"
        f"Cú sốc S5: -{shock_pct}% GDP\n"
        f"S3 LP allocation: I={s3_ratio['I']:.2f}, D={s3_ratio['D']:.2f}, "
        f"AI={s3_ratio['AI']:.2f}, H={s3_ratio['H']:.2f}"
    )
    render_ai_panel("M12 — Đồ án tổng hợp AIDEOM-VN", summary)
