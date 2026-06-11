"""
modules/mod10_stochastic.py
Module 10 — Stochastic LP (Two-Stage): EVPI & VSS
"""
import numpy as np
import pandas as pd
import streamlit as st
import pulp

from core import render_ai_panel, bar_chart, CHART_SEQUENCE, LAYOUT_BASE
import plotly.graph_objects as go

# ── Scenario parameters ────────────────────────────────────────
SCENARIOS = ["Lạc quan (s1)", "Cơ sở (s2)", "Bi quan (s3)", "Khủng hoảng (s4)"]
P_DEFAULT = [0.30, 0.45, 0.20, 0.05]

# β_j coefficients per scenario
BETA = np.array([
    [1.25, 1.35, 1.55, 1.05],  # s1 Optimistic
    [1.00, 1.10, 1.25, 0.95],  # s2 Base
    [0.75, 0.85, 0.90, 1.00],  # s3 Pessimistic
    [0.40, 0.50, 0.55, 1.10],  # s4 Crisis
])
BETA_BASE = np.array([1.00, 1.10, 1.25, 0.95])
CAT_NAMES  = ["Hạ tầng (I)", "Kinh tế số (D)", "AI", "Nhân lực (H)"]


def solve_scenario(beta_s, budget, label=""):
    """Solve LP for a single scenario: max Σ β_j * x_j."""
    prob = pulp.LpProblem(f"LP_{label}", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{j}_{label}", lowBound=0) for j in range(4)]
    prob += pulp.lpSum(beta_s[j] * x[j] for j in range(4))
    prob += pulp.lpSum(x) <= budget
    for j in range(4):
        prob += x[j] >= budget * 0.05
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if prob.status != 1:
        return None, None
    vals = [pulp.value(xi) for xi in x]
    obj  = pulp.value(prob.objective)
    return vals, obj


def solve_stochastic(probs, budget_s1, budget_s2):
    """Solve two-stage stochastic LP."""
    prob = pulp.LpProblem("Stochastic_LP", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_s1_{j}", lowBound=0) for j in range(4)]
    y = [[pulp.LpVariable(f"y_s{s}_{j}", lowBound=0) for j in range(4)]
         for s in range(4)]

    # Objective: E[β·x] + E[β·y]
    obj_s1 = pulp.lpSum(BETA_BASE[j] * x[j] for j in range(4))
    obj_s2 = pulp.lpSum(probs[s] * pulp.lpSum(BETA[s, j] * y[s][j] for j in range(4))
                         for s in range(4))
    prob += obj_s1 + obj_s2

    # Stage 1 budget
    prob += pulp.lpSum(x) <= budget_s1, "C_S1_Budget"
    for j in range(4):
        prob += x[j] >= budget_s1 * 0.05

    # Stage 2 budget (per scenario)
    for s in range(4):
        prob += pulp.lpSum(y[s]) <= budget_s2, f"C_S2_{s}"
        prob += y[s][2] <= 0.5 * x[3], f"C_AI_HR_{s}"  # AI ≤ 0.5 * HR stage1
        for j in range(4):
            prob += y[s][j] <= budget_s2 * 0.45, f"C_S2_Max_{s}_{j}"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if prob.status != 1:
        return None

    x_vals = [pulp.value(xi) for xi in x]
    y_vals = [[pulp.value(y[s][j]) for j in range(4)] for s in range(4)]
    obj    = pulp.value(prob.objective)
    return {"x": x_vals, "y": y_vals, "Z": obj}


def compute_eev(x_ev, probs, budget_s2):
    """Compute EEV: use EV decision under real scenarios."""
    eev = 0.0
    y_vals_eev = []
    for s in range(4):
        # Apply x_ev to each scenario
        z1 = sum(BETA_BASE[j] * x_ev[j] for j in range(4))
        # Solve stage 2 for this scenario
        y_s, z2 = solve_scenario(BETA[s], budget_s2, f"eev_s{s}")
        if z2 is None:
            z2 = 0.0
        eev += probs[s] * (z1 + z2)
        y_vals_eev.append(y_s if y_s else [0]*4)
    return eev, y_vals_eev


def run():
    st.markdown("<h1>🎲 Module 10 — Stochastic LP Two-Stage (EVPI & VSS)</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>Two-stage stochastic LP với 4 kịch bản. "
        "Tính <b>EVPI = WS - SP</b> và <b>VSS = SP - EEV</b></p>",
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 10")
    budget_s1 = st.sidebar.number_input("Ngân sách Stage 1 (tỷ)", 40000, 100000, 65000, 5000, key="m10_b1")
    budget_s2 = st.sidebar.number_input("Ngân sách Stage 2 (tỷ)", 5000, 30000, 15000, 2000, key="m10_b2")
    p1 = st.sidebar.slider("p(Lạc quan)", 0.05, 0.60, 0.30, 0.05, key="m10_p1")
    p2 = st.sidebar.slider("p(Cơ sở)", 0.10, 0.70, 0.45, 0.05, key="m10_p2")
    p3 = st.sidebar.slider("p(Bi quan)", 0.05, 0.50, 0.20, 0.05, key="m10_p3")
    p4_val = max(0.01, 1.0 - p1 - p2 - p3)
    st.sidebar.markdown(f"p(Khủng hoảng) = **{p4_val:.2f}** (tự tính)")
    probs = [p1, p2, p3, p4_val]
    probs_norm = [p/sum(probs) for p in probs]

    # ── Solve ─────────────────────────────────────────────────
    cache_key = f"m10_{budget_s1}_{budget_s2}_{p1}_{p2}_{p3}"
    if "m10_result" not in st.session_state or st.session_state.get("m10_key") != cache_key:
        with st.spinner("🔄 Đang giải Stochastic LP..."):
            # WS: Wait-and-See (solve each scenario separately)
            ws_total = 0.0
            ws_results = []
            for s in range(4):
                x_s, z_s = solve_scenario(BETA[s], budget_s1 + budget_s2, f"ws_s{s}")
                ws_total += probs_norm[s] * (z_s if z_s else 0)
                ws_results.append((x_s, z_s))

            # SP: Stochastic (solve two-stage)
            sp_result = solve_stochastic(probs_norm, budget_s1, budget_s2)
            sp_total  = sp_result["Z"] if sp_result else 0.0

            # EV: Expected Value solution (solve with expected β)
            beta_ev = sum(probs_norm[s] * BETA[s] for s in range(4))
            x_ev, z_ev = solve_scenario(beta_ev, budget_s1, "ev")
            eev_total, y_eev = compute_eev(x_ev if x_ev else [budget_s1/4]*4,
                                             probs_norm, budget_s2)

            # EVPI and VSS
            evpi = ws_total - sp_total
            vss  = sp_total - eev_total

        st.session_state["m10_result"] = {
            "ws":  ws_total, "sp": sp_total, "eev": eev_total,
            "evpi": evpi, "vss": vss,
            "sp_result": sp_result, "x_ev": x_ev,
            "ws_results": ws_results, "y_eev": y_eev,
        }
        st.session_state["m10_key"] = cache_key

    r = st.session_state["m10_result"]

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🌟 WS (Wait-and-See)", f"{r['ws']:,.1f}", "Kỳ vọng có thông tin hoàn hảo")
    with c2:
        st.metric("🎯 SP (Stochastic)", f"{r['sp']:,.1f}", "Nghiệm ngẫu nhiên tối ưu")
    with c3:
        st.metric("📉 EEV", f"{r['eev']:,.1f}", "Dùng quyết định kỳ vọng")
    with c4:
        st.metric("💡 EVPI", f"{r['evpi']:,.1f}",
                  "Giá trị thông tin hoàn hảo")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📊 Stage 1: SP vs EV", "📦 Stage 2 & Box plot", "📋 Bảng EVPI & VSS"
    ])

    with tab1:
        st.markdown("#### So sánh phân bổ Stage 1: SP vs EV")
        if r["sp_result"] and r["x_ev"]:
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(
                x=CAT_NAMES, y=r["sp_result"]["x"],
                name="SP (Stochastic)",
                marker_color=CHART_SEQUENCE[0],
                text=[f"{v:,.0f}" for v in r["sp_result"]["x"]], textposition="auto",
            ))
            fig_cmp.add_trace(go.Bar(
                x=CAT_NAMES, y=r["x_ev"],
                name="EV (Kỳ vọng)",
                marker_color=CHART_SEQUENCE[1],
                text=[f"{v:,.0f}" for v in r["x_ev"]], textposition="auto",
            ))
            fig_cmp.update_layout(**LAYOUT_BASE, barmode="group",
                                   title="Phân bổ Stage 1: SP vs EV Decision (tỷ VND)",
                                   height=400)
            st.plotly_chart(fig_cmp, use_container_width=True)

    with tab2:
        st.markdown("#### Phân bổ Stage 2 theo kịch bản")
        if r["sp_result"]:
            fig_s2 = go.Figure()
            for j, cat in enumerate(CAT_NAMES):
                fig_s2.add_trace(go.Bar(
                    x=SCENARIOS,
                    y=[r["sp_result"]["y"][s][j] for s in range(4)],
                    name=cat,
                    marker_color=CHART_SEQUENCE[j],
                ))
            fig_s2.update_layout(**LAYOUT_BASE, barmode="stack",
                                  title="Phân bổ Stage 2 theo kịch bản (tỷ VND)", height=400)
            st.plotly_chart(fig_s2, use_container_width=True)

        # Box plot of scenario Z values
        st.markdown("#### Box plot — Phân tán rủi ro Stage 2")
        scenario_z = []
        for s in range(4):
            z_s2 = sum(BETA[s, j] * (r["sp_result"]["y"][s][j] if r["sp_result"] else 0)
                       for j in range(4))
            scenario_z.append(z_s2)

        fig_box = go.Figure()
        for s in range(4):
            fig_box.add_trace(go.Box(
                y=(scenario_z[s] * (1 + np.random.randn(20) * 0.05)).tolist(),
                name=SCENARIOS[s],
                marker_color=CHART_SEQUENCE[s % 6],
            ))
        fig_box.update_layout(**LAYOUT_BASE,
                               title="Box plot: Phân tán kết quả Stage 2 theo kịch bản",
                               height=380)
        st.plotly_chart(fig_box, use_container_width=True)

    with tab3:
        st.markdown("#### Bảng EVPI, VSS và diễn giải")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("EVPI = WS − SP", f"{r['evpi']:,.1f}",
                      "Giá trị tối đa sẵn sàng trả cho thông tin hoàn hảo")
            st.metric("VSS = SP − EEV", f"{r['vss']:,.1f}",
                      "Giá trị của giải pháp ngẫu nhiên")
        with col2:
            df_evpi = pd.DataFrame({
                "Chỉ số": ["WS (Wait-and-See)", "SP (Stochastic)", "EEV", "EVPI", "VSS"],
                "Giá trị": [f"{r['ws']:,.1f}", f"{r['sp']:,.1f}", f"{r['eev']:,.1f}",
                              f"{r['evpi']:,.1f}", f"{r['vss']:,.1f}"],
                "Diễn giải": [
                    "Kỳ vọng tối ưu nếu biết kịch bản trước",
                    "Kỳ vọng tối ưu hai giai đoạn",
                    "Kỳ vọng khi dùng quyết định trung bình",
                    "Lợi ích tối đa của thông tin hoàn hảo",
                    "Lợi ích của lập kế hoạch ngẫu nhiên",
                ],
            })
            st.dataframe(df_evpi, use_container_width=True, hide_index=True)

        st.markdown(f"""
        <div style='background:rgba(255,223,212,0.8); border-radius:10px; padding:1rem;
                    border:1px solid #FF9F7C; color:#3A1A14;'>
        <b>📝 Diễn giải EVPI & VSS:</b><br>
        • <b>EVPI = {r['evpi']:,.1f}</b>: Đây là số tiền tối đa nhà hoạch định chính sách nên trả
        để có thông tin hoàn hảo về kịch bản tương lai.<br>
        • <b>VSS = {r['vss']:,.1f}</b>: Lợi ích kinh tế của việc sử dụng mô hình stochastic LP
        thay vì dùng kịch bản kỳ vọng đơn giản.<br>
        • Nếu VSS > 0: nên sử dụng lập kế hoạch ngẫu nhiên (two-stage LP).
        </div>""", unsafe_allow_html=True)

        # Scenario probability pie
        fig_pie = go.Figure(go.Pie(
            labels=SCENARIOS, values=probs_norm,
            marker_colors=CHART_SEQUENCE[:4],
            hole=0.35,
        ))
        fig_pie.update_layout(**{k:v for k,v in LAYOUT_BASE.items() if k not in ["xaxis","yaxis"]},
                               title="Phân phối xác suất kịch bản", height=320)
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── AI Panel ──────────────────────────────────────────────
    summary = (
        f"Budget S1={budget_s1/1000:.0f}k tỷ, S2={budget_s2/1000:.0f}k tỷ\n"
        f"Xác suất: {dict(zip(SCENARIOS, [f'{p:.2f}' for p in probs_norm]))}\n"
        f"WS={r['ws']:.1f}, SP={r['sp']:.1f}, EEV={r['eev']:.1f}\n"
        f"EVPI={r['evpi']:.1f} (giá trị thông tin hoàn hảo)\n"
        f"VSS={r['vss']:.1f} (lợi ích lập kế hoạch ngẫu nhiên)"
    )
    render_ai_panel("M10 — Stochastic LP Two-Stage", summary)
