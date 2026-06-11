"""
modules/mod04_lp_regional.py
Module 4 — LP Đa Vùng: Phân bổ vốn 6 vùng với ràng buộc công bằng (Fairness)
"""
import numpy as np
import pandas as pd
import streamlit as st
import pulp

from core import (
    load_regions, render_ai_panel,
    bar_chart, treemap_chart, heatmap, CHART_SEQUENCE, LAYOUT_BASE,
)
import plotly.graph_objects as go

REGION_CRITERIA = [
    ("GRDP/người", "grdp_per_capita_million_VND"),
    ("Digital Index", "digital_index_0_100"),
    ("AI Readiness", "ai_readiness_0_100"),
    ("LĐ đào tạo", "trained_labor_pct"),
]


def solve_regional_lp(regions_df, budget, min_alloc, max_alloc, max_gap,
                       fairness_on, force_tay_nguyen):
    """Solve multi-region LP with optional fairness constraint."""
    n = len(regions_df)
    g = (regions_df["grdp_growth_pct"] / 100).values

    prob = pulp.LpProblem("Regional_LP", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{v+1}", lowBound=0) for v in range(n)]

    # Objective: max Σ g_v * x_v
    prob += pulp.lpSum(g[v] * x[v] for v in range(n))

    # Budget
    prob += pulp.lpSum(x) <= budget, "C_Budget"

    # Box constraints
    for v in range(n):
        prob += x[v] >= min_alloc, f"C_Min_{v}"
        prob += x[v] <= max_alloc, f"C_Max_{v}"

    # Tây Nguyên priority (region_id=4, index=3)
    if force_tay_nguyen:
        prob += x[3] >= min_alloc * 1.5, "C_TayNguyen"

    # Fairness: M - m <= max_gap
    if fairness_on:
        M = pulp.LpVariable("M_max", lowBound=0)
        m = pulp.LpVariable("m_min", lowBound=0)
        for v in range(n):
            prob += x[v] <= M, f"C_Mx_{v}"
            prob += x[v] >= m, f"C_Mn_{v}"
        prob += M - m <= max_gap, "C_Fairness"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if prob.status != 1:
        return None

    vals  = [max(0, pulp.value(xi)) for xi in x]
    obj   = pulp.value(prob.objective)
    gap   = max(vals) - min(vals)
    return {"x": vals, "Z": obj, "gap": gap, "status": pulp.LpStatus[prob.status]}


def run():
    st.markdown("<h1>🗺️ Module 4 — LP Đa Vùng & Công Bằng Phân Bổ</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>Hàm mục tiêu: <b>max Σ<sub>v</sub> g<sub>v</sub> · x<sub>v</sub></b> "
        "với g<sub>v</sub> = GRDP growth | Linearized fairness: M - m ≤ max_gap</p>",
        unsafe_allow_html=True
    )

    regions = load_regions()
    region_names = regions["region_name_vi"].tolist()
    n = len(regions)

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 4")
    budget      = st.sidebar.number_input("Ngân sách tổng B (nghìn tỷ)", 100, 300, 150, 10, key="m4_budget")
    min_alloc   = st.sidebar.slider("Sàn tối thiểu / vùng", 5, 30, 10, 5, key="m4_min")
    max_alloc   = st.sidebar.slider("Trần tối đa / vùng", 20, 120, 80, 5, key="m4_max")
    max_gap     = st.sidebar.slider("Max gap (M - m ≤ ?)", 5, 50, 20, 5, key="m4_gap")
    fairness_on = st.sidebar.checkbox("✅ Bật ràng buộc công bằng", value=True, key="m4_fair")
    force_tn    = st.sidebar.checkbox("🌿 Ưu tiên Tây Nguyên (≥ 1.5×sàn)", value=False, key="m4_tn")

    # ── Solve both (fairness ON and OFF for comparison) ──────
    res_on  = solve_regional_lp(regions, budget, min_alloc, max_alloc, max_gap, True, force_tn)
    res_off = solve_regional_lp(regions, budget, min_alloc, max_alloc, max_gap, False, force_tn)
    res     = res_on if fairness_on else res_off

    if res is None:
        st.error("❌ Không có nghiệm tối ưu. Vui lòng điều chỉnh tham số.")
        return

    x_vals = res["x"]
    Z_opt  = res["Z"]
    gap    = res["gap"]

    # Price of Fairness
    pof = 0.0
    if res_off and res_on:
        pof = (res_off["Z"] - res_on["Z"]) / res_off["Z"] * 100 if res_off["Z"] > 0 else 0

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🎯 Z* (Tối ưu)", f"{Z_opt:.2f}",
                  f"{'Có' if fairness_on else 'Không'} ràng buộc công bằng")
    with c2:
        st.metric("⚖️ Gap (M - m)", f"{gap:.1f} nghìn tỷ",
                  f"Max cho phép: {max_gap}")
    with c3:
        st.metric("💸 Price of Fairness", f"{pof:.2f}%",
                  "% giảm Z khi bật fairness")
    with c4:
        st.metric("📊 TB phân bổ / vùng", f"{sum(x_vals)/n:.1f} nghìn tỷ",
                  f"Tổng: {sum(x_vals):.0f}/{budget}")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "🗺️ Kết quả phân bổ", "📊 So sánh Fairness ON/OFF", "🔥 Heatmap đa tiêu chí"
    ])

    with tab1:
        col_l, col_r = st.columns([1, 1])

        with col_l:
            st.markdown("#### Phân bổ ngân sách theo vùng")
            pct = [v/budget*100 for v in x_vals]
            text_lab = [f"{v:.1f}\n({p:.1f}%)" for v, p in zip(x_vals, pct)]
            fig = bar_chart(
                region_names, x_vals,
                title="Phân bổ ngân sách tối ưu (nghìn tỷ VND)",
                colors=CHART_SEQUENCE[:n], text=[f"{v:.1f}" for v in x_vals], height=400
            )
            fig.add_hline(y=min_alloc, line_dash="dot", line_color="#9A6050",
                          annotation_text=f"Sàn={min_alloc}")
            fig.add_hline(y=max_alloc, line_dash="dot", line_color="#FF6347",
                          annotation_text=f"Trần={max_alloc}")
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            st.markdown("#### Treemap phân bổ ngân sách")
            labels = ["Tổng ngân sách"] + region_names
            parents = [""] + ["Tổng ngân sách"] * n
            values  = [sum(x_vals)] + x_vals
            fig_tm = treemap_chart(labels, parents, values,
                                    title="Cơ cấu phân bổ ngân sách", height=400)
            st.plotly_chart(fig_tm, use_container_width=True)

        # GRDP growth comparison
        grdp_growth = regions["grdp_growth_pct"].tolist()
        df_result = pd.DataFrame({
            "Vùng": region_names,
            "Phân bổ (nghìn tỷ)": [f"{v:.1f}" for v in x_vals],
            "GRDP Growth (%)": grdp_growth,
            "GDP gain": [f"{g/100*x:.2f}" for g, x in zip(grdp_growth, x_vals)],
        })
        st.dataframe(df_result, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("#### So sánh phân bổ: Fairness ON vs OFF")
        if res_on and res_off:
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Bar(
                name="Fairness ON",
                x=region_names, y=res_on["x"],
                marker_color=CHART_SEQUENCE[0],
                text=[f"{v:.1f}" for v in res_on["x"]], textposition="auto",
            ))
            fig_comp.add_trace(go.Bar(
                name="Fairness OFF",
                x=region_names, y=res_off["x"],
                marker_color=CHART_SEQUENCE[1],
                text=[f"{v:.1f}" for v in res_off["x"]], textposition="auto",
            ))
            fig_comp.update_layout(**LAYOUT_BASE, barmode="group",
                                    title="Phân bổ vốn: Có/Không ràng buộc công bằng",
                                    height=400)
            st.plotly_chart(fig_comp, use_container_width=True)

            # Price of Fairness summary
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Z* (Fairness ON)",  f"{res_on['Z']:.2f}")
            with col2:
                st.metric("Z* (Fairness OFF)", f"{res_off['Z']:.2f}")
            with col3:
                st.metric("Price of Fairness", f"{pof:.2f}%",
                          "Mất đi để đảm bảo công bằng vùng")

            st.markdown(f"""
            <div style='background:rgba(255,223,212,0.8); border-radius:10px; padding:1rem;
                        border:1px solid #FF9F7C; color:#3A1A14;'>
            <b>⚖️ Phân tích Price of Fairness:</b><br>
            Khi áp dụng ràng buộc max_gap ≤ {max_gap} nghìn tỷ, hàm mục tiêu giảm 
            <b>{pof:.2f}%</b> (từ {res_off["Z"]:.2f} → {res_on["Z"]:.2f}).
            Đây là "chi phí kinh tế" để đảm bảo phát triển vùng cân bằng theo NQ 81/2023/QH15.
            </div>""", unsafe_allow_html=True)

    with tab3:
        st.markdown("#### Heatmap đa tiêu chí 6 vùng")
        crit_vals = []
        for _, col in REGION_CRITERIA:
            col_data = regions[col].values
            mn, mx = col_data.min(), col_data.max()
            norm = (col_data - mn) / (mx - mn) if mx > mn else np.ones(n)
            crit_vals.append(norm.tolist())

        Z_hm = list(map(list, zip(*crit_vals)))
        fig_hm = heatmap(
            z=Z_hm,
            x=[c[0] for c in REGION_CRITERIA],
            y=region_names,
            title="Chuẩn hóa Min-Max các tiêu chí phát triển vùng",
            height=400,
        )
        fig_hm.update_traces(
            text=[[f"{v:.2f}" for v in row] for row in Z_hm],
            texttemplate="%{text}", textfont_size=10,
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    # ── AI Panel ──────────────────────────────────────────────
    summary = (
        f"Budget={budget} nghìn tỷ, Fairness={'ON' if fairness_on else 'OFF'}, max_gap={max_gap}\n"
        f"Phân bổ: {dict(zip(region_names, [f'{v:.1f}' for v in x_vals]))}\n"
        f"Z*={Z_opt:.2f}, Gap={gap:.1f}, Price of Fairness={pof:.2f}%\n"
        f"Vùng nhận nhiều nhất: {region_names[int(np.argmax(x_vals))]} ({max(x_vals):.1f})\n"
        f"Vùng nhận ít nhất: {region_names[int(np.argmin(x_vals))]} ({min(x_vals):.1f})"
    )
    render_ai_panel("M4 — LP Đa vùng & Fairness", summary)
