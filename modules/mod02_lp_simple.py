"""
modules/mod02_lp_simple.py
Module 2 — LP Đơn Giản: Phân bổ ngân sách 4 hạng mục đầu tư số
"""
import numpy as np
import streamlit as st
import pulp

from core import render_ai_panel, bar_chart, line_chart, gauge_chart, CHART_SEQUENCE, LAYOUT_BASE
import plotly.graph_objects as go

# Decision variable labels
VAR_NAMES = ["x1 — Hạ tầng số", "x2 — AI & Dữ liệu", "x3 — Nhân lực số", "x4 — R&D"]
VAR_SHORT  = ["Hạ tầng số", "AI & Dữ liệu", "Nhân lực số", "R&D"]
COEFFS     = [0.85, 1.20, 0.95, 1.35]   # Objective coefficients
MINS       = [25, 15, 20, 10]            # Floor constraints


def solve_lp(budget: float, mins: list = None, tech_ratio: float = 0.35, coeffs: list = None, max_alloc: float = 60.0):
    """Solve LP and return results."""
    if mins is None:
        mins = MINS
    if coeffs is None:
        coeffs = COEFFS
    prob = pulp.LpProblem("LP_Budget_Allocation", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i+1}", lowBound=0) for i in range(4)]

    # Objective
    prob += pulp.lpSum(coeffs[i] * x[i] for i in range(4))

    # Constraints
    prob += pulp.lpSum(x) <= budget, "C_Budget"
    for i in range(4):
        prob += x[i] >= mins[i], f"C_Min_{i+1}"
        prob += x[i] <= max_alloc, f"C_Max_{i+1}"
    # Tech strategic ≥ 35%: x2 + x4 ≥ tech_ratio * (x1+x2+x3+x4)
    prob += (x[1] + x[3]) >= tech_ratio * pulp.lpSum(x), "C_Tech"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if prob.status != 1:
        return None

    vals = [pulp.value(xi) for xi in x]
    obj  = pulp.value(prob.objective)
    shadow = {
        "Budget":  prob.constraints["C_Budget"].pi,
        "Tech":    prob.constraints["C_Tech"].pi,
    }
    slack = {
        "Budget":  prob.constraints["C_Budget"].slack,
        "Tech":    prob.constraints["C_Tech"].slack,
    }
    return {"x": vals, "Z": obj, "shadow": shadow, "slack": slack}


def sensitivity_curve(b_range, mins, tech_ratio, coeffs, max_alloc):
    """Z*(B) for budget range."""
    zvals = []
    for b in b_range:
        r = solve_lp(b, mins, tech_ratio, coeffs, max_alloc)
        zvals.append(r["Z"] if r else np.nan)
    return zvals


def run():
    st.markdown("<h1>📐 Module 2 — LP Phân Bổ Ngân Sách Đầu Tư Số</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>Hàm mục tiêu: <b>max Z = 0.85x₁ + 1.20x₂ + 0.95x₃ + 1.35x₄</b> "
        "(đơn vị: nghìn tỷ VND)</p>",
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 2")
    budget     = st.sidebar.number_input("Ngân sách tổng B (nghìn tỷ)", 70, 200, 100, 5, key="m2_budget")
    min1       = st.sidebar.slider("Sàn x1 — Hạ tầng số", 10, 50, 25, 5, key="m2_min1")
    min2       = st.sidebar.slider("Sàn x2 — AI & Dữ liệu", 5, 40, 15, 5, key="m2_min2")
    min3       = st.sidebar.slider("Sàn x3 — Nhân lực số", 5, 40, 20, 5, key="m2_min3")
    min4       = st.sidebar.slider("Sàn x4 — R&D", 5, 30, 10, 5, key="m2_min4")
    max_alloc  = st.sidebar.slider("Trần phân bổ tối đa mỗi loại", 30, 100, 60, 5, key="m2_max")
    tech_ratio = st.sidebar.slider("Tỷ lệ công nghệ chiến lược (x2+x4)", 0.20, 0.60, 0.35, 0.05, key="m2_tech")
    x4_coeff   = st.sidebar.slider("Hệ số mục tiêu R&D (x4)", 1.0, 2.0, 1.35, 0.05, key="m2_x4_c")

    mins = [min1, min2, min3, min4]
    current_coeffs = [0.85, 1.20, 0.95, x4_coeff]

    # ── Solve ─────────────────────────────────────────────────
    result = solve_lp(budget, mins, tech_ratio, current_coeffs, max_alloc)

    if result is None:
        st.error("❌ Bài toán LP không có nghiệm tối ưu. Vui lòng điều chỉnh tham số.")
        return

    x_vals = result["x"]
    Z_opt  = result["Z"]

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🎯 Z* (GDP gain, tỷ tỷ VND)", f"{Z_opt:.1f}", "Giá trị hàm mục tiêu tối ưu")
    with c2:
        tech_alloc = x_vals[1] + x_vals[3]
        st.metric("💻 Công nghệ chiến lược", f"{tech_alloc:.1f} nghìn tỷ",
                  f"{tech_alloc/budget*100:.1f}% ngân sách")
    with c3:
        st.metric("🌑 Shadow price (Budget)", f"{result['shadow']['Budget']:.4f}",
                  "GDP tăng thêm / thêm 1 nghìn tỷ")
    with c4:
        st.metric("📊 Ngân sách đã dùng", f"{sum(x_vals):.1f}/{budget} nghìn tỷ",
                  f"Slack={abs(result['slack']['Budget']):.1f}")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📊 Phân bổ tối ưu", "📈 Đường cong Z*(B)", "💰 Shadow Prices"
    ])

    with tab1:
        col_left, col_right = st.columns([1.6, 1])

        with col_left:
            st.markdown("#### Phân bổ tối ưu theo hạng mục")
            pct = [v/budget*100 for v in x_vals]
            text_labels = [f"{v:.1f} ({p:.1f}%)" for v, p in zip(x_vals, pct)]
            fig = bar_chart(
                VAR_SHORT, x_vals, title="Phân bổ ngân sách tối ưu (nghìn tỷ VND)",
                colors=CHART_SEQUENCE[:4], text=text_labels, height=380
            )
            fig.add_hline(y=budget/4, line_dash="dot",
                          annotation_text="Equal split", line_color="#9A6050")
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.markdown("#### Gauge — Tổng ngân sách")
            fig_g = gauge_chart(
                value=sum(x_vals), reference=budget,
                title="Ngân sách đã phân bổ", min_val=0, max_val=budget, height=310
            )
            st.plotly_chart(fig_g, use_container_width=True)

            # Mini table
            data_rows = []
            for i, (name, val, coef, mn) in enumerate(zip(VAR_SHORT, x_vals, current_coeffs, mins)):
                data_rows.append({
                    "Hạng mục": name, "Giá trị": f"{val:.1f}",
                    "Hệ số c": coef, "Sàn": mn, "Trần": max_alloc,
                    "Đóng góp Z": f"{coef*val:.1f}"
                })
            import pandas as pd
            st.dataframe(pd.DataFrame(data_rows), use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("#### Phân tích độ nhạy Z*(B) khi B từ 70 → 200")
        b_range = list(range(70, 201, 5))
        z_curve = sensitivity_curve(b_range, mins, tech_ratio, current_coeffs, max_alloc)

        fig_sens = line_chart(
            b_range,
            {"Z*(B)": z_curve},
            title="Đường cong hàm mục tiêu tối ưu theo ngân sách",
            height=420
        )
        # Mark current budget
        current_z = solve_lp(budget, mins, tech_ratio, current_coeffs, max_alloc)
        if current_z:
            fig_sens.add_vline(x=budget, line_dash="dash", line_color="#FF6347",
                               annotation_text=f"B={budget}", annotation_position="top")
            fig_sens.add_scatter(x=[budget], y=[Z_opt], mode="markers",
                                 marker=dict(size=14, color="#FF6347", symbol="star"),
                                 name="Điểm hiện tại", showlegend=True)
        fig_sens.update_xaxes(title_text="Ngân sách B (nghìn tỷ VND)")
        fig_sens.update_yaxes(title_text="Z* — Giá trị hàm mục tiêu")
        st.plotly_chart(fig_sens, use_container_width=True)

        # Marginal Z
        dZ = np.gradient(z_curve, b_range)
        fig_marg = line_chart(
            b_range, {"ΔZ/ΔB (Marginal gain)": dZ.tolist()},
            title="Lợi ích biên khi tăng ngân sách", height=280
        )
        fig_marg.update_xaxes(title_text="B (nghìn tỷ VND)")
        fig_marg.update_yaxes(title_text="ΔZ/ΔB")
        st.plotly_chart(fig_marg, use_container_width=True)

    with tab3:
        st.markdown("#### Bảng Shadow Prices & Slack")
        import pandas as pd

        constraints_info = [
            {
                "Ràng buộc": "C_Budget (Σxᵢ ≤ B)",
                "Shadow Price (π)": f"{result['shadow']['Budget']:.4f}",
                "Diễn giải": f"Tăng B thêm 1 nghìn tỷ → Z* tăng {result['shadow']['Budget']:.4f}",
                "Slack": f"{abs(result['slack']['Budget']):.2f}",
            },
            {
                "Ràng buộc": "C_Tech (x₂+x₄ ≥ 35%·B)",
                "Shadow Price (π)": f"{result['shadow']['Tech']:.4f}",
                "Diễn giải": f"Ràng buộc công nghệ{'đang ràng buộc' if abs(result['slack']['Tech'])<0.01 else 'không ràng buộc'}",
                "Slack": f"{abs(result['slack']['Tech']):.2f}",
            },
        ]
        for i, (name, mn) in enumerate(zip(VAR_SHORT, mins)):
            key = f"C_Min_{i+1}"
            if 'prob' in locals() and key in prob.constraints if hasattr(solve_lp, '__wrapped__') else True:
                pass
        st.dataframe(pd.DataFrame(constraints_info), use_container_width=True, hide_index=True)

        st.markdown("""
        <div style='background:rgba(255,223,212,0.8); border-radius:10px; padding:1rem;
                    border:1px solid #FF9F7C; color:#3A1A14; margin-top:1rem;'>
        <b>📝 Giải thích Shadow Price (π):</b><br>
        Shadow price phản ánh <i>giá trị gia tăng của hàm mục tiêu khi tăng 1 đơn vị tài nguyên</i>.
        Ví dụ: nếu ngân sách chưa bị các trần (Trần tối đa) cản trở, π sẽ bằng chính hệ số của R&D (x4).
        Nhưng khi ngân sách B tăng lên và R&D chạm ngưỡng trần tối đa, ngân sách mới buộc phải chảy sang hạng mục có hệ số cao thứ hai (ví dụ AI). Lúc này, bạn sẽ thấy Shadow Price giảm (lợi ích biên giảm dần - Diminishing Returns). Hãy thử tăng mạnh ngân sách B để xem Shadow Price nhảy xuống!
        </div>""", unsafe_allow_html=True)

    # ── AI Panel ──────────────────────────────────────────────
    summary = (
        f"Ngân sách B={budget} nghìn tỷ. Tỷ lệ công nghệ chiến lược={tech_ratio*100:.0f}%\n"
        f"Phân bổ tối ưu: Hạ tầng={x_vals[0]:.1f}, AI={x_vals[1]:.1f}, "
        f"Nhân lực={x_vals[2]:.1f}, R&D={x_vals[3]:.1f} (nghìn tỷ VND)\n"
        f"Z*={Z_opt:.2f} | Shadow price ngân sách={result['shadow']['Budget']:.4f}\n"
        f"R&D hệ số c={x4_coeff:.2f}"
    )
    render_ai_panel("M2 — LP Phân bổ ngân sách", summary)
