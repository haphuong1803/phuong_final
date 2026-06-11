"""
modules/mod01_production.py
Module 1 — Cobb-Douglas mở rộng: Y = A·K^α·L^β·D^γ·AI^δ·H^θ
"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import (
    load_macro, render_ai_panel,
    line_chart, waterfall_chart, stacked_bar_chart, CHART_SEQUENCE, LAYOUT_BASE,
)

# ── Hard-coded factor data (MoST/GSO 2020-2025) ─────────────
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
K  = [16500, 17800, 19600, 21300, 23500, 25900]  # Vốn tích lũy (nghìn tỷ VND)
L  = [53.6, 50.5, 51.7, 52.4, 52.9, 53.4]        # Lao động (triệu người)
D  = [12.0, 12.7, 14.3, 16.5, 18.3, 19.5]        # KTS/GDP (%)
AI = [55.6, 60.2, 65.4, 67.0, 73.8, 80.1]        # DN công nghệ số (nghìn)
H  = [24.1, 26.1, 26.2, 27.0, 28.4, 29.2]        # LĐ qua đào tạo (%)

# Forecast 2030 assumptions
FORECAST_YEARS = [2026, 2027, 2028, 2029, 2030]


def compute_production(alpha, beta, gamma, delta, theta):
    """Compute TFP and Y for each year."""
    K_a = np.array(K); L_a = np.array(L)
    D_a = np.array(D); AI_a = np.array(AI); H_a = np.array(H)
    macro = load_macro()
    Y = macro["GDP_trillion_VND"].values[:6]
    # TFP
    factor = (K_a**alpha) * (L_a**beta) * (D_a**gamma) * (AI_a**delta) * (H_a**theta)
    A = Y / factor
    return Y, A, K_a, L_a, D_a, AI_a, H_a


def growth_decomp(Y, A, K_a, L_a, D_a, AI_a, H_a, alpha, beta, gamma, delta, theta):
    """Growth accounting: Δln Y decomposition."""
    lnY  = np.log(Y)
    lnA  = np.log(A)
    lnK  = np.log(K_a)
    lnL  = np.log(L_a)
    lnD  = np.log(D_a)
    lnAI = np.log(AI_a)
    lnH  = np.log(H_a)

    dY  = np.diff(lnY)
    dA  = np.diff(lnA)
    dK  = alpha * np.diff(lnK)
    dL  = beta  * np.diff(lnL)
    dD  = gamma * np.diff(lnD)
    dAI = delta * np.diff(lnAI)
    dH  = theta * np.diff(lnH)
    return dY, dA, dK, dL, dD, dAI, dH


def forecast_2030(Y, A, alpha, beta, gamma, delta, theta):
    """Forecast Y to 2030 with given assumptions."""
    K_f = [K[-1]]; L_f = [L[-1]]; D_f = [D[-1]]
    AI_f = [AI[-1]]; H_f = [H[-1]]; A_f = [A[-1]]; Y_f = [Y[-1]]
    for t in range(5):
        K_f.append(K_f[-1] * 1.06)
        L_f.append(L_f[-1] * 1.006)
        D_f.append(min(D_f[-1] + 2.1, 30))
        AI_f.append(min(AI_f[-1] + 4, 100))
        H_f.append(min(H_f[-1] + 1.16, 35))
        A_f.append(A_f[-1] * 1.012)
        y_new = A_f[-1] * (K_f[-1]**alpha) * (L_f[-1]**beta) * \
                (D_f[-1]**gamma) * (AI_f[-1]**delta) * (H_f[-1]**theta)
        Y_f.append(y_new)
    return (
        [2025] + FORECAST_YEARS,
        Y_f, K_f, D_f, AI_f, H_f
    )


def run():
    st.markdown("<h1>📊 Module 1 — Hàm Sản Xuất Cobb-Douglas Mở Rộng</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>Mô hình: <b>Y<sub>t</sub> = A<sub>t</sub> · K<sup>α</sup> · "
        "L<sup>β</sup> · D<sup>γ</sup> · AI<sup>δ</sup> · H<sup>θ</sup></b></p>",
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 1")
    alpha = st.sidebar.slider("α — Vốn (K)", 0.01, 0.60, 0.33, 0.01, key="m1_alpha")
    beta  = st.sidebar.slider("β — Lao động (L)", 0.01, 0.60, 0.42, 0.01, key="m1_beta")
    gamma = st.sidebar.slider("γ — Kinh tế số (D)", 0.01, 0.60, 0.10, 0.01, key="m1_gamma")
    delta = st.sidebar.slider("δ — AI (AI)", 0.01, 0.60, 0.08, 0.01, key="m1_delta")
    theta = st.sidebar.slider("θ — Nhân lực số (H)", 0.01, 0.60, 0.07, 0.01, key="m1_theta")

    total = alpha + beta + gamma + delta + theta
    if abs(total - 1.0) < 0.001:
        rts = "🟢 CRS (Lợi suất không đổi)"
    elif total > 1.0:
        rts = "🔵 IRS (Lợi suất tăng dần)"
    else:
        rts = "🔴 DRS (Lợi suất giảm dần)"

    st.sidebar.markdown(f"""
    <div style='background:rgba(255,99,71,0.1); border:1px solid #FF9F7C;
                border-radius:8px; padding:0.7rem; margin-top:0.5rem;'>
        <b>Tổng: {total:.2f}</b><br>{rts}
    </div>
    """, unsafe_allow_html=True)

    # ── Compute ───────────────────────────────────────────────
    Y, A, K_a, L_a, D_a, AI_a, H_a = compute_production(alpha, beta, gamma, delta, theta)
    dY, dA, dK, dL, dD, dAI, dH = growth_decomp(Y, A, K_a, L_a, D_a, AI_a, H_a,
                                                  alpha, beta, gamma, delta, theta)
    fc_years, Y_fc, K_fc, D_fc, AI_fc, H_fc = forecast_2030(Y, A, alpha, beta, gamma, delta, theta)

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("TFP 2025", f"{A[-1]:.4f}", f"{(A[-1]/A[-2]-1)*100:.1f}% YoY")
    with c2:
        st.metric("GDP 2025", f"{Y[-1]/1000:.1f} nghìn tỷ", f"+{(Y[-1]/Y[-2]-1)*100:.1f}%")
    with c3:
        st.metric("GDP 2030 (ước tính)", f"{Y_fc[-1]/1000:.1f} nghìn tỷ",
                  f"+{(Y_fc[-1]/Y[-1]-1)*100:.0f}%")
    with c4:
        st.metric("Tổng α+β+γ+δ+θ", f"{total:.2f}",
                  "CRS" if abs(total-1)<0.001 else ("IRS" if total>1 else "DRS"))

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 TFP Trend", "📊 Phân rã tăng trưởng", "🔮 Dự báo 2030", "🌐 Mặt sản xuất 3D"
    ])

    with tab1:
        st.markdown("#### Xu hướng TFP (2020–2025)")
        fig = line_chart(YEARS, {"TFP (A)": A.tolist()}, "Năng suất tổng hợp TFP theo năm", height=380)
        fig.add_hline(y=float(A.mean()), line_dash="dash",
                      line_color="#FF9F7C", annotation_text=f"TB={A.mean():.4f}")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(f"""
        <div style='background:rgba(255,223,212,0.8); border-radius:10px; padding:1rem;
                    border:1px solid #FF9F7C; color:#3A1A14;'>
        <b>📝 Diễn giải:</b> TFP tăng từ <b>{A[0]:.4f}</b> (2020) lên <b>{A[-1]:.4f}</b> (2025),
        phản ánh hiệu quả sử dụng yếu tố đầu vào ngày càng tốt hơn.
        Mức tăng trưởng TFP bình quân <b>{((A[-1]/A[0])**(1/5)-1)*100:.2f}%/năm</b>.
        </div>""", unsafe_allow_html=True)

    with tab2:
        st.markdown("#### Phân rã tăng trưởng GDP (Δln Y)")
        yr_labels = [f"{YEARS[i]}-{YEARS[i+1]}" for i in range(5)]

        # Stacked bar
        fig_stack = stacked_bar_chart(yr_labels, {
            "TFP (ΔlnA)": dA.tolist(),
            "α·ΔlnK": dK.tolist(),
            "β·ΔlnL": dL.tolist(),
            "γ·ΔlnD": dD.tolist(),
            "δ·ΔlnAI": dAI.tolist(),
            "θ·ΔlnH": dH.tolist(),
        }, "Phân rã tăng trưởng GDP theo nhân tố", height=380)
        st.plotly_chart(fig_stack, use_container_width=True)

        # Waterfall for 2024-2025
        st.markdown("#### Waterfall 2024→2025")
        labels_wf = ["ΔlnY", "TFP", "α·ΔlnK", "β·ΔlnL", "γ·ΔlnD", "δ·ΔlnAI", "θ·ΔlnH"]
        measure_wf = ["absolute", "relative", "relative", "relative", "relative", "relative", "relative"]
        vals_wf = [dY[-1], dA[-1], dK[-1], dL[-1], dD[-1], dAI[-1], dH[-1]]
        fig_wf = waterfall_chart(labels_wf, measure_wf, vals_wf,
                                  "Waterfall phân rã tăng trưởng 2024-2025", height=360)
        st.plotly_chart(fig_wf, use_container_width=True)

    with tab3:
        st.markdown("#### Dự báo GDP đến 2030")
        all_years = YEARS + FORECAST_YEARS
        all_Y = list(Y) + Y_fc[1:]

        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(
            x=YEARS, y=list(Y),
            mode="lines+markers", name="Thực tế (2020-2025)",
            line=dict(color=CHART_SEQUENCE[0], width=3),
            marker=dict(size=8),
        ))
        fig_fc.add_trace(go.Scatter(
            x=[2025] + FORECAST_YEARS, y=Y_fc,
            mode="lines+markers", name="Dự báo (2025-2030)",
            line=dict(color=CHART_SEQUENCE[2], width=3, dash="dot"),
            marker=dict(size=8, symbol="diamond"),
        ))
        fig_fc.add_vrect(x0=2025, x1=2030,
                          fillcolor="rgba(255,159,124,0.08)", layer="below",
                          annotation_text="Vùng dự báo")
        fig_fc.update_layout(**LAYOUT_BASE, title="Quỹ đạo GDP 2020–2030 (nghìn tỷ VND)", height=400)
        st.plotly_chart(fig_fc, use_container_width=True)

        # Factor forecasts
        col1, col2 = st.columns(2)
        with col1:
            fig_d = line_chart([2025]+FORECAST_YEARS, {"D — KTS/GDP (%)": D_fc[:]},
                                "Dự báo Kinh tế số / GDP", height=280)
            fig_d.add_hline(y=30, line_dash="dash", line_color="#FF6347",
                             annotation_text="Mục tiêu 30% (NQ 57)")
            st.plotly_chart(fig_d, use_container_width=True)
        with col2:
            fig_ai = line_chart([2025]+FORECAST_YEARS, {"AI — DN số (nghìn)": AI_fc[:]},
                                 "Dự báo DN Công nghệ số", height=280)
            fig_ai.add_hline(y=100, line_dash="dash", line_color="#FF6347",
                              annotation_text="Mục tiêu 100k DN")
            st.plotly_chart(fig_ai, use_container_width=True)

    with tab4:
        st.markdown("#### Mặt Sản Xuất 3D (D × AI → Y/A)")
        d_range = np.linspace(D[0], 30, 30)
        ai_range = np.linspace(AI[0], 100, 30)
        D_g, AI_g = np.meshgrid(d_range, ai_range)
        K_mid = np.mean(K); L_mid = np.mean(L); H_mid = np.mean(H); A_mid = float(np.mean(A))
        Z = A_mid * (K_mid**alpha) * (L_mid**beta) * (D_g**gamma) * (AI_g**delta) * (H_mid**theta)

        fig3d = go.Figure(go.Surface(
            z=Z, x=d_range, y=ai_range,
            colorscale=[
                [0, "#FFDFD4"], [0.25, "#FFBFA8"], [0.5, "#FF9F7C"],
                [0.75, "#FF7F50"], [1, "#FF6347"]
            ],
            opacity=0.9,
            hovertemplate="D=%{x:.1f}%, AI=%{y:.0f}k, Y=%{z:.0f}<extra></extra>",
        ))
        fig3d.update_layout(
            **{k: v for k, v in LAYOUT_BASE.items() if k not in ["xaxis", "yaxis"]},
            scene=dict(
                xaxis_title="Kinh tế số D (%)",
                yaxis_title="DN AI (nghìn)",
                zaxis_title="GDP Y (nghìn tỷ)",
                bgcolor="rgba(255,245,240,0.3)",
            ),
            title="Mặt sản xuất 3D: D × AI → GDP (K, L, H cố định ở mức TB)",
            height=500,
        )
        st.plotly_chart(fig3d, use_container_width=True)

    # ── AI Panel ──────────────────────────────────────────────
    summary = (
        f"Tham số: α={alpha}, β={beta}, γ={gamma}, δ={delta}, θ={theta} (tổng={total:.2f}, {rts})\n"
        f"TFP 2020-2025: {[f'{a:.4f}' for a in A]}\n"
        f"GDP 2025: {Y[-1]:.0f} nghìn tỷ VND\n"
        f"GDP 2030 dự báo: {Y_fc[-1]:.0f} nghìn tỷ VND\n"
        f"Nhân tố đóng góp lớn nhất 2024-2025: Vốn={dK[-1]:.4f}, LĐ={dL[-1]:.4f}, "
        f"KTS={dD[-1]:.4f}, AI={dAI[-1]:.4f}"
    )
    render_ai_panel("M1 — Cobb-Douglas mở rộng", summary)
