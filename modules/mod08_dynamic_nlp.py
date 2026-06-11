"""
modules/mod08_dynamic_nlp.py
Module 8 — Tối ưu động (NLP): Phúc lợi liên thời gian với SLSQP, 40 biến
"""
import numpy as np
import streamlit as st
from scipy.optimize import minimize

from core import render_ai_panel, line_chart, area_chart, CHART_SEQUENCE, LAYOUT_BASE
import plotly.graph_objects as go

# ── Initial conditions (2026) ────────────────────────────────
K0_DEF  = 27500.0   # Capital stock
L0_FIXED = 53.9     # Labor (fixed)
D0_DEF  = 20.3      # Digital economy share
AI0_DEF = 86.0      # AI firms (thousands)
H0_DEF  = 30.0      # Trained labor pct

# Production parameters (same as Mod01 defaults)
ALPHA, BETA, GAMMA, DELTA, THETA = 0.33, 0.42, 0.10, 0.08, 0.07


def init_A0(K0, D0, AI0, H0, Y0_target=10000):
    """Back-compute A0 so that Y0 ≈ Y0_target."""
    factor = (K0**ALPHA) * (L0_FIXED**BETA) * (D0**GAMMA) * (AI0**DELTA) * (H0**THETA)
    return Y0_target / factor


def simulate(I_flat, T, K0, D0, AI0, H0, shock_year=None, shock_pct=0.0, rho=0.97):
    """Simulate dynamic system and return welfare + trajectories."""
    I_K  = I_flat[:T]
    I_D  = I_flat[T:2*T]
    I_AI = I_flat[2*T:3*T]
    I_H  = I_flat[3*T:]

    A0 = init_A0(K0, D0, AI0, H0)

    K  = np.zeros(T+1); K[0]  = K0
    D  = np.zeros(T+1); D[0]  = D0
    AI = np.zeros(T+1); AI[0] = AI0
    H  = np.zeros(T+1); H[0]  = H0
    A  = np.zeros(T+1); A[0]  = A0

    Y = np.zeros(T); C = np.zeros(T)
    welfare = 0.0

    for t in range(T):
        Y[t] = A[t] * (K[t]**ALPHA) * (L0_FIXED**BETA) * \
               (D[t]**GAMMA) * (AI[t]**DELTA) * (H[t]**THETA)

        # Shock at specified year
        if shock_year is not None and t == shock_year:
            Y[t] *= (1 - shock_pct / 100)

        I_total = I_K[t] + I_D[t] + I_AI[t] + I_H[t]
        C[t] = max(Y[t] - I_total, 0.01)
        welfare += (rho**t) * np.log(max(C[t], 0.001))

        # State transitions
        K[t+1]  = 0.95 * K[t]  + I_K[t]
        D[t+1]  = 0.88 * D[t]  + I_D[t]
        AI[t+1] = 0.85 * AI[t] + I_AI[t]
        H[t+1]  = 0.98 * H[t]  + 0.8 * I_H[t]
        A[t+1]  = A[t] * (1 + 0.003 * D[t] + 0.002 * AI[t] + 0.004 * H[t])

    return welfare, Y, C, K[1:], D[1:], AI[1:], H[1:]


def objective(I_flat, T, K0, D0, AI0, H0, shock_year=None, shock_pct=0.0, rho=0.97):
    w, *_ = simulate(I_flat, T, K0, D0, AI0, H0, shock_year, shock_pct, rho)
    return -w  # minimize negative welfare


def run():
    st.markdown("<h1>⏱️ Module 8 — Tối Ưu Động (NLP/SLSQP)</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>Hàm mục tiêu: <b>max Σ<sub>t</sub> ρᵗ·ln(C<sub>t</sub>)</b> "
        "| SLSQP | 40 biến I_K, I_D, I_AI, I_H × 10 năm</p>",
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 8")
    T         = st.sidebar.slider("Chân trời T (năm)", 5, 15, 10, 1, key="m8_T")
    rho       = st.sidebar.slider("Tỷ lệ chiết khấu ρ", 0.90, 0.99, 0.97, 0.01, key="m8_rho")
    K0        = st.sidebar.number_input("K₀ (nghìn tỷ VND)", 20000, 35000, 27500, 500, key="m8_K0")
    D0        = st.sidebar.slider("D₀ — KTS/GDP (%)", 15.0, 25.0, 20.3, 0.1, key="m8_D0")
    AI0       = st.sidebar.slider("AI₀ — DN số (nghìn)", 70.0, 100.0, 86.0, 1.0, key="m8_AI0")
    H0        = st.sidebar.slider("H₀ — LĐ đào tạo (%)", 25.0, 35.0, 30.0, 0.5, key="m8_H0")
    shock_pct = st.sidebar.slider("Cú sốc GDP (%)", 0, 30, 0, 1, key="m8_shock")
    shock_yr  = st.sidebar.slider("Năm xảy ra cú sốc (0=năm đầu)", 0, T-1, 2, 1, key="m8_shock_yr")

    shock_year = shock_yr if shock_pct > 0 else None

    # ── Optimize (cached) ─────────────────────────────────────
    cache_key = f"m8_{T}_{rho}_{K0}_{D0}_{AI0}_{H0}_{shock_pct}_{shock_yr}"
    if "m8_result" not in st.session_state or st.session_state.get("m8_key") != cache_key:
        with st.spinner("🔄 Đang tối ưu với SLSQP (40 biến)..."):
            bounds = [(100, 10000)] * (4 * T)
            x0 = np.full(4 * T, 2000.0)

            # Constraint: C_t >= 0.1 * Y_t
            def cons_func(I_flat):
                _, Y, C, *_ = simulate(I_flat, T, K0, D0, AI0, H0, shock_year, shock_pct, rho)
                return C - 0.1 * Y  # must be >= 0

            cons = {"type": "ineq", "fun": cons_func}

            res = minimize(
                objective, x0,
                args=(T, K0, D0, AI0, H0, shock_year, shock_pct, rho),
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options={"maxiter": 500, "ftol": 1e-6},
            )

            I_opt = res.x
            w_opt, Y_opt, C_opt, K_opt, D_opt, AI_opt, H_opt = simulate(
                I_opt, T, K0, D0, AI0, H0, shock_year, shock_pct, rho
            )

            # Baseline: equal investment
            I_base = np.full(4*T, x0[0])
            _, Y_base, C_base, *_ = simulate(I_base, T, K0, D0, AI0, H0)

        st.session_state["m8_result"] = {
            "I_opt": I_opt, "Y": Y_opt, "C": C_opt,
            "K": K_opt, "D": D_opt, "AI": AI_opt, "H": H_opt,
            "welfare": w_opt, "Y_base": Y_base, "C_base": C_base,
        }
        st.session_state["m8_key"] = cache_key

    r = st.session_state["m8_result"]
    years = list(range(2026, 2026 + T))
    I_opt = r["I_opt"]
    I_K_opt  = I_opt[:T]
    I_D_opt  = I_opt[T:2*T]
    I_AI_opt = I_opt[2*T:3*T]
    I_H_opt  = I_opt[3*T:]

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("📈 GDP 2030 (cuối kỳ)", f"{r['Y'][-1]:,.0f} nghìn tỷ")
    with c2:
        st.metric("💰 Phúc lợi tổng W", f"{r['welfare']:.2f}")
    with c3:
        st.metric("🆚 GDP vs Baseline", f"+{(r['Y'][-1]/r['Y_base'][-1]-1)*100:.1f}%")
    with c4:
        if shock_pct > 0:
            st.metric(f"⚡ Cú sốc năm +{shock_yr}", f"-{shock_pct}% GDP")
        else:
            st.metric("⚡ Cú sốc", "Không có")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📈 Quỹ đạo Y & C", "📊 Phân bổ đầu tư", "🔄 So sánh baseline"
    ])

    with tab1:
        st.markdown("#### Quỹ đạo GDP và Tiêu dùng tối ưu")
        fig = line_chart(years,
                          {"GDP Y (nghìn tỷ)": r["Y"].tolist(),
                           "Tiêu dùng C (nghìn tỷ)": r["C"].tolist()},
                          title="Quỹ đạo tối ưu GDP & Tiêu dùng (2026-2035)", height=400)
        if shock_pct > 0:
            shock_year_actual = 2026 + shock_yr
            fig.add_vline(x=shock_year_actual, line_dash="dash",
                          line_color="#FF6347",
                          annotation_text=f"Cú sốc -{shock_pct}%")
        st.plotly_chart(fig, use_container_width=True)

        # Factor trajectories
        col1, col2 = st.columns(2)
        with col1:
            fig_k = line_chart(years, {"Vốn K": r["K"].tolist()},
                                "Động học vốn K", height=250)
            st.plotly_chart(fig_k, use_container_width=True)
        with col2:
            fig_d = line_chart(years,
                                {"KTS D(%)": r["D"].tolist(), "AI (nghìn)": r["AI"].tolist()},
                                "Động học D và AI", height=250)
            st.plotly_chart(fig_d, use_container_width=True)

    with tab2:
        st.markdown("#### Phân bổ đầu tư tối ưu theo năm")
        fig_area = area_chart(years, {
            "I_K (Vốn)": I_K_opt.tolist(),
            "I_D (KTS)": I_D_opt.tolist(),
            "I_AI (AI)": I_AI_opt.tolist(),
            "I_H (Nhân lực)": I_H_opt.tolist(),
        }, title="Phân bổ đầu tư tối ưu (nghìn tỷ VND/năm)", height=400)
        st.plotly_chart(fig_area, use_container_width=True)

        # Animated bar chart
        st.markdown("#### Cơ cấu đầu tư theo năm (animated)")
        fig_anim = go.Figure()
        for t_idx, yr in enumerate(years):
            vals = [I_K_opt[t_idx], I_D_opt[t_idx], I_AI_opt[t_idx], I_H_opt[t_idx]]
            cats = ["I_K", "I_D", "I_AI", "I_H"]
            for j, (cat, val) in enumerate(zip(cats, vals)):
                fig_anim.add_trace(go.Bar(
                    x=[cat], y=[val],
                    name=cat,
                    marker_color=CHART_SEQUENCE[j],
                    visible=(t_idx == 0),
                ))

        steps = []
        n_cats = 4
        for t_idx in range(T):
            step = dict(
                method="update",
                args=[{"visible": [False] * T * n_cats}],
                label=str(years[t_idx]),
            )
            for k in range(n_cats):
                step["args"][0]["visible"][t_idx * n_cats + k] = True
            steps.append(step)

        fig_anim.update_layout(**LAYOUT_BASE,
                                title="Phân bổ đầu tư theo năm (chọn năm bằng slider)",
                                sliders=[dict(active=0, steps=steps,
                                              currentvalue=dict(prefix="Năm: "),
                                              pad=dict(b=10))],
                                height=380)
        st.plotly_chart(fig_anim, use_container_width=True)

    with tab3:
        st.markdown("#### So sánh Y_optimal vs Y_baseline")
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Scatter(
            x=years, y=r["Y"].tolist(),
            mode="lines+markers", name="Tối ưu (SLSQP)",
            line=dict(color=CHART_SEQUENCE[0], width=3),
            marker=dict(size=8),
        ))
        fig_cmp.add_trace(go.Scatter(
            x=years, y=r["Y_base"].tolist(),
            mode="lines+markers", name="Baseline (đầu tư đều)",
            line=dict(color=CHART_SEQUENCE[1], width=2.5, dash="dot"),
            marker=dict(size=6),
        ))
        fig_cmp.add_trace(go.Scatter(
            x=years + years[::-1],
            y=r["Y"].tolist() + r["Y_base"].tolist()[::-1],
            fill="toself", fillcolor="rgba(255,99,71,0.08)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Vùng cải thiện", showlegend=True,
        ))
        fig_cmp.update_layout(**LAYOUT_BASE,
                               title="GDP Tối ưu vs Baseline (nghìn tỷ VND)", height=400)
        st.plotly_chart(fig_cmp, use_container_width=True)

        # KPI comparison table
        import pandas as pd
        gain = [(r["Y"][t] - r["Y_base"][t]) for t in range(T)]
        df_cmp = pd.DataFrame({
            "Năm": years,
            "Y Tối ưu": [f"{v:,.0f}" for v in r["Y"]],
            "Y Baseline": [f"{v:,.0f}" for v in r["Y_base"]],
            "Cải thiện": [f"+{g:,.0f}" for g in gain],
            "Cải thiện (%)": [f"+{g/b*100:.1f}%" for g, b in zip(gain, r["Y_base"])],
        })
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)

    # ── AI Panel ──────────────────────────────────────────────
    summary = (
        f"T={T} năm, ρ={rho}, K0={K0}, D0={D0}%, AI0={AI0}k, H0={H0}%\n"
        f"Phúc lợi W*={r['welfare']:.4f}\n"
        f"GDP cuối kỳ: {r['Y'][-1]:,.0f} vs baseline {r['Y_base'][-1]:,.0f} "
        f"(+{(r['Y'][-1]/r['Y_base'][-1]-1)*100:.1f}%)\n"
        f"Cú sốc: {shock_pct}% năm +{shock_yr if shock_pct>0 else 'N/A'}\n"
        f"Phân bổ I_K={I_K_opt.mean():.0f}, I_D={I_D_opt.mean():.0f}, "
        f"I_AI={I_AI_opt.mean():.0f}, I_H={I_H_opt.mean():.0f} (TB/năm)"
    )
    render_ai_panel("M8 — Tối ưu động NLP", summary)
