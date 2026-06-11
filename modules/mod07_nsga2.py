"""
modules/mod07_nsga2.py
Module 7 — NSGA-II: Tối ưu đa mục tiêu (GDP, Gini, CO2, Rủi ro) — 24 biến, 4 mục tiêu
"""
import numpy as np
import pandas as pd
import streamlit as st

from core import render_ai_panel, CHART_SEQUENCE, LAYOUT_BASE
import plotly.graph_objects as go

# ── Parameters ────────────────────────────────────────────────
BETA = np.array([
    [1.15, 0.85, 0.55, 1.30],
    [0.95, 1.25, 1.40, 1.05],
    [1.05, 0.95, 0.85, 1.15],
    [1.20, 0.75, 0.45, 1.35],
    [0.90, 1.30, 1.55, 1.00],
    [1.10, 0.85, 0.65, 1.25],
])  # 6 regions × 4 categories (I, D, AI, H)

E   = np.array([0.42, 0.55, 0.48, 0.32, 0.62, 0.38])   # CO2 coefficients
RHO = np.array([0.18, 0.45, 0.28, 0.12, 0.52, 0.22])   # Risk coefficients
SIG = np.array([0.32, 0.28, 0.30, 0.35, 0.25, 0.30])   # HR mitigation

REGION_NAMES = [
    "TDMNPB", "ĐBSH", "BTB-DHMT", "Tây Nguyên", "ĐNB", "ĐBSCL"
]
CAT_NAMES = ["Hạ tầng (I)", "Kinh tế số (D)", "AI", "Nhân lực (H)"]

XL, XU = 0.0, 12000.0
BUDGET_MAX = 50000.0
H_FLOOR    = 12000.0
REGION_MIN = 5000.0
REGION_MAX = 12000.0


def evaluate_objectives(x: np.ndarray):
    """Evaluate 4 objectives for solution x (shape: 24,)."""
    X = x.reshape(6, 4)  # rows=regions, cols=categories

    # f1: GDP gain (maximize → minimize negative)
    f1 = -np.sum(BETA * X)

    # f2: Gini (MAD)
    sums_r = X.sum(axis=1)
    f2 = np.mean(np.abs(sums_r - sums_r.mean()))

    # f3: CO2
    f3 = np.sum(E * (X[:, 0] + X[:, 2]))   # I and AI categories

    # f4: Net risk
    f4 = np.sum(RHO * X[:, 2]) - np.sum(SIG * X[:, 3])

    return np.array([f1, f2, f3, f4])


def check_constraints(x: np.ndarray):
    """Return constraint violations (≤0 = feasible)."""
    X = x.reshape(6, 4)
    g = []
    g.append(X.sum() - BUDGET_MAX)        # total budget
    g.append(H_FLOOR - X[:, 3].sum())     # H floor
    for r in range(6):
        g.append(REGION_MIN - X[r].sum()) # region floor
        g.append(X[r].sum() - REGION_MAX) # region ceiling
    return np.array(g)


def simple_pareto_front(pop_size=200, n_gen=100, seed=42):
    """
    Lightweight random-search + non-domination filter to generate Pareto front.
    Falls back if pymoo unavailable.
    """
    rng = np.random.default_rng(seed)
    solutions, objectives = [], []

    attempts = 0
    while len(solutions) < pop_size and attempts < pop_size * 20:
        x = rng.uniform(XL, XU, 24)
        attempts += 1
        g = check_constraints(x)
        if np.all(g <= 0):
            f = evaluate_objectives(x)
            solutions.append(x)
            objectives.append(f)

    if not solutions:
        # Fallback: generate feasible solutions manually
        for _ in range(pop_size):
            budget_per_region = BUDGET_MAX / 6
            x = rng.uniform(REGION_MIN/4, budget_per_region/4, 24)
            x = x / x.sum() * BUDGET_MAX
            solutions.append(x)
            objectives.append(evaluate_objectives(x))

    F = np.array(objectives)
    X_sol = np.array(solutions)
    return X_sol, F


def is_dominated(f1, f2):
    """Returns True if f1 is dominated by f2."""
    return np.all(f2 <= f1) and np.any(f2 < f1)


def compute_pareto_front(F):
    """Compute Pareto front indices."""
    n = len(F)
    pareto_idx = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i != j and is_dominated(F[i], F[j]):
                dominated = True
                break
        if not dominated:
            pareto_idx.append(i)
    return np.array(pareto_idx)


def topsis_compromise(F, weights=(0.40, 0.25, 0.20, 0.15)):
    """Select compromise solution using TOPSIS on Pareto set."""
    w = np.array(weights)
    F_norm = (F - F.min(axis=0)) / (np.ptp(F, axis=0) + 1e-10)
    # Ideal: min for all (since f1 is already negative)
    ideal   = F_norm.min(axis=0)
    antiid  = F_norm.max(axis=0)
    d_pos   = np.sqrt(((F_norm - ideal)**2 * w).sum(axis=1))
    d_neg   = np.sqrt(((F_norm - antiid)**2 * w).sum(axis=1))
    c_star  = d_neg / (d_pos + d_neg + 1e-10)
    return np.argmax(c_star), c_star


def run():
    st.markdown("<h1>🌐 Module 7 — NSGA-II Pareto Đa Mục Tiêu</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>4 mục tiêu: <b>GDP, Gini (Bất bình đẳng), CO₂, Rủi ro ròng</b> "
        "| 24 biến (6 vùng × 4 hạng mục) | Ràng buộc ngân sách & vùng</p>",
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 7")
    pop_size = st.sidebar.slider("Số nghiệm (pop_size)", 50, 500, 200, 50, key="m7_pop")
    n_gen    = st.sidebar.slider("Số thế hệ (n_gen)", 20, 200, 80, 20, key="m7_gen")
    w1 = st.sidebar.slider("w₁ GDP (maximize)", 0.10, 0.70, 0.40, 0.05, key="m7_w1")
    w2 = st.sidebar.slider("w₂ Gini (minimize)", 0.05, 0.50, 0.25, 0.05, key="m7_w2")
    w3 = st.sidebar.slider("w₃ CO₂ (minimize)", 0.05, 0.50, 0.20, 0.05, key="m7_w3")
    w4 = st.sidebar.slider("w₄ Risk (minimize)", 0.05, 0.50, 0.15, 0.05, key="m7_w4")
    topsis_weights = (w1, w2, w3, w4)

    use_pymoo = st.sidebar.checkbox("Dùng pymoo NSGA-II (nếu cài)", value=False, key="m7_pymoo")

    # ── Run optimization ─────────────────────────────────────
    cache_key = f"m7_{pop_size}_{n_gen}_{use_pymoo}_{w1}_{w2}_{w3}_{w4}"
    if "m7_result" not in st.session_state or st.session_state.get("m7_key") != cache_key:
        with st.spinner("🔄 Đang tìm tập Pareto..."):
            if use_pymoo:
                try:
                    from pymoo.core.problem import ElementwiseProblem
                    from pymoo.algorithms.moo.nsga2 import NSGA2
                    from pymoo.operators.crossover.sbx import SBX
                    from pymoo.operators.mutation.pm import PM
                    from pymoo.optimize import minimize as pymoo_minimize

                    class AIDEOMProblem(ElementwiseProblem):
                        def __init__(self):
                            super().__init__(n_var=24, n_obj=4, n_ieq_constr=14,
                                             xl=np.zeros(24), xu=np.ones(24)*XU)
                        def _evaluate(self, x, out, *args, **kwargs):
                            out["F"] = evaluate_objectives(x)
                            out["G"] = check_constraints(x)

                    algo = NSGA2(pop_size=min(pop_size, 100),
                                  crossover=SBX(eta=15), mutation=PM(eta=20),
                                  eliminate_duplicates=True)
                    res = pymoo_minimize(AIDEOMProblem(), algo,
                                         ("n_gen", min(n_gen, 50)),
                                         seed=42, verbose=False)
                    X_sol, F = res.X, res.F
                except Exception as e:
                    st.warning(f"pymoo lỗi: {e}. Dùng fallback.")
                    X_sol, F = simple_pareto_front(pop_size, n_gen)
            else:
                X_sol, F = simple_pareto_front(pop_size, n_gen)

        pareto_idx = compute_pareto_front(F)
        if len(pareto_idx) < 3:
            pareto_idx = np.arange(min(len(F), 50))  # fallback

        st.session_state["m7_result"] = (X_sol, F, pareto_idx)
        st.session_state["m7_key"] = cache_key

    X_sol, F, pareto_idx = st.session_state["m7_result"]
    F_pareto = F[pareto_idx]
    X_pareto = X_sol[pareto_idx]

    # Compromise solution
    comp_idx, c_star = topsis_compromise(F_pareto, topsis_weights)
    comp_x = X_pareto[comp_idx].reshape(6, 4)

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🌐 Nghiệm trên Pareto front", f"{len(F_pareto)}")
    with c2:
        st.metric("💹 GDP gain (thỏa hiệp)", f"{-F_pareto[comp_idx, 0]:,.0f}",
                  "nghìn tỷ VND")
    with c3:
        st.metric("⚖️ Gini MAD (thỏa hiệp)", f"{F_pareto[comp_idx, 1]:,.0f}")
    with c4:
        st.metric("🌱 CO₂ (thỏa hiệp)", f"{F_pareto[comp_idx, 2]:,.0f}")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "🌐 Scatter 3D Pareto", "📊 MRS & Parallel Coord", "✅ Nghiệm thỏa hiệp"
    ])

    with tab1:
        st.markdown("#### Tập Pareto front 3D (GDP × Gini × CO₂, màu=Risk)")
        f1_vals = -F_pareto[:, 0]  # GDP (positive = better)
        f2_vals = F_pareto[:, 1]   # Gini
        f3_vals = F_pareto[:, 2]   # CO2
        f4_vals = F_pareto[:, 3]   # Risk

        fig3d = go.Figure(go.Scatter3d(
            x=f1_vals, y=f2_vals, z=f3_vals,
            mode="markers",
            marker=dict(
                size=6,
                color=f4_vals,
                colorscale=[[0,"#FFDFD4"],[0.5,"#FF7F50"],[1,"#FF6347"]],
                showscale=True,
                colorbar=dict(title="Risk"),
                opacity=0.85,
            ),
            hovertemplate="GDP=%{x:.0f}<br>Gini=%{y:.0f}<br>CO2=%{z:.0f}<extra></extra>",
        ))
        # Mark compromise solution
        fig3d.add_trace(go.Scatter3d(
            x=[f1_vals[comp_idx]], y=[f2_vals[comp_idx]], z=[f3_vals[comp_idx]],
            mode="markers",
            marker=dict(size=15, color="#3A1A14", symbol="diamond"),
            name="Nghiệm thỏa hiệp",
        ))
        fig3d.update_layout(
            **{k: v for k, v in LAYOUT_BASE.items() if k not in ["xaxis", "yaxis"]},
            scene=dict(
                xaxis_title="GDP gain",
                yaxis_title="Gini MAD",
                zaxis_title="CO₂",
                bgcolor="rgba(255,245,240,0.3)",
            ),
            title="Pareto Front 3D: Trade-off GDP × Gini × CO₂",
            height=550,
        )
        st.plotly_chart(fig3d, use_container_width=True)

    with tab2:
        st.markdown("#### MRS — Marginal Rate of Substitution (GDP vs Gini)")
        sort_by_gini = np.argsort(F_pareto[:, 1])
        gini_sorted  = F_pareto[sort_by_gini, 1]
        gdp_sorted   = -F_pareto[sort_by_gini, 0]

        mrs_vals = []
        for i in range(1, len(gini_sorted)):
            dg = gini_sorted[i] - gini_sorted[i-1]
            dy = gdp_sorted[i]  - gdp_sorted[i-1]
            mrs_vals.append(dy / dg if abs(dg) > 1e-6 else np.nan)

        df_mrs = pd.DataFrame({
            "Điểm": range(1, len(mrs_vals)+1),
            "ΔGini": [f"{gini_sorted[i+1]-gini_sorted[i]:+.1f}" for i in range(len(mrs_vals))],
            "ΔGDP":  [f"{gdp_sorted[i+1]-gdp_sorted[i]:+.1f}" for i in range(len(mrs_vals))],
            "MRS (ΔGDP/ΔGini)": [f"{m:.2f}" if not np.isnan(m) else "—" for m in mrs_vals],
        })
        st.dataframe(df_mrs.head(15), use_container_width=True, hide_index=True)

        # Parallel Coordinates of Pareto front
        st.markdown("#### Parallel Coordinates — Tập Pareto front")
        df_pc = pd.DataFrame({
            "GDP": f1_vals,
            "Gini": f2_vals,
            "CO₂": f3_vals,
            "Risk": f4_vals,
            "C*": c_star,
        })
        dims = [
            dict(label="GDP gain", values=df_pc["GDP"].tolist()),
            dict(label="Gini MAD", values=df_pc["Gini"].tolist()),
            dict(label="CO₂", values=df_pc["CO₂"].tolist()),
            dict(label="Rủi ro", values=df_pc["Risk"].tolist()),
        ]
        fig_pc = go.Figure(go.Parcoords(
            line=dict(color=df_pc["C*"].tolist(),
                      colorscale=[[0,"#FFDFD4"],[0.5,"#FF7F50"],[1,"#FF6347"]],
                      showscale=True,
                      colorbar=dict(title="C* TOPSIS")),
            dimensions=dims,
            labelfont=dict(color="#3A1A14"),
        ))
        fig_pc.update_layout(**{k: v for k, v in LAYOUT_BASE.items() if k not in ["xaxis","yaxis"]},
                              title="Parallel Coordinates tập Pareto front", height=400)
        st.plotly_chart(fig_pc, use_container_width=True)

    with tab3:
        st.markdown("#### Nghiệm thỏa hiệp (TOPSIS trên Pareto front)")
        comp_alloc_df = pd.DataFrame(
            comp_x,
            index=REGION_NAMES,
            columns=CAT_NAMES,
        )
        comp_alloc_df["Tổng vùng"] = comp_alloc_df.sum(axis=1)

        st.dataframe(comp_alloc_df.style.format("{:.0f}"), use_container_width=True)

        # Grouped bar
        fig_comp = go.Figure()
        for j, cat in enumerate(CAT_NAMES):
            fig_comp.add_trace(go.Bar(
                x=REGION_NAMES, y=comp_x[:, j],
                name=cat, marker_color=CHART_SEQUENCE[j],
            ))
        fig_comp.update_layout(**LAYOUT_BASE, barmode="stack",
                                title="Phân bổ nghiệm thỏa hiệp theo vùng & hạng mục",
                                height=400)
        st.plotly_chart(fig_comp, use_container_width=True)

    # ── AI Panel ──────────────────────────────────────────────
    summary = (
        f"Tập Pareto: {len(F_pareto)} nghiệm\n"
        f"TOPSIS weights: GDP={w1}, Gini={w2}, CO2={w3}, Risk={w4}\n"
        f"Nghiệm thỏa hiệp: GDP_gain={-F_pareto[comp_idx,0]:.0f}, Gini={F_pareto[comp_idx,1]:.0f}, "
        f"CO2={F_pareto[comp_idx,2]:.0f}, Risk={F_pareto[comp_idx,3]:.0f}\n"
        f"Phân bổ vùng thỏa hiệp: {dict(zip(REGION_NAMES, comp_x.sum(axis=1).tolist()))}"
    )
    render_ai_panel("M7 — NSGA-II Pareto đa mục tiêu", summary)
