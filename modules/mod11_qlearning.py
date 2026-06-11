"""
modules/mod11_qlearning.py
Module 11 — Q-Learning (RL): MDP 81 trạng thái × 5 hành động
"""
import numpy as np
import pandas as pd
import streamlit as st

from core import render_ai_panel, line_chart, bar_chart, CHART_SEQUENCE, LAYOUT_BASE
import plotly.graph_objects as go

# ── MDP Parameters ────────────────────────────────────────────
N_STATES  = 81   # 3^4
N_ACTIONS = 5
ACTIONS = np.array([
    [0.70, 0.10, 0.10, 0.10],  # a0: Truyền thống
    [0.40, 0.25, 0.15, 0.20],  # a1: Cân bằng
    [0.25, 0.45, 0.15, 0.15],  # a2: Số hóa nhanh
    [0.20, 0.20, 0.45, 0.15],  # a3: AI dẫn dắt
    [0.30, 0.20, 0.10, 0.40],  # a4: Bao trùm
])
ACTION_NAMES = ["Truyền thống", "Cân bằng", "Số hóa nhanh", "AI dẫn dắt", "Bao trùm"]
BUDGET_YEAR  = 1000.0  # nghìn tỷ/năm


def state_idx(s: list) -> int:
    return s[0] * 27 + s[1] * 9 + s[2] * 3 + s[3]


def get_initial_state():
    return [1, 0, 0, 0]  # Medium GDP, Low Digital, Low AI, Low Unemployment


def transition(state, action_idx, rng):
    """Simulate one-year transition and return (next_state, reward)."""
    alloc = ACTIONS[action_idx] * BUDGET_YEAR
    K_inv, D_inv, AI_inv, H_inv = alloc

    # Simple economic simulation
    dGDP       = 5.0 + K_inv * 0.003 + D_inv * 0.005 + AI_inv * 0.008 + H_inv * 0.004 + rng.normal(0, 0.5)
    dD         = D_inv * 0.04 + rng.normal(0, 0.3)
    dAI        = AI_inv * 0.05 + rng.normal(0, 2)
    dUnemploy  = -H_inv * 0.002 + AI_inv * 0.001 + rng.normal(0, 0.3)
    CyberRisk  = AI_inv * 0.001 + rng.uniform(0, 0.5)
    Emission   = K_inv * 0.002 + rng.uniform(0, 0.3)

    # State update
    D_level = state[1]
    new_D_level = max(0, min(2, D_level + (1 if dD > 5 else (-1 if dD < 0 else 0))))
    new_s = [
        0 if dGDP < 5.5 else (2 if dGDP > 7.0 else 1),
        new_D_level,
        0 if AI_inv < 150 else (2 if AI_inv > 300 else 1),
        0 if dUnemploy < 0 else (2 if dUnemploy > 1.5 else 1),
    ]

    # Reward
    R = 0.40 * dGDP - 0.25 * dUnemploy - 0.20 * CyberRisk - 0.15 * Emission
    return new_s, R


def run_qlearning(n_episodes, alpha, gamma, eps_start, eps_end, eps_decay, T=10, seed=42):
    """Train Q-table using epsilon-greedy Q-learning."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    episode_rewards = []
    moving_avg = []

    for ep in range(n_episodes):
        state = get_initial_state()
        total_R = 0.0
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / eps_decay)

        for t in range(T):
            s_idx = state_idx(state)
            if rng.random() < eps:
                action = rng.integers(N_ACTIONS)
            else:
                action = int(np.argmax(Q[s_idx]))

            next_state, R = transition(state, action, rng)
            ns_idx = state_idx(next_state)

            # Q-update
            Q[s_idx, action] += alpha * (R + gamma * np.max(Q[ns_idx]) - Q[s_idx, action])
            state = next_state
            total_R += R

        episode_rewards.append(total_R)
        if len(episode_rewards) >= 50:
            moving_avg.append(np.mean(episode_rewards[-50:]))
        else:
            moving_avg.append(np.mean(episode_rewards))

    return Q, episode_rewards, moving_avg


def extract_policy(Q):
    """Get greedy policy from Q-table."""
    return np.argmax(Q, axis=1)


def run():
    st.markdown("<h1>🤖 Module 11 — Q-Learning Chính Sách Kinh Tế Số</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6B3A2A;'>MDP: <b>81 trạng thái × 5 hành động</b> | ε-greedy | "
        "Reward = 0.4·ΔGDP - 0.25·ΔUnemploy - 0.20·CyberRisk - 0.15·Emission</p>",
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Module 11")
    n_episodes  = st.sidebar.slider("Số episodes", 1000, 20000, 8000, 1000, key="m11_ep")
    alpha       = st.sidebar.slider("α (Learning rate)", 0.01, 0.5, 0.10, 0.01, key="m11_a")
    gamma       = st.sidebar.slider("γ (Discount factor)", 0.80, 0.99, 0.95, 0.01, key="m11_g")
    eps_start   = st.sidebar.slider("ε start (exploration)", 0.5, 1.0, 1.0, 0.05, key="m11_es")
    eps_end     = st.sidebar.slider("ε end (exploitation)", 0.01, 0.20, 0.05, 0.01, key="m11_ee")
    eps_decay   = st.sidebar.slider("ε decay (episodes)", 1000, 10000, 5000, 500, key="m11_ed")
    eval_seed   = st.sidebar.slider("Random seed mô phỏng", 1, 100, 42, 1, key="m11_seed")

    # ── Train ─────────────────────────────────────────────────
    cache_key = f"m11_{n_episodes}_{alpha}_{gamma}_{eps_start}_{eps_end}_{eps_decay}"
    if "m11_result" not in st.session_state or st.session_state.get("m11_key") != cache_key:
        with st.spinner(f"🔄 Đang huấn luyện Q-Learning ({n_episodes} episodes)..."):
            Q, rewards, ma = run_qlearning(n_episodes, alpha, gamma,
                                            eps_start, eps_end, eps_decay)
        policy = extract_policy(Q)
        st.session_state["m11_result"] = {"Q": Q, "rewards": rewards, "ma": ma, "policy": policy}
        st.session_state["m11_key"] = cache_key

    r = st.session_state["m11_result"]
    Q, rewards, ma, policy = r["Q"], r["rewards"], r["ma"], r["policy"]

    # Metrics
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("📈 Reward trung bình (cuối)", f"{np.mean(rewards[-500:]):.2f}")
    with c2:
        best_action = policy[state_idx([1, 1, 1, 0])]  # Normal state
        st.metric("🎯 Chính sách tốt nhất (trạng thái cơ sở)", ACTION_NAMES[best_action])
    with c3:
        st.metric("🧠 Số trạng thái đã khám phá",
                  f"{int((np.max(np.abs(Q), axis=1) > 0.01).sum())}/81")

    # ── Tabs ──────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📈 Learning curve", "📊 So sánh chính sách", "📋 Hành vi tại 4 trạng thái"
    ])

    with tab1:
        st.markdown("#### Đường cong học tập (Moving Average 50 episodes)")
        ep_range = list(range(1, len(ma)+1))
        fig = line_chart(ep_range,
                          {"Moving Avg (50)": ma,
                           "Reward thô": rewards[:len(ma)]},
                          title=f"Learning Curve — {n_episodes} episodes", height=400)
        fig.update_xaxes(title_text="Episode")
        fig.update_yaxes(title_text="Total Reward")
        # Mark convergence
        conv_ep = int(eps_decay * 1.2)
        if conv_ep < len(ma):
            fig.add_vline(x=conv_ep, line_dash="dash", line_color="#FF9F7C",
                          annotation_text=f"ε≈min (ep {conv_ep})")
        st.plotly_chart(fig, use_container_width=True, theme=None)

        # Policy trajectory
        st.markdown("#### Policy Trajectory: Mô phỏng chuỗi hành động 2026-2035")
        state_sim = [1, 0, 0, 0]
        traj_actions, traj_rewards, traj_states = [], [], []
        rng_test = np.random.default_rng(eval_seed)
        for yr in range(2026, 2036):
            s_idx_sim = state_idx(state_sim)
            act = int(np.argmax(Q[s_idx_sim]))
            next_s, rew = transition(state_sim, act, rng_test)
            traj_actions.append(act)
            traj_rewards.append(rew)
            traj_states.append(state_sim.copy())
            state_sim = next_s

        fig_traj = go.Figure()
        years_traj = list(range(2026, 2036))
        fig_traj.add_trace(go.Scatter(
            x=years_traj, y=traj_actions, mode="lines+markers+text",
            text=[ACTION_NAMES[a][:10] for a in traj_actions],
            textposition="top center",
            textfont=dict(size=8),
            marker=dict(size=14, color=[CHART_SEQUENCE[a] for a in traj_actions]),
            line=dict(color="#FF9F7C", width=1.5),
        ))
        fig_traj.update_layout(**{k:v for k,v in LAYOUT_BASE.items() if k not in ["xaxis", "yaxis"]},
                                title="Policy Trajectory: Chuỗi chính sách tối ưu 2026-2035",
                                yaxis=dict(ticktext=ACTION_NAMES, tickvals=list(range(5)),
                                           tickfont=dict(color="#3A1A14", size=11),
                                           gridcolor="rgba(255,159,124,0.25)"),
                                xaxis=dict(tickfont=dict(color="#3A1A14", size=11)),
                                height=350)
        st.plotly_chart(fig_traj, use_container_width=True, theme=None)

    with tab2:
        st.markdown("#### So sánh tổng reward theo chính sách (mô phỏng)")
        policy_results = {}
        rng_eval = np.random.default_rng(eval_seed)
        for a_fixed in range(N_ACTIONS):
            total_r = 0.0
            s = [1, 0, 0, 0]
            for t in range(10):
                ns, r_t = transition(s, a_fixed, rng_eval)
                total_r += r_t
                s = ns
            policy_results[ACTION_NAMES[a_fixed]] = total_r

        # Q-Learning policy
        s_ql = [1, 0, 0, 0]
        total_ql = 0.0
        rng_ql = np.random.default_rng(eval_seed)
        for t in range(10):
            act = int(np.argmax(Q[state_idx(s_ql)]))
            ns, r_t = transition(s_ql, act, rng_ql)
            total_ql += r_t
            s_ql = ns
        policy_results["Q-Learning*"] = total_ql

        names = list(policy_results.keys())
        vals  = list(policy_results.values())
        colors = CHART_SEQUENCE[:5] + ["#3A1A14"]

        fig_pol = bar_chart(names, vals,
                             title="Tổng reward 10 năm theo chính sách cố định vs Q-Learning",
                             colors=colors, text=[f"{v:.1f}" for v in vals], height=380)
        fig_pol.update_layout(
            xaxis=dict(tickfont=dict(color="#3A1A14", size=11)),
            yaxis=dict(tickfont=dict(color="#3A1A14", size=11))
        )
        st.plotly_chart(fig_pol, use_container_width=True, theme=None)

    with tab3:
        st.markdown("#### Hành vi Q-agent tại 4 trạng thái đặc biệt")
        special_states = [
            ([2, 2, 2, 0], "Tốt nhất: GDP cao, Digital cao, AI cao, Việc làm tốt"),
            ([0, 0, 0, 2], "Khủng hoảng: Tất cả thấp, Thất nghiệp cao"),
            ([1, 0, 1, 0], "Cơ sở: GDP TB, AI TB"),
            ([1, 1, 0, 1], "Cảnh báo: GDP TB, Digital TB, Thất nghiệp cao"),
        ]
        rows = []
        for s, desc in special_states:
            si  = state_idx(s)
            q_v = Q[si]
            best = int(np.argmax(q_v))
            rows.append({
                "Trạng thái": desc,
                "Chính sách Q*": ACTION_NAMES[best],
                "Q-value tốt nhất": f"{q_v[best]:.3f}",
                "Q-values (tất cả)": " | ".join([f"{ACTION_NAMES[a][:6]}={q_v[a]:.2f}" for a in range(5)]),
            })
        df_special = pd.DataFrame(rows)
        st.dataframe(df_special, use_container_width=True, hide_index=True)

        # Q-table heatmap (top 20 states with highest activity / explored states)
        st.markdown("#### Heatmap Q-table (Các trạng thái đã được khám phá)")
        
        state_activity = np.max(np.abs(Q), axis=1)
        # Only take states that are actually explored (activity > 0.01)
        explored_indices = np.where(state_activity > 0.01)[0]
        
        if len(explored_indices) == 0:
            active_indices = np.arange(10)
        else:
            # Sort active indices by activity descending
            sorted_explored = explored_indices[np.argsort(state_activity[explored_indices])[::-1]]
            # Take at most 20 states
            active_indices = sorted_explored[:20]
            # Sort them ascending by state index to keep y-axis ordered logically
            active_indices = np.sort(active_indices)
            
        q_sample = Q[active_indices, :]
        
        gdp_lbl = ["Thấp", "TB", "Cao"]
        dig_lbl = ["Thấp", "TB", "Cao"]
        ai_lbl  = ["Thấp", "TB", "Cao"]
        une_lbl = ["Thấp", "TB", "Cao"]
        
        y_labels = []
        for si in active_indices:
            g = si // 27
            r = si % 27
            d = r // 9
            r = r % 9
            a = r // 3
            u = r % 3
            y_labels.append(f"s{si} (GDP: {gdp_lbl[g]} | D: {dig_lbl[d]} | AI: {ai_lbl[a]} | TN: {une_lbl[u]})")
            
        fig_qhm = go.Figure(go.Heatmap(
            z=q_sample,
            x=ACTION_NAMES,
            y=y_labels,
            colorscale=[[0,"#FFDFD4"],[0.5,"#FF7F50"],[1,"#FF6347"]],
            hovertemplate="State %{y}, Action %{x}: Q=%{z:.3f}<extra></extra>",
            xgap=2,
            ygap=2
        ))
        
        # Override margin l to accommodate longer labels and enforce dark ticks
        layout_qhm = LAYOUT_BASE.copy()
        layout_qhm["margin"] = dict(l=260, r=40, t=50, b=40)
        if "xaxis" in layout_qhm:
            del layout_qhm["xaxis"]
        if "yaxis" in layout_qhm:
            del layout_qhm["yaxis"]
        
        fig_qhm.update_layout(
            **layout_qhm,
            title="Q-table heatmap",
            height=500,
            xaxis=dict(
                tickfont=dict(color="#3A1A14", size=11, family="Inter"),
                title=dict(text="Hành động", font=dict(color="#3A1A14", size=12, family="Inter"))
            ),
            yaxis=dict(
                tickfont=dict(color="#3A1A14", size=10, family="Inter"),
                title=dict(text="Trạng thái", font=dict(color="#3A1A14", size=12, family="Inter"))
            )
        )
        st.plotly_chart(fig_qhm, use_container_width=True, theme=None)

    # ── AI Panel ──────────────────────────────────────────────
    best_global = ACTION_NAMES[int(np.argmax(Q.max(axis=1).mean()))]
    summary = (
        f"Q-Learning: {n_episodes} episodes, α={alpha}, γ={gamma}\n"
        f"ε: {eps_start} → {eps_end} (decay over {eps_decay} episodes)\n"
        f"Reward TB (cuối): {np.mean(rewards[-500:]):.2f}\n"
        f"Chính sách tốt nhất (trạng thái cơ sở [1,1,1,0]): "
        f"{ACTION_NAMES[policy[state_idx([1,1,1,0])]]}\n"
        f"Policy trajectory 2026-2030: {[ACTION_NAMES[a] for a in traj_actions[:5]]}"
    )
    render_ai_panel("M11 — Q-Learning chính sách kinh tế số", summary)
