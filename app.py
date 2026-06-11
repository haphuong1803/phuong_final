"""
app.py — AIDEOM-VN Dashboard Entry Point
Artificial Intelligence-Driven Economic Optimization Model for Vietnam
"""
import streamlit as st
from pathlib import Path

# ── Page Config (must be first Streamlit call) ───────────────
st.set_page_config(
    page_title="AIDEOM-VN | Tối ưu Kinh tế số Việt Nam",
    layout="wide",
    page_icon="🇻🇳",
    initial_sidebar_state="expanded",
)

# ── Load CSS ─────────────────────────────────────────────────
css_path = Path(__file__).parent / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Module Registry ──────────────────────────────────────────
MODULES = {
    "🏠 Trang chủ": "home",
    "📊 M1 — Cobb-Douglas mở rộng": "mod01",
    "📐 M2 — LP Phân bổ ngân sách": "mod02",
    "🏆 M3 — MCDM Xếp hạng ngành": "mod03",
    "🗺️ M4 — LP Phân bổ vùng": "mod04",
    "🎯 M5 — MIP Danh mục dự án": "mod05",
    "⚖️ M6 — TOPSIS Xếp hạng vùng": "mod06",
    "🌐 M7 — NSGA-II Pareto đa mục tiêu": "mod07",
    "⏱️ M8 — Tối ưu động (NLP)": "mod08",
    "👷 M9 — Mô phỏng lao động": "mod09",
    "🎲 M10 — Stochastic LP": "mod10",
    "🤖 M11 — Q-Learning (RL)": "mod11",
    "🔗 M12 — Đồ án tổng hợp": "mod12",
}

MODULE_META = {
    "mod01": {"icon": "📊", "bai": "Bài 1", "title": "Cobb-Douglas mở rộng",
               "desc": "Hàm sản xuất 5 nhân tố: Vốn, Lao động, KTS, AI, Nhân lực số", "color": "#FF6347"},
    "mod02": {"icon": "📐", "bai": "Bài 2", "title": "LP Phân bổ ngân sách",
               "desc": "Quy hoạch tuyến tính phân bổ 4 hạng mục đầu tư số", "color": "#FF7F50"},
    "mod03": {"icon": "🏆", "bai": "Bài 3", "title": "MCDM Xếp hạng ngành",
               "desc": "Phương pháp WSM cho 10 ngành kinh tế theo 7 tiêu chí", "color": "#FF9F7C"},
    "mod04": {"icon": "🗺️", "bai": "Bài 4", "title": "LP Đa vùng (Fairness)",
               "desc": "Tối ưu phân bổ vốn 6 vùng kinh tế với ràng buộc công bằng", "color": "#FFBFA8"},
    "mod05": {"icon": "🎯", "bai": "Bài 5", "title": "MIP Danh mục dự án",
               "desc": "Bài toán Knapsack nhị phân chọn 15 dự án chiến lược", "color": "#FF6347"},
    "mod06": {"icon": "⚖️", "bai": "Bài 6", "title": "TOPSIS Xếp hạng vùng",
               "desc": "TOPSIS 8 tiêu chí cho 6 vùng, so sánh trọng số entropy vs chuyên gia", "color": "#FF7F50"},
    "mod07": {"icon": "🌐", "bai": "Bài 7", "title": "NSGA-II Pareto",
               "desc": "Tối ưu đa mục tiêu: GDP, Gini, CO2, Rủi ro ròng (24 biến)", "color": "#FF9F7C"},
    "mod08": {"icon": "⏱️", "bai": "Bài 8", "title": "Tối ưu động (NLP)",
               "desc": "Phúc lợi tối đa liên thời gian với 40 biến quyết định (SLSQP)", "color": "#FFBFA8"},
    "mod09": {"icon": "👷", "bai": "Bài 9", "title": "Mô phỏng lao động",
               "desc": "NetJob = Tạo mới + Nâng cấp - Dịch chuyển, LP 8 ngành", "color": "#FF6347"},
    "mod10": {"icon": "🎲", "bai": "Bài 10", "title": "Stochastic LP",
               "desc": "Two-stage LP 4 kịch bản, tính EVPI và VSS", "color": "#FF7F50"},
    "mod11": {"icon": "🤖", "bai": "Bài 11", "title": "Q-Learning (RL)",
               "desc": "MDP 81 trạng thái × 5 hành động, ε-greedy policy", "color": "#FF9F7C"},
    "mod12": {"icon": "🔗", "bai": "Bài 12", "title": "Đồ án tổng hợp",
               "desc": "AIDEOM-VN Index tổng hợp 6 kịch bản, Monte Carlo fan chart", "color": "#FF6347"},
}


# ── Sidebar Navigation ────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem;'>
        <div style='background: linear-gradient(135deg, #FF6347, #FF9F7C); color: #FFFFFF; display: inline-flex; align-items: center; justify-content: center; width: 64px; height: 64px; border-radius: 50%; font-weight: 800; font-size: 1.8rem; margin-bottom: 12px; box-shadow: inset 2px 2px 5px rgba(255,255,255,0.6), inset -2px -2px 5px rgba(0,0,0,0.1), 0 4px 10px rgba(255,99,71,0.3); text-shadow: 1px 1px 2px rgba(0,0,0,0.1);'>VN</div>
        <div style='font-size:1.1rem; font-weight:800; color:#3A1A14; letter-spacing:1px;'>AIDEOM-VN</div>
        <div style='font-size:0.75rem; color:#3A1A14; margin-top:4px;'>Tối ưu Kinh tế số Việt Nam</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    selected = st.selectbox(
        "📌 Chọn Module",
        list(MODULES.keys()),
        key="main_nav",
    )
    page = MODULES[selected]

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#3A1A14; line-height:1.6;'>
    <b>📋 Chính sách liên quan</b><br>
    • NQ 57-NQ/TW (2024)<br>
    • QĐ 749/QĐ-TTg (2020)<br>
    • QĐ 127/QĐ-TTg (2021)<br>
    • QĐ 411/QĐ-TTg (2022)<br>
    • NQ 81/2023/QH15
    </div>
    """, unsafe_allow_html=True)


# ── Home Page ─────────────────────────────────────────────────
def render_home():
    st.markdown(
        "<h1 style='text-align:center; font-size:2.4rem;'>AIDEOM-VN Dashboard</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='text-align:center; color:#3A1A14; font-size:1.05rem; margin-bottom:2rem;'>"
        "Artificial Intelligence-Driven Economic Optimization Model for Vietnam | 2026–2030</p>",
        unsafe_allow_html=True
    )

    # Stats row
    from core import load_macro, load_sectors, load_regions
    macro = load_macro()
    sectors = load_sectors()
    regions = load_regions()

    latest = macro.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🇻🇳 GDP 2025", f"${latest['GDP_billion_USD']:.0f}B USD",
                  f"+{latest['GDP_growth_pct']:.2f}%")
    with c2:
        st.metric("💻 Kinh tế số", f"{latest['digital_economy_share_GDP_pct']:.1f}% GDP",
                  "Mục tiêu >30% năm 2030")
    with c3:
        st.metric("🏭 Số ngành phân tích", f"{len(sectors)} ngành",
                  "10 ngành kinh tế chủ chốt")
    with c4:
        st.metric("🗺️ Số vùng kinh tế", f"{len(regions)} vùng",
                  "6 vùng trên cả nước")

    st.markdown("<br>", unsafe_allow_html=True)

    # Module cards — 4 columns × 3 rows
    mods = list(MODULE_META.items())
    for row in range(3):
        cols = st.columns(4)
        for col_idx in range(4):
            idx = row * 4 + col_idx
            if idx >= len(mods):
                break
            mod_key, meta = mods[idx]
            with cols[col_idx]:
                st.markdown(f"""
                <div style='
                    background: rgba(255,223,212,0.92);
                    border: 1.5px solid rgba(255,159,124,0.5);
                    border-radius: 14px;
                    padding: 1.2rem 1rem;
                    margin-bottom: 0.8rem;
                    min-height: 145px;
                    box-shadow: 0 4px 20px rgba(255,99,71,0.12);
                    transition: all 0.3s ease;
                    cursor: pointer;
                '>
                    <div style='font-size:1.7rem;'>{meta["icon"]}</div>
                    <div style='color:{meta["color"]}; font-size:0.75rem; font-weight:700;
                                margin-top:0.3rem; letter-spacing:0.5px;'>{meta["bai"].upper()}</div>
                    <div style='color:#3A1A14; font-weight:700; font-size:0.9rem;
                                margin:0.25rem 0;'>{meta["title"]}</div>
                    <div style='color:#3A1A14; font-size:0.76rem; line-height:1.4;'>{meta["desc"]}</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:#3A1A14; font-size:0.8rem; padding:1rem;'>
        AIDEOM-VN v1.0 | Dữ liệu: GSO, MoST, Ngân hàng Thế giới | Năm học 2025-2026
    </div>
    """, unsafe_allow_html=True)


# ── Router ────────────────────────────────────────────────────
if page == "home":
    render_home()
elif page == "mod01":
    from modules import mod01_production as mod
    mod.run()
elif page == "mod02":
    from modules import mod02_lp_simple as mod
    mod.run()
elif page == "mod03":
    from modules import mod03_mcdm as mod
    mod.run()
elif page == "mod04":
    from modules import mod04_lp_regional as mod
    mod.run()
elif page == "mod05":
    from modules import mod05_mip_knapsack as mod
    mod.run()
elif page == "mod06":
    from modules import mod06_topsis as mod
    mod.run()
elif page == "mod07":
    from modules import mod07_nsga2 as mod
    mod.run()
elif page == "mod08":
    from modules import mod08_dynamic_nlp as mod
    mod.run()
elif page == "mod09":
    from modules import mod09_labor as mod
    mod.run()
elif page == "mod10":
    from modules import mod10_stochastic as mod
    mod.run()
elif page == "mod11":
    from modules import mod11_qlearning as mod
    mod.run()
elif page == "mod12":
    from modules import mod12_integration as mod
    mod.run()
