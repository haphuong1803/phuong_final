"""
core/ai_agent.py
Gemini AI wrapper for AIDEOM-VN analysis panels
"""
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

POLICY_CONTEXT = """
Bối cảnh chính sách Việt Nam:
- NQ 57-NQ/TW (12/2024): Đột phá KH-CN, AI, CĐS Quốc gia; mục tiêu 2030 Top 3 ĐNA về AI, KTS >30% GDP
- QĐ 749/QĐ-TTg (06/2020): Chuyển đổi số Quốc gia giai đoạn 2025-2030
- QĐ 127/QĐ-TTg (01/2021): Chiến lược AI quốc gia đến 2030
- QĐ 411/QĐ-TTg (03/2022): Kinh tế số và xã hội số
- NQ 81/2023/QH15: Quy hoạch tổng thể quốc gia, phát triển vùng cân bằng
- Cam kết COP26: Net zero 2050
"""


def get_client():
    """Initialize Gemini client. Returns None if no API key."""
    try:
        import google.generativeai as genai
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key or api_key == "your_gemini_api_key_here":
            return None
        genai.configure(api_key=api_key)
        return genai.GenerativeModel("gemini-2.5-flash")
    except Exception:
        return None


def analyze_result(module_name: str, results_summary: str, extra_context: str = "") -> str:
    """
    Call Gemini to analyze results and return Markdown (Vietnamese).
    Falls back to a placeholder if no API key or error.
    """
    client = get_client()
    if client is None:
        return (
            "⚠️ **Chưa cấu hình Gemini API Key.**\n\n"
            "Vui lòng thêm `GEMINI_API_KEY=your_key` vào file `.env` "
            "để kích hoạt tính năng phân tích AI.\n\n"
            f"*Kết quả module {module_name} đã được tính toán thành công — "
            "bật AI để nhận phân tích chuyên sâu.*"
        )

    prompt = f"""
{POLICY_CONTEXT}

Bạn là chuyên gia kinh tế vĩ mô và chính sách số Việt Nam.
Module phân tích: **{module_name}**

Kết quả tính toán:
{results_summary}

{extra_context}

Hãy phân tích kết quả trên theo 3-5 đoạn văn bằng tiếng Việt, bao gồm:
1. Diễn giải kết quả chính và ý nghĩa kinh tế
2. Liên hệ với bối cảnh chính sách Việt Nam (NQ/QĐ liên quan)
3. Khuyến nghị chính sách cụ thể
4. Rủi ro hoặc hạn chế cần lưu ý
Định dạng Markdown, ngắn gọn, học thuật nhưng dễ hiểu.
"""

    try:
        response = client.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"❌ Lỗi khi gọi Gemini API: {str(e)}"


def render_ai_panel(module_name: str, results_summary: str, extra_context: str = "") -> None:
    """
    Render the AI analysis expander panel in Streamlit.
    Results are cached in session_state to avoid re-calling API on reruns.
    """
    key = f"ai_{module_name}"
    with st.expander("🤖 Phân tích AI (Gemini)", expanded=False):
        if st.button("▶ Chạy phân tích AI", key=f"btn_{key}"):
            with st.spinner("Đang phân tích với Gemini AI..."):
                result = analyze_result(module_name, results_summary, extra_context)
            st.session_state[key] = result

        if key in st.session_state:
            st.markdown(
                f"<div class='ai-box'>{st.session_state[key]}</div>",
                unsafe_allow_html=True,
            )
