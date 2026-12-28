import base64
import logging
import streamlit as st
from backend import run_agent
from memory import load_msgs, replace_msgs, clear_facts, load_facts, delete_fact

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Health Buddy", page_icon="./logo.png", layout="centered")
st.caption("Not medical advice. This assistant provides general information and does not replace a healthcare professional.")

# ---------- SIDEBAR / STATE ----------
uid = st.sidebar.text_input("Your name", value="guest").strip() or "guest"
length = st.sidebar.selectbox("Answer length", ["short", "medium", "long"], index=1)
with st.sidebar.expander("What I remember"):
    saved_facts = load_facts(uid)
    if not saved_facts:
        st.caption("No saved facts.")
    for fact_index, fact in enumerate(saved_facts):
        fact_col, action_col = st.columns([4, 1])
        with fact_col:
            st.write(fact)
        with action_col:
            if st.button("Delete", key=f"delete_fact_{fact_index}"):
                delete_fact(uid, fact)
                st.rerun()

if st.session_state.get("uid") != uid:          # first run or user switched
    st.session_state.uid = uid
    st.session_state.messages = load_msgs(uid)
    st.session_state.edit_idx = None

def commit():
    replace_msgs(uid, st.session_state.messages)

def respond():
    try:
        with st.spinner("Thinking… "):
            ans = st.write_stream(run_agent(st.session_state.messages, length, uid))
    except Exception:
        logger.exception("Response generation failed")
        st.error("I couldn't complete that response right now. Please try again.")
        return
    st.session_state.messages.append({"role": "assistant", "content": ans})
    commit()
    st.rerun()

if st.sidebar.button("➕ New chat"):
    st.session_state.messages = []
    st.session_state.edit_idx = None
    commit()
    st.rerun()

if st.sidebar.button("🗑️ Delete my data"):
    st.session_state.messages = []
    st.session_state.edit_idx = None
    commit()
    clear_facts(uid)
    st.session_state.deletion_confirmed = True
    st.rerun()

# ---------- CSS ----------
st.markdown("""
<style>
.centered-header { display:flex; align-items:center; justify-content:center; gap:12px; margin-top:1.5rem; margin-bottom:0.3rem; }
.centered-header h1 { font-family:'Times New Roman',Times,serif; font-size:3.2rem; font-weight:700; margin:0; }
.centered-header img { height:65px; width:65px; }
div.stButton > button { border-radius:20px; padding:8px 18px; background:#1c1f26; color:#e5e7eb;
    border:1px solid rgba(255,255,255,0.1); font-size:14px; font-family:'Times New Roman',Times,serif; }
div.stButton > button:hover { border-color:rgba(139,92,246,0.6); background:#23262f; }
.home-page-marker { height:0; }
.stApp:has(.home-page-marker) [data-testid='stMainBlockContainer'] {
    padding-top:1rem;
    padding-bottom:1rem;
}
.stApp:has(.home-page-marker) [data-testid='stMain'] .stVerticalBlock { gap:0.65rem; }
.stApp:has(.home-page-marker) .centered-header { margin-top:0.25rem; margin-bottom:0; }
.stApp:has(.home-page-marker) .centered-header h1 { font-size:clamp(2.1rem, 5vh, 3.2rem); }
.stApp:has(.home-page-marker) .centered-header img { height:clamp(44px, 8vh, 65px); width:clamp(44px, 8vh, 65px); }
.stApp:has(.home-page-marker) [data-testid='stButton'] button { padding:6px 12px; }
@media (max-height:700px) {
    .stApp:has(.home-page-marker) [data-testid='stMainBlockContainer'] { padding-top:0.5rem; padding-bottom:0.5rem; }
    .stApp:has(.home-page-marker) [data-testid='stMain'] .stVerticalBlock { gap:0.35rem; }
}
</style>
""", unsafe_allow_html=True)

is_home = len(st.session_state.messages) == 0
if is_home:
    st.markdown("<div class='home-page-marker'></div>", unsafe_allow_html=True)
    if st.session_state.pop("deletion_confirmed", False):
        st.success("Your chats and facts were deleted.")

# ---------- HEADER ----------
quick_prompt = None

if is_home:
    _, col2, _ = st.columns([1, 3, 1])
    with col2:
        with open("./logo.png", "rb") as f:
            logo_b64 = base64.b64encode(f.read()).decode()
        st.markdown(
            f"<div class='centered-header'><img src='data:image/png;base64,{logo_b64}'><h1>Health Buddy</h1></div>",
            unsafe_allow_html=True)
        st.markdown(
            "<p style='text-align:center; font-family:Times New Roman,serif; color:#9ca3af; margin-top:0;'>"
            "Your AI health & wellness companion</p>", unsafe_allow_html=True)

        with st.form("home_input", clear_on_submit=True):
            typed = st.text_input("Ask", placeholder="How can I help you today?", label_visibility="collapsed")
            submitted = st.form_submit_button("Send")
        if submitted and typed:
            quick_prompt = typed

        cards = [
            ("😴 Sleep", "Simple tips for better sleep"),
            ("💧 Hydration", "How much water should I drink daily?"),
            ("⚖️ BMI", "What is BMI and how is it calculated?"),
            ("🏃 Exercise", "What are simple exercises for staying fit?"),
            ("🥗 Nutrition", "Give details on basics of good nutrition"),
            ("🧠 Stress", "Give some tips to manage stress and mental wellness"),
        ]
        pcols = st.columns(3)
        for i, (label, question) in enumerate(cards):
            with pcols[i % 3]:
                if st.button(label, key=f"pill_{i}"):
                    quick_prompt = question
else:
    c1, c2 = st.columns([1, 12])
    with c1:
        st.image("./logo.png", width=50)
    with c2:
        st.markdown("<h4 style='margin:0; font-family:Times New Roman,Times,serif; font-size:2.25rem;'>Health Buddy</h4>",
                    unsafe_allow_html=True)

# ---------- CHAT HISTORY ----------
msgs = st.session_state.messages
for i, msg in enumerate(msgs):
    if msg["role"] == "user":
        with st.chat_message("user"):
            if st.session_state.edit_idx == i:
                new_text = st.text_area("Edit message", value=msg["content"], key=f"edit_input_{i}")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Save & Resend", key=f"save_{i}") and new_text.strip():
                        st.session_state.messages = msgs[:i] + [{"role": "user", "content": new_text.strip()}]
                        st.session_state.edit_idx = None
                        commit()
                        respond()
                with c2:
                    if st.button("Cancel", key=f"cancel_{i}"):
                        st.session_state.edit_idx = None
                        st.rerun()
            else:
                st.markdown(msg["content"])
                if st.button("✏️ Edit", key=f"edit_btn_{i}"):
                    st.session_state.edit_idx = i
                    st.rerun()
    else:
        with st.chat_message("assistant"):
            st.markdown(msg["content"])
            if i == len(msgs) - 1 and st.button("🔄 Regenerate", key=f"regen_{i}"):
                st.session_state.messages.pop()
                commit()
                respond()

# ---------- INPUT ----------
query = st.chat_input("Ask a health/wellness question...") if not is_home else None
final_query = query or quick_prompt

if final_query:
    st.session_state.messages.append({"role": "user", "content": final_query})
    commit()
    with st.chat_message("user"):
        st.markdown(final_query)
    with st.chat_message("assistant"):
        respond()
