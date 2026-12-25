"""
Kira - AIOps Assistant (Claude API version)

Same chat UI as app.py, but the reasoning runs on the Claude API instead of an
Amazon Bedrock Agent. Tools are the same three AWS Lambda functions.

Setup:
    1. pip install -r requirements.txt
    2. Claude API credentials:  ant auth login   (or set ANTHROPIC_API_KEY in .env)
    3. AWS credentials that can invoke the aiops-* Lambdas (aws configure, SSO, or keys in .env)
    4. streamlit run app_claude.py
"""

import json
import os
import uuid

import anthropic
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

import kira_agent  # noqa: E402  (reads env vars at import, so load .env first)

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_SESSION_TOKEN = os.getenv("AWS_SESSION_TOKEN")

TOOL_ICONS = {"fetch_logs": "📋", "fetch_metrics": "📊", "fetch_service_health": "🏥"}

st.set_page_config(page_title="Kira — AIOps Assistant", page_icon="🔍", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=DM+Sans:wght@400;500;700&display=swap');
    .stApp { background-color: #0a0e14; color: #c5c8c6; }
    .main-header { padding: 1.5rem 0 1rem 0; border-bottom: 1px solid #1a1f2e; margin-bottom: 1.5rem; }
    .main-header h1 { font-family: 'JetBrains Mono', monospace; color: #22d3ee; font-size: 1.6rem; font-weight: 700; margin: 0; letter-spacing: -0.5px; }
    .main-header p { font-family: 'DM Sans', sans-serif; color: #5a6270; font-size: 0.85rem; margin: 0.3rem 0 0 0; }
    .status-bar { display: flex; align-items: center; gap: 0.5rem; padding: 0.5rem 1rem; background: #0d1117; border: 1px solid #1a1f2e;
                  border-radius: 6px; margin-bottom: 1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; }
    .status-dot { width: 8px; height: 8px; background: #22d3ee; border-radius: 50%; box-shadow: 0 0 6px #22d3ee; animation: pulse 2s infinite; }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }
    .stChatMessage { background: #0d1117 !important; border: 1px solid #1a1f2e !important; border-radius: 8px !important; font-family: 'DM Sans', sans-serif !important; }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { background: #111820 !important; border-left: 3px solid #22d3ee !important; }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) { background: #0d1117 !important; border-left: 3px solid #f97316 !important; }
    .stChatInput textarea { font-family: 'DM Sans', sans-serif !important; background: #0d1117 !important; color: #c5c8c6 !important; }
    [data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #1a1f2e; }
    .stButton > button { background: #111820 !important; border: 1px solid #1a1f2e !important; color: #8b95a5 !important;
                         font-family: 'JetBrains Mono', monospace !important; font-size: 0.75rem !important; padding: 0.4rem 0.8rem !important; border-radius: 4px !important; }
    .stButton > button:hover { border-color: #22d3ee !important; color: #22d3ee !important; background: #0d1117 !important; }
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# --- Session state ---
# messages: what the chat shows. api_history: the exact conversation sent to the API.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "api_history" not in st.session_state:
    st.session_state.api_history = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())


@st.cache_resource
def get_clients():
    aws_kwargs = {}
    if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
        aws_kwargs = {"aws_access_key_id": AWS_ACCESS_KEY_ID, "aws_secret_access_key": AWS_SECRET_ACCESS_KEY}
        if AWS_SESSION_TOKEN:
            aws_kwargs["aws_session_token"] = AWS_SESSION_TOKEN
    return kira_agent.make_clients(aws_kwargs)


def short_result(call: kira_agent.ToolCall) -> str:
    """One-line summary of a tool result for the investigation log."""
    try:
        data = json.loads(call.result)
    except json.JSONDecodeError:
        return call.result[:120]
    status = data.get("status", "?")
    if "total_events" in data:
        return f"{status}, {data['total_events']} log lines"
    if "data" in data:
        return f"{status}, {len(data['data'])} series"
    if "overall_healthy" in data:
        return f"{status}, overall_healthy={data['overall_healthy']}"
    return f"{status} {data.get('message', '')}"[:160]


def render_tool_call(call: kira_agent.ToolCall):
    icon = TOOL_ICONS.get(call.name, "🔧")
    args = ", ".join(f"{k}={v}" for k, v in call.params.items() if k not in ("region", "cluster_name"))
    flag = " ❌" if call.is_error else ""
    st.markdown(f"{icon} `{call.name}({args})` → {short_result(call)}{flag}")


def render_details(msg: dict):
    calls = msg.get("tool_calls") or []
    thinking = msg.get("thinking") or []
    if calls:
        with st.expander(f"🔎 Evidence: {len(calls)} tool call(s)"):
            for call in calls:
                render_tool_call(call)
                st.code(call.result[:3000], language="json")
    if thinking:
        with st.expander("🧠 Reasoning summary"):
            st.markdown("\n\n---\n\n".join(thinking))
    if msg.get("note"):
        st.caption(f"⚠️ {msg['note']}")


# --- Header & status ---
st.markdown("""
<div class="main-header">
    <h1>⚡ KIRA</h1>
    <p>AIOps Assistant — Root Cause Analysis Engine · Claude API</p>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="status-bar">
    <div class="status-dot"></div>
    <span style="color: #22d3ee;">ONLINE</span>
    <span style="color: #2a3040;">|</span>
    <span style="color: #5a6270;">Session: {st.session_state.session_id[:8]}</span>
    <span style="color: #2a3040;">|</span>
    <span style="color: #5a6270;">Region: {kira_agent.AWS_REGION}</span>
    <span style="color: #2a3040;">|</span>
    <span style="color: #5a6270;">Model: {kira_agent.MODEL} · effort {kira_agent.EFFORT}</span>
</div>
""", unsafe_allow_html=True)

# --- Quick actions ---
quick = {
    "🔴 Check 503 errors": "Why are we seeing 503 errors in the last hour?",
    "📊 CPU & Memory": "Check CPU and memory utilization across all services",
    "🏥 Pod health": "Are all pods healthy? Any restarts or unavailable replicas?",
    "🔍 Recent errors": "What are the most frequent errors in the last hour?",
}
for col, (label, question) in zip(st.columns(len(quick)), quick.items()):
    with col:
        if st.button(label):
            st.session_state.quick_action = question

st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

# --- Chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_details(msg)

prompt = st.session_state.pop("quick_action", None) or st.chat_input("Describe the issue... e.g. 'Why is checkout failing?'")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        history = st.session_state.api_history
        rollback_to = len(history)
        reply = {"role": "assistant", "content": ""}

        with st.status("🔍 Kira is investigating...", expanded=True) as status:
            try:
                claude, lambda_client = get_clients()
                turn = kira_agent.run_turn(claude, lambda_client, history, prompt, on_tool_call=render_tool_call)
                reply.update(content=turn.text, tool_calls=turn.tool_calls, thinking=turn.thinking, note=turn.note)
                if turn.served_by != kira_agent.MODEL:
                    reply["note"] = (reply["note"] + " " if reply["note"] else "") + f"Answered by fallback model {turn.served_by}."
                status.update(label=f"✅ Investigation complete ({len(turn.tool_calls)} tool calls)", state="complete", expanded=False)
            except anthropic.CredentialsError:
                reply["content"] = ("⚠️ No Claude API credentials found. Run `ant auth login` in a terminal, "
                                    "or set `ANTHROPIC_API_KEY` in `.env`, then restart Streamlit.")
            except anthropic.AuthenticationError:
                reply["content"] = ("⚠️ Claude API authentication failed. Sign in with `ant auth login`, "
                                    "or set `ANTHROPIC_API_KEY` in `.env`, then restart Streamlit.")
            except anthropic.PermissionDeniedError as e:
                reply["content"] = f"⚠️ Claude API permission denied: {e.message}"
            except anthropic.NotFoundError as e:
                reply["content"] = f"⚠️ Model or endpoint not found ({kira_agent.MODEL}): {e.message}"
            except anthropic.RateLimitError:
                reply["content"] = "⚠️ Claude API rate limit reached after retries. Wait a minute and try again."
            except anthropic.BadRequestError as e:
                reply["content"] = f"⚠️ Claude API rejected the request: {e.message}"
            except anthropic.APIStatusError as e:
                reply["content"] = f"⚠️ Claude API error {e.status_code}: {e.message}"
            except anthropic.APIConnectionError:
                reply["content"] = "⚠️ Could not reach the Claude API. Check your internet connection."
            except Exception as e:  # e.g. missing AWS credentials
                reply["content"] = f"⚠️ Error: {e}"

            if reply["content"].startswith("⚠️"):
                del history[rollback_to:]  # drop the failed turn so the next question starts clean
                status.update(label="❌ Investigation failed", state="error", expanded=False)

        st.markdown(reply["content"])
        render_details(reply)

    st.session_state.messages.append(reply)

# --- Sidebar ---
with st.sidebar:
    st.markdown("""
    <div style="font-family: 'JetBrains Mono', monospace; padding: 1rem 0;">
        <h3 style="color: #22d3ee; font-size: 1rem;">⚡ KIRA</h3>
        <p style="color: #5a6270; font-size: 0.8rem;">AIOps Assistant v2.0 · Claude API</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Tools (AWS Lambda):**")
    st.markdown("- 📋 `fetch_logs` — CloudWatch Logs")
    st.markdown("- 📊 `fetch_metrics` — Prometheus")
    st.markdown("- 🏥 `fetch_service_health` — EKS + pod health")
    st.markdown("---")
    st.markdown("**Sample questions:**")
    st.markdown("""
    - Why are we seeing 503 errors?
    - Is CPU or memory high on any pod?
    - Are all pods healthy?
    - What errors happened in the last 2 hours?
    - Why is checkout failing?
    """)
    st.markdown("---")
    if st.button("🔄 New Session"):
        st.session_state.messages = []
        st.session_state.api_history = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()
