"""
Signal Console — Streamlit front-end for the AI meeting summarizer pipeline.

This wraps the exact same functions your CLI (main.py) already calls:
    process_input -> transcribe_all -> generate_title / summarize / extract_* -> build_rag_chain -> ask_question

It does not change any of your core/utils modules — it just gives the pipeline
a UI, with per-stage progress, downloadable outputs, and a chat panel for the
RAG engine instead of the CLI's input() loop.

Run with:  streamlit run app.py
"""

import random
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Meeting Assistant · Signal Console",
    page_icon="▚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling — "Signal Console": dark, oscilloscope-amber, terminal-panel UI.
# Audio in, structured signal out — the palette and motion follow that idea
# rather than a generic dark-mode default.
# --------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-void: #0A0B0E;
    --bg-panel: #131519;
    --bg-panel-2: #1A1D22;
    --border-line: #262A31;
    --text-primary: #E8E6E1;
    --text-muted: #868C96;
    --accent-signal: #FFB000;
    --accent-cyan: #4DD4C4;
    --accent-alert: #FF6B6B;
}

.stApp {
    background: var(--bg-void);
    color: var(--text-primary);
    font-family: 'Inter', sans-serif;
}

section[data-testid="stSidebar"] {
    background: var(--bg-panel);
    border-right: 1px solid var(--border-line);
}
section[data-testid="stSidebar"] * { font-family: 'JetBrains Mono', monospace; }

.stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Space Grotesk', sans-serif;
    letter-spacing: 0.02em;
    color: var(--text-primary);
}

/* Hero */
.sc-hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    color: var(--accent-signal);
    font-size: 0.8rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}
.sc-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.1rem;
    font-weight: 700;
    line-height: 1.15;
    margin-bottom: 0.35rem;
}
.sc-hero-sub {
    color: var(--text-muted);
    font-size: 0.95rem;
    margin-bottom: 0.5rem;
}

/* Waveform signature element */
.waveform { display: flex; align-items: flex-end; gap: 3px; height: 44px; margin: 0.4rem 0 1.1rem 0; }
.waveform span {
    flex: 1;
    transform-origin: bottom;
    background: linear-gradient(180deg, var(--accent-signal), rgba(255,176,0,0.12));
    border-radius: 2px;
    height: var(--h);
}
.waveform.idle span { opacity: 0.4; }
.waveform.active span {
    animation: sc-pulse 1.1s ease-in-out infinite;
    animation-delay: calc(var(--i) * 0.045s);
}
@keyframes sc-pulse {
    0%, 100% { transform: scaleY(0.35); opacity: 0.55; }
    50% { transform: scaleY(1); opacity: 1; }
}

/* Panel title bars */
.panel-title {
    font-family: 'JetBrains Mono', monospace;
    color: var(--accent-cyan);
    font-size: 0.8rem;
    letter-spacing: 0.1em;
    margin-bottom: 0.6rem;
}

/* Bordered containers -> terminal panels */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-panel);
    border: 1px solid var(--border-line) !important;
    border-radius: 6px;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    font-family: 'JetBrains Mono', monospace;
    background: var(--bg-panel-2);
    color: var(--accent-signal);
    border: 1px solid var(--accent-signal);
    border-radius: 4px;
    letter-spacing: 0.03em;
    transition: all 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--accent-signal);
    color: var(--bg-void);
    box-shadow: 0 0 14px rgba(255,176,0,0.35);
}
.stButton > button[kind="primary"] {
    background: var(--accent-signal);
    color: var(--bg-void);
}

/* Inputs */
.stTextInput input, .stTextArea textarea {
    font-family: 'JetBrains Mono', monospace;
    background: var(--bg-panel-2) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-line) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-panel);
    border-bottom: 1px solid var(--border-line);
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.05em;
    color: var(--text-muted);
}
.stTabs [aria-selected="true"] {
    color: var(--accent-signal) !important;
    border-bottom-color: var(--accent-signal) !important;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: var(--bg-panel);
    border: 1px solid var(--border-line);
    border-radius: 6px;
    padding: 0.6rem 0.9rem;
}
div[data-testid="stMetricLabel"] { font-family: 'JetBrains Mono', monospace; color: var(--text-muted); }
div[data-testid="stMetricValue"] { color: var(--accent-signal); }

/* Chat */
div[data-testid="stChatMessage"] {
    background: var(--bg-panel);
    border: 1px solid var(--border-line);
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
}

/* Status widget */
div[data-testid="stStatusWidget"] {
    background: var(--bg-panel);
    border: 1px solid var(--border-line);
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
}

/* Scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg-void); }
::-webkit-scrollbar-thumb { background: var(--border-line); border-radius: 4px; }

/* Divider */
hr { border-color: var(--border-line) !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def waveform_html(n: int = 32, active: bool = False) -> str:
    """Decorative oscilloscope-style waveform. Deterministic pattern (seeded)
    so the idle state looks like a real captured signal, not random noise."""
    rng = random.Random(42)
    spans = "".join(
        f'<span style="--i:{i}; --h:{rng.randint(18, 95)}%;"></span>' for i in range(n)
    )
    css_class = "waveform active" if active else "waveform idle"
    return f'<div class="{css_class}">{spans}</div>'


def count_items(content) -> str:
    """Best-effort item count for a pipeline output, whatever shape it comes back as."""
    if content is None:
        return "—"
    if isinstance(content, (list, tuple, dict, set)):
        return str(len(content))
    if isinstance(content, str):
        lines = [l for l in content.splitlines() if l.strip()]
        return str(len(lines)) if lines else "0"
    return "—"


def format_block(content) -> str:
    """Render a pipeline output (str, list, or dict) as clean markdown."""
    if content is None:
        return "_Nothing came back for this section._"
    if isinstance(content, (list, tuple)):
        if not content:
            return "_None found._"
        return "\n".join(f"- {item}" for item in content)
    if isinstance(content, dict):
        if not content:
            return "_None found._"
        return "\n".join(f"- **{k}**: {v}" for k, v in content.items())
    text = str(content).strip()
    return text if text else "_None found._"


def build_report_markdown(results: dict) -> str:
    return (
        f"# {results['title']}\n\n"
        f"## Summary\n{format_block(results['summary'])}\n\n"
        f"## Action Items\n{format_block(results['action_items'])}\n\n"
        f"## Key Decisions\n{format_block(results['key_decisions'])}\n\n"
        f"## Open Questions\n{format_block(results['open_questions'])}\n"
    )


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
_DEFAULTS = {
    "results": None,
    "chat_history": [],
    "last_error": None,
}
for _k, _v in _DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### `~/meeting-assistant`")
    st.caption("Signal Console")
    st.divider()
    st.markdown(
        "**Pipeline**\n"
        "1. Ingest + chunk audio\n"
        "2. Transcribe\n"
        "3. Title, summary, extraction\n"
        "4. Build chat index (RAG)"
    )
    st.divider()
    st.caption(
        "Keep the `.env` your CLI already uses (same API keys) in the project "
        "root — this app loads it the same way `main.py` does."
    )
    if st.session_state.results:
        st.divider()
        st.markdown("**Loaded meeting**")
        st.write(st.session_state.results["title"])
        if st.button("Start a new session", use_container_width=True):
            st.session_state.results = None
            st.session_state.chat_history = []
            st.session_state.last_error = None
            st.rerun()


# --------------------------------------------------------------------------
# Pipeline runner (mirrors run_pipeline() from main.py, with UI progress)
# --------------------------------------------------------------------------
def run_pipeline_ui(source: str) -> None:
    wf_slot = st.empty()
    wf_slot.markdown(waveform_html(active=True), unsafe_allow_html=True)

    with st.status("Booting pipeline…", expanded=True) as status:
        try:
            status.update(label="Ingesting + chunking source…")
            chunk_paths = process_input(source)
            st.write(f"`[OK]` chunked into {len(chunk_paths)} segment(s)")

            status.update(label="Transcribing audio…")
            transcriptions = transcribe_all(chunk_paths)
            word_count = len(transcriptions.split()) if isinstance(transcriptions, str) else None
            st.write(f"`[OK]` transcribed" + (f" ~{word_count:,} words" if word_count else ""))

            status.update(label="Naming the meeting…")
            title = generate_title(transcriptions)
            st.write(f"`[OK]` title: {title}")

            status.update(label="Summarizing…")
            summary = summarize(transcriptions)
            st.write("`[OK]` summary generated")

            status.update(label="Extracting action items…")
            action_items = extract_action_items(transcriptions)
            st.write("`[OK]` action items extracted")

            status.update(label="Extracting key decisions…")
            decisions = extract_decisions(transcriptions)
            st.write("`[OK]` decisions extracted")

            status.update(label="Extracting open questions…")
            questions = extract_questions(transcriptions)
            st.write("`[OK]` questions extracted")

            status.update(label="Indexing transcript for chat (RAG)…")
            rag_chain = build_rag_chain(transcriptions)
            st.write("`[OK]` chat index ready")

            status.update(label="Pipeline complete", state="complete", expanded=False)
        except Exception as e:
            status.update(label="Pipeline failed", state="error", expanded=True)
            wf_slot.empty()
            st.error(f"Stopped mid-pipeline: {e}")
            st.session_state.last_error = str(e)
            return

    wf_slot.empty()
    st.session_state.results = {
        "title": title,
        "transcriptions": transcriptions,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
        "word_count": word_count,
    }
    st.session_state.last_error = None
    st.rerun()


# --------------------------------------------------------------------------
# Results view
# --------------------------------------------------------------------------
def render_chat(rag_chain) -> None:
    for q, a in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            st.markdown(a)

    prompt = st.chat_input("Ask something about this meeting…")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    answer = ask_question(rag_chain, prompt)
                except Exception as e:
                    answer = f"Couldn't get an answer from the RAG chain: {e}"
            st.markdown(answer)
        st.session_state.chat_history.append((prompt, answer))


def render_results(results: dict) -> None:
    st.markdown('<div class="sc-hero-eyebrow">// meeting decoded</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sc-hero-title">{results["title"]}</div>', unsafe_allow_html=True)
    st.markdown(waveform_html(active=False), unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Words", f'{results["word_count"]:,}' if results["word_count"] else "—")
    c2.metric("Actions", count_items(results["action_items"]))
    c3.metric("Decisions", count_items(results["key_decisions"]))
    c4.metric("Questions", count_items(results["open_questions"]))

    st.download_button(
        "⬇ Download full report (.md)",
        data=build_report_markdown(results),
        file_name="meeting_report.md",
        mime="text/markdown",
        key="dl_full_report",
    )

    st.write("")
    tab_summary, tab_actions, tab_decisions, tab_questions, tab_transcript, tab_chat = st.tabs(
        ["[ SUMMARY ]", "[ ACTIONS ]", "[ DECISIONS ]", "[ QUESTIONS ]", "[ TRANSCRIPT ]", "[ CHAT ]"]
    )

    with tab_summary:
        with st.container(border=True):
            st.markdown('<div class="panel-title">SUMMARY.LOG</div>', unsafe_allow_html=True)
            st.markdown(format_block(results["summary"]))
        st.download_button("Download summary", results["summary"] if isinstance(results["summary"], str) else format_block(results["summary"]),
                            file_name="summary.md", key="dl_summary")

    with tab_actions:
        with st.container(border=True):
            st.markdown('<div class="panel-title">ACTION_ITEMS.LOG</div>', unsafe_allow_html=True)
            st.markdown(format_block(results["action_items"]))
        st.download_button("Download action items", format_block(results["action_items"]),
                            file_name="action_items.md", key="dl_actions")

    with tab_decisions:
        with st.container(border=True):
            st.markdown('<div class="panel-title">DECISIONS.LOG</div>', unsafe_allow_html=True)
            st.markdown(format_block(results["key_decisions"]))
        st.download_button("Download decisions", format_block(results["key_decisions"]),
                            file_name="decisions.md", key="dl_decisions")

    with tab_questions:
        with st.container(border=True):
            st.markdown('<div class="panel-title">OPEN_QUESTIONS.LOG</div>', unsafe_allow_html=True)
            st.markdown(format_block(results["open_questions"]))
        st.download_button("Download open questions", format_block(results["open_questions"]),
                            file_name="open_questions.md", key="dl_questions")

    with tab_transcript:
        with st.container(border=True):
            st.markdown('<div class="panel-title">TRANSCRIPT.RAW</div>', unsafe_allow_html=True)
            st.text_area("Full transcript", results["transcriptions"], height=420, label_visibility="collapsed")
        st.download_button("Download transcript", results["transcriptions"],
                            file_name="transcript.txt", key="dl_transcript")

    with tab_chat:
        with st.container(border=True):
            st.markdown('<div class="panel-title">CHAT // ask the transcript anything</div>', unsafe_allow_html=True)
            render_chat(results["rag_chain"])


# --------------------------------------------------------------------------
# Input view
# --------------------------------------------------------------------------
def render_input_view() -> None:
    st.markdown('<div class="sc-hero-eyebrow">// signal in, structure out</div>', unsafe_allow_html=True)
    st.markdown('<div class="sc-hero-title">Meeting Assistant</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sc-hero-sub">Point it at a YouTube link or a local recording. '
        'It transcribes, summarizes, pulls out actions and decisions, and leaves you '
        'a chat window into the transcript.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(waveform_html(active=False), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="panel-title">[ SOURCE ]</div>', unsafe_allow_html=True)
        mode = st.radio(
            "Input type", ["YouTube URL", "Upload a local file"],
            horizontal=True, label_visibility="collapsed",
        )

        source_value = None
        if mode == "YouTube URL":
            source_value = st.text_input(
                "YouTube URL", placeholder="https://www.youtube.com/watch?v=…",
                label_visibility="collapsed",
            ) or None
        else:
            uploaded = st.file_uploader(
                "Upload audio/video",
                type=["mp4", "mov", "mkv", "avi", "webm", "mp3", "wav", "m4a"],
                label_visibility="collapsed",
            )
            if uploaded is not None:
                tmp_dir = Path(tempfile.gettempdir()) / "meeting_assistant_uploads"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = tmp_dir / uploaded.name
                tmp_path.write_bytes(uploaded.getbuffer())
                source_value = str(tmp_path)
                st.caption(f"Saved locally to `{tmp_path}` — passed to `process_input()` as-is.")

        run_clicked = st.button(
            "Run pipeline ▸", type="primary", disabled=not source_value, use_container_width=True
        )

    if st.session_state.last_error:
        st.error(f"Last run failed: {st.session_state.last_error}")

    if run_clicked and source_value:
        run_pipeline_ui(source_value)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
if st.session_state.results:
    render_results(st.session_state.results)
else:
    render_input_view()