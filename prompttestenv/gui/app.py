from __future__ import annotations

import webbrowser

# No sys.path manipulation: streamlit run executes this file by path, but the
# package is installed, so importing prompttestenv works without help. Inserting
# the repo root here published the package's own generic module names to every
# import that followed.

import streamlit as st

import prompttestenv.logger as logger
from prompttestenv.api import configure_ai_logging
from prompttestenv.config import init_project
from prompttestenv.fingerprints import (
    ON_CHANGE_KEEP, ON_CHANGE_MODES, ON_CHANGE_REDO, ON_CHANGE_STOP,
)
from prompttestenv.gui.common import browse_button, report_path
from prompttestenv.runner import analyze_project, render_from_progress, run_project, status_of

logger.set_backend("streamlit")
configure_ai_logging()

st.set_page_config(page_title="PromptTestEnv", page_icon="🧪", layout="wide")
st.title("🧪 PromptTestEnv — LLM Benchmarking")

_ON_CHANGE_LABELS = {
    ON_CHANGE_STOP: "Stop and list them",
    ON_CHANGE_REDO: "Redo only what changed",
    ON_CHANGE_KEEP: "Keep them as valid",
}

_VERDICT_LABELS = {
    None: "As the project says",
    True: "Yes",
    False: "No, charts and tables only",
}

st.session_state.setdefault("project_dir", "")
st.session_state.setdefault("pending_action", None)
st.session_state.setdefault("last_result", None)

with st.sidebar:
    st.header("⚙️ Project")
    project_dir = st.text_input(
        "Project directory path",
        value=st.session_state.project_dir,
        placeholder="Projects/MyBenchmark",
    )
    st.session_state.project_dir = project_dir

    browse_button(st, "project_dir")

    st.divider()
    output_mode = st.selectbox("Output mode", ["html", "md", "json", "winner_only"])
    verdict = st.selectbox(
        "Verdict in the report", list(_VERDICT_LABELS), format_func=_VERDICT_LABELS.get,
        help="Without it no verdict judge is called. Only for html and json: "
             "md is the verdict alone, and winner_only never has one.",
    )
    force_restart = st.checkbox("Force restart (ignore progress)")
    on_change = st.selectbox(
        "If settings behind stored results changed", ON_CHANGE_MODES,
        format_func=_ON_CHANGE_LABELS.get,
        help="New candidates, tests and repetitions always run without asking.",
    )
    retry_errors = st.checkbox("Retry errors (redo failed steps only)")
    retry_scores = st.checkbox("Retry scores (redo failed judgements only, no generation)")
    force_reanalyze = st.checkbox("Force reanalyze (redo reasoning analysis)")


def _request(action: str) -> None:
    """Queue an action for the full-width execution block below the columns."""
    if not project_dir:
        st.error("Project directory is required.")
    else:
        st.session_state.pending_action = (action, project_dir)


col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("📁 Initialize Project", width="stretch"):
        _request("init")

with col2:
    if st.button("▶️ Run Benchmark", type="primary", width="stretch"):
        _request("run")

with col3:
    if st.button("🧠 Analyze Reasoning", width="stretch"):
        _request("analyze")

with col4:
    if st.button("📊 Render from Progress", width="stretch"):
        _request("render")

# ── Full-width execution + result area ────────────────────────────────────────
# The work runs here, outside the narrow columns, so the logger's inline
# Streamlit output during a run is readable at full width, and the outcome is
# stored in session_state so it survives the reruns that later widget clicks
# trigger.

_SPINNERS = {
    "init": "Initializing project...",
    "run": "Running benchmark...",
    "analyze": "Analyzing reasoning traces...",
    "render": "Rendering report...",
}

pending = st.session_state.pending_action
if pending:
    action, pdir = pending
    st.session_state.pending_action = None
    with st.spinner(_SPINNERS[action]):
        try:
            if action == "init":
                init_project(pdir)
                st.session_state.last_result = ("success", f"Initialized: {pdir}")
            elif action == "run":
                result = run_project(
                    pdir, output_mode, force_restart, retry_errors, on_change, verdict,
                    retry_scores,
                )
                st.session_state.last_result = (status_of(result), result)
            elif action == "analyze":
                result = analyze_project(pdir, force_reanalyze)
                st.session_state.last_result = (status_of(result), result)
            elif action == "render":
                result = render_from_progress(pdir, output_mode, verdict)
                st.session_state.last_result = (status_of(result), result)
        except Exception as exc:
            st.session_state.last_result = ("error", f"Error: {exc}")

last = st.session_state.last_result
if last:
    status, text = last
    if status == "error":
        # Two trailing spaces keep a multi-line message on its own lines.
        st.error(text.replace("\n", "  \n"))
    elif status == "warning":
        st.warning(text)
    else:
        st.success(text)
        report = report_path(text)
        if report is not None:
            # Opened server-side rather than as a link: browsers refuse to
            # navigate to a file:// URL from an http page, so a markdown link
            # would look clickable and do nothing. This GUI is local by
            # construction — the folder picker already assumes it — so the
            # server's browser is the user's own.
            if st.button(f"🔗 Open {report.name}", key="open_report"):
                webbrowser.open(report.resolve().as_uri())
