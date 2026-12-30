"""
IntelliMaintain: Industrial Condition Monitoring & Supervisory Diagnostics Platform
Architecture: Two-Tier Edge Anomaly Detection + Grounded LLM Advisory
Theme Support: Dual Mode (Obsidian Midnight Dark & Modern Precision Light) with Sidebar Moon/Sun Toggle
"""
import os
import sys
import time
from pathlib import Path

# Ensure repository root is on sys.path and set as current working directory
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.chdir(str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import importlib
from schemas import Diagnosis, AgentResult
import agent.orchestrator
importlib.reload(agent.orchestrator)
from agent.orchestrator import run_agent
from agent.llm import api_key
from app.alarm import alarm_html
from agent.tools import ML_LOAD_ERROR, fault_frequency_calc
from ml.envelope import envelope_spectrum
from ml.load_data import FILE_INFO, read_cwru_mat
from ml.stream_feeder import stream_generator, load_vibration_series, CWRU_SAMPLES, DEFAULT_SAMPLES_DIR
from ml.edge_detector import process_edge_window
from rag.retriever import get_retriever

# Professional Page Config
st.set_page_config(
    page_title="IntelliMaintain | Supervisory Predictive Maintenance",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Helper function to prevent Streamlit from interpreting indented HTML as Markdown code blocks
def render_html(html_str: str):
    """Renders raw HTML safely in Streamlit using st.html (pure HTML engine) to prevent Markdown code block leaks."""
    if hasattr(st, "html"):
        st.html(html_str)
    else:
        clean_html = "\n".join(line.strip() for line in html_str.strip().split("\n") if line.strip())
        st.markdown(clean_html, unsafe_allow_html=True)


# ==============================================================================
# THEME ENGINE STATE INITIALIZATION
# ==============================================================================
if "app_theme" not in st.session_state:
    st.session_state.app_theme = "Dark"

is_dark = (st.session_state.app_theme == "Dark")

# ==============================================================================
# DUAL THEME ENGINE (OBSIDIAN MIDNIGHT DARK & CRISP PRECISION LIGHT)
# ==============================================================================
if is_dark:
    # 1. Obsidian Midnight Dark Palette
    css_theme_vars = """
    :root {
        --bg-main: #0A0E17;
        --bg-card: #111827;
        --bg-card-subtle: #0F172A;
        --bg-sidebar: #0D131F;
        --border-color: #1E293B;
        --border-subtle: #283548;
        --text-primary: #F8FAFC;
        --text-secondary: #94A3B8;
        --text-muted: #64748B;
        --accent-primary: #00D2FF;
        --accent-blue: #38BDF8;
        --accent-green: #34D399;
        --accent-green-bg: rgba(16, 185, 129, 0.15);
        --accent-amber: #FBBF24;
        --accent-amber-bg: rgba(245, 158, 11, 0.15);
        --accent-red: #F87171;
        --accent-red-bg: rgba(239, 68, 68, 0.18);
        --header-gradient: linear-gradient(135deg, #0F172A 0%, #131E33 50%, #0B1120 100%);
        --card-shadow: 0 4px 18px rgba(0, 0, 0, 0.5);
        --btn-primary-bg: linear-gradient(135deg, #0284C7 0%, #0369A1 100%);
        --btn-primary-border: #38BDF8;
        --btn-primary-text: #FFFFFF;
        --btn-secondary-bg: #162032;
        --btn-secondary-border: #283548;
        --btn-secondary-text: #E2E8F0;
        --input-bg: #111827;
        --input-border: #1E293B;
        --input-text: #F8FAFC;
    }
    """
else:
    # 2. Crisp Precision Light Palette (Pure White Cards, Slate-50 Background, Sharp Contrast)
    css_theme_vars = """
    :root {
        --bg-main: #F1F5F9;
        --bg-card: #FFFFFF;
        --bg-card-subtle: #F8FAFC;
        --bg-sidebar: #FFFFFF;
        --border-color: #CBD5E1;
        --border-subtle: #E2E8F0;
        --text-primary: #0F172A;
        --text-secondary: #475569;
        --text-muted: #64748B;
        --accent-primary: #0284C7;
        --accent-blue: #0284C7;
        --accent-green: #059669;
        --accent-green-bg: rgba(5, 150, 105, 0.12);
        --accent-amber: #D97706;
        --accent-amber-bg: rgba(217, 119, 6, 0.12);
        --accent-red: #DC2626;
        --accent-red-bg: rgba(220, 38, 38, 0.12);
        --header-gradient: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%);
        --card-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
        --btn-primary-bg: linear-gradient(135deg, #0284C7 0%, #0369A1 100%);
        --btn-primary-border: #0284C7;
        --btn-primary-text: #FFFFFF;
        --btn-secondary-bg: #FFFFFF;
        --btn-secondary-border: #CBD5E1;
        --btn-secondary-text: #0F172A;
        --input-bg: #FFFFFF;
        --input-border: #CBD5E1;
        --input-text: #0F172A;
    }
    """

render_html(f"""
<style>
    {css_theme_vars}

    /* Global Base Reset */
    html, body, [data-testid="stAppViewContainer"], .main {{
        background-color: var(--bg-main) !important;
        color: var(--text-primary) !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    }}

    [data-testid="stHeader"] {{
        background-color: var(--bg-main) !important;
        border-bottom: 1px solid var(--border-color) !important;
    }}

    /* Sidebar Styling */
    [data-testid="stSidebar"] {{
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border-color) !important;
    }}
    [data-testid="stSidebar"] .stMarkdown p, [data-testid="stSidebar"] label {{
        color: var(--text-secondary) !important;
    }}
    [data-testid="stSidebar"] div[data-baseweb="select"] span {{
        color: var(--input-text) !important;
    }}

    /* Sidebar Theme Toggle Button */
    div[data-testid="stSidebar"] div.stButton > button {{
        background: var(--bg-card) !important;
        border: 1px solid var(--border-color) !important;
        color: var(--text-primary) !important;
        font-size: 1.15rem !important;
        padding: 2px 6px !important;
        border-radius: 6px !important;
        cursor: pointer !important;
        box-shadow: var(--card-shadow) !important;
        transition: all 0.2s ease-in-out !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        height: 34px !important;
        width: 44px !important;
        margin-left: auto !important;
        margin-right: 0 !important;
        margin-top: 0px !important;
    }}
    div[data-testid="stSidebar"] div.stButton > button:hover {{
        border-color: var(--accent-primary) !important;
        box-shadow: 0 0 10px var(--accent-primary) !important;
        transform: scale(1.05) !important;
    }}

    /* Prominent Top Technical Header */
    .top-header-bar {{
        background: var(--header-gradient);
        border: 1px solid var(--border-color);
        border-top: 4px solid var(--accent-primary);
        padding: 22px 28px;
        margin-bottom: 22px;
        border-radius: 8px;
        box-shadow: var(--card-shadow);
    }}
    .brand-tag {{
        color: var(--accent-primary);
        font-size: 0.80rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        font-family: "SF Mono", Consolas, monospace;
        margin-bottom: 6px;
    }}
    .system-title {{
        color: var(--text-primary);
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin: 0;
        line-height: 1.25;
    }}
    .system-subtitle {{
        color: var(--text-secondary);
        font-size: 0.88rem;
        margin-top: 8px;
        letter-spacing: 0.02em;
        line-height: 1.5;
    }}

    /* Professional Status Badges */
    .status-badge {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-family: "SF Mono", Consolas, "Liberation Mono", Menlo, monospace;
    }}
    .badge-normal {{
        background-color: var(--accent-green-bg);
        color: var(--accent-green);
        border: 1px solid var(--accent-green);
    }}
    .badge-warning {{
        background-color: var(--accent-amber-bg);
        color: var(--accent-amber);
        border: 1px solid var(--accent-amber);
    }}
    .badge-critical {{
        background-color: var(--accent-red-bg);
        color: var(--accent-red);
        border: 1px solid var(--accent-red);
    }}
    .badge-blind {{
        background-color: rgba(2, 132, 199, 0.12);
        color: var(--accent-blue);
        border: 1px solid var(--accent-blue);
    }}

    /* Structured Technical Containers */
    .section-card {{
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: var(--card-shadow);
    }}
    .card-title {{
        color: var(--text-secondary);
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }}
    .card-value-primary {{
        color: var(--text-primary);
        font-size: 1.05rem;
        font-weight: 600;
        line-height: 1.45;
    }}

    /* Unified Solution Box */
    .unified-solution-card {{
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-left: 4px solid var(--accent-green);
        border-radius: 8px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: var(--card-shadow);
    }}
    .unified-solution-content {{
        background-color: var(--bg-card-subtle);
        border: 1px solid var(--border-color);
        border-radius: 6px;
        padding: 14px 18px;
    }}
    .solution-step-line {{
        padding: 8px 0;
        font-size: 0.88rem;
        color: var(--text-primary);
        line-height: 1.55;
    }}

    /* Metric Cards Overrides */
    div[data-testid="stMetric"] {{
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
        box-shadow: var(--card-shadow) !important;
    }}
    div[data-testid="stMetricLabel"] {{
        color: var(--text-secondary) !important;
        font-size: 0.76rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase !important;
    }}
    div[data-testid="stMetricValue"] {{
        color: var(--text-primary) !important;
        font-family: "SF Mono", "Roboto Mono", Consolas, monospace !important;
        font-size: 1.35rem !important;
        font-weight: 700 !important;
    }}

    /* Standard Button Styling */
    div.stButton > button[kind="primary"], div.stButton > button:first-child[data-testid="stBaseButton-primary"] {{
        background: var(--btn-primary-bg) !important;
        color: var(--btn-primary-text) !important;
        border: 1px solid var(--btn-primary-border) !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        letter-spacing: 0.04em !important;
        padding: 8px 20px !important;
        transition: all 0.2s ease-in-out !important;
    }}
    div.stButton > button[kind="secondary"], div.stButton > button {{
        background-color: var(--btn-secondary-bg) !important;
        color: var(--btn-secondary-text) !important;
        border: 1px solid var(--btn-secondary-border) !important;
        border-radius: 6px !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
    }}
    div.stButton > button:hover {{
        border-color: var(--accent-primary) !important;
    }}

    /* Download Button */
    div.stDownloadButton > button {{
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #34D399 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }}

    /* Native Inputs & Selectboxes */
    div[data-baseweb="select"] > div {{
        background-color: var(--input-bg) !important;
        border: 1px solid var(--input-border) !important;
        color: var(--input-text) !important;
        border-radius: 6px !important;
    }}
    div[data-baseweb="select"] span {{
        color: var(--input-text) !important;
    }}
    div[data-baseweb="input"] > div {{
        background-color: var(--input-bg) !important;
        border: 1px solid var(--input-border) !important;
        color: var(--input-text) !important;
    }}
    div[data-baseweb="input"] input {{
        color: var(--input-text) !important;
    }}
    div[data-baseweb="textarea"] > textarea {{
        background-color: var(--bg-card-subtle) !important;
        border: 1px solid var(--border-color) !important;
        color: var(--text-primary) !important;
        font-family: "SF Mono", Consolas, monospace !important;
    }}

    /* Expanders */
    div[data-testid="stExpander"] {{
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 6px !important;
        margin-top: 12px !important;
    }}
    div[data-testid="stExpander"] summary {{
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }}

    /* Checkboxes & Labels */
    label[data-testid="stCheckbox"] span {{
        color: var(--text-primary) !important;
        font-size: 0.88rem !important;
    }}
    label[data-testid="stWidgetLabel"] p {{
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }}
    div[role="radiogroup"] label span {{
        color: var(--text-primary) !important;
    }}
</style>
""")


# ==============================================================================
# SIDEBAR HEADER: PROMINENT INTELLIMAINTAIN TITLE & MOON/SUN TOGGLE
# ==============================================================================
sb_top_badge, sb_top_toggle = st.sidebar.columns([3.4, 1.2])
with sb_top_badge:
    render_html("""
    <div style="padding-top: 4px;">
        <span class="status-badge" style="background: var(--bg-card); color: var(--accent-primary); border: 1px solid var(--border-color); font-size: 0.68rem; letter-spacing: 0.08em; padding: 3px 8px;">
            SYSTEM ACTIVE
        </span>
    </div>
    """)

with sb_top_toggle:
    # Dedicated Corner Moon/Sun Toggle
    if is_dark:
        if st.button("☀️", key="sidebar_theme_toggle_btn", help="Dark Mode Active. Click to switch to Light Mode."):
            st.session_state.app_theme = "Light"
            st.rerun()
    else:
        if st.button("🌙", key="sidebar_theme_toggle_btn", help="Light Mode Active. Click to switch to Dark Mode."):
            st.session_state.app_theme = "Dark"
            st.rerun()

# Prominent Full-Width Title (Unobstructed by any buttons)
render_html(f"""
<div style="margin-top: 6px; margin-bottom: 4px;">
    <div style="font-size: 1.65rem; font-weight: 800; color: var(--text-primary); letter-spacing: 0.03em; text-transform: uppercase; line-height: 1.15; white-space: nowrap;">
        IntelliMaintain
    </div>
    <div style="font-size: 0.78rem; color: var(--text-secondary); letter-spacing: 0.02em; margin-top: 4px;">
        AI Predictive Maintenance Copilot
    </div>
</div>
""")

st.sidebar.markdown(f"<div style='border-bottom: 1px solid var(--border-color); margin: 12px 0 16px 0;'></div>", unsafe_allow_html=True)

app_mode = st.sidebar.radio(
    "Navigation Console",
    ["Real-Time Telemetry Acquisition", "Controlled Factorial Ablation (C0-C5)", "Maintenance Standards Repository"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;'>Asset Physical Specifications</div>", unsafe_allow_html=True)
shaft_rpm = st.sidebar.number_input("Shaft Speed for Uploaded Data (RPM)", value=1730.0, step=10.0,
                                    help="The CWRU demo channels use the speed of their own recording, about 1730 RPM.")
bearing_spec = "SKF 6205-2RS"
st.sidebar.caption("Bearing: SKF 6205-2RS (CWRU drive end). Fault frequencies are calculated for this bearing only.")

st.sidebar.markdown("---")
st.sidebar.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;'>Diagnostic Reasoning Configuration</div>", unsafe_allow_html=True)
engine_mode = st.sidebar.radio(
    "Inference Engine",
    ["Edge Diagnostic Engine (local rules)", "Cloud Generative Inference (Gemini)"],
    index=0,
    help="The local engine writes the report from fixed templates, the signal analysis and the retrieved manual pages. It does not use an LLM."
)
try:
    get_retriever()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

use_fast_mode = "Edge Diagnostic" in engine_mode
if not use_fast_mode:
    if api_key():
        st.sidebar.caption("Gemini writes the report. It takes a few seconds and uses your free quota.")
    else:
        st.sidebar.warning("No Gemini key found. Add GEMINI_API_KEY=your_key to a file called .env in the project folder, then restart.")

alarm_on = st.sidebar.toggle("Alarm Sound", value=True, help="Beeps when a fault is detected: fast for CRITICAL, slow for WARNING.")
if st.sidebar.button("Test Alarm Sound"):
    st.html(alarm_html("WARNING").replace("Fault detected.", "This is only a sound test."), unsafe_allow_javascript=True)

edge_threshold = st.sidebar.slider("Kurtosis Display Limit", min_value=3.5, max_value=7.0, value=4.5, step=0.1)


# ==============================================================================
# HELPER: PROMINENT TOP HEADER COMPONENT (FULL WIDTH)
# ==============================================================================
def render_top_header(title: str, subtitle: str):
    """Renders the top header bar across the full width of the main console."""
    render_html(f"""
<div class="top-header-bar">
<div class="brand-tag">INTELLIMAINTAIN // SUPERVISORY AI COPILOT</div>
<div class="system-title">{title}</div>
<div class="system-subtitle">{subtitle}</div>
</div>
""")


# ==============================================================================
# MODE 1: REAL-TIME TELEMETRY ACQUISITION
# ==============================================================================
if app_mode == "Real-Time Telemetry Acquisition":
    render_top_header(
        title="Asset Telemetry Monitoring & Supervisory Copilot",
        subtitle="Demo signals: original CWRU Bearing Data Center recordings, 2 HP Reliance motor, drive end, 48 kHz, 3 HP load"
    )

    # Blind Protocol Notice
    render_html("""
<div style="background-color: var(--bg-card); border: 1px solid var(--border-color); padding: 12px 18px; border-radius: 6px; margin-bottom: 18px; display: flex; align-items: center; justify-content: space-between;">
<div>
<span class="status-badge badge-blind">Protocol: Unlabelled Sensor Input</span>
<span style="color: var(--text-secondary); font-size: 0.85rem; margin-left: 12px;">
These recordings were not used to train the model. Their true condition is listed in data/samples/SOURCE.md.
</span>
</div>
</div>
""")

    channels = {f"Channel {n}: CWRU recording {s['file_no']}.mat": s for n, s in enumerate(CWRU_SAMPLES, 1)}
    feed_col1, feed_col2 = st.columns([2.5, 1])
    with feed_col1:
        feed_choice = st.selectbox(
            "Select Telemetry Signal Channel",
            [
                *channels,
                "Custom Telemetry Data: Upload CSV File"
            ]
        )

    uploaded_file = None
    if feed_choice == "Custom Telemetry Data: Upload CSV File":
        uploaded_file = st.file_uploader("Upload a vibration recording: CWRU .mat, or .csv with columns time_sec and vibration_g", type=["mat", "csv"])
        mat_fs = st.radio("Sampling rate of a .mat file (it is not stored in the file)", [48000, 12000], horizontal=True,
                          format_func=lambda v: f"{v // 1000} kHz" + (" (the model was trained on this)" if v == 48000 else ""))

    if feed_choice in channels:
        source_path = DEFAULT_SAMPLES_DIR / channels[feed_choice]["csv"]
        shaft_rpm = channels[feed_choice]["rpm"]
    else:
        source_path = uploaded_file

    col_btn1, col_btn2, col_btn3 = st.columns([1.5, 1.2, 3])
    start_stream = col_btn1.button("Acquire Telemetry Stream", type="primary")
    stop_stream = col_btn2.button("Halt Acquisition")

    alarm_placeholder = st.empty()
    metrics_placeholder = st.empty()
    chart_placeholder = st.empty()
    copilot_placeholder = st.empty()

    if start_stream and source_path is None:
        st.warning("Upload a .mat or .csv file first.")
    elif start_stream:
        if ML_LOAD_ERROR:
            st.error("Random Forest model could not be loaded, so labels come from simple threshold rules. Fix: pip install -r requirements.txt")
        known_file = None
        if source_path is uploaded_file and uploaded_file.name.lower().endswith(".mat"):
            try:
                series, file_rpm, known_file = read_cwru_mat(uploaded_file, uploaded_file.name)
            except Exception as e:
                st.error(f"Could not read {uploaded_file.name}: {e}")
                st.stop()
            fs = float(mat_fs)
            shaft_rpm = file_rpm or shaft_rpm
            st.caption(f"{uploaded_file.name}: {len(series):,} samples at {fs / 1000:.0f} kHz, {shaft_rpm:.0f} RPM")
        else:
            series, fs = load_vibration_series(source_path)
        stream_df = pd.DataFrame({"time_sec": np.arange(len(series)) / fs, "vibration_g": series})
        stream_gen = stream_generator(stream_df, window_size=2048, step_size=512)
        copilot_triggered = False

        # An uploaded file can be shorter than 12 windows; the generator loops back to the start
        for w_idx in range(12):
            w_num, window, t_sec = next(stream_gen)
            edge_res = process_edge_window(window, fs=fs)
            # The fault-tone check needs about 0.2 s of signal, which is more than one window at high sampling rates
            seg_len = min(len(series), max(len(window), int(0.2 * fs)))
            seg_start = min(int(round(t_sec * fs)), len(series) - seg_len)
            segment = series[seg_start:seg_start + seg_len] if len(series) >= len(window) else window

            # Update Metric Cards
            with metrics_placeholder.container():
                m1, m2, m3, m4, m5 = st.columns(5)
                status_color = "badge-critical" if edge_res.status == "CRITICAL" else ("badge-warning" if edge_res.status == "WARNING" else "badge-normal")
                
                with m1:
                    render_html(f"<div style='font-size:0.75rem; color:var(--text-secondary); font-weight:700;'>OPERATING STATE</div><span class='status-badge {status_color}'>{edge_res.status}</span>")
                with m2:
                    delta_label = "High" if edge_res.features['kurtosis'] > edge_threshold else "OK"
                    st.metric("Kurtosis", f"{edge_res.features['kurtosis']:.2f}", delta=delta_label, delta_color="inverse")
                with m3:
                    st.metric("RMS (g)", f"{edge_res.features['rms']:.3f}")
                with m4:
                    st.metric("Peak (Hz)", f"{edge_res.dominant_freq_hz:.0f}")
                with m5:
                    st.metric("Time (ms)", f"{edge_res.processing_ms:.1f}")

            # High-Precision Matplotlib Plots
            if is_dark:
                # 1. Dark Mode Chart
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.2), facecolor="#0A0E17")
                ax1.set_facecolor("#111827")
                ax2.set_facecolor("#111827")
                wave_color = "#00D2FF"
                fft_color = "#F59E0B"
                title_color = "#F8FAFC"
                label_color = "#94A3B8"
                tick_color = "#64748B"
                grid_color = "#1E293B"
                spine_color = "#1E293B"
                legend_bg = "#0F172A"
                legend_edge = "#1E293B"
                legend_text = "#E2E8F0"
                marker_1x = "#34D399"
                marker_peak = "#EF4444"
            else:
                # 2. Light Mode Chart (Pure White, Cobalt Blue, Warm Amber)
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.2), facecolor="#F1F5F9")
                ax1.set_facecolor("#FFFFFF")
                ax2.set_facecolor("#FFFFFF")
                wave_color = "#0284C7"
                fft_color = "#D97706"
                title_color = "#0F172A"
                label_color = "#475569"
                tick_color = "#64748B"
                grid_color = "#E2E8F0"
                spine_color = "#CBD5E1"
                legend_bg = "#FFFFFF"
                legend_edge = "#CBD5E1"
                legend_text = "#0F172A"
                marker_1x = "#059669"
                marker_peak = "#DC2626"

            ax1.plot(window, color=wave_color, linewidth=0.85)
            ax1.set_title(f"Waveform Time Series [Window #{w_num} | 2048 Samples]", color=title_color, fontsize=9, loc="left", fontweight="bold")
            ax1.set_ylabel("Acceleration (g)", color=label_color, fontsize=8)
            ax1.set_xlabel("Sample Index", color=label_color, fontsize=8)
            ax1.tick_params(colors=tick_color, labelsize=7)
            ax1.grid(True, color=grid_color, linestyle="--", linewidth=0.5)
            for spine in ax1.spines.values():
                spine.set_color(spine_color)

            # Envelope spectrum: this is where bearing fault tones appear
            env_f, env_a = envelope_spectrum(segment, fs)
            shown = env_f <= 400.0
            ax2.plot(env_f[shown], env_a[shown], color=fft_color, linewidth=1.0)
            ax2.fill_between(env_f[shown], env_a[shown], color=fft_color, alpha=0.18)
            ax2.set_xlim(0, 400)
            # Scale to the noise floor so a healthy signal does not look full of peaks
            ax2.set_ylim(0, 1.1 * max(env_a[shown].max(), 10 * np.median(env_a[shown])))

            # Expected fault frequencies for this shaft speed
            fault_hz = fault_frequency_calc(rpm=shaft_rpm)
            for name, hz, line_color in [
                ("1X shaft", fault_hz["shaft_hz"], marker_1x),
                ("BPFO outer", fault_hz["BPFO_hz"], marker_peak),
                ("BPFI inner", fault_hz["BPFI_hz"], wave_color),
                ("2x BSF ball", 2 * fault_hz["BSF_hz"], label_color),
            ]:
                ax2.axvline(x=hz, color=line_color, linestyle="--", linewidth=1.0, alpha=0.9, label=f"{name} ({hz:.1f} Hz)")
            ax2.legend(loc="upper right", facecolor=legend_bg, edgecolor=legend_edge, fontsize=7, labelcolor=legend_text)

            ax2.set_title("Envelope Spectrum (0 - 400 Hz)", color=title_color, fontsize=9, loc="left", fontweight="bold")
            ax2.set_xlabel("Frequency (Hz)", color=label_color, fontsize=8)
            ax2.tick_params(colors=tick_color, labelsize=7)
            ax2.grid(True, color=grid_color, linestyle="--", linewidth=0.5)
            for spine in ax2.spines.values():
                spine.set_color(spine_color)

            plt.tight_layout()
            chart_placeholder.pyplot(fig)
            plt.close(fig)

            # Trigger Advisory Copilot on Breach
            if edge_res.is_anomaly and not copilot_triggered:
                copilot_triggered = True
                if alarm_on:
                    alarm_placeholder.html(alarm_html(edge_res.status), unsafe_allow_javascript=True)
                with copilot_placeholder.container():
                    st.markdown("---")
                    render_html("""
<div style="background-color: var(--accent-amber-bg); border: 1px solid var(--accent-amber); border-left: 4px solid var(--accent-amber); padding: 14px 20px; border-radius: 6px; margin-bottom: 18px;">
<span style="font-weight:700; color:var(--accent-amber); font-size:0.85rem; letter-spacing:0.06em; text-transform:uppercase;">
Vibration Threshold Exceeded
</span>
<div style="color:var(--text-primary); font-size:0.88rem; margin-top:4px;">
Sensor telemetry crossed statistical threshold limit. Generating grounded diagnostic advisory and maintenance protocol.
</div>
</div>
""")
                    
                    t_agent_start = time.perf_counter()
                    agent_res = run_agent(
                        question=f"Abnormal vibration (Kurtosis {edge_res.features['kurtosis']:.2f}, RMS {edge_res.features['rms']:.3f}g). Diagnose condition and recommend corrective maintenance.",
                        features=edge_res.features,
                        rpm=shaft_rpm,
                        config="C5",
                        signal=segment,
                        fs=fs,
                        fast_mode=use_fast_mode,
                    )
                    agent_dur = (time.perf_counter() - t_agent_start) * 1000.0

                    diag = agent_res.diagnosis
                    trace = agent_res.trace

                    for w in trace.warnings_or_conflicts:
                        if w.startswith("Gemini"):
                            st.warning(w)

                    # Advisory Layout (Cards)
                    render_html("<div style='font-size:1.15rem; font-weight:700; color:var(--text-primary); letter-spacing:0.04em; margin-bottom:12px;'>DIAGNOSTIC ADVISORY REPORT</div>")
                    
                    c_diag1, c_diag2 = st.columns([1.5, 1])
                    with c_diag1:
                        render_html(f"""
<div class="section-card" style="border-left: 4px solid var(--accent-red);">
<div class="card-title">Identified Mechanical Condition</div>
<div class="card-value-primary" style="color: var(--accent-red);">{diag.diagnosis}</div>
<div style="margin-top: 12px; font-size: 0.85rem; color: var(--text-primary); line-height: 1.55;">
{diag.sensor_evidence}
</div>
</div>
""")

                    with c_diag2:
                        render_html(f"""
<div class="section-card">
<div class="card-title">Verification & Uncertainty Quantification</div>
<div style="font-size: 0.86rem; color: var(--text-primary); line-height: 1.55;">
{diag.uncertainty}
</div>
<div style="margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border-color); font-size: 0.78rem; color: var(--text-muted); font-family: monospace;">
Report written by: {'Gemini (' + trace.llm_model + ')' if trace.llm_provider == 'gemini' else 'local rules'} | Response: {agent_dur:.0f} ms
</div>
</div>
""")

                    # Unified 1-Textbox Solution Card
                    solution_lines = [l.strip() for l in diag.recommended_actions.split("\n") if l.strip()]
                    step_items = []
                    for idx, s_line in enumerate(solution_lines):
                        border_style = "border-bottom: 1px solid var(--border-color); padding-bottom: 10px; margin-bottom: 10px;" if idx < len(solution_lines) - 1 else ""
                        step_items.append(f'<div class="solution-step-line" style="{border_style}">{s_line}</div>')
                    
                    unified_steps_html = "".join(step_items)

                    render_html(f"""
<div class="unified-solution-card">
<div class="card-title" style="color: var(--accent-green); margin-bottom: 12px;">
Recommended Actions & Sources
</div>
<div class="unified-solution-content">
{unified_steps_html}
</div>
</div>
""")

                    # Human Verification Checklist
                    render_html("""
<div class="section-card">
<div class="card-title">Technician On-Site Verification Protocol</div>
<div style="font-size: 0.86rem; color: var(--text-secondary); margin-bottom: 8px;">
Execute physical on-site checks before authorizing mechanical disassembly:
</div>
</div>
""")
                    
                    chk1, chk2, chk3 = st.columns(3)
                    chk1.checkbox("Thermal Survey: Housing Temperature < 70 deg C")
                    chk2.checkbox("Acoustic Probe: High-Frequency Clicking Verified")
                    chk3.checkbox("Coupling: Laser Alignment & Runout Inspected")

                    # Human Authorization Decision
                    st.markdown("---")
                    render_html("<div style='font-size:0.85rem; font-weight:700; color:var(--text-secondary); text-transform:uppercase; letter-spacing:0.06em; margin-bottom:8px;'>Supervisory Authorization Action</div>")
                    
                    b_auth, b_edit, b_dismiss = st.columns([1.5, 1.2, 1.2])
                    if b_auth.button("Authorize Maintenance Work Order", key="auth_btn", type="primary"):
                        st.success("Approved in this session only. This demo is not connected to a maintenance system.")
                    if b_edit.button("Modify Repair Protocol", key="edit_btn"):
                        st.text_area("Adjusted Corrective Actions:", value=diag.recommended_actions)
                    if b_dismiss.button("Dismiss Alert as False Positive", key="dismiss_btn"):
                        st.info("Dismissed in this session only. Nothing is stored.")

                    # Download Formal Work Order
                    work_order_text = f"""================================================================================
DRAFT MAINTENANCE WORK ORDER (generated by a student project, not approved)
Signal source: {feed_choice} | Bearing: {bearing_spec}
Operating Velocity: {shaft_rpm} RPM | Diagnostic Status: {edge_res.status}
Prepared by: IntelliMaintain
================================================================================

1. DIAGNOSIS
{diag.diagnosis}

2. TRANSDUCER & KINEMATICS EVIDENCE
{diag.sensor_evidence}

3. RECOMMENDED ACTIONS & SOURCES
{diag.recommended_actions}

4. UNCERTAINTY STATEMENT & MODEL VERIFICATION
{diag.uncertainty}

5. FIELD TECHNICIAN CHECKLIST
{diag.human_should_verify}

REVIEWED BY (name, signature, date): ______________________________
================================================================================
"""
                    st.download_button(
                        label="Export Draft Work Order (.txt)",
                        data=work_order_text,
                        file_name="IntelliMaintain_Draft_Work_Order.txt",
                        mime="text/plain"
                    )

                    # Observability Trace
                    with st.expander(f"Agent Multi-Tool Execution Log ({trace.steps_taken} Steps Completed | {trace.llm_latency_ms:.0f} ms)"):
                        st.write(f"Ablation Configuration: `{trace.config}` | Maximum Allowed Steps: `{trace.max_steps}`")
                        for t_rec in trace.tools_called:
                            st.write(f"- Step {t_rec.step} (`{t_rec.tool_name}`): {t_rec.output_summary} *({t_rec.duration_ms} ms)*")

            time.sleep(0.06)


    if start_stream and source_path is not None:
        if not copilot_triggered:
            st.success("No fault detected in this recording. No maintenance report was needed.")
        if known_file is not None:
            truth, size, load = FILE_INFO[known_file]
            answer = truth.replace("_", " ") + (f", 0.{size:03d} inch" if size else "")
            seen = "The model never saw this recording in training." if load == 3 else (
                "The model was trained on this recording, so a correct answer here does not show how accurate it is. "
                "Use a 3 HP file for a fair test.")
            st.info(f"Answer key, not used in the diagnosis: {answer}, {load} HP. {seen}")


# ==============================================================================
# MODE 2: FACTORIAL ABLATION EXPLORER (C0 - C5)
# ==============================================================================
elif app_mode == "Controlled Factorial Ablation (C0-C5)":
    render_top_header(
        title="Controlled Factorial Ablation Study Console",
        subtitle="Systematic evaluation of retrieval presence, retrieval quality, and ML injection across 6 formal configurations (C0 through C5)."
    )

    test_config = st.selectbox(
        "Ablation Configuration Arm",
        [
            "C0: Baseline Model (Signal Summary Text Only, No Retrieval, No Classifier)",
            "C1: Basic Dense Retrieval (No Classifier)",
            "C2: Improved Hybrid Retrieval with Reranking (No Classifier)",
            "C3: Supervised Classifier Output Only (No Documentation Retrieval)",
            "C4: Supervised Classifier + Basic Dense Retrieval",
            "C5: Integrated Multi-Tool System (Agent + Hybrid RAG + Classifier + Kinematics)"
        ]
    )
    cfg_code = test_config[:2]

    col_q1, col_q2 = st.columns([2.5, 1])
    with col_q1:
        test_question = st.text_input(
            "Diagnostic Query",
            value="Drive-end motor bearing exhibits recurring impact peaks and elevated kurtosis. Provide diagnostic and maintenance protocols."
        )
    with col_q2:
        kurt_val = st.slider("Input Signal Kurtosis", 2.5, 12.0, 7.82)
        rms_val = st.slider("Input Energy RMS (g)", 0.05, 1.0, 0.45)

    if st.button("Execute Configuration Evaluation", type="primary"):
        with st.spinner(f"Evaluating Configuration Arm {cfg_code}..."):
            feats = {"rms": rms_val, "kurtosis": kurt_val, "crest_factor": 5.24, "skewness": 0.31}
            res = run_agent(
                question=test_question,
                features=feats,
                rpm=shaft_rpm,
                config=cfg_code,
                fast_mode=use_fast_mode,
            )

        st.markdown(f"#### Evaluation Output: Configuration {cfg_code}")
        st.caption("Report written by: " + (f"Gemini ({res.trace.llm_model})" if res.trace.llm_provider == "gemini" else "local rules"))
        for w in res.trace.warnings_or_conflicts:
            if w.startswith("Gemini"):
                st.warning(w)
        
        render_html(f"""
<div class="section-card">
<div class="card-title">Diagnosis & Root Cause</div>
<div class="card-value-primary">{res.diagnosis.diagnosis}</div>
<div style="margin-top: 8px; font-size: 0.85rem; color: var(--text-primary);">{res.diagnosis.sensor_evidence}</div>
</div>
""")

        # Single unified textbox for Prescribed Protocols
        ablation_lines = [l.strip() for l in res.diagnosis.recommended_actions.split("\n") if l.strip()]
        ablation_items = []
        for idx, a_line in enumerate(ablation_lines):
            b_style = "border-bottom: 1px solid var(--border-color); padding-bottom: 10px; margin-bottom: 10px;" if idx < len(ablation_lines) - 1 else ""
            ablation_items.append(f'<div class="solution-step-line" style="{b_style}">{a_line}</div>')
        
        unified_ablation_html = "".join(ablation_items)

        render_html(f"""
<div class="unified-solution-card">
<div class="card-title" style="color: var(--accent-green); margin-bottom: 12px;">
Prescribed Maintenance Protocols & Standards Evidence
</div>
<div class="unified-solution-content">
{unified_ablation_html}
</div>
</div>
""")

        st.markdown("##### Retrieved Literature Citations")
        if res.diagnosis.document_evidence:
            citation_cards = "".join([
                f'<div style="padding: 10px 14px; margin-bottom: 8px; background-color: var(--bg-card); border-left: 3px solid var(--accent-primary); border-radius: 4px; border: 1px solid var(--border-color);"><div style="font-weight: 700; color: var(--accent-blue); font-size: 0.86rem; font-family: monospace;">[{c.source}, Page {c.page}] (Relevance: {c.score:.3f})</div><div style="font-size: 0.84rem; color: var(--text-secondary); margin-top: 4px;">{c.text[:220]}...</div></div>'
                for c in res.diagnosis.document_evidence
            ])
            render_html(citation_cards)
        else:
            st.info("No external literature retrieved under this experimental configuration arm.")

        with st.expander("Structured Execution Trace"):
            st.json(res.trace.model_dump())


# ==============================================================================
# MODE 3: MAINTENANCE STANDARDS REPOSITORY
# ==============================================================================
elif app_mode == "Maintenance Standards Repository":
    render_top_header(
        title="Industrial Maintenance Standards Knowledge Base",
        subtitle="Search the maintenance documents used by the advisory engine."
    )

    retriever = get_retriever()
    if retriever.corpus == "manuals":
        st.success("Searching published manuals: " + ", ".join(sorted({c["source"] for c in retriever.chunks})) + ". Page numbers are PDF pages.")
    search_q = st.text_input("Enter Engineering Search Terms", value="outer race spalling fatigue failure repair")
    search_k = st.slider("Maximum Retrieved Excerpts", 1, 6, 3)

    if st.button("Execute Technical Search", type="primary"):
        results = retriever.retrieve(query=search_q, k=search_k, mode="hybrid")
        for i, chunk in enumerate(results, 1):
            render_html(f"""
<div class="section-card">
<div style="display:flex; justify-content:space-between; align-items:center;">
<div style="font-weight:700; color:var(--accent-blue); font-size:0.9rem;">
[{i}] {chunk.source} | Page {chunk.page}
</div>
<div style="font-size:0.75rem; color:var(--text-muted); font-family:monospace;">
Relevance: {chunk.score:.3f}
</div>
</div>
<div style="margin-top:10px; font-size:0.86rem; color:var(--text-primary); line-height:1.55;">
{chunk.text}
</div>
</div>
""")
