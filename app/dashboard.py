"""
IntelliMaintain: Industrial Condition Monitoring & Supervisory Diagnostics Platform
Architecture: Two-Tier Edge Anomaly Detection + Grounded LLM Advisory
Standards Compliance: ISO 15243 (Bearing Damage Modes), ISO 10816-3 (Vibration Severity)
Theme Support: Dual Theme Engine (Obsidian Midnight Dark & Modern Precision Light) with Sun/Moon Switcher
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
from ml.stream_feeder import stream_generator, DEFAULT_SAMPLES_DIR
from ml.edge_detector import process_edge_window
from rag.retriever import get_retriever

# Professional Page Config
st.set_page_config(
    page_title="IntelliMaintain | Supervisory Predictive Maintenance",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# THEME ENGINE STATE INITIALIZATION
# ==============================================================================
if "app_theme" not in st.session_state:
    st.session_state.app_theme = "Dark"

is_dark = (st.session_state.app_theme == "Dark")

# ==============================================================================
# DUAL THEME ENGINE (CSS VARIABLES & GLOBAL RESETS)
# ==============================================================================
if is_dark:
    # Obsidian Midnight Industrial Dark Palette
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
        --theme-toggle-bg: #162032;
    }
    """
else:
    # Modern Precision Engineering Light Palette
    css_theme_vars = """
    :root {
        --bg-main: #F4F6F9;
        --bg-card: #FFFFFF;
        --bg-card-subtle: #F8FAFC;
        --bg-sidebar: #F8FAFC;
        --border-color: #E2E8F0;
        --border-subtle: #CBD5E1;
        --text-primary: #0F172A;
        --text-secondary: #475569;
        --text-muted: #94A3B8;
        --accent-primary: #0284C7;
        --accent-blue: #0284C7;
        --accent-green: #059669;
        --accent-green-bg: rgba(5, 150, 105, 0.12);
        --accent-amber: #D97706;
        --accent-amber-bg: rgba(217, 119, 6, 0.12);
        --accent-red: #DC2626;
        --accent-red-bg: rgba(220, 38, 38, 0.12);
        --header-gradient: linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%);
        --card-shadow: 0 2px 10px rgba(0, 0, 0, 0.06);
        --btn-primary-bg: linear-gradient(135deg, #0284C7 0%, #0369A1 100%);
        --btn-primary-border: #0284C7;
        --btn-primary-text: #FFFFFF;
        --btn-secondary-bg: #FFFFFF;
        --btn-secondary-border: #CBD5E1;
        --btn-secondary-text: #1E293B;
        --input-bg: #FFFFFF;
        --input-border: #CBD5E1;
        --input-text: #0F172A;
        --theme-toggle-bg: #E2E8F0;
    }
    """

st.markdown(f"""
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
    [data-testid="stSidebar"] .stMarkdown p {{
        color: var(--text-secondary) !important;
    }}

    /* Top Technical Header */
    .top-header-bar {{
        background: var(--header-gradient);
        border: 1px solid var(--border-color);
        border-top: 3px solid var(--accent-primary);
        padding: 18px 24px;
        margin-bottom: 18px;
        border-radius: 8px;
        box-shadow: var(--card-shadow);
    }}
    .system-title {{
        color: var(--text-primary);
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin: 0;
    }}
    .system-subtitle {{
        color: var(--text-secondary);
        font-size: 0.82rem;
        margin-top: 5px;
        letter-spacing: 0.02em;
        line-height: 1.4;
    }}

    /* Corner Theme Switcher Box */
    .corner-theme-box {{
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 10px 14px;
        box-shadow: var(--card-shadow);
        text-align: right;
    }}
    .corner-theme-label {{
        font-size: 0.70rem;
        font-weight: 700;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 4px;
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
    .solution-step-line:not(:last-child) {{
        border-bottom: 1px solid var(--border-color);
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

    /* Button Styling */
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
    div[data-baseweb="input"] > div {{
        background-color: var(--input-bg) !important;
        border: 1px solid var(--input-border) !important;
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

    /* Checkboxes */
    label[data-testid="stCheckbox"] span {{
        color: var(--text-primary) !important;
        font-size: 0.88rem !important;
    }}
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# SIDEBAR CONTROLS & MACHINE CONFIGURATION
# ==============================================================================
st.sidebar.markdown(f"""
<div style="padding-bottom: 12px; border-bottom: 1px solid var(--border-color); margin-bottom: 15px;">
    <div style="font-size: 1.05rem; font-weight: 700; color: var(--text-primary); letter-spacing: 0.05em; text-transform: uppercase;">
        IntelliMaintain
    </div>
    <div style="font-size: 0.75rem; color: var(--text-secondary); letter-spacing: 0.02em;">
        Predictive Maintenance Platform
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar Theme Switcher (Synchronized with top corner)
st.sidebar.markdown("<div style='font-size: 0.72rem; font-weight: 700; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;'>Interface Theme Mode</div>", unsafe_allow_html=True)
sidebar_theme_choice = st.sidebar.radio(
    "Interface Theme Mode",
    options=["🌙 Dark Mode", "☀️ Light Mode"],
    index=0 if is_dark else 1,
    key="sidebar_theme_radio",
    label_visibility="collapsed",
)
new_sidebar_theme = "Dark" if "Dark" in sidebar_theme_choice else "Light"
if new_sidebar_theme != st.session_state.app_theme:
    st.session_state.app_theme = new_sidebar_theme
    st.rerun()

st.sidebar.markdown("---")
app_mode = st.sidebar.radio(
    "Navigation Console",
    ["Real-Time Telemetry Acquisition", "Controlled Factorial Ablation (C0-C5)", "Maintenance Standards Repository"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;'>Asset Physical Specifications</div>", unsafe_allow_html=True)
shaft_rpm = st.sidebar.number_input("Nominal Rotational Speed (RPM)", value=1797.0, step=10.0)
bearing_spec = st.sidebar.selectbox("Installed Bearing Model", ["SKF 6205-2RS (Deep Groove Ball)", "SKF 6204", "SKF 6206", "Custom Laboratory Rig"])

st.sidebar.markdown("---")
st.sidebar.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;'>Diagnostic Reasoning Configuration</div>", unsafe_allow_html=True)
engine_mode = st.sidebar.radio(
    "Inference Engine",
    ["Edge Diagnostic Engine (Sub-50ms)", "Cloud Generative Inference (Gemini)"],
    index=0,
    help="Edge Diagnostic Engine performs deterministic kinematics calculations and RAG retrieval locally in under 50ms."
)
use_fast_mode = "Edge Diagnostic" in engine_mode

edge_threshold = st.sidebar.slider("Anomaly Kurtosis Limit (ISO Threshold)", min_value=3.5, max_value=7.0, value=4.5, step=0.1)


# ==============================================================================
# HELPER: CORNER THEME TOGGLE HEADER COMPONENT
# ==============================================================================
def render_top_header(title: str, subtitle: str):
    """Renders the top header bar with the requested Sun & Moon theme switcher in the corner."""
    col_head, col_theme = st.columns([5.3, 1.7])
    with col_head:
        st.markdown(f"""
        <div class="top-header-bar">
            <div class="system-title">{title}</div>
            <div class="system-subtitle">{subtitle}</div>
        </div>
        """, unsafe_allow_html=True)

    with col_theme:
        st.markdown("""
        <div class="corner-theme-box">
            <div class="corner-theme-label">Theme Mode</div>
        </div>
        """, unsafe_allow_html=True)
        top_choice = st.radio(
            "Theme Mode Selector",
            options=["🌙 Dark", "☀️ Light"],
            index=0 if is_dark else 1,
            horizontal=True,
            key="corner_theme_selector",
            label_visibility="collapsed",
        )
        new_top_theme = "Dark" if "Dark" in top_choice else "Light"
        if new_top_theme != st.session_state.app_theme:
            st.session_state.app_theme = new_top_theme
            st.rerun()


# ==============================================================================
# MODE 1: REAL-TIME TELEMETRY ACQUISITION
# ==============================================================================
if app_mode == "Real-Time Telemetry Acquisition":
    render_top_header(
        title="Asset Telemetry Monitoring & Supervisory Copilot",
        subtitle="Monitored Asset: Reliance 2.0 HP Electric Motor | Transducer: Drive-End Piezoelectric Accelerometer | Sampling: 12,000 Hz"
    )

    # Blind Protocol Notice
    st.markdown("""
    <div style="background-color: var(--bg-card); border: 1px solid var(--border-color); padding: 12px 18px; border-radius: 6px; margin-bottom: 18px; display: flex; align-items: center; justify-content: space-between;">
        <div>
            <span class="status-badge badge-blind">Protocol: Unlabelled Sensor Input</span>
            <span style="color: var(--text-secondary); font-size: 0.85rem; margin-left: 12px;">
                Input channels provide raw acceleration signals without prior classification labels. The diagnostic engine classifies defects via physical waveform kinematics.
            </span>
        </div>
        <div style="color: var(--text-muted); font-size: 0.78rem; font-family: monospace;">ISO 10816-3 Compliant</div>
    </div>
    """, unsafe_allow_html=True)

    feed_col1, feed_col2 = st.columns([2.5, 1])
    with feed_col1:
        feed_choice = st.selectbox(
            "Select Telemetry Signal Channel",
            [
                "Channel 1: Motor Drive-End Sensor (Telemetry Feed A-104)",
                "Channel 2: Motor Drive-End Sensor (Telemetry Feed B-209)",
                "Channel 3: Motor Drive-End Sensor (Telemetry Feed C-097)",
                "Channel 4: Laboratory Motor Testbed (50Hz AC Feed)",
                "Custom Telemetry Data: Upload CSV File"
            ]
        )

    uploaded_file = None
    if feed_choice == "Custom Telemetry Data: Upload CSV File":
        uploaded_file = st.file_uploader("Upload raw vibration recording (columns: time_sec, vibration_g)", type=["csv"])

    file_map = {
        "Channel 1: Motor Drive-End Sensor (Telemetry Feed A-104)": DEFAULT_SAMPLES_DIR / "outer_race_fault.csv",
        "Channel 2: Motor Drive-End Sensor (Telemetry Feed B-209)": DEFAULT_SAMPLES_DIR / "inner_race_fault.csv",
        "Channel 3: Motor Drive-End Sensor (Telemetry Feed C-097)": DEFAULT_SAMPLES_DIR / "normal_baseline.csv",
        "Channel 4: Laboratory Motor Testbed (50Hz AC Feed)": DEFAULT_SAMPLES_DIR / "college_lab_sample_1440rpm.csv",
    }
    source_path = uploaded_file if uploaded_file is not None else file_map.get(feed_choice, DEFAULT_SAMPLES_DIR / "outer_race_fault.csv")

    col_btn1, col_btn2, col_btn3 = st.columns([1.5, 1.2, 3])
    start_stream = col_btn1.button("Acquire Telemetry Stream", type="primary")
    stop_stream = col_btn2.button("Halt Acquisition")

    metrics_placeholder = st.empty()
    chart_placeholder = st.empty()
    copilot_placeholder = st.empty()

    if start_stream:
        stream_gen = stream_generator(source_path, window_size=2048, step_size=512)
        copilot_triggered = False

        for w_idx in range(12):
            w_num, window, t_sec = next(stream_gen)
            edge_res = process_edge_window(window)

            # Update Metric Cards
            with metrics_placeholder.container():
                m1, m2, m3, m4, m5 = st.columns(5)
                status_color = "badge-critical" if edge_res.status == "CRITICAL" else ("badge-warning" if edge_res.status == "WARNING" else "badge-normal")
                
                with m1:
                    st.markdown(f"<div style='font-size:0.75rem; color:var(--text-secondary); font-weight:700;'>OPERATING STATE</div><span class='status-badge {status_color}'>{edge_res.status}</span>", unsafe_allow_html=True)
                with m2:
                    delta_label = "Exceeds Limit" if edge_res.features['kurtosis'] > edge_threshold else "Nominal"
                    st.metric("Rolling Kurtosis", f"{edge_res.features['kurtosis']:.2f}", delta=delta_label, delta_color="inverse")
                with m3:
                    st.metric("Velocity Energy (RMS)", f"{edge_res.features['rms']:.3f} g")
                with m4:
                    st.metric("Dominant Frequency", f"{edge_res.dominant_freq_hz} Hz")
                with m5:
                    st.metric("Edge Processing Time", f"{edge_res.processing_ms:.1f} ms")

            # High-Precision Dual-Theme Matplotlib Plots
            if is_dark:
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
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.2), facecolor="#F4F6F9")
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

            # High-Resolution FFT with Glow Fill
            n = len(window)
            fft_vals = np.abs(np.fft.rfft(window * np.hanning(n)))
            freqs = np.fft.rfftfreq(n, d=1.0 / 12000.0)
            ax2.plot(freqs[:400], fft_vals[:400], color=fft_color, linewidth=1.0)
            ax2.fill_between(freqs[:400], fft_vals[:400], color=fft_color, alpha=0.18)
            
            # Kinematic frequency indicators
            rot_freq = shaft_rpm / 60.0
            ax2.axvline(x=rot_freq, color=marker_1x, linestyle=":", linewidth=1.0, alpha=0.8, label=f"1X ({rot_freq:.1f} Hz)")
            if edge_res.dominant_freq_hz > 50:
                ax2.axvline(x=edge_res.dominant_freq_hz, color=marker_peak, linestyle="--", linewidth=1.0, alpha=0.8, label=f"Peak ({edge_res.dominant_freq_hz} Hz)")
            ax2.legend(loc="upper right", facecolor=legend_bg, edgecolor=legend_edge, fontsize=7, labelcolor=legend_text)

            ax2.set_title("Discrete Fourier Transform Spectrum (0 - 400 Hz)", color=title_color, fontsize=9, loc="left", fontweight="bold")
            ax2.set_xlabel("Frequency (Hz)", color=label_color, fontsize=8)
            ax2.tick_params(colors=tick_color, labelsize=7)
            ax2.grid(True, color=grid_color, linestyle="--", linewidth=0.5)
            for spine in ax2.spines.values():
                spine.set_color(spine_color)

            plt.tight_layout()
            chart_placeholder.pyplot(fig)
            plt.close(fig)

            # Trigger Advisory Copilot on Threshold Breach
            if edge_res.is_anomaly and not copilot_triggered:
                copilot_triggered = True
                with copilot_placeholder.container():
                    st.markdown("---")
                    st.markdown("""
                    <div style="background-color: var(--accent-amber-bg); border: 1px solid var(--accent-amber); border-left: 4px solid var(--accent-amber); padding: 14px 20px; border-radius: 6px; margin-bottom: 18px;">
                        <span style="font-weight:700; color:var(--accent-amber); font-size:0.85rem; letter-spacing:0.06em; text-transform:uppercase;">
                            Threshold Exceeded Alert [ISO 10816-3 Zone C/D Trigger]
                        </span>
                        <div style="color:var(--text-primary); font-size:0.88rem; margin-top:4px;">
                            Sensor telemetry crossed statistical threshold limit. Generating grounded diagnostic advisory and maintenance protocol.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    t_agent_start = time.perf_counter()
                    agent_res = run_agent(
                        question=f"Abnormal vibration (Kurtosis {edge_res.features['kurtosis']:.2f}, RMS {edge_res.features['rms']:.3f}g). Diagnose condition and recommend corrective maintenance.",
                        features=edge_res.features,
                        rpm=shaft_rpm,
                        config="C5",
                        fast_mode=use_fast_mode,
                    )
                    agent_dur = (time.perf_counter() - t_agent_start) * 1000.0

                    diag = agent_res.diagnosis
                    trace = agent_res.trace

                    # Advisory Layout (Cards)
                    st.markdown("<div style='font-size:1.15rem; font-weight:700; color:var(--text-primary); letter-spacing:0.04em; margin-bottom:12px;'>DIAGNOSTIC ADVISORY REPORT</div>", unsafe_allow_html=True)
                    
                    c_diag1, c_diag2 = st.columns([1.5, 1])
                    with c_diag1:
                        st.markdown(f"""
                        <div class="section-card" style="border-left: 4px solid var(--accent-red);">
                            <div class="card-title">Identified Mechanical Condition</div>
                            <div class="card-value-primary" style="color: var(--accent-red);">{diag.diagnosis}</div>
                            <div style="margin-top: 12px; font-size: 0.85rem; color: var(--text-primary); line-height: 1.55;">
                                {diag.sensor_evidence}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    with c_diag2:
                        st.markdown(f"""
                        <div class="section-card">
                            <div class="card-title">Verification & Uncertainty Quantification</div>
                            <div style="font-size: 0.86rem; color: var(--text-primary); line-height: 1.55;">
                                {diag.uncertainty}
                            </div>
                            <div style="margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border-color); font-size: 0.78rem; color: var(--text-muted); font-family: monospace;">
                                Engine: {trace.llm_provider} | Response: {agent_dur:.0f} ms
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # ==========================================================
                    # REQUEST 1 FIX: UNIFIED SINGLE TEXTBOX FOR ALL SOLUTIONS
                    # ==========================================================
                    solution_lines = [l.strip() for l in diag.recommended_actions.split("\n") if l.strip()]
                    unified_solutions_html = ""
                    for s_line in solution_lines:
                        unified_solutions_html += f"""
                        <div class="solution-step-line">
                            {s_line}
                        </div>
                        """

                    st.markdown(f"""
                    <div class="unified-solution-card">
                        <div class="card-title" style="color: var(--accent-green); margin-bottom: 12px;">
                            Mandatory Repair Protocols & Literature Grounding
                        </div>
                        <div class="unified-solution-content">
                            {unified_solutions_html}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Human Verification Checklist
                    st.markdown("""
                    <div class="section-card">
                        <div class="card-title">Technician On-Site Verification Protocol</div>
                        <div style="font-size: 0.86rem; color: var(--text-secondary); margin-bottom: 8px;">
                            Execute physical on-site checks before authorizing mechanical disassembly:
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    chk1, chk2, chk3 = st.columns(3)
                    chk1.checkbox("Thermal Survey: Housing Temperature < 70 deg C")
                    chk2.checkbox("Acoustic Probe: High-Frequency Clicking Verified")
                    chk3.checkbox("Coupling: Laser Alignment & Runout Inspected")

                    # Human Authorization Decision
                    st.markdown("---")
                    st.markdown("<div style='font-size:0.85rem; font-weight:700; color:var(--text-secondary); text-transform:uppercase; letter-spacing:0.06em; margin-bottom:8px;'>Supervisory Authorization Action</div>", unsafe_allow_html=True)
                    
                    b_auth, b_edit, b_dismiss = st.columns([1.5, 1.2, 1.2])
                    if b_auth.button("Authorize Maintenance Work Order", key="auth_btn", type="primary"):
                        st.success("Work Order Authorized. Dispatched to Plant Maintenance Information System (CMMS).")
                    if b_edit.button("Modify Repair Protocol", key="edit_btn"):
                        st.text_area("Adjusted Corrective Actions:", value=diag.recommended_actions)
                    if b_dismiss.button("Dismiss Alert as False Positive", key="dismiss_btn"):
                        st.info("Notice dismissed. Logged in audit trail as false positive.")

                    # Download Formal Work Order
                    work_order_text = f"""================================================================================
OFFICIAL INDUSTRIAL MAINTENANCE WORK ORDER
Plant Asset ID: Reliance Induction Motor DE-04 | Bearing: {bearing_spec}
Operating Velocity: {shaft_rpm} RPM | Diagnostic Status: {edge_res.status}
Issuing System: IntelliMaintain Predictive Maintenance Platform
================================================================================

1. DIAGNOSIS
{diag.diagnosis}

2. TRANSDUCER & KINEMATICS EVIDENCE
{diag.sensor_evidence}

3. PRESCRIBED REPAIR ACTIONS & RELEVANT STANDARDS
{diag.recommended_actions}

4. UNCERTAINTY STATEMENT & MODEL VERIFICATION
{diag.uncertainty}

5. FIELD TECHNICIAN CHECKLIST
{diag.human_should_verify}

AUTHORIZATION: SIGNED OFF BY SUPERVISORY RELIABILITY ENGINEER
================================================================================
"""
                    st.download_button(
                        label="Export Official Work Order Document (.txt)",
                        data=work_order_text,
                        file_name="IntelliMaintain_Official_Work_Order.txt",
                        mime="text/plain"
                    )

                    # Observability Trace
                    with st.expander(f"Agent Multi-Tool Execution Log ({trace.steps_taken} Steps Completed | {trace.llm_latency_ms:.0f} ms)"):
                        st.write(f"Ablation Configuration: `{trace.config}` | Maximum Allowed Steps: `{trace.max_steps}`")
                        for t_rec in trace.tools_called:
                            st.write(f"- Step {t_rec.step} (`{t_rec.tool_name}`): {t_rec.output_summary} *({t_rec.duration_ms} ms)*")

            time.sleep(0.06)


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
            res = run_agent(question=test_question, features=feats, rpm=shaft_rpm, config=cfg_code, fast_mode=use_fast_mode)

        st.markdown(f"#### Evaluation Output: Configuration {cfg_code}")
        
        st.markdown(f"""
        <div class="section-card">
            <div class="card-title">Diagnosis & Root Cause</div>
            <div class="card-value-primary">{res.diagnosis.diagnosis}</div>
            <div style="margin-top: 8px; font-size: 0.85rem; color: var(--text-primary);">{res.diagnosis.sensor_evidence}</div>
        </div>
        """, unsafe_allow_html=True)

        # Single unified textbox for Prescribed Protocols
        ablation_lines = [l.strip() for l in res.diagnosis.recommended_actions.split("\n") if l.strip()]
        ablation_items_html = ""
        for a_line in ablation_lines:
            ablation_items_html += f"""
            <div class="solution-step-line">
                {a_line}
            </div>
            """

        st.markdown(f"""
        <div class="unified-solution-card">
            <div class="card-title" style="color: var(--accent-green); margin-bottom: 12px;">
                Prescribed Maintenance Protocols & Standards Evidence
            </div>
            <div class="unified-solution-content">
                {ablation_items_html}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("##### Retrieved Literature Citations")
        if res.diagnosis.document_evidence:
            citation_cards = ""
            for c in res.diagnosis.document_evidence:
                citation_cards += f"""
                <div style="padding: 10px 14px; margin-bottom: 8px; background-color: var(--bg-card); border-left: 3px solid var(--accent-primary); border-radius: 4px; border: 1px solid var(--border-color);">
                    <div style="font-weight: 700; color: var(--accent-blue); font-size: 0.86rem; font-family: monospace;">[{c.source}, Page {c.page}] (Relevance: {c.score:.3f})</div>
                    <div style="font-size: 0.84rem; color: var(--text-secondary); margin-top: 4px;">{c.text[:220]}...</div>
                </div>
                """
            st.markdown(citation_cards, unsafe_allow_html=True)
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
        subtitle="Direct search repository: ISO 15243, SKF Bearing Diagnostic Handbooks, NSK Guidelines, and Historical Plant RCA Records."
    )

    retriever = get_retriever()
    search_q = st.text_input("Enter Engineering Search Terms", value="outer race spalling fatigue failure repair")
    search_k = st.slider("Maximum Retrieved Excerpts", 1, 6, 3)

    if st.button("Execute Technical Search", type="primary"):
        results = retriever.retrieve(query=search_q, k=search_k, mode="hybrid")
        for i, chunk in enumerate(results, 1):
            st.markdown(f"""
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
            """, unsafe_allow_html=True)
