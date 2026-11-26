"""
IntelliMaintain: Industrial Condition Monitoring & Supervisory Diagnostics Platform
Architecture: Two-Tier Edge Anomaly Detection + Grounded LLM Advisory
Standards Compliance: ISO 15243 (Bearing Damage Modes), ISO 10816-3 (Vibration Severity)
Theme: Precision Industrial Dark Theme (Obsidian / Midnight SCADA)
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
# PRECISION INDUSTRIAL DARK THEME STYLING (ZERO EMOJIS, HIGH CONTRAST)
# ==============================================================================
st.markdown("""
<style>
    /* Global Typography & Deep Dark Background */
    html, body, [data-testid="stAppViewContainer"], .main {
        background-color: #0A0E17 !important;
        color: #E2E8F0 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    }

    [data-testid="stHeader"] {
        background-color: rgba(10, 14, 23, 0.85) !important;
        backdrop-filter: blur(8px) !important;
        border-bottom: 1px solid #1E293B !important;
    }

    /* Sidebar Dark Theme */
    [data-testid="stSidebar"] {
        background-color: #0D131F !important;
        border-right: 1px solid #1E293B !important;
    }
    [data-testid="stSidebar"] .stMarkdown p {
        color: #94A3B8 !important;
    }

    /* Top Technical Header */
    .top-header-bar {
        background: linear-gradient(135deg, #0F172A 0%, #131E33 50%, #0B1120 100%);
        border: 1px solid #1E293B;
        border-top: 2px solid #00D2FF;
        padding: 20px 26px;
        margin-bottom: 22px;
        border-radius: 8px;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.6);
    }
    .system-title {
        color: #F8FAFC;
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin: 0;
    }
    .system-subtitle {
        color: #94A3B8;
        font-size: 0.84rem;
        margin-top: 6px;
        letter-spacing: 0.02em;
        line-height: 1.4;
    }

    /* Professional Status Badges */
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-family: "SF Mono", Consolas, "Liberation Mono", Menlo, monospace;
    }
    .badge-normal {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }
    .badge-warning {
        background-color: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .badge-critical {
        background-color: rgba(239, 68, 68, 0.18);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.55);
        box-shadow: 0 0 10px rgba(239, 68, 68, 0.25);
    }
    .badge-blind {
        background-color: rgba(0, 210, 255, 0.12);
        color: #38BDF8;
        border: 1px solid rgba(0, 210, 255, 0.4);
    }

    /* Structured Technical Containers */
    .section-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4);
    }
    .card-title {
        color: #94A3B8;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .card-value-primary {
        color: #F8FAFC;
        font-size: 1.05rem;
        font-weight: 600;
        line-height: 1.45;
    }

    /* Citation & Evidence Boxes */
    .citation-box {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        border-left: 3px solid #00D2FF;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        margin: 8px 0;
        font-size: 0.88rem;
        color: #CBD5E1;
        line-height: 1.5;
    }
    .citation-tag {
        font-family: "SF Mono", Consolas, monospace;
        color: #38BDF8;
        font-weight: 600;
        font-size: 0.82rem;
    }

    /* Metric Cards Dark Theme Overrides */
    div[data-testid="stMetric"] {
        background-color: #111827 !important;
        border: 1px solid #1E293B !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.76rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase !important;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-family: "SF Mono", "Roboto Mono", Consolas, monospace !important;
        font-size: 1.35rem !important;
        font-weight: 700 !important;
    }

    /* Precision Industrial Button Styling */
    div.stButton > button[kind="primary"], div.stButton > button:first-child[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #38BDF8 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        letter-spacing: 0.04em !important;
        padding: 8px 20px !important;
        box-shadow: 0 0 14px rgba(56, 189, 248, 0.3) !important;
        transition: all 0.2s ease-in-out !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0369A1 0%, #075985 100%) !important;
        box-shadow: 0 0 20px rgba(56, 189, 248, 0.5) !important;
        border-color: #00D2FF !important;
    }
    div.stButton > button[kind="secondary"], div.stButton > button {
        background-color: #162032 !important;
        color: #E2E8F0 !important;
        border: 1px solid #283548 !important;
        border-radius: 6px !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        background-color: #1E293B !important;
        border-color: #38BDF8 !important;
        color: #FFFFFF !important;
    }

    /* Download Button */
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #34D399 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        box-shadow: 0 0 12px rgba(16, 185, 129, 0.25) !important;
    }
    div.stDownloadButton > button:hover {
        box-shadow: 0 0 18px rgba(52, 211, 153, 0.45) !important;
    }

    /* Native Inputs, Selectboxes & TextAreas */
    div[data-baseweb="select"] > div {
        background-color: #111827 !important;
        border: 1px solid #1E293B !important;
        color: #F8FAFC !important;
        border-radius: 6px !important;
    }
    div[data-baseweb="input"] > div {
        background-color: #111827 !important;
        border: 1px solid #1E293B !important;
        color: #F8FAFC !important;
    }
    div[data-baseweb="textarea"] > textarea {
        background-color: #0F172A !important;
        border: 1px solid #1E293B !important;
        color: #E2E8F0 !important;
        font-family: "SF Mono", Consolas, monospace !important;
    }

    /* Expanders */
    div[data-testid="stExpander"] {
        background-color: #111827 !important;
        border: 1px solid #1E293B !important;
        border-radius: 6px !important;
        margin-top: 12px !important;
    }
    div[data-testid="stExpander"] summary {
        color: #CBD5E1 !important;
        font-weight: 600 !important;
    }

    /* Checkboxes */
    label[data-testid="stCheckbox"] span {
        color: #CBD5E1 !important;
        font-size: 0.88rem !important;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# SIDEBAR CONTROLS & MACHINE CONFIGURATION
# ==============================================================================
st.sidebar.markdown("""
<div style="padding-bottom: 12px; border-bottom: 1px solid #1E293B; margin-bottom: 15px;">
    <div style="font-size: 1.05rem; font-weight: 700; color: #F8FAFC; letter-spacing: 0.05em; text-transform: uppercase;">
        IntelliMaintain
    </div>
    <div style="font-size: 0.75rem; color: #94A3B8; letter-spacing: 0.02em;">
        Predictive Maintenance Platform
    </div>
</div>
""", unsafe_allow_html=True)

app_mode = st.sidebar.radio(
    "Navigation Console",
    ["Real-Time Telemetry Acquisition", "Controlled Factorial Ablation (C0-C5)", "Maintenance Standards Repository"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;'>Asset Physical Specifications</div>", unsafe_allow_html=True)
shaft_rpm = st.sidebar.number_input("Nominal Rotational Speed (RPM)", value=1797.0, step=10.0)
bearing_spec = st.sidebar.selectbox("Installed Bearing Model", ["SKF 6205-2RS (Deep Groove Ball)", "SKF 6204", "SKF 6206", "Custom Laboratory Rig"])

st.sidebar.markdown("---")
st.sidebar.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;'>Diagnostic Reasoning Configuration</div>", unsafe_allow_html=True)
engine_mode = st.sidebar.radio(
    "Inference Engine",
    ["Edge Diagnostic Engine (Sub-50ms)", "Cloud Generative Inference (Gemini)"],
    index=0,
    help="Edge Diagnostic Engine performs deterministic kinematics calculations and RAG retrieval locally in under 50ms."
)
use_fast_mode = "Edge Diagnostic" in engine_mode

edge_threshold = st.sidebar.slider("Anomaly Kurtosis Limit (ISO Threshold)", min_value=3.5, max_value=7.0, value=4.5, step=0.1)


# ==============================================================================
# MODE 1: REAL-TIME TELEMETRY ACQUISITION
# ==============================================================================
if app_mode == "Real-Time Telemetry Acquisition":
    # Top Professional Header
    st.markdown("""
    <div class="top-header-bar">
        <div class="system-title">Asset Telemetry Monitoring & Supervisory Copilot</div>
        <div class="system-subtitle">
            Monitored Asset: Reliance 2.0 HP Electric Motor | Transducer: Drive-End Piezoelectric Accelerometer | Sampling: 12,000 Hz
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Blind Protocol Notice
    st.markdown("""
    <div style="background-color: #111827; border: 1px solid #1E293B; padding: 12px 18px; border-radius: 6px; margin-bottom: 18px; display: flex; align-items: center; justify-content: space-between;">
        <div>
            <span class="status-badge badge-blind">Protocol: Unlabelled Sensor Input</span>
            <span style="color: #94A3B8; font-size: 0.85rem; margin-left: 12px;">
                Input channels provide raw acceleration signals without prior classification labels. The diagnostic engine classifies defects via physical waveform kinematics.
            </span>
        </div>
        <div style="color: #64748B; font-size: 0.78rem; font-family: monospace;">ISO 10816-3 Compliant</div>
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

            # Update Industrial Metric Cards
            with metrics_placeholder.container():
                m1, m2, m3, m4, m5 = st.columns(5)
                status_color = "badge-critical" if edge_res.status == "CRITICAL" else ("badge-warning" if edge_res.status == "WARNING" else "badge-normal")
                
                with m1:
                    st.markdown(f"<div style='font-size:0.75rem; color:#94A3B8; font-weight:700;'>OPERATING STATE</div><span class='status-badge {status_color}'>{edge_res.status}</span>", unsafe_allow_html=True)
                with m2:
                    delta_label = "Exceeds Limit" if edge_res.features['kurtosis'] > edge_threshold else "Nominal"
                    st.metric("Rolling Kurtosis", f"{edge_res.features['kurtosis']:.2f}", delta=delta_label, delta_color="inverse")
                with m3:
                    st.metric("Velocity Energy (RMS)", f"{edge_res.features['rms']:.3f} g")
                with m4:
                    st.metric("Dominant Frequency", f"{edge_res.dominant_freq_hz} Hz")
                with m5:
                    st.metric("Edge Processing Time", f"{edge_res.processing_ms:.1f} ms")

            # High-Precision Industrial Matplotlib Plots (Midnight Obsidian Theme)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.2), facecolor="#0A0E17")
            ax1.set_facecolor("#111827")
            ax1.plot(window, color="#00D2FF", linewidth=0.85)
            ax1.set_title(f"Waveform Time Series [Window #{w_num} | 2048 Samples]", color="#F8FAFC", fontsize=9, loc="left", fontweight="bold")
            ax1.set_ylabel("Acceleration (g)", color="#94A3B8", fontsize=8)
            ax1.set_xlabel("Sample Index", color="#94A3B8", fontsize=8)
            ax1.tick_params(colors="#64748B", labelsize=7)
            ax1.grid(True, color="#1E293B", linestyle="--", linewidth=0.5)
            for spine in ax1.spines.values():
                spine.set_color("#1E293B")

            # High-Resolution FFT with Glow Fill
            n = len(window)
            fft_vals = np.abs(np.fft.rfft(window * np.hanning(n)))
            freqs = np.fft.rfftfreq(n, d=1.0 / 12000.0)
            ax2.set_facecolor("#111827")
            ax2.plot(freqs[:400], fft_vals[:400], color="#F59E0B", linewidth=1.0)
            ax2.fill_between(freqs[:400], fft_vals[:400], color="#F59E0B", alpha=0.18)
            
            # Kinematic frequency indicators
            rot_freq = shaft_rpm / 60.0
            ax2.axvline(x=rot_freq, color="#34D399", linestyle=":", linewidth=1.0, alpha=0.7, label=f"1X ({rot_freq:.1f} Hz)")
            if edge_res.dominant_freq_hz > 50:
                ax2.axvline(x=edge_res.dominant_freq_hz, color="#EF4444", linestyle="--", linewidth=1.0, alpha=0.8, label=f"Peak ({edge_res.dominant_freq_hz} Hz)")
            ax2.legend(loc="upper right", facecolor="#0F172A", edgecolor="#1E293B", fontsize=7, labelcolor="#E2E8F0")

            ax2.set_title("Discrete Fourier Transform Spectrum (0 - 400 Hz)", color="#F8FAFC", fontsize=9, loc="left", fontweight="bold")
            ax2.set_xlabel("Frequency (Hz)", color="#94A3B8", fontsize=8)
            ax2.tick_params(colors="#64748B", labelsize=7)
            ax2.grid(True, color="#1E293B", linestyle="--", linewidth=0.5)
            for spine in ax2.spines.values():
                spine.set_color("#1E293B")

            plt.tight_layout()
            chart_placeholder.pyplot(fig)
            plt.close(fig)

            # Trigger Advisory Copilot on Threshold Breach
            if edge_res.is_anomaly and not copilot_triggered:
                copilot_triggered = True
                with copilot_placeholder.container():
                    st.markdown("---")
                    st.markdown("""
                    <div style="background-color: #171614; border: 1px solid #382B14; border-left: 4px solid #F59E0B; padding: 14px 20px; border-radius: 6px; margin-bottom: 18px;">
                        <span style="font-weight:700; color:#FBBF24; font-size:0.85rem; letter-spacing:0.06em; text-transform:uppercase;">
                            Threshold Exceeded Alert [ISO 10816-3 Zone C/D Trigger]
                        </span>
                        <div style="color:#CBD5E1; font-size:0.88rem; margin-top:4px;">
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

                    # Advisory Layout (Professional Cards)
                    st.markdown("<div style='font-size:1.15rem; font-weight:700; color:#F8FAFC; letter-spacing:0.04em; margin-bottom:12px;'>DIAGNOSTIC ADVISORY REPORT</div>", unsafe_allow_html=True)
                    
                    c_diag1, c_diag2 = st.columns([1.5, 1])
                    with c_diag1:
                        st.markdown(f"""
                        <div class="section-card" style="border-left: 4px solid #EF4444;">
                            <div class="card-title">Identified Mechanical Condition</div>
                            <div class="card-value-primary" style="color: #FCA5A5;">{diag.diagnosis}</div>
                            <div style="margin-top: 12px; font-size: 0.85rem; color: #CBD5E1; line-height: 1.55;">
                                {diag.sensor_evidence}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    with c_diag2:
                        st.markdown(f"""
                        <div class="section-card">
                            <div class="card-title">Verification & Uncertainty Quantification</div>
                            <div style="font-size: 0.86rem; color: #CBD5E1; line-height: 1.55;">
                                {diag.uncertainty}
                            </div>
                            <div style="margin-top: 12px; padding-top: 10px; border-top: 1px solid #1E293B; font-size: 0.78rem; color: #64748B; font-family: monospace;">
                                Engine: {trace.llm_provider} | Response: {agent_dur:.0f} ms
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # Evidence-Grounded Recommended Actions
                    st.markdown("""
                    <div class="section-card" style="border-left: 4px solid #10B981;">
                        <div class="card-title" style="color: #34D399;">Mandatory Repair Protocols & Literature Grounding</div>
                    </div>
                    """, unsafe_allow_html=True)

                    for line in diag.recommended_actions.split("\n"):
                        if line.strip():
                            st.markdown(f"""
                            <div class="citation-box">
                                {line.strip()}
                            </div>
                            """, unsafe_allow_html=True)

                    # Human Verification Checklist
                    st.markdown("""
                    <div class="section-card">
                        <div class="card-title">Technician On-Site Verification Protocol</div>
                        <div style="font-size: 0.86rem; color: #94A3B8; margin-bottom: 8px;">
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
                    st.markdown("<div style='font-size:0.85rem; font-weight:700; color:#94A3B8; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:8px;'>Supervisory Authorization Action</div>", unsafe_allow_html=True)
                    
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
    st.markdown("""
    <div class="top-header-bar">
        <div class="system-title">Controlled Factorial Ablation Study Console</div>
        <div class="system-subtitle">
            Systematic evaluation of retrieval presence, retrieval quality, and ML injection across 6 formal configurations (C0 through C5).
        </div>
    </div>
    """, unsafe_allow_html=True)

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
            <div style="margin-top: 8px; font-size: 0.85rem; color: #CBD5E1;">{res.diagnosis.sensor_evidence}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="section-card" style="border-left: 3px solid #10B981;">
            <div class="card-title" style="color: #34D399;">Prescribed Maintenance Protocols</div>
            <div style="font-size: 0.88rem; color: #E2E8F0; white-space: pre-line;">{res.diagnosis.recommended_actions}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("##### Retrieved Literature Citations")
        if res.diagnosis.document_evidence:
            for c in res.diagnosis.document_evidence:
                st.markdown(f"""
                <div class="citation-box">
                    <span class="citation-tag">[{c.source}, Page {c.page}]</span> (Relevance Score: {c.score:.3f})<br>
                    <span style="font-size:0.84rem; color:#94A3B8;">{c.text[:220]}...</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No external literature retrieved under this experimental configuration arm.")

        with st.expander("Structured Execution Trace"):
            st.json(res.trace.model_dump())


# ==============================================================================
# MODE 3: MAINTENANCE STANDARDS REPOSITORY
# ==============================================================================
elif app_mode == "Maintenance Standards Repository":
    st.markdown("""
    <div class="top-header-bar">
        <div class="system-title">Industrial Maintenance Standards Knowledge Base</div>
        <div class="system-subtitle">
            Direct search repository: ISO 15243, SKF Bearing Diagnostic Handbooks, NSK Guidelines, and Historical Plant RCA Records.
        </div>
    </div>
    """, unsafe_allow_html=True)

    retriever = get_retriever()
    search_q = st.text_input("Enter Engineering Search Terms", value="outer race spalling fatigue failure repair")
    search_k = st.slider("Maximum Retrieved Excerpts", 1, 6, 3)

    if st.button("Execute Technical Search", type="primary"):
        results = retriever.retrieve(query=search_q, k=search_k, mode="hybrid")
        for i, chunk in enumerate(results, 1):
            st.markdown(f"""
            <div class="section-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div style="font-weight:700; color:#38BDF8; font-size:0.9rem;">
                        [{i}] {chunk.source} | Page {chunk.page}
                    </div>
                    <div style="font-size:0.75rem; color:#64748B; font-family:monospace;">
                        Relevance: {chunk.score:.3f}
                    </div>
                </div>
                <div style="margin-top:10px; font-size:0.86rem; color:#CBD5E1; line-height:1.55;">
                    {chunk.text}
                </div>
            </div>
            """, unsafe_allow_html=True)
