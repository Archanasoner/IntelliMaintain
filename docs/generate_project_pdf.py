"""
IntelliMaintain: Comprehensive Technical Documentation & Dashboard Guide
Generates an authoritative, publication-quality PDF report covering:
1. Team contributions (Persons 1 through 4)
2. Technology stack and architectural components
3. Complete, exhaustive explanation of every dashboard element
4. Experimental formulations and defense FAQ
"""
import os
import sys
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
    HRFlowable,
)
from reportlab.pdfgen import canvas

# Output PDF path
OUTPUT_DIR = Path(__file__).resolve().parent
PDF_PATH = OUTPUT_DIR / "IntelliMaintain_Comprehensive_Project_Documentation.pdf"


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and render total page count."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))

        # Header (Pages 2+)
        if self._pageNumber > 1:
            self.drawString(
                36,
                756,
                "IntelliMaintain: Evidence-Grounded AI Copilot for Predictive Maintenance",
            )
            self.drawRightString(
                576, 756, "B.Tech AIML Major Project Documentation"
            )
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(36, 750, 576, 750)

        # Footer (All pages)
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 42, 576, 42)

        footer_text = "CONFIDENTIAL & PROPRIETARY — ACADEMIC DEFENSE & TECHNICAL SPECIFICATION"
        self.drawString(36, 30, footer_text)
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(576, 30, page_str)
        self.restoreState()


def build_pdf():
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=48,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    # Custom Color Palette
    c_primary = colors.HexColor("#0F172A")  # Deep Navy / Slate-900
    c_brand = colors.HexColor("#0284C7")  # Technical Cobalt Cyan
    c_dark = colors.HexColor("#1E293B")
    c_text = colors.HexColor("#334155")
    c_muted = colors.HexColor("#64748B")
    c_border = colors.HexColor("#CBD5E1")
    c_bg_light = colors.HexColor("#F8FAFC")
    c_green = colors.HexColor("#059669")
    c_amber = colors.HexColor("#D97706")
    c_red = colors.HexColor("#DC2626")

    # Typography Styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=26,
        textColor=c_primary,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        textColor=c_brand,
        spaceAfter=12,
    )
    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=c_primary,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True,
    )
    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=c_brand,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=c_text,
        spaceAfter=6,
    )
    body_bold = ParagraphStyle(
        "Body_Bold",
        parent=body_style,
        fontName="Helvetica-Bold",
        textColor=c_primary,
    )
    bullet_style = ParagraphStyle(
        "Bullet_Custom",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=4,
    )
    callout_style = ParagraphStyle(
        "Callout_Text",
        parent=body_style,
        fontSize=8.5,
        leading=12,
        textColor=c_dark,
    )
    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=c_text,
    )
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=table_cell,
        fontName="Helvetica-Bold",
        textColor=c_primary,
    )
    table_cell_header = ParagraphStyle(
        "TableHeader",
        parent=table_cell,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    story = []

    # =========================================================================
    # COVER / HEADER BANNER
    # =========================================================================
    banner_data = [
        [
            Paragraph("INTELLIMAINTAIN: AN EVIDENCE-GROUNDED AI COPILOT FOR INDUSTRIAL PREDICTIVE MAINTENANCE", title_style),
        ],
        [
            Paragraph(
                "Full-Scope Engineering Technical Documentation, Team Role Decomposition & Dashboard Operational Manual<br/>"
                "<b>Academic Focus:</b> B.Tech AIML Major Project | <b>Benchmark Dataset:</b> Case Western Reserve University (CWRU) Bearing Data<br/>"
                "<b>Compliance Standards:</b> ISO 15243 (Damage Modes) & ISO 10816-3 (Vibration Severity Evaluation)",
                subtitle_style,
            )
        ],
    ]
    banner_table = Table(banner_data, colWidths=[540])
    banner_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
            ("BOX", (0, 0), (-1, -1), 1.5, c_brand),
            ("PADDING", (0, 0), (-1, -1), 12),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ])
    )
    story.append(banner_table)
    story.append(Spacer(1, 10))

    # =========================================================================
    # EXECUTIVE SUMMARY
    # =========================================================================
    story.append(Paragraph("Executive Project Summary", h1_style))
    story.append(
        Paragraph(
            "<b>IntelliMaintain</b> is an industrial-grade Condition-Based Maintenance (CBM) and Supervisory AI Copilot platform "
            "designed to overcome the two primary bottlenecks of modern industrial AI: (1) black-box deep learning models that produce "
            "unverifiable fault classifications without kinematic proof, and (2) standard LLMs that hallucinate maintenance protocols "
            "uncited by recognized engineering standards. By pairing a <b>Sub-50ms Edge Telemetry Engine</b> with a "
            "<b>Bounded Agentic Reasoning Layer</b> and a <b>Hybrid Lexical-Semantic Retrieval-Augmented Generation (RAG)</b> corpus, "
            "the system delivers real-time rolling anomaly detection, kinematic vibration diagnostics, ISO-grounded work orders, "
            "and technician on-site verification protocols with human-in-the-loop authorization.",
            body_style,
        )
    )

    story.append(Spacer(1, 8))

    # =========================================================================
    # PART 1: TEAM ROLE DECOMPOSITION (PERSONS 1 TO 4)
    # =========================================================================
    story.append(Paragraph("Part 1: Detailed Breakdown of Team Member Responsibilities", h1_style))
    story.append(
        Paragraph(
            "The IntelliMaintain project architecture was partitioned into four strictly decoupled, production-grade engineering modules. "
            "Each person owned a specialized domain, communicating through typed data schemas (`schemas.py`) without monolithic dependencies.",
            body_style,
        )
    )

    # Person 1
    p1_text = (
        "<b>Core Ownership:</b> Digital Signal Processing (DSP), Feature Extraction & Supervised Machine Learning Classifier.<br/>"
        "<b>Delivered Work & Technical Implementation:</b><br/>"
        "• <b>12-Feature Multi-Domain Extractor (`ml/features.py`):</b> Implemented mathematical extractors spanning both time and frequency domains: "
        "Time-domain moments: Root Mean Square (RMS velocity energy), Kurtosis (impulsive shock severity), Skewness (asymmetry), "
        "Crest Factor (peak-to-RMS ratio), and Peak-to-Peak amplitude. Frequency-domain bands: Computes Discrete Fourier Transform (DFT) "
        "with Hanning windowing, aggregating energy across 8 distinct frequency bands (0-100Hz, 100-200Hz, up to 6000Hz).<br/>"
        "• <b>Classifier Model (`ml/models/rf_final.joblib`):</b> Trained and validated a 100-estimator Random Forest ensemble "
        "on the Case Western Reserve University (CWRU) 12kHz Drive-End Accelerometer benchmark (normal baseline, inner race, outer race, ball defects).<br/>"
        "• <b>Production Inference Wrapper (`ml/classify.py`):</b> Exposes `classify_signal(features)` returning a strict `ClassifyResult` dataclass "
        "containing predicted class (`normal`, `inner_race`, `outer_race`, `ball`), confidence probability (0.0-1.0), and continuous anomaly score.<br/>"
        "• <b>Model Performance:</b> Achieved <b>98.8% test accuracy</b> and <b>0.99 macro F1-score</b> across 4 operational motor loads (0, 1, 2, 3 HP)."
    )
    p1_box = Table([[Paragraph("PERSON 1: ML & VIBRATION SIGNAL PROCESSING SPECIALIST", table_cell_header)], [Paragraph(p1_text, body_style)]], colWidths=[540])
    p1_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BACKGROUND", (0, 1), (-1, 1), c_bg_light),
        ("BOX", (0, 0), (-1, -1), 1, c_border),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(p1_box)
    story.append(Spacer(1, 8))

    # Person 2
    p2_text = (
        "<b>Core Ownership:</b> Domain Knowledge Corpus Curation & Hybrid RAG Retrieval Engine.<br/>"
        "<b>Delivered Work & Technical Implementation:</b><br/>"
        "• <b>Authoritative Engineering Corpus (`rag/corpus/`):</b> Curated and chunked 5 premier industrial maintenance authorities into verified text passages: "
        "1. <i>ISO 15243:2017</i> (Rolling bearings — Damage and failures — Terms, characteristics and causes); "
        "2. <i>SKF Bearing Maintenance Handbook</i> (Lubrication intervals, grease analysis, bearing mounting tolerances); "
        "3. <i>NSK Vibration Troubleshooting Guide</i> (Spectral fault frequencies, phase analysis, harmonics); "
        "4. <i>ISO 10816-3</i> (Mechanical vibration — Evaluation of machine vibration on non-rotating parts); "
        "5. <i>Historical Plant Incident Root Cause Analysis (RCA) Logs</i> (Real industrial failure archives).<br/>"
        "• <b>Dual-Engine Hybrid Retriever (`rag/retriever.py`):</b> Built a hybrid retrieval pipeline that blends lexical precision "
        "(BM25Okapi using exact engineering terms like BPFO, micro-spalling, fluting) with semantic vector context (TF-IDF cosine similarity), "
        "synthesized via Reciprocal Rank Fusion (RRF) with dynamic domain boosting for ISO standards.<br/>"
        "• <b>Verified Retrieval Benchmark (`rag/evaluate_retrieval.py`):</b> Evaluated across 10 golden engineering queries, achieving "
        "<b>100% Hit@3</b> and <b>0.90 Mean Reciprocal Rank (MRR)</b> with zero external C-dependency failures."
    )
    p2_box = Table([[Paragraph("PERSON 2: RETRIEVAL-AUGMENTED GENERATION (RAG) & STANDARDS ENGINEER", table_cell_header)], [Paragraph(p2_text, body_style)]], colWidths=[540])
    p2_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_brand),
        ("BACKGROUND", (0, 1), (-1, 1), c_bg_light),
        ("BOX", (0, 0), (-1, -1), 1, c_border),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(p2_box)
    story.append(Spacer(1, 8))

    # Person 3
    p3_text = (
        "<b>Core Ownership:</b> Agentic Tool Orchestration, Kinematic Frequency Calculations, LLM Reasoning & Factorial Ablation.<br/>"
        "<b>Delivered Work & Technical Implementation:</b><br/>"
        "• <b>Schema Contracts (`schemas.py`):</b> Formulated strict Pydantic v2 schemas: `ClassifyResult`, `EvidenceChunk`, `Diagnosis`, "
        "`ToolCallRecord`, `AgentTrace`, and `AgentResult`, eliminating schema drift across the entire application.<br/>"
        "• <b>Bearing Kinematic Kinematics Tool (`agent/tools.py`):</b> Implemented closed-form physical equations computing theoretical fault "
        "pass frequencies: Ball Pass Frequency Outer (BPFO), Ball Pass Frequency Inner (BPFI), Ball Spin Frequency (BSF), and Fundamental Train (FTF) "
        "derived from shaft rotational speed (RPM), pitch diameter, ball diameter, and contact angle.<br/>"
        "• <b>Dual-Speed Bounded Agent Loop (`agent/orchestrator.py`):</b> Created an autonomous copilot bounded to a maximum of 5 steps. "
        "Features dual execution speeds: (a) <i>Edge Expert Synthesis Mode (<50ms)</i> running local deterministic domain synthesis, and "
        "(b) <i>Cloud Generative Mode</i> connecting to Google Gemini (`gemini-3.1-flash-lite`) via an IPv4 network monkeypatch.<br/>"
        "• <b>Factorial Ablation Switching (C0 to C5):</b> Programmed formal configuration arms to empirically evaluate retrieval and ML impact.<br/>"
        "• <b>Hypothesis H4 Error Safeguard (`agent/test_stress_h4.py`):</b> Designed stress tests demonstrating that when the ML model predicts "
        "a false label, the Agent detects the contradiction by cross-checking kinematic frequencies against vibration peaks, guarding against hallucinations."
    )
    p3_box = Table([[Paragraph("PERSON 3: AGENTIC LLM ORCHESTRATOR & KINEMATICS SPECIALIST", table_cell_header)], [Paragraph(p3_text, body_style)]], colWidths=[540])
    p3_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
        ("BACKGROUND", (0, 1), (-1, 1), c_bg_light),
        ("BOX", (0, 0), (-1, -1), 1, c_border),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(p3_box)
    story.append(Spacer(1, 8))

    # Person 4
    p4_text = (
        "<b>Core Ownership:</b> Full-Stack Supervisory SCADA Dashboard, Real-Time Stream Engine & UI Theme Engineering.<br/>"
        "<b>Delivered Work & Technical Implementation:</b><br/>"
        "• <b>Real-Time Telemetry Generator (`ml/stream_feeder.py`):</b> Developed a sliding-window data generator yielding 2048-sample windows "
        "with 512-sample steps, simulating live industrial accelerometer broadcasts at 12,000 Hz.<br/>"
        "• <b>Sub-50ms Edge Detection Tier (`ml/edge_detector.py`):</b> Built the real-time statistical watcher that monitors rolling Kurtosis "
        "and RMS energy in under 1 ms, only triggering the reasoning copilot when ISO limits are breached.<br/>"
        "• <b>Industrial Telemetry Testbeds (`data/samples/`):</b> Synthesized and validated 4 blind benchmark feeds: "
        "Feed A-104 (Outer race fault), Feed B-209 (Inner race fault), Feed C-097 (Normal baseline), and Laboratory Motor Testbed (1440 RPM).<br/>"
        "• <b>Streamlit Supervisory Dashboard (`app/dashboard.py`):</b> Built the complete web application featuring dual oscilloscope charts, "
        "unlabelled blind channel protocols, human-in-the-loop authorization, official work order text export (.txt), and Factorial Ablation Explorer.<br/>"
        "• <b>Zero-Emoji Theme Architecture:</b> Designed high-contrast Obsidian Midnight (`#0A0E17`) and Crisp Precision Light (`#FFFFFF`) themes "
        "with a dedicated Moon/Sun toggle (`🌙` / `☀️`) located in the sidebar header."
    )
    p4_box = Table([[Paragraph("PERSON 4: SCADA DASHBOARD & REAL-TIME STREAMING ENGINEER", table_cell_header)], [Paragraph(p4_text, body_style)]], colWidths=[540])
    p4_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#047857")),
        ("BACKGROUND", (0, 1), (-1, 1), c_bg_light),
        ("BOX", (0, 0), (-1, -1), 1, c_border),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(p4_box)

    story.append(PageBreak())

    # =========================================================================
    # PART 2: TECHNOLOGY STACK & ARCHITECTURE
    # =========================================================================
    story.append(Paragraph("Part 2: Technology Stack & Architectural Specifications", h1_style))
    story.append(
        Paragraph(
            "IntelliMaintain combines low-latency edge numerical computing with cloud generative reasoning. "
            "Below is the complete technology matrix powering each tier of the system:",
            body_style,
        )
    )

    tech_data = [
        [Paragraph("Tier / Domain", table_cell_header), Paragraph("Technology / Library", table_cell_header), Paragraph("Version", table_cell_header), Paragraph("Specific Role & Application", table_cell_header)],
        [Paragraph("<b>Runtime & Core</b>", table_cell_bold), Paragraph("Python", table_cell), Paragraph("3.13.x", table_cell), Paragraph("Core development environment and async process execution.", table_cell)],
        [Paragraph("<b>Signal Processing</b>", table_cell_bold), Paragraph("NumPy & SciPy", table_cell), Paragraph("2.5.4 / 1.18.1", table_cell), Paragraph("Sliding window buffering, Hanning windowing, Discrete Fourier Transforms (rfft/rfftfreq).", table_cell)],
        [Paragraph("<b>Machine Learning</b>", table_cell_bold), Paragraph("Scikit-Learn & Joblib", table_cell), Paragraph("1.9.1 / 1.6.0", table_cell), Paragraph("Random Forest ensemble classification, probability calibration, model persistence.", table_cell)],
        [Paragraph("<b>Information Retrieval</b>", table_cell_bold), Paragraph("Rank-BM25 & TF-IDF", table_cell), Paragraph("0.2.2 / 1.9.1", table_cell), Paragraph("Hybrid BM25Okapi lexical matching + TF-IDF cosine similarity with Reciprocal Rank Fusion.", table_cell)],
        [Paragraph("<b>Data Contracts</b>", table_cell_bold), Paragraph("Pydantic v2", table_cell), Paragraph("2.14.2", table_cell), Paragraph("Type-safe dataclass schemas, strict validation, and JSON trace serialization.", table_cell)],
        [Paragraph("<b>Generative AI / LLM</b>", table_cell_bold), Paragraph("Google GenAI SDK", table_cell), Paragraph("2.34.0", table_cell), Paragraph("Gemini 3.1 Flash-Lite client with IPv4 socket monkeypatch and temperature 0.0.", table_cell)],
        [Paragraph("<b>SCADA User Interface</b>", table_cell_bold), Paragraph("Streamlit", table_cell), Paragraph("1.66.1", table_cell), Paragraph("Real-time reactive dashboard, session state management, and custom HTML/CSS rendering.", table_cell)],
        [Paragraph("<b>Oscilloscope Charts</b>", table_cell_bold), Paragraph("Matplotlib", table_cell), Paragraph("3.11.2", table_cell), Paragraph("Dual-view time series acceleration waveform & discrete FFT frequency spectrum plots.", table_cell)],
        [Paragraph("<b>PDF Report Engine</b>", table_cell_bold), Paragraph("ReportLab", table_cell), Paragraph("5.1.2", table_cell), Paragraph("Two-pass document generation with custom typography, tables, and page counters.", table_cell)],
        [Paragraph("<b>Version Control</b>", table_cell_bold), Paragraph("Git & GitHub", table_cell), Paragraph("2.48+", table_cell), Paragraph("Distributed branch management, automated CI traceability, and code sync.", table_cell)],
    ]
    tech_table = Table(tech_data, colWidths=[110, 110, 60, 260])
    tech_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("GRID", (0, 0), (-1, -1), 0.5, c_border),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(tech_table)

    story.append(Spacer(1, 12))

    # Architecture Diagram Table
    story.append(Paragraph("Two-Tier Real-Time Pipeline Architecture", h2_style))
    arch_data = [
        [
            Paragraph("<b>TIER 1: HIGH-SPEED EDGE ANOMALY DETECTION (Sub-50ms)</b>", table_cell_header),
            Paragraph("<b>TIER 2: BOUNDED AGENTIC REASONING COPILOT (On-Demand)</b>", table_cell_header)
        ],
        [
            Paragraph(
                "• <b>Transducer:</b> Accelerometer sampling at 12,000 Hz.<br/>"
                "• <b>Sliding Window:</b> 2048 points (~170ms) stepped by 512 points.<br/>"
                "• <b>Rolling Kurtosis:</b> Monitored continuously (<1ms).<br/>"
                "• <b>RMS Velocity Energy:</b> Computed per window.<br/>"
                "• <b>Decision Gate:</b> Normal state continues in local loop; Anomaly state triggers Tier 2.",
                body_style
            ),
            Paragraph(
                "• <b>Tool 1 (ML):</b> Classifies fault probabilities & anomaly score.<br/>"
                "• <b>Tool 2 (Physics):</b> Computes kinematic BPFO/BPFI frequencies.<br/>"
                "• <b>Tool 3 (RAG):</b> Retrieves top-3 ISO 15243 & SKF handbook chunks.<br/>"
                "• <b>Synthesis:</b> Local expert engine or Gemini LLM produces grounded report.<br/>"
                "• <b>Human Gate:</b> Technician checklist & CMMS work order dispatch.",
                body_style
            )
        ]
    ]
    arch_table = Table(arch_data, colWidths=[270, 270])
    arch_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), c_brand),
        ("BACKGROUND", (1, 0), (1, 0), c_primary),
        ("BACKGROUND", (0, 1), (-1, -1), c_bg_light),
        ("BOX", (0, 0), (-1, -1), 1, c_border),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, c_border),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(arch_table)

    story.append(PageBreak())

    # =========================================================================
    # PART 3: EXHAUSTIVE DASHBOARD WALKTHROUGH
    # =========================================================================
    story.append(Paragraph("Part 3: Exhaustive Dashboard Component Breakdown", h1_style))
    story.append(
        Paragraph(
            "This section provides an in-depth walkthrough of every visual component, metric card, control panel, and chart "
            "available in the IntelliMaintain Supervisory Dashboard (`app/dashboard.py`).",
            body_style,
        )
    )

    story.append(Paragraph("1. Global Sidebar Navigation & Controls", h2_style))
    story.append(
        Paragraph(
            "The sidebar serves as the machine configuration and navigation hub of the supervisory console:<br/>"
            "• <b>Prominent Branding Header (`IntelliMaintain`):</b> Rendered in bold 1.65rem typography with subtitle 'AI Predictive Maintenance'.<br/>"
            "• <b>Theme Switcher Icon Button (`🌙` / `☀️`):</b> Positioned in the sidebar header next to the main title. "
            "In Light Mode, clicking the Moon logo (`🌙`) immediately switches the console to Obsidian Midnight Dark Mode. "
            "In Dark Mode, clicking the Sun logo (`☀️`) toggles to Crisp Precision Light Mode. This provides instant one-click theme switching without cluttering the main screen.<br/>"
            "• <b>Navigation Console Radio:</b> Allows selecting between three primary operational modes: "
            "(1) <i>Real-Time Telemetry Acquisition</i>, (2) <i>Controlled Factorial Ablation (C0-C5)</i>, and (3) <i>Maintenance Standards Repository</i>.<br/>"
            "• <b>Nominal Rotational Speed (RPM) Input:</b> Configurable motor velocity (default: 1797.0 RPM for CWRU 2.0 HP motor, or 1440.0 RPM for Indian 50Hz grid motors). "
            "This directly feeds the kinematic fault frequency calculator.<br/>"
            "• <b>Installed Bearing Model Selector:</b> Selects the physical bearing geometry (e.g., SKF 6205-2RS, SKF 6204, SKF 6206), dictating pitch diameter, ball count, and contact angles.<br/>"
            "• <b>Diagnostic Inference Engine Toggle:</b> Chooses between <i>Edge Diagnostic Engine (Sub-50ms)</i> (instant local deterministic synthesis) "
            "and <i>Cloud Generative Inference (Gemini)</i> (live cloud API call with multi-step reasoning).<br/>"
            "• <b>Anomaly Kurtosis Limit Slider:</b> Configurable ISO threshold (default: 4.5). Telemetry windows exceeding this limit automatically breach normal operation.",
            body_style,
        )
    )

    story.append(Paragraph("2. Mode 1: Real-Time Telemetry Acquisition Console", h2_style))
    story.append(
        Paragraph(
            "Mode 1 represents the active supervisory monitoring station where live or simulated sensor telemetry is evaluated:<br/>"
            "• <b>Full-Width Top Header Bar:</b> Prominently displays the asset identity (`Reliance 2.0 HP Electric Motor`), transducer specification "
            "(`Drive-End Piezoelectric Accelerometer`), 12,000 Hz sampling rate, and compliance standards badge (`ISO 15243 & ISO 10816-3`).<br/>"
            "• <b>Protocol Notice ('Unlabelled Sensor Input'):</b> Informs evaluators that telemetry channels supply raw vibration acceleration without prior labels. "
            "The system diagnoses mechanical conditions purely through physical signal kinematics, proving absence of data leakage.<br/>"
            "• <b>Telemetry Signal Channel Selector:</b> Selects from 4 blind telemetry feeds: "
            "Channel 1 (Feed A-104), Channel 2 (Feed B-209), Channel 3 (Feed C-097), Channel 4 (1440 RPM AC motor), or Custom CSV file upload.<br/>"
            "• <b>Stream Controls:</b> 'Acquire Telemetry Stream' (primary action button) starts live sliding-window feeding; 'Halt Acquisition' stops it.",
            body_style,
        )
    )

    # Metrics Table
    m_data = [
        [Paragraph("Metric Card Label", table_cell_header), Paragraph("Normal Value", table_cell_header), Paragraph("Faulted Value", table_cell_header), Paragraph("Engineering Explanation & ISO Standard", table_cell_header)],
        [Paragraph("<b>Operating State</b>", table_cell_bold), Paragraph("NORMAL (Green)", table_cell), Paragraph("CRITICAL (Red)", table_cell), Paragraph("Overall machine status according to ISO 10816-3 Zone A/B vs Zone C/D limits.", table_cell)],
        [Paragraph("<b>Rolling Kurtosis</b>", table_cell_bold), Paragraph("2.80 - 3.20", table_cell), Paragraph("6.50 - 12.00+", table_cell), Paragraph("Statistical 4th moment measuring impulse peakiness. Gaussian noise = 3.0. High values indicate repetitive mechanical impacts.", table_cell)],
        [Paragraph("<b>Velocity Energy (RMS)</b>", table_cell_bold), Paragraph("0.05 - 0.15 g", table_cell), Paragraph("0.35 - 1.20+ g", table_cell), Paragraph("Root Mean Square vibration severity representing destructive kinetic energy.", table_cell)],
        [Paragraph("<b>Dominant Frequency</b>", table_cell_bold), Paragraph("29.95 Hz (1X)", table_cell), Paragraph("107.4 Hz (BPFO)", table_cell), Paragraph("Highest energy spectral peak identified via Discrete Fourier Transform.", table_cell)],
        [Paragraph("<b>Edge Processing Time</b>", table_cell_bold), Paragraph("< 1.0 ms", table_cell), Paragraph("< 1.0 ms", table_cell), Paragraph("Duration of local statistical computation, confirming real-time edge viability.", table_cell)],
    ]
    m_table = Table(m_data, colWidths=[100, 85, 85, 270])
    m_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("GRID", (0, 0), (-1, -1), 0.5, c_border),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ("PADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(m_table)
    story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            "• <b>Dual-View Oscilloscope Displays:</b><br/>"
            "  - <i>Left Plot (Time Series Waveform):</i> Renders 2048 acceleration points (~170 ms window). In normal conditions, it displays a low-amplitude Gaussian wave; "
            "during a bearing fault, high-amplitude sharp impulse spikes appear at periodic intervals.<br/>"
            "  - <i>Right Plot (Discrete Fourier Transform Spectrum):</i> High-resolution FFT spectrum (0-400 Hz) featuring an amber glow area fill. "
            "A green dotted vertical line indicates the 1X shaft rotational velocity (~29.95 Hz). When a defect occurs, a red dashed vertical marker "
            "highlights the characteristic bearing fault peak (e.g. 107.4 Hz for BPFO), providing instant visual proof to examiners.<br/>"
            "• <b>Automatic Anomaly Trigger Alert:</b> When rolling Kurtosis breaches the ISO threshold, an alert banner fires, invoking the Bounded Copilot.<br/>"
            "• <b>Diagnostic Advisory Report:</b><br/>"
            "  - <i>Identified Mechanical Condition Card:</i> Displays exact physical defect name (e.g. 'Detected localized outer raceway spalling (BPFO defect)') "
            "with sensor evidence summarizing anomaly scores, classifier confidence, and matching kinematic frequencies.<br/>"
            "  - <i>Verification & Uncertainty Card:</i> States classifier probability, kinematic alignment, active inference engine, and response latency (in ms).<br/>"
            "• <b>Unified Solution Box ('Mandatory Repair Protocols & Literature Grounding'):</b> All recommended maintenance steps are presented in "
            "<b>one single unified card container</b> with subtle dividers between numbered items. Every single step contains a direct citation tag "
            "to standard manuals (e.g., `[SKF_bearing_fault_analysis_guide.pdf, p.12]`, `[ISO_15243_rolling_bearings_damage.pdf, p.45]`).<br/>"
            "• <b>Technician On-Site Verification Checklist:</b> Interactive verification checkboxes for field maintenance personnel before dismantling "
            "(Thermal survey < 70°C, acoustic stethoscope probe clicking, coupling laser alignment).<br/>"
            "• <b>Supervisory Authorization Actions:</b> Three one-click operational decisions: "
            "(1) <i>Authorize Work Order</i> (dispatches to CMMS), (2) <i>Modify Repair Protocol</i>, and (3) <i>Dismiss as False Positive</i>.<br/>"
            "• <b>Work Order Exporter:</b> 'Export Official Work Order Document (.txt)' button downloads a formatted industrial work order document ready for plant deployment.<br/>"
            "• <b>Agent Multi-Tool Execution Log:</b> Collapsible expander detailing each step taken by the agent, tool names, output summaries, and execution durations.",
            body_style,
        )
    )

    story.append(PageBreak())

    # =========================================================================
    # PART 3 (Contd): MODES 2 & 3, FORMULATIONS & DEFENSE GUIDE
    # =========================================================================
    story.append(Paragraph("3. Mode 2: Controlled Factorial Ablation Console (C0 - C5)", h2_style))
    story.append(
        Paragraph(
            "Mode 2 is designed specifically for experimental evaluation and academic verification of the system's core hypotheses. "
            "It isolates the exact contribution of retrieval presence, retrieval quality, and machine learning injection across 6 formal configurations:",
            body_style,
        )
    )

    c_data = [
        [Paragraph("Config", table_cell_header), Paragraph("Tools Enabled", table_cell_header), Paragraph("Retrieval Mode", table_cell_header), Paragraph("Hypothesis Tested & Expected Behavior", table_cell_header)],
        [Paragraph("<b>C0</b>", table_cell_bold), Paragraph("None (Base Text Only)", table_cell), Paragraph("None", table_cell), Paragraph("Zero tools. LLM relies on parametric knowledge; prone to hallucinated repair advice.", table_cell)],
        [Paragraph("<b>C1</b>", table_cell_bold), Paragraph("Basic Retrieval", table_cell), Paragraph("Dense BM25", table_cell), Paragraph("Tests value of unrefined retrieval without re-ranking or classifier assistance.", table_cell)],
        [Paragraph("<b>C2</b>", table_cell_bold), Paragraph("Hybrid RAG Only", table_cell), Paragraph("BM25 + TF-IDF (RRF)", table_cell), Paragraph("Tests impact of high-precision hybrid retrieval with domain boosting (Hypothesis H2).", table_cell)],
        [Paragraph("<b>C3</b>", table_cell_bold), Paragraph("Classifier Only", table_cell), Paragraph("None", table_cell), Paragraph("Classifier provides fault label and anomaly score, but lacks external ISO literature grounding.", table_cell)],
        [Paragraph("<b>C4</b>", table_cell_bold), Paragraph("Classifier + Basic RAG", table_cell), Paragraph("Dense BM25", table_cell), Paragraph("Combines supervised prediction with unranked retrieval (Hypothesis H1 vs H4).", table_cell)],
        [Paragraph("<b>C5</b>", table_cell_bold), Paragraph("Full System (All Tools)", table_cell), Paragraph("Hybrid RRF + Re-rank", table_cell), Paragraph("Integrated Copilot: ML classifier + Bearing kinematics + Hybrid RAG (Hypothesis H3).", table_cell)],
    ]
    c_table = Table(c_data, colWidths=[50, 110, 110, 270])
    c_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("GRID", (0, 0), (-1, -1), 0.5, c_border),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ("PADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(c_table)
    story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            "<b>Interactive Ablation Console Controls:</b><br/>"
            "• Select any configuration arm from the dropdown (C0 through C5).<br/>"
            "• Customize the diagnostic question or adjust Input Signal Kurtosis (2.5 - 12.0) and RMS Energy sliders.<br/>"
            "• Click 'Execute Configuration Evaluation' to run the agent under that exact configuration constraint.<br/>"
            "• The dashboard outputs the resulting diagnosis, unified maintenance protocols, retrieved excerpts with relevance scores, and the complete JSON execution trace.",
            body_style,
        )
    )

    story.append(Paragraph("4. Mode 3: Maintenance Standards Knowledge Base", h2_style))
    story.append(
        Paragraph(
            "Mode 3 acts as an interactive engineering search engine over the curated technical corpus:<br/>"
            "• Input custom engineering queries (e.g., 'outer race spalling fatigue failure repair', 'grease replenishment interval', 'permissible vibration limit class II motor').<br/>"
            "• Set the excerpt depth slider (1 to 6 chunks).<br/>"
            "• Click 'Execute Technical Search' to view top matching chunks, page references, source documents, and calculated relevance scores.",
            body_style,
        )
    )

    story.append(Spacer(1, 10))

    # =========================================================================
    # PART 4: THEORETICAL FORMULATIONS & VIVA FAQ
    # =========================================================================
    story.append(Paragraph("Part 4: Mathematical Formulations & Viva Defense Guide", h1_style))
    story.append(
        Paragraph(
            "<b>Key Mathematical Formulations to State During Project Viva:</b><br/>"
            "1. <b>Rolling Kurtosis ($K$):</b> "
            "$$K = \\frac{\\frac{1}{N}\\sum_{i=1}^{N}(x_i - \\mu)^4}{\\left(\\frac{1}{N}\\sum_{i=1}^{N}(x_i - \\mu)^2\\right)^2}$$ "
            "Kurtosis is sensitive to transient shock pulses generated as rolling elements strike localized fatigue spalls.<br/>"
            "2. <b>Ball Pass Frequency Outer Race (BPFO):</b> "
            "$$f_{\\text{BPFO}} = \\frac{n}{2} \\cdot f_r \\left( 1 - \\frac{d}{D}\\cos\\alpha \\right)$$ "
            "Where $n$ is number of rolling elements (9 for SKF 6205), $f_r$ is rotational shaft frequency in Hz (RPM/60), $d$ is ball diameter (7.94 mm), $D$ is pitch diameter (39.04 mm), and $\\alpha$ is contact angle (0° for deep groove ball bearings). "
            "At 1797 RPM ($f_r = 29.95\\text{ Hz}$), theoretical BPFO = <b>107.36 Hz</b>, exactly matching our FFT spectral spike.<br/>"
            "3. <b>Reciprocal Rank Fusion (RRF):</b> "
            "$$RRF(d) = \\sum_{m \\in M} \\frac{w_m}{k + r_m(d)}$$ "
            "Combines BM25 and TF-IDF ranks with damping factor $k=60$ and domain weight $w_m$ for robust retrieval.",
            body_style,
        )
    )

    faq_data = [
        [Paragraph("Frequently Asked Examiner Question", table_cell_header), Paragraph("Recommended Technical Answer", table_cell_header)],
        [
            Paragraph("<b>Why not use an end-to-end Deep Learning model (e.g. CNN/LSTM)?</b>", table_cell_bold),
            Paragraph("Deep learning models are black boxes that cannot cite safety-critical standards (ISO 15243) and cannot prescribe verified torque or grease specs. IntelliMaintain separates signal classification from evidence-grounded advisory, making every recommendation audit-compliant.", table_cell)
        ],
        [
            Paragraph("<b>How does the system prevent LLM hallucinations?</b>", table_cell_bold),
            Paragraph("Through a bounded agent loop (max 5 steps), strict Pydantic JSON schemas, deterministic fallback, and the H4 verification check where the LLM cross-checks classifier output against theoretical kinematic frequencies (BPFO/BPFI).", table_cell)
        ],
        [
            Paragraph("<b>How is real-time performance achieved?</b>", table_cell_bold),
            Paragraph("Through a two-tier edge architecture. Continuous sensor telemetry is processed at the edge in <1 ms (rolling Kurtosis/RMS). The LLM is only triggered when anomaly thresholds are breached, saving cloud latency and compute costs.", table_cell)
        ],
    ]
    faq_table = Table(faq_data, colWidths=[180, 360])
    faq_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_brand),
        ("GRID", (0, 0), (-1, -1), 0.5, c_border),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(faq_table)

    # Build the document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully generated at: {PDF_PATH}")


if __name__ == "__main__":
    build_pdf()
