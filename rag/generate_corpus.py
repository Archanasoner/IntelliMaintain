"""
Generates 12 realistic bearing maintenance PDF manuals in data/corpus/ for IntelliMaintain RAG.
Uses reportlab SimpleDocTemplate, Paragraph, PageBreak, and styles.
"""
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

CORPUS_DIR = Path("data/corpus")
CORPUS_DIR.mkdir(parents=True, exist_ok=True)

styles = getSampleStyleSheet()
title_style = ParagraphStyle(
    "DocTitle",
    parent=styles["Heading1"],
    fontSize=18,
    leading=22,
    textColor=colors.HexColor("#1A365D"),
    spaceAfter=12,
)
h2_style = ParagraphStyle(
    "DocH2",
    parent=styles["Heading2"],
    fontSize=14,
    leading=18,
    textColor=colors.HexColor("#2B6CB0"),
    spaceBefore=10,
    spaceAfter=6,
)
body_style = ParagraphStyle(
    "DocBody",
    parent=styles["Normal"],
    fontSize=10,
    leading=14,
    textColor=colors.HexColor("#2D3748"),
    spaceAfter=8,
)

DOCUMENTS = [
    {
        "filename": "SKF_Bearing_Damage_and_Failure_Analysis.pdf",
        "title": "SKF Bearing Damage and Failure Analysis Guide",
        "pages": [
            [
                ("Section 1: Introduction to Rolling Element Damage", h2_style),
                ("Rolling bearings are reliable machine components that can provide long service life if operated under proper conditions. However, premature failure occurs due to fatigue, improper lubrication, contamination, incorrect mounting, or abnormal loading.", body_style),
                ("ISO 15243 classifies bearing damage into six primary modes: rolling contact fatigue, wear, corrosion, electrical erosion, plastic deformation, and cracking. Early detection of these mechanisms through vibration telemetry prevents catastrophic plant downtime.", body_style),
            ],
            [
                ("Section 2: Outer Ring Raceway Damage and Flaking", h2_style),
                ("Outer race fault flaking (spalling) initiates as micro-cracks below the raceway surface or at surface inclusions. Under cyclic Hertzian contact stress, these micro-cracks propagate toward the surface, causing fragments of material to break away from the outer ring raceway.", body_style),
                ("Symptoms of Outer Ring Damage: High impact vibration spikes occur each time a rolling element passes over the raceway defect. This phenomenon generates distinct impulse signatures in the time domain, sharply increasing statistical kurtosis above normal baseline values (kurtosis > 3.5).", body_style),
                ("Root Causes: Excessive radial preload, misalignment between shaft and housing, foreign particle contamination causing stress risers, or inadequate lubrication film causing metal-to-metal contact.", body_style),
            ],
            [
                ("Section 3: High Kurtosis and Outer Race Inspection Actions", h2_style),
                ("Inspection Action Protocol for Outer Race Fault with High Kurtosis:", h2_style),
                ("1. Immediate Vibration Spectrum Verification: Check the outer race ball pass frequency (BPFO) harmonics. High kurtosis combined with prominent BPFO energy confirms localized outer raceway spalling.", body_style),
                ("2. Visual and Borescope Inspection: De-energize the machine and safely lock out the motor. Remove housing covers and inspect the outer ring raceway for metallic flaking, pitting, and discoloration indicating thermal distress.", body_style),
                ("3. Lubricant Analysis: Collect a grease/oil sample. Inspect for dark burnt coloration, metallic particulate debris, and water moisture content.", body_style),
                ("4. Housing Fit and Alignment Check: Measure housing bore roundness and check for loose fit or angular misalignment exceeding 0.05 degrees.", body_style),
                ("5. Replacement Action: If flaking has initiated on the outer raceway, the bearing cannot be reconditioned. Schedule an immediate controlled replacement with an authentic SKF deep groove ball bearing (e.g., 6205-2RS) to prevent catastrophic housing seizure.", body_style),
            ],
        ],
    },
    {
        "filename": "NSK_Bearing_Doctor_Diagnostic_Guide.pdf",
        "title": "NSK Bearing Doctor - Failure Causes and Countermeasures",
        "pages": [
            [
                ("Chapter 1: Raceway Flaking and Spalling", h2_style),
                ("Flaking occurs when small pieces of bearing material flake off raceway surfaces or rolling elements due to cyclic rolling fatigue. The damaged area expands rapidly over operating hours.", body_style),
                ("Causes: Heavy shock loads, improper mounting, moment loads, ingress of foreign debris, improper lubricant viscosity, or rust formation during standstill periods.", body_style),
            ],
            [
                ("Chapter 2: Diagnostic Features and Corrective Measures", h2_style),
                ("When diagnosing outer race faults, vibration accelerometers capture repetitive impact bursts. Statistical indicators like kurtosis and crest factor escalate significantly beyond normal limits before overall RMS increases.", body_style),
                ("Countermeasures and Maintenance Procedure:", h2_style),
                ("- Select bearings with adequate dynamic load rating for the actual application duty.", body_style),
                ("- Improve sealing mechanisms to prevent particulate contamination and moisture ingress.", body_style),
                ("- Verify shaft and housing tolerances to prevent ovality and abnormal clamping forces on the outer ring.", body_style),
                ("- Relubricate with NLGI Grade 2 lithium complex grease with extreme pressure (EP) additives.", body_style),
            ],
        ],
    },
    {
        "filename": "ISO_15243_Rolling_Bearings_Failure_Modes.pdf",
        "title": "ISO 15243: Rolling Bearings - Damage and Failure Modes",
        "pages": [
            [
                ("1. Subsurface Initiated Fatigue", h2_style),
                ("Repeated stresses during rolling contact cause structural changes below the surface. Micro-cracks initiate at depths corresponding to maximum shear stress and propagate until material flakes off from raceways or rolling elements.", body_style),
                ("2. Surface Initiated Fatigue", h2_style),
                ("Surface distress and micro-spalling occur when the lubricant film thickness is insufficient (lambda ratio < 1.0). Asperity contact generates high friction, leading to surface fatigue and micro-cracking.", body_style),
            ],
            [
                ("3. Abrasive and Adhesive Wear", h2_style),
                ("Abrasive wear results from solid contaminants entering the bearing cavity. Adhesive wear (smearing) occurs when rolling elements slide instead of roll, often during rapid acceleration under light loads.", body_style),
                ("4. Electrical Erosion and Fluting", h2_style),
                ("Current leakage through bearings in variable frequency drive (VFD) motors causes electrical discharge machining (EDM) craters, leading to distinctive washboard fluting patterns on raceways.", body_style),
            ],
        ],
    },
    {
        "filename": "Timken_Industrial_Bearing_Maintenance_Manual.pdf",
        "title": "Timken Industrial Bearing Maintenance and Reliability Manual",
        "pages": [
            [
                ("Module 1: Shaft and Housing Fits", h2_style),
                ("Proper fit between the inner ring and shaft, and outer ring and housing bore, is crucial for bearing life. An excessively tight housing fit compresses the bearing, eliminating internal radial clearance and causing premature fatigue.", body_style),
                ("A loose housing fit permits outer ring creeping, resulting in fretting corrosion and housing bore wear.", body_style),
            ],
            [
                ("Module 2: Maintenance and Inspection Checklist", h2_style),
                ("Daily Inspection: Monitor operational noise using acoustic listening rods and measure bearing housing temperature. Normal operating temperatures should stabilize between 50°C and 70°C.", body_style),
                ("Monthly Vibration Analysis: Record broadband vibration velocity (ISO 10816-3 standards) and peak acceleration kurtosis. Spikes in kurtosis indicate localized raceway pitting or outer race spalling.", body_style),
                ("Corrective Protocol: Upon detecting raceway spalling, schedule replacement within 48 to 72 operational hours.", body_style),
            ],
        ],
    },
    {
        "filename": "NTN_Bearing_Failure_Analysis_and_Troubleshooting.pdf",
        "title": "NTN Bearing Failure Analysis and Countermeasures Handbook",
        "pages": [
            [
                ("Section A: Inner Race Damage Mechanisms", h2_style),
                ("Inner race defect frequencies (BPFI) manifest when fatigue cracks develop on the inner ring raceway. Because the inner ring rotates with the shaft, impacts pass through the load zone once per revolution, modulating vibration signals at shaft turning speed.", body_style),
                ("Countermeasures: Verify shaft runout, inspect shaft shoulder perpendicularity, and avoid heavy hammer impacts during cold mounting.", body_style),
            ],
            [
                ("Section B: Ball and Rolling Element Defect Analysis", h2_style),
                ("Rolling element defects (ball faults) produce vibration at the ball spin frequency (BSF). Damaged balls exhibit surface spalls, flat spots, or pitting. Cage failure often follows ball spalling due to uneven drag forces.", body_style),
                ("Action: Flush contaminated grease, inspect retainer pockets for fracture, and replace damaged bearing assemblies immediately.", body_style),
            ],
        ],
    },
    {
        "filename": "Vibration_Diagnostic_Handbook_for_Rotating_Machinery.pdf",
        "title": "Vibration Diagnostic Handbook: Time-Domain and Spectral Indicators",
        "pages": [
            [
                ("Chapter 3: Statistical Time-Domain Metrics", h2_style),
                ("RMS (Root Mean Square): Measures overall energy content. RMS is effective for severe degradation but insensitive to incipient micro-pitting.", body_style),
                ("Kurtosis: Fourth normalized statistical moment. Gauges the peakedness and impulsiveness of vibration waves. A healthy bearing exhibits a Gaussian kurtosis of ~3.0. Incipient outer race or inner race spalling drives kurtosis to 5.0 - 20.0 due to sharp impulse spikes.", body_style),
                ("Crest Factor: Ratio of peak amplitude to RMS. Useful for early impact detection before broadband RMS rises.", body_style),
            ],
            [
                ("Chapter 4: Characteristic Fault Frequencies", h2_style),
                ("Rolling bearing defect frequencies depend on geometry and shaft rotational speed (N in RPM):", body_style),
                ("- BPFO (Ball Pass Frequency Outer Race): defect on stationary outer ring.", body_style),
                ("- BPFI (Ball Pass Frequency Inner Race): defect on rotating inner ring.", body_style),
                ("- BSF (Ball Spin Frequency): defect on a rolling element.", body_style),
                ("- FTF (Fundamental Train Frequency): cage rotation frequency.", body_style),
                ("Diagnosticians must inspect both spectral peak harmonics (BPFO multiples) and time-domain kurtosis to substantiate failure severity.", body_style),
            ],
        ],
    },
    {
        "filename": "SOP_Electric_Motor_Drive_End_Bearing_Inspection.pdf",
        "title": "Standard Operating Procedure: Drive-End Bearing Inspection & Overhaul",
        "pages": [
            [
                ("1. Safety and Preparation", h2_style),
                ("Ensure electrical lock-out/tag-out (LOTO) procedures are executed. Allow motor housing to cool below 40°C before commencing inspection. Prepare clean lint-free cloths, dial indicators, and calibrated torque wrenches.", body_style),
                ("2. In-Situ Non-Destructive Examination", h2_style),
                ("Examine bearing end-caps for grease leakage or blackened oxidized oil weeping. Rotate shaft by hand to detect rough ratcheting, binding, or axial play.", body_style),
            ],
            [
                ("3. Disassembly and Raceway Inspection Actions", h2_style),
                ("Carefully decouple motor from driven load. Remove drive-end bearing bracket using mechanical pullers to avoid brinelling balls.", body_style),
                ("For outer race fault indications: Clean raceway with mineral solvent. Visually inspect outer ring under 10x magnification for contact fatigue flaking, scoring marks, or fretting rust on outer diameter.", body_style),
                ("Action Threshold: Any visible metal spalling or surface flaking mandates immediate replacement. Record findings in plant CMMS.", body_style),
            ],
        ],
    },
    {
        "filename": "CWRU_Bearing_Test_Rig_Technical_Specification.pdf",
        "title": "CWRU Bearing Data Center Benchmark Technical Specification",
        "pages": [
            [
                ("1. Test Rig Configuration", h2_style),
                ("The Case Western Reserve University (CWRU) bearing test rig comprises a 2 horsepower Reliance electric motor, a torque transducer/encoder, and a dynamometer. Vibration was collected using accelerometers attached to motor housing with magnetic bases.", body_style),
                ("Drive-end motor bearings tested are SKF deep groove ball bearings (model 6205-2RS JEM). Fan-end bearings are SKF 6203-2RS JEM.", body_style),
            ],
            [
                ("2. Bearing Geometry and Defect Multipliers", h2_style),
                ("SKF 6205-2RS JEM Geometry:", body_style),
                ("- Pitch diameter (D): 39.04 mm (1.537 in)", body_style),
                ("- Ball diameter (d): 7.94 mm (0.3126 in)", body_style),
                ("- Number of rolling elements (Z): 9 balls", body_style),
                ("- Contact angle: 0 degrees", body_style),
                ("Characteristic Defect Frequency Multipliers (per Hz shaft speed):", body_style),
                ("- BPFO = 3.5848 x Shaft Speed", body_style),
                ("- BPFI = 5.4152 x Shaft Speed", body_style),
                ("- BSF = 2.322 x Shaft Speed", body_style),
                ("- FTF = 0.3983 x Shaft Speed", body_style),
            ],
        ],
    },
    {
        "filename": "Synthetic_Maintenance_Incident_Logs_Motor_Assets.pdf",
        "title": "Plant Incident Logs: Motor Asset Maintenance and Failure Histories",
        "pages": [
            [
                ("Incident Log #2024-08-14: Motor Unit M-104 Outer Race Spalling", h2_style),
                ("Asset: 2HP Cooling Water Pump Motor (Drive End).", body_style),
                ("Symptom: Automated telemetry detected sudden kurtosis rise to 6.8 with elevated vibration at 107 Hz (matching 3.58x 1797 RPM BPFO). Overall RMS rose from 0.08g to 0.29g.", body_style),
                ("Action Taken: Technician dispatched under Work Order WO-8921. Housing disassembled. Discovered 14 mil flaking patch on outer ring raceway at 6 o'clock load zone. Replaced bearing with new SKF 6205-2RS.", body_style),
                ("Root Cause: Water ingress past deteriorated labyrinth seal causing boundary lubrication failure.", body_style),
            ],
            [
                ("Incident Log #2024-10-02: Motor Unit M-218 Inner Race Fatigue", h2_style),
                ("Asset: Centrifugal Blower Motor (Drive End).", body_style),
                ("Symptom: Vibration spectrum exhibited 162 Hz peak with 1x running speed sidebands. Kurtosis measured 5.2.", body_style),
                ("Action Taken: Motor pulled for workshop overhaul. Inner raceway exhibited circumferential fatigue peeling due to shaft interference fit exceeding tolerance.", body_style),
                ("Corrective Measure: Shaft journal precision machined to js6 tolerance before fitting new bearing.", body_style),
            ],
        ],
    },
    {
        "filename": "Rolling_Bearing_Lubrication_and_Grease_Selection_Guide.pdf",
        "title": "Industrial Rolling Bearing Lubrication and Grease Guide",
        "pages": [
            [
                ("Chapter 1: Lubrication Film Parameters", h2_style),
                ("The kappa value (viscosity ratio = actual operating viscosity / rated viscosity) determines lubrication regime. For reliable bearing life, kappa should ideally range between 1.5 and 4.0. Kappa < 1.0 indicates boundary lubrication where metal contact accelerates raceway flaking.", body_style),
                ("Grease Selection: Use mineral oil based lithium or polyurea greases with base oil viscosity of 100-150 cSt at 40°C for general electric motor service.", body_style),
            ],
            [
                ("Chapter 2: Relubrication and Contamination Inspection", h2_style),
                ("Over-greasing causes churning, high temperatures exceeding 90°C, and accelerated grease oxidation.", body_style),
                ("Under-greasing causes dry sliding, leading to high vibration kurtosis, ball scuffing, and raceway fatigue.", body_style),
                ("Action upon abnormal vibration: Purge 30% of old grease and inspect for black oxidation or metallic sheen. If grease contains hard particles, flush bearing cavity and replace grease immediately.", body_style),
            ],
        ],
    },
    {
        "filename": "Advanced_Vibration_Signal_Processing_and_Envelope_Analysis.pdf",
        "title": "Advanced Vibration Signal Processing and Envelope Demodulation",
        "pages": [
            [
                ("1. Demodulation and High-Frequency Resonance Technique", h2_style),
                ("When rolling elements encounter raceway defects, brief impulse impacts excite structural resonance frequencies of the machine (typically 2 kHz - 10 kHz). Envelope analysis bandpass filters around this resonance zone and applies Hilbert transform demodulation.", body_style),
                ("The resulting envelope spectrum reveals defect repetition frequencies (BPFO, BPFI) with high signal-to-noise ratio even in early fault development stages.", body_style),
            ],
            [
                ("2. Kurtosis Sensitivity in Signal Processing", h2_style),
                ("Kurtosis is exceptionally sensitive to early impact stages. As fault size grows from a single microscopic spall to distributed raceway roughness, kurtosis initially peaks sharply, then may decrease as impacts merge into continuous broadband random noise.", body_style),
                ("Therefore, an early warning alert triggered by high kurtosis requires immediate inspection action before severe damage propagates.", body_style),
            ],
        ],
    },
    {
        "filename": "Work_Order_and_Bearing_Replacement_Protocols.pdf",
        "title": "Plant Standard Work Orders: Bearing Removal and Installation Protocols",
        "pages": [
            [
                ("Section 1: Safe Bearing Dismounting", h2_style),
                ("Always utilize mechanical or hydraulic three-arm pullers applied strictly to the press-fitted ring. Never apply dismounting force through rolling elements, as this indents raceways and damages balls.", body_style),
                ("Inspect dismounted bearing raceways immediately for root cause forensics.", body_style),
            ],
            [
                ("Section 2: Precision Induction Mounting and Commissioning", h2_style),
                ("1. Clean shaft journal and housing bore with residue-free solvent. Verify diametral tolerances with micrometer.", body_style),
                ("2. Heat new bearing uniformly to 110°C using an induction heater with demagnetization capability. Never use open torch flames.", body_style),
                ("3. Slide bearing smoothly against shaft shoulder and hold until firmly seated.", body_style),
                ("4. Allow bearing to cool naturally, pack 30-50% cavity volume with fresh recommended grease, and perform uncoupled baseline vibration verification.", body_style),
            ],
        ],
    },
]


def generate_pdf(doc_data):
    filepath = CORPUS_DIR / doc_data["filename"]
    doc = SimpleDocTemplate(
        str(filepath),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )
    story = []
    
    # Title on page 1
    story.append(Paragraph(doc_data["title"], title_style))
    story.append(Spacer(1, 12))
    
    for page_idx, page_content in enumerate(doc_data["pages"]):
        if page_idx > 0:
            story.append(PageBreak())
            story.append(Paragraph(f"{doc_data['title']} (Page {page_idx + 1})", title_style))
            story.append(Spacer(1, 10))
        for text, style in page_content:
            story.append(Paragraph(text, style))
            story.append(Spacer(1, 6))
            
    doc.build(story)
    print(f"Generated {filepath.name} ({len(doc_data['pages'])} pages)")


def main():
    print(f"Generating {len(DOCUMENTS)} bearing maintenance PDFs in {CORPUS_DIR}...")
    for doc in DOCUMENTS:
        generate_pdf(doc)
    print(f"All {len(DOCUMENTS)} PDFs successfully generated in {CORPUS_DIR}!")


if __name__ == "__main__":
    main()
