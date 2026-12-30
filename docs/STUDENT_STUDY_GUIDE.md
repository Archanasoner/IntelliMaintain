# IntelliMaintain: Complete Student Study Guide & Reference Document
**Designed for B.Tech AIML Students | Project: Industrial Predictive Maintenance Copilot**

---

## 1. Introduction: The Big Picture

### 1.1 What is Predictive Maintenance (PdM)?
In traditional industrial factories, machinery maintenance is done in one of two suboptimal ways:
1. **Reactive Maintenance ("Run-to-Failure"):** You run a motor or pump until it breaks down completely. This causes catastrophic downtime, dangerous factory conditions, and expensive emergency repairs.
2. **Preventative / Scheduled Maintenance:** You replace components on a fixed schedule (e.g., replace bearing every 6 months regardless of its actual health). This wastes perfectly good parts and still fails if a defect develops unexpectedly in month 2.
3. **Predictive Maintenance (PdM - Our Focus):** We continuously monitor physical sensor signals (vibration, temperature, current) while the machine is running, predict when and where degradation begins, and service the machine *just in time*.

### 1.2 The Real-World Industry Problem
Most existing Machine Learning solutions for predictive maintenance stop at an unhelpful output:
> *"Machine #4: 87% Probability of Failure."*

A factory technician reading this still has no idea:
* *Which exact component inside the machine is failing?*
* *Why is it failing?*
* *What specific tools, lubrication, or disassembly steps should be taken according to safety manuals?*

On the other hand, feeding sensor data directly to a plain Large Language Model (LLM like ChatGPT) is dangerous: LLMs can **hallucinate** procedures or make up specifications.

### 1.3 The IntelliMaintain Solution
IntelliMaintain is an **evidence-grounded AI copilot** that combines three complementary technologies:
1. **Machine Learning Layer:** Analyzes vibration waveforms to detect and classify physical defects with statistical confidence.
2. **Retrieval-Augmented Generation (RAG) Layer:** Finds passages in published bearing manuals (SKF, NSK) and a NASA report, and cites the PDF page.
3. **Bounded Agentic Orchestrator (Person 3 - Your Core Work):** Dynamically calls diagnostic tools, verifies physical kinematics against ML predictions, and synthesizes a structured, human-in-the-loop explanation with **mandatory page-level citations**.

---

## 2. Mechanical Engineering from Scratch for AIML Students

You don't need a mechanical engineering degree to master this. Here are the core concepts explained in plain language.

### 2.1 What is a Rolling Element Bearing?
Bearings are the most ubiquitous mechanical components in the world. Any machine that spins—electric motors, jet engines, factory conveyor belts, car wheels, wind turbines—uses bearings to allow the shaft to rotate smoothly with minimal friction.

```
       ┌────────────────────────────────────────────────────────┐
       │                      OUTER RACE                        │
       │                   (Stationary Ring)                    │
       │    ┌──────────────────────────────────────────────┐    │
       │    │  ( ) Ball      ( ) Ball        ( ) Ball      │    │  <-- Rolling Elements
       │    │    └───────────── CAGE / TRAIN ──────────────┘    │      kept in place by Cage
       │    │    ┌────────────────────────────────────────┐    │
       │    │    │              INNER RACE                │    │
       │    │    │       (Spins with Motor Shaft)         │    │
       │    │    │               [SHAFT]                  │    │
```

A standard deep-groove ball bearing (like the **SKF 6205** used in our project) consists of four basic parts:
1. **Outer Race:** The outer metal ring. It is mounted into the stationary motor housing (it does not spin).
2. **Inner Race:** The inner metal ring. It is pressed directly onto the rotating motor shaft (it spins at the motor's speed, e.g., 1797 RPM).
3. **Rolling Elements (Balls):** Hardened steel spheres that roll between the inner and outer raceways.
4. **Cage (Separator / Train):** A metal or polymer retainer that holds the balls at equal distances from each other so they do not collide.

---

### 2.2 How Does a Bearing Get Damaged?
Over time, due to heavy mechanical loads, insufficient grease/lubrication, shaft misalignment, or normal metal fatigue, microscopic cracks develop on the surfaces. Eventually, small pieces of metal flake off, leaving a rough pit or crater called a **spall**.

### 2.3 The "Pothole Analogy" (Why Faults Vibrate)
Imagine you are driving a car on a highway:
* **Normal Road:** Smooth ride, gentle hum (low vibration).
* **Pothole in the Road:** Every time your car's tire rolls over that pothole, you feel a sharp impact shock: *THUMP!*
* If you drive at 60 km/h and hit 10 potholes evenly spaced, your car will vibrate at a very specific, predictable frequency!

In a bearing:
* Every time a steel ball rolls over a spall (pothole) on the outer race, inner race, or ball surface, it strikes the edge and rings the metal like a tiny hammer.
* Because the motor rotates at a steady speed, these impact strikes repeat at **mathematically exact physical frequencies**!

---

### 2.4 The Characteristic Bearing Fault Frequencies
By knowing the motor's rotational speed and the bearing dimensions, mechanical physics gives us exact formulas for the rate of impacts (in Hertz / cycles per second):

| Frequency | Full Name | What It Means Physically | SKF 6205 Multiplier (at 1797 RPM) |
| :--- | :--- | :--- | :--- |
| **$f_r$** | **Shaft Rotational Speed** | How many times the motor shaft turns per second ($RPM / 60$). | $1797 / 60 \approx \mathbf{29.95\text{ Hz}}$ |
| **BPFO** | **Ball Pass Frequency Outer** | Frequency at which rolling balls roll over a defect on the **fixed outer raceway**. | $\approx 3.585 \times f_r = \mathbf{107.36\text{ Hz}}$ |
| **BPFI** | **Ball Pass Frequency Inner** | Frequency at which rolling balls strike a defect on the **rotating inner raceway**. | $\approx 5.415 \times f_r = \mathbf{162.19\text{ Hz}}$ |
| **BSF** | **Ball Spin Frequency** | Rate at which a damaged spot on an individual **ball** rotates and strikes both races. | $\approx 2.357 \times f_r = \mathbf{70.58\text{ Hz}}$ |
| **FTF** | **Fundamental Train Frequency** | Rotational speed of the **cage** holding the balls together. | $\approx 0.398 \times f_r = \mathbf{11.93\text{ Hz}}$ |

> **Why is BPFI higher than BPFO?**
> On the outer race, the ring is stationary while balls roll by. On the inner race, the ring is spinning *towards* the oncoming balls. The relative motion is faster, so balls strike an inner defect more frequently per second than an outer defect!

---

## 3. The CWRU Bearing Dataset Explained

The **Case Western Reserve University (CWRU) Bearing Data Center** dataset is the most famous, universally recognized benchmark in the predictive maintenance field (the "MNIST" or "ImageNet" of industrial machinery).

### 3.1 Experimental Setup
* **Motor:** 2-horsepower (HP) Reliance Electric induction motor.
* **Test Rig:** The motor shaft is connected to a torque transducer and a dynamometer (which applies mechanical load).
* **Bearings Tested:** Drive-end bearing (**SKF 6205-2RS deep-groove ball bearing**) and fan-end bearing (SKF 6203).
* **Sensors:** Accelerometers placed with magnetic bases on the motor housing, measuring acceleration in units of $g$ (gravitational acceleration).
* **Sampling Frequency:** Signals were digitized at **12,000 samples/sec (12 kHz)** and **48,000 samples/sec (48 kHz)**.

### 3.2 Operating Conditions & Fault Severities
The CWRU researchers introduced single-point defects using electro-discharge machining (EDM) into:
1. **Outer Raceway** (at 3 o'clock, 6 o'clock, and 12 o'clock positions relative to the load zone)
2. **Inner Raceway**
3. **Rolling Element (Ball)**

Fault diameters introduced were:
* `0.007 inches` ($0.18\text{ mm}$ - mild early damage)
* `0.014 inches` ($0.36\text{ mm}$ - moderate damage)
* `0.021 inches` ($0.53\text{ mm}$ - severe damage)

The motor was operated under 4 different motor loads:
* **0 HP** ($\approx 1797\text{ RPM}$)
* **1 HP** ($\approx 1772\text{ RPM}$)
* **2 HP** ($\approx 1750\text{ RPM}$)
* **3 HP** ($\approx 1730\text{ RPM}$)

---

### 3.3 The "Benchmark Trap" (Data Leakage) — Why Mentors Will Probe You!

Many beginner student papers claim *"We trained a 1D-CNN or Random Forest on CWRU and achieved 99.9% accuracy!"*
In reality, academic reviewers and knowledgeable professors know this is usually an artifact of **data leakage**.

#### What causes the leakage?
A single continuous vibration recording of 10 seconds contains $120,000$ data points. If a student randomly splits sliding windows from that same 10-second recording into 80% train and 20% test, window #105 (train) and window #106 (test) are virtually identical adjacent time slices. The model simply memorizes the specific recording's noise profile rather than learning true fault physics!

#### Our Project's Academic Defense (Cross-Condition Evaluation):
Instead of random splitting, our team uses **Cross-Condition Validation**:
* Train on Motor Loads 0, 1, and 2 HP $\rightarrow$ Test on held-out **Load 3 HP**.
* Result: **87.5%** of windows correct on 3 HP, against 97.2% with the leaky random split. Report the 87.5%.
* Limit: CWRU uses the same bearings at every load, so even this split is easier than a new machine.

---

## 4. Signal Processing & Feature Engineering

Vibration data comes out of the accelerometer as an oscillating time-series array of numbers: `[-0.042, 0.125, 0.089, -0.210, ...]`. 
To feed this into machine learning models, Person 1 extracts statistical features from sliding windows (e.g., 2048 samples per window):

### 4.1 Time-Domain Statistical Features
1. **RMS (Root Mean Square):** Measures the overall energy of the vibration signal. As bearings wear out and loosen, overall vibration amplitude rises.
2. **Kurtosis:** Measures the "peakedness" or spikiness of the signal distribution:
   * A healthy, normal bearing produces Gaussian noise, which has a Kurtosis of $\approx \mathbf{3.0}$.
   * When a spall exists, rolling balls generate sharp, impulsive shock spikes that shoot Kurtosis up to **5.0, 8.0, or even 15.0+**!
   * Kurtosis can miss faults: the CWRU 0.007" ball fault has a kurtosis of about 3.0, like a healthy bearing.
3. **Crest Factor:** Peak amplitude divided by RMS ($\text{Peak} / \text{RMS}$). High crest factors indicate isolated, sharp impact shocks rather than continuous hum.
4. **Skewness:** Measures the asymmetry of the vibration distribution around the mean.
5. **Peak-to-Peak:** The absolute distance between the highest positive peak and lowest negative valley.

### 4.2 Frequency-Domain Features (FFT)
While time-domain features tell you *that* something is spiky, they don't always tell you *which* component is damaged.
* **Fast Fourier Transform (FFT):** Converts the time-domain signal into a frequency spectrum ($X$-axis = Frequency in Hz, $Y$-axis = Amplitude).
* Bearing fault frequencies are usually hard to see in the plain FFT. We use the **envelope spectrum** (`ml/envelope.py`), which shows how often impacts repeat.
* At 1797 RPM, a peak at **107.4 Hz** in the envelope spectrum points to an **outer race fault**, and a peak at **162.2 Hz** to an **inner race fault**.

---

## 5. The 4-Layer IntelliMaintain System & Team Roles

```
               ┌────────────────────────────────────────────────────────┐
               │          Vibration Time-Series Signal (CSV)            │
               └───────────────────────────┬────────────────────────────┘
                                           │
                        ┌──────────────────┴──────────────────┐
                        ▼                                     ▼
             ┌─────────────────────┐               ┌─────────────────────┐
             │   PERSON 1: ML      │               │   PERSON 2: RAG     │
             │ Preprocessing       │               │ Knowledge Base      │
             │ Time/Freq Features  │               │ SKF / NSK / NASA    │
             │ Class + Confidence  │               │ Hybrid Retrieve     │
             └──────────┬──────────┘               └──────────┬──────────┘
                        │                                     │
                        │   ClassifyResult    EvidenceChunks  │
                        └──────────────┐       ┌──────────────┘
                                       ▼       ▼
                        ┌─────────────────────────────────────┐
                        │   PERSON 3: AGENT & LLM (YOU!)      │
                        │ Bounded Tool Execution (<= 5 steps) │
                        │ Bearing Kinematics Calculator       │
                        │ Local rules, or Gemini (optional)   │
                        │ H4 Physics Cross-Check Safeguard    │
                        │ Execution Tracing (AgentTrace)      │
                        └──────────────────┬──────────────────┘
                                           │
                                           │ AgentResult
                                           ▼
                        ┌─────────────────────────────────────┐
                        │   PERSON 4: FRONTEND & EVALUATION   │
                        │ Streamlit Interactive Dashboard     │
                        │ Factorial Ablation (C0 - C5)        │
                        │ Retrieval and H4 tests on real data │
                        │ Human Review / Approval Workflows   │
                        └─────────────────────────────────────┘
```

### Team Division Breakdown:
* **Person 1 (ML / Signal Processing):** Prepares data pipelines, extracts features, trains a Random Forest, and outputs `ClassifyResult` (`fault_class`, `confidence`, `anomaly_score`, `top_features`).
* **Person 2 (RAG Pipeline):** Reads published manuals (SKF, NSK) and a NASA report, splits them into passages with page numbers, builds hybrid retrieval (BM25 + TF-IDF; BGE embeddings were tested and did not help), and returns `EvidenceChunk` with citations.
* **Person 3 (YOU - Agent & LLM):** Designs the agent loop, defines the contracts, integrates the Gemini LLM, implements execution tracing, builds the factorial ablation switcher (C0–C5), and establishes the H4 stress-test cross-verification safeguard.
* **Person 4 (Dashboard & Evaluation):** Builds the Streamlit web dashboard for factory engineers, and runs the C0-C5, retrieval and error-propagation tests on real CWRU data (`eval/`).

---

## 6. Everything Done in Person 3's Layer (Your Accomplishments)

Here is the exact code architecture you have implemented in the `agent/` module:

### 6.1 Strict Data Contracts (`schemas.py`)
To ensure the 4 teammates can work in parallel without breaking each other's code, you created standard Pydantic models:
* `ClassifyResult`: Output of the ML model (`fault_class`, `confidence`, `anomaly_score`, `top_features`).
* `EvidenceChunk`: Output of RAG (`text`, `source`, `page`, `score`).
* `Diagnosis`: The structured final response required for industrial review (`diagnosis`, `sensor_evidence`, `document_evidence`, `recommended_actions`, `uncertainty`, `human_should_verify`).
* `ToolCallRecord` & `AgentTrace`: Tracks the exact step-by-step history of what the agent did, how long it took, what provider was called, and any warnings detected.
* `AgentResult`: Bundles the `Diagnosis` and `AgentTrace` together.

### 6.2 The Three Approved Tools (`agent/tools.py`)
1. `classify_signal(features)`: Queries the ML classifier.
2. `retrieve_evidence(query, k, mode)`: Queries the documentation knowledge base using either dense or hybrid retrieval.
3. `fault_frequency_calc(rpm, ...)`: An analytical physics calculator that computes theoretical BPFO, BPFI, BSF, and FTF in Hertz based on bearing geometry.

### 6.3 Multi-Provider LLM Wrapper (`agent/llm.py`)
* Connects to **Google Gemini API** (`gemini-3.5-flash-lite` by default) via the official `google-genai` SDK using a free API key from Google AI Studio.
* Configured strictly with `temperature=0.0` for deterministic, scientifically reproducible academic outputs.
* Tries up to three stable Gemini models if one is busy or out of quota.
* If Gemini does not answer, the local rules write the report and the app says so. It never presents that report as Gemini's.
* Citations in a Gemini report are checked against the retrieved pages, and any that do not match are flagged.

### 6.4 The Bounded Orchestrator (`agent/orchestrator.py`)
* Guarantees bounded autonomy with a hard limit of `MAX_STEPS = 5` to prevent infinite tool loops.
* In C5 it always runs the same four steps: classify, calculate fault frequencies, check the signal for those frequencies, retrieve manual pages. The signal check can override the classifier.
* Supports all **6 Factorial Ablation Configurations**:
  * `C0`: LLM-only baseline (raw sensor features summary only).
  * `C1`: Basic Dense RAG (no ML class).
  * `C2`: Improved Hybrid RAG (no ML class).
  * `C3`: ML-only (classifier output, no retrieval).
  * `C4`: Basic RAG + ML classifier.
  * `C5`: Full System (Agent + Hybrid RAG + ML + Kinematics + Traces).

### 6.5 Prompt Guardrails & The H4 Stress-Test (`eval/run_h4_llm.py`)
* **Grounded-or-Silent:** If documents lack proof, the LLM must state "insufficient documentation" rather than inventing maintenance protocols.
* **Mandatory Citations:** Every claim must reference `[source, p.page]`.
* **Hypothesis H4 Safeguard:**
  * We forced 1,500 wrong labels on real CWRU signals. Without the signal check (C3, C4) all of them reached the final answer. With it (C5), 26.6% were corrected, and it never raised a false conflict on a correct label.
  * It only works when the fault frequency is visible in the signal, which was true for 3 of the 9 faulty 3 HP recordings.
  * With Gemini (`eval/run_h4_llm.py`), 9 wrong labels were given on three easy recordings. Told to trust the classifier, it gave the right diagnosis 0 times out of 9. Told to cross-check, 9 out of 9. This is a small test.

---

## 7. Viva & Mentor FAQ: How to Answer Like a Pro

### Q1: "Why did you build an Agent instead of just a standard RAG pipeline?"
**Your Answer:**
> *"A standard RAG pipeline is purely sequential: Question -> Retrieve -> Generate. In predictive maintenance, this is rigid. 
> Our agent uses bounded conditional logic: it runs the ML classifier first. It then calculates the bearing fault frequencies, looks for them in the vibration signal, and overrides the classifier if the signal clearly shows a different fault. Every step is recorded, with a limit of 5 steps. The order of steps is fixed; the agent does not plan them itself."*

### Q2: "How do you guarantee the LLM won't hallucinate dangerous advice?"
**Your Answer:**
> *"We cannot guarantee it, but we reduce the risk in four ways:
> 1. Prompt Constraints: 'Grounded or Silent' rule with temperature 0.0.
> 2. Citations: the local engine copies its actions from retrieved manual pages and cites the PDF page. Citations in Gemini reports are checked against the retrieved pages and flagged if they do not match.
> 3. Physics Cross-Verification (H4): The agent cross-checks ML predictions against calculated kinematics frequencies to detect contradictions.
> 4. Human-in-the-Loop: The output is strictly advisory—an engineer on the Streamlit dashboard must review and approve the recommended actions before any work order is created."*

### Q3: "What is your team's core academic research contribution?"
**Your Answer:**
> *"Rather than just building a demo, our core research contribution is a **controlled 2x3 factorial ablation study** (C0 through C5). On unseen 3 HP recordings, the classifier configurations (C3 to C5) named the right condition for 91% of 0.2-second segments. Retrieval adds cited actions but does not change that accuracy.
> For **Hypothesis H4**, we forced wrong classifier labels: the signal check corrected 26.6% of them with no false conflicts. With Gemini, the cross-check instruction raised correct diagnoses from 0 of 9 to 9 of 9 in a small test."*

### Q4: "Why did you choose the CWRU dataset?"
**Your Answer:**
> *"CWRU is the benchmark standard for rotating machinery because it provides real physical vibration signals with documented mechanical kinematics (SKF 6205 bearing), allowing us to connect real signals to published SKF and NSK manuals. To avoid the common pitfall of data leakage from random window splitting, we evaluate our models using cross-condition splits across held-out motor loads."*
