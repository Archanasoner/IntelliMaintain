# IntelliMaintain
An Evidence-Grounded AI Copilot for Industrial Predictive Maintenance

## Run
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

## Test and evaluate
```
python -m unittest discover tests
python -m eval.run_retrieval                 # H2: dense vs BM25 vs hybrid
python -m eval.run_ablation --data samples   # C0-C5 on the simulated demo signals
python -m eval.run_ablation --data cwru      # C0-C5 on real CWRU files in data/raw
python -m agent.test_stress_h4               # H4 with a live LLM (needs GEMINI_API_KEY)
```
Results are saved in `eval/results/`.

## Known limits
- The demo signals in `data/samples/` appear to be simulated, not CWRU recordings.
- The texts in `rag/corpus/` have not been checked against the original SKF, NSK and ISO
  publications. Do not present their page citations as real until that is done.
- The Random Forest was trained on 48 kHz data; its confidence is unreliable at other sampling rates.
