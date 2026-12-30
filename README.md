# IntelliMaintain
An Evidence-Grounded AI Copilot for Industrial Predictive Maintenance

## Run
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m rag.download_manuals   # gets the real manuals
streamlit run app/dashboard.py
```

## Test and evaluate
```
python -m unittest discover tests
python -m ml.download_cwru                   # original CWRU recordings, about 250 MB
python -m ml.train                           # retrains the model on 0-2 HP
python -m eval.run_ablation                  # C0-C5 and H4 on unseen 3 HP recordings
python -m eval.run_retrieval                 # H2: dense vs BM25 vs hybrid
python -m eval.run_retrieval --bge           # also BGE embeddings (downloads a 130 MB model)
python -m agent.test_stress_h4               # H4 with a live LLM (needs GEMINI_API_KEY)
```
Results are saved in `ml/results/` and `eval/results/`.

## Where the data comes from
- **Signals:** Case Western Reserve University Bearing Data Center, https://engineering.case.edu/bearingdatacenter.
  The demo signals are unmodified excerpts from recordings the model never saw (`data/samples/SOURCE.md`).
- **Manuals:** published SKF, NSK and NASA documents, listed in `rag/sources.json`. They are copyrighted, so
  each person downloads their own copy. Citations use PDF page numbers.
- `tests/fixtures/` holds simulated signals and synthetic texts. Only the automated tests use them.

## Known limits
- CWRU has the same bearings at every load, so real machines will be harder than our 3 HP test.
- The signal check finds only faults with a clear repeating impact: 3 of the 9 faulty 3 HP recordings.
- Kurtosis and RMS alarm limits are project settings, not values from an ISO standard.
- The Random Forest is only valid for 48 kHz signals from this test rig. Its confidence is not calibrated.
- The manuals give the same advice for spalling on either ring.
- The default report is written by fixed rules. The Gemini mode has not been evaluated.
