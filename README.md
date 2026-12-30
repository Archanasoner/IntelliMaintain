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
python -m eval.run_retrieval                 # H2: dense vs BM25 vs hybrid
python -m eval.run_retrieval --bge           # also BGE embeddings (downloads a 130 MB model)
python -m eval.run_ablation --data samples   # C0-C5 on the simulated demo signals
python -m eval.run_ablation --data cwru      # C0-C5 on real CWRU files in data/raw
python -m agent.test_stress_h4               # H4 with a live LLM (needs GEMINI_API_KEY)
```
Results are saved in `eval/results/`.

## Known limits
- The demo signals in `data/samples/` appear to be simulated, not CWRU recordings.
- With no PDFs in `data/manuals/`, the app cites the texts in `rag/corpus/`. Those are synthetic,
  named `SYNTHETIC_*`, and must not be presented as SKF, NSK or ISO publications.
- The manuals are copyrighted, so they are not in this repository. `rag/sources.json` lists where they come from.
- Page numbers in citations are PDF pages. NSK's PDF shows two printed pages on each PDF page.
- The manuals give the same advice for spalling on either ring, so advice for ring faults is similar.
- The Random Forest was trained on 48 kHz data; its confidence is unreliable at other sampling rates.
