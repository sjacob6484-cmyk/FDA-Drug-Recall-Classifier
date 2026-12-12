# FDA drug recall severity assistant
Python 3.11. Research prototype. Install with `pip install -r requirements.txt`.
Run `python train.py --baseline-only` for baseline or `python train.py` for all models (GPU recommended). Internet required for FDA data and pretrained weights. The raw API snapshot is cached in recalls.json; preserve it for reproducibility. The current API sample may differ from Phase 3. Seven stratified group folds yield approximately 71/14/14 splits; actual proportions vary. Outputs include split CSVs, JSON metrics, confusion matrices and model files. Run `streamlit run app.py` after training. The notebook contains preliminary EDA. No final training run has been verified in this environment. Check all split class counts and inspect near-duplicate descriptions across events before interpreting results. Do not commit sensitive data or model checkpoints. Suggested actions are generic rules, not learned corrective actions.

## Reproduce
1. Create a Python 3.11 virtual environment and install requirements.
2. If available, copy the original Phase 3 API snapshot to `recalls.json` (JSON list of records); otherwise training downloads a fresh sample.
3. Run `python train.py` on a GPU-enabled environment. Save `outputs/*_metrics.json` and `outputs/*_confusion.png` for the report. The held-out test is not used for checkpoint selection.
4. Run `streamlit run app.py` to launch the demo. Enter a quality issue and product description.
5. Optional smoke test: `pip install pytest` then `python -m pytest -q`.

The provided smoke test uses synthetic records only; it does not establish real-world model performance. Review the raw snapshot before sharing it. The EDA notebook is unexecuted; original Phase 3 counts are documented in the report.
