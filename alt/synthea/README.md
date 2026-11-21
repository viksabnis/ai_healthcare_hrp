# Alternative dataset: Synthea 10k COVID-19 (parked)

Not wired into the main pipeline. `synthea_loader.py` targets a different 4-bundle
schema (CBC/BMP, Inflammatory, Cardiac/Coag, ABG) and complication labels; to use it,
swap `BUNDLE_COLS`/`BASELINE_COLS` in `src/ddx_estimator.py` accordingly.
Useful as a credential-free replication of the MIMIC-IV experiment.
