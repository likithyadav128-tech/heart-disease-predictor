# HeartSense on Cloudflare Pages

Publish only the contents of `ui/`. For Git integration, select the repository root, no framework, build command `exit 0`, and output directory `ui`. For Pages Direct Upload, upload a ZIP with index.html at its root. For Workers Static Assets, use ui as the static assets directory.

Use fictitious research cases only. Static scoring, batch CSV, sample-based feature explanations and report printing run in the browser. The browser downloads models-v1.json once per worker. The static build does not run Streamlit, Python or report OCR. Only use simple comma-delimited CSV files following the template. Extract values manually from PDF and image reports or use the Streamlit version.

The parameters are public, including the KNN examples already in this public repository. Do not deploy models trained on private records this way. Browser attribution samples groups of related columns together and can differ from Python SHAP. Scores are educational model outputs, not diagnoses.

To update after retraining, run python export_browser.py then python -m unittest test_browser test_risk with project dependencies and Node.js available. Verify the fitted model structure and the output before committing. To test static hosting, run python -m http.server 8000 --directory ui and visit http://localhost:8000/.
