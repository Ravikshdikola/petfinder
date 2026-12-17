# PawMatch & Micro-Sponsor — Streamlit App (`PetFinder.my – AI Fur Good`)

A lightweight, near-zero-cost Streamlit fundraising application powered by the **v2 Ensemble (`0.2 LightGBM + 0.5 XGBoost + 0.3 Ridge`)** validated in `idea1_pawmatch_microsponsor_v2_executed.ipynb`.

## Project Files
- `app.py` — Streamlit UI with 3 views:
  1. **Donor: Sponsor-a-Stay Feed** (urgency-ranked synthetic listings, `$3–$18` micro-tiers, bundled cart, Local QR vs. Card rail toggle, 2-click sandbox checkout & receipt)
  2. **Rescuer: Live AI Scorer & Optimizer** (score any unseen pet live, see CPU latency in ms, auto-generated micro-tiers, listing tips, and a What-If improvement simulation)
  3. **Model Proof & Unit Economics** (v1 vs. v2 `GroupKFold` benchmarks + interactive gateway fee & ROI calculator)
- `predictor.py` — Feature builder, v2 ensemble loader, latency tracker, and micro-sponsorship generator
- `sample_pets.py` — Synthetic starter-schema shelter profiles & PetFinder breed/state lookups (zero live scraping)
- `requirements.txt` — Minimal CPU-only dependencies

---

## 1. Quick Notebook Export Fix (Recommended)
In **Cell 9** of your v2 Kaggle notebook, add `"freq_mappings"` and `"best_w"` to `joblib.dump(...)` so live inference uses your exact training frequency counts and tuned ensemble weights:

```python
freq_mappings = {col: X_dev_tab[col].value_counts().to_dict() for col in FREQ_COLS}

joblib.dump(
    {
        "lgb": final_lgb, "xgb": final_xgb, "ridge": final_ridge,
        "text": final_text, "rounder": final_rounder, "cat_cols": CAT_COLS,
        "te_mappings": te_mappings, "te_global_mean": te_global_mean,
        "freq_cols": FREQ_COLS, "freq_mappings": freq_mappings, "best_w": best_w,
    },
    ARTIFACT_DIR / "pawmatch_urgency_bundle_v2.joblib",
    compress=3,
)
```
Download `pawmatch_urgency_bundle_v2.joblib` (~17.3 MB) from Kaggle and place it at:
`artifacts_v2/pawmatch_urgency_bundle_v2.joblib`
*(You can also upload the `.joblib` file directly inside the Streamlit sidebar at runtime.)*

---

## 2. Run Locally
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

---

## 3. Deploy Free for Judges (Streamlit Community Cloud)
1. Push `app.py`, `predictor.py`, `sample_pets.py`, `requirements.txt`, and `artifacts_v2/pawmatch_urgency_bundle_v2.joblib` (~17 MB, fits cleanly under GitHub's 100 MB limit) to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repo, and set the main file to `app.py`.
3. Judges get a public HTTPS URL with zero login friction and `$0` monthly hosting cost.

---

## 4. 3-Minute Demo Video Script Checklist
- **0:00–0:30 — Problem:** Explain the Visibility Paradox (cute puppies get clicks while senior/injured pets drain shelter budgets).
- **0:30–1:40 — Live App Walkthrough:**
  - Show Tab 1 (**Sponsor-a-Stay Feed**) ranking senior/injured pets first, add micro-tiers to cart, switch between Card (`2.9% + $0.30`) and Local QR (`1.0%`), and complete **Sandbox Checkout** to show the live receipt & funded progress bar.
  - Switch to Tab 2 (**Live AI Scorer**), enter a brand-new pet listing, run live CPU inference, show the What-If improvement delta, and publish it to the feed.
- **1:40–2:30 — Notebook Proof:** Show Tab 3 / Kaggle Notebook metrics (`10-fold GroupKFold` by `RescuerID`, `0.3888` OOF QWK, `0.3830` Holdout QWK, slice calibration).
- **2:30–3:00 — Cost & Limitations:** Highlight `17.32 MB` bundle, `~1.78 ms` CPU latency, `$0–$5/mo` hosting, and transparent limitations (synthetic donor conversion rates; future Pawpularity CV scoring).
