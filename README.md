# DigitVision — AI-Powered Handwritten Digit Recognition & Verification Platform

[![DigitVision CI](https://github.com/adarshmichael/Digitvision/actions/workflows/ci.yml/badge.svg)](https://github.com/adarshmichael/Digitvision/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-4f46e5)
![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.89%25-16a34a)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-digitvision--99x8.onrender.com-16a34a)](https://digitvision-99x8.onrender.com)

> **Live Website:** https://digitvision-99x8.onrender.com *(Render Free Web Service — auto-deploys from `main`)*
> **Suggested GitHub Repo Description:** *AI-powered 8x8 handwritten digit recognition and calibrated confidence-routing platform built with scikit-learn, Flask, SQLite, and zero-CDN responsive web UI.*
> **Suggested Topics:** `machine-learning`, `scikit-learn`, `svm`, `flask`, `sqlite`, `confidence-calibration`, `human-in-the-loop`, `handwriting-recognition`

---

## Project Overview & Problem Statement

Automated optical character and digit recognition pipelines fail silently when forced to emit a hard label on ambiguous handwriting. A classifier that achieves ~99% overall accuracy still produces costly errors if low-confidence predictions are auto-accepted without human oversight.

**DigitVision** solves this by pairing a calibrated RBF Support Vector Machine (`probability=True`) with uniform pixel scaling (`pixels / 16.0`) and **three-tier confidence-band routing** derived strictly from `argmax(predict_proba)`:

| Confidence Band | Threshold | Recommended Action | Test Set Volume (360) | Test Precision |
| :--- | :--- | :--- | :---: | :---: |
| **High** | `>= 0.90` | Auto-accept the digit | 311 (86.4%) | **100.0%** |
| **Medium** | `0.60 – 0.90` | Quick visual check by a reviewer | 37 (10.3%) | **100.0%** |
| **Low** | `< 0.60` | Manual entry by a reviewer | 12 (3.3%) | 66.7% *(captures all 4 errors)* |

---

## Architecture Diagram

```mermaid
flowchart LR
    UI["Responsive Web UI<br/>(Freehand Canvas, Grid, Batch, Review, Models)"] -->|POST /api/predict| API["Flask API<br/>(Validation + Routing)"]
    UI -->|POST /api/predict_batch| API
    UI -->|GET / POST /api/review| API
    UI -->|POST /api/feedback| API
    API -->|argmax predict_proba| Model["SVM RBF Pipeline<br/>FunctionTransformer (/16)"]
    API -->|Parameterised SQL| DB[("SQLite DB<br/>predictions, reviews, feedback")]
    ML["Offline ML Pipeline<br/>ml/prep.py, train.py, evaluate.py, noise_test.py"] -->|joblib + metrics.json| Model
    ML -->|360-row test split| Batch["data/digits_batch.csv"]
```

---

## Model Evaluation Results

Evaluated on the stratified 80/20 split of `sklearn.datasets.load_digits` (`1,437` train / `360` test, `random_state=42`) using 5-fold `StratifiedKFold` CV and `argmax(predict_proba)`:

| Model | 5-Fold CV Mean | CV Std | Test Accuracy | Macro F1 | Test Errors | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 96.52% | ± 0.73% | 95.56% | 0.9549 | 16 / 360 | — |
| KNN (k=3) | 98.68% | ± 0.56% | 98.61% | 0.9859 | 5 / 360 | — |
| Random Forest (300 trees) | 97.49% | ± 0.78% | 96.94% | 0.9689 | 11 / 360 | — |
| MLP (64,) | 97.50% | ± 0.99% | 98.06% | 0.9804 | 7 / 360 | — |
| **SVM (RBF)** | **98.96%** | **± 0.38%** | **98.89%** | **0.9888** | **4 / 360** | **Selected** |
| Tuned SVM (GridSearchCV `C=10, gamma=0.1`) | 99.10% | ± 0.35% | 99.17% | 0.9916 | 3 / 360 | — |

**Selection rule:** Accept `Tuned SVM` over default `SVM (RBF)` only if CV accuracy improves by more than 1 default CV std (`+0.0014 <= 0.0038`), so default `SVM (RBF)` is retained for simplicity and generalization.

**Why `FunctionTransformer(x / 16)` instead of `StandardScaler`?**  
Zero-variance border pixels make `StandardScaler` divide small noise perturbations by near-zero feature standard deviations. Under Gaussian noise `sigma = 0.5`, `FunctionTransformer (/16)` maintains **98.89%** accuracy (and **90.00%** at `sigma = 5.0`), whereas `StandardScaler` collapses to **27.22%** at `sigma = 0.5`.

---

## Screenshots & Diagnostic Visuals

### Application Screenshots *(Desktop 1280px & Mobile 375px, Light & Dark Themes)*

| Desktop Light (`1280px`) | Desktop Dark (`1280px`) |
| :---: | :---: |
| ![Dashboard Light](reports/screens/dashboard-desktop-light.png) | ![Dashboard Dark](reports/screens/dashboard-desktop-dark.png) |

| Freehand Recognise (`1280px`) | Interactive Models & Sliders (`1280px`) |
| :---: | :---: |
| ![Recognise Desktop](reports/screens/recognise-desktop.png) | ![Models Desktop](reports/screens/models-desktop.png) |

| Batch CSV Scoring (`1280px`) | Human Review Queue (`1280px`) |
| :---: | :---: |
| ![Batch Desktop](reports/screens/batch-desktop.png) | ![Review Desktop](reports/screens/review-desktop.png) |

| Mobile Dashboard (`375px`) | Mobile Recognise (`375px`) |
| :---: | :---: |
| ![Dashboard Mobile](reports/screens/dashboard-mobile.png) | ![Recognise Mobile](reports/screens/recognise-mobile.png) |

### Offline Diagnostic Charts (`reports/`)
![Model Comparison](reports/model_comparison.png)
![Noise Robustness](reports/noise_robustness.png)

---

## API Reference (`curl` Examples)

### Health Check
```bash
curl http://127.0.0.1:5000/health
# {"status":"ok"}
```

### Single Digit Prediction (`POST /api/predict`)
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"image_id":"sample-7","pixels":[0,0,7,13,15,5,0,0,0,0,8,16,16,12,0,0,0,0,0,1,6,15,1,0,0,0,0,0,3,15,2,0,0,0,2,10,15,16,6,0,0,0,7,16,16,13,2,0,0,0,0,9,10,0,0,0,0,0,5,15,3,0,0,0]}'
```

### Batch CSV Scoring (`POST /api/predict_batch`)
```bash
curl -X POST http://127.0.0.1:5000/api/predict_batch \
  -F "file=@data/digits_batch.csv"
```

### Recent History (`GET /api/history`)
```bash
curl http://127.0.0.1:5000/api/history
```

### Review Queue & Feedback (`GET/POST /api/review`, `GET/POST /api/feedback`, `GET /api/metrics`, `GET /api/sample`)
```bash
curl "http://127.0.0.1:5000/api/review?band=Low&status=Open"
curl -X POST http://127.0.0.1:5000/api/feedback \
  -H "Content-Type: application/json" \
  -d '{"predicted_digit":7,"is_correct":true}'
```

---

## Local Setup

```bash
git clone https://github.com/adarshmichael/Digitvision.git
cd Digitvision
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt

# Optional: re-run ML pipeline & generate charts (pre-trained model is already committed)
python -m ml.prep
python -m ml.train
python -m ml.evaluate
python -m ml.noise_test

# Run tests (19 tests)
pytest -v

# Start local Flask server
python wsgi.py
```

---

## Free Deployment

### Option 1: Render (Primary — Free Web Service via `render.yaml`)
Live production URL: **https://digitvision-99x8.onrender.com**

1. Push this repository to GitHub (`main` branch).
2. In Render Dashboard, click **New + -> Blueprint** and connect `adarshmichael/Digitvision`.
3. Render reads [`render.yaml`](render.yaml) automatically:
   - `plan: free`, `autoDeploy: true`
   - `buildCommand: pip install -r requirements.txt` *(no deploy-time training; `models/digit_model.joblib` is committed)*
   - `startCommand: gunicorn wsgi:app --workers 1 --threads 4 --bind 0.0.0.0:$PORT`
   - `healthCheckPath: /health`
4. **Optional Keep-Warm (Free):** Configure a free [UptimeRobot](https://uptimerobot.com/) HTTP monitor pinging `https://digitvision-99x8.onrender.com/health` every 5 minutes to reduce cold starts. *(Note: Render free-tier instances may still sleep after inactivity or restart periodically.)*

### Option 2: Hugging Face Spaces (Backup — Free Docker SDK)
1. Create a new Space on Hugging Face choosing **Docker** SDK.
2. Push this repo (the included [`Dockerfile`](Dockerfile) binds to port `7860`, runs `gunicorn --workers 1 --threads 4`, and makes `/app/instance` writable).
3. Prepend the YAML block from [`spaces/README_HEADER.md`](spaces/README_HEADER.md) to the top of your Space `README.md`.

---

## Limitations

- **8x8 UCI resolution:** The model is trained on 1,797 low-resolution `8x8` optical digits; very thin, off-center, or messy freehand strokes can degrade accuracy.
- **4 test errors:** The held-out test set has 4 misclassifications (`98.89%`), though all 4 fall inside the `< 0.60` Low confidence band.
- **Ephemeral SQLite on free hosting:** SQLite at `DB_PATH` (`instance/digitvision.db`) resets whenever a free-tier container redeploys or restarts.
- **No authentication / RBAC:** Designed as a single-reviewer verification prototype without user login.

## Future Scope

- Train a lightweight CNN on full 28x28 MNIST/EMNIST data with stroke-thickness normalization and deskewing.
- Replace local ephemeral SQLite with a serverless free-tier Postgres/libSQL backend (e.g., **Turso** or **Neon**) via `DB_PATH` / `DATABASE_URL` so review logs persist across deploys.
- Add multi-user OAuth / RBAC authentication and reviewer audit trails.
