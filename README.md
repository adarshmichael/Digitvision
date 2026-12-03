<div align="center">

# 🔢 DigitVision

**AI-powered handwritten digit recognition with calibrated confidence routing — auto-accept clean digits, verify borderline cases, and flag uncertain inputs for human review.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-4f46e5?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.3-0f172a?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-f7931e?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![CI](https://github.com/adarshmichael/Digitvision/actions/workflows/ci.yml/badge.svg)](https://github.com/adarshmichael/Digitvision/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-4f46e5)](https://digitvision-99x8.onrender.com)
[![Render](https://img.shields.io/badge/Render-Free%20Tier-46e3b7?logo=render&logoColor=0f172a)](https://digitvision-99x8.onrender.com)

<br>

<a href="https://digitvision-99x8.onrender.com">
  <img src="https://img.shields.io/badge/%E2%96%B6%20%20Live%20Demo%20%E2%80%94%20Try%20DigitVision-4f46e5?style=for-the-badge" alt="Open DigitVision Live Demo" />
</a>

<br>

<sub>⏳ <em>Free hosting – first load may take about 1 minute to wake up.</em></sub>

<br><br>

<img src="docs/screenshots/hero-recognise.png" alt="DigitVision Recognise page showing a freehand drawn digit 7, live 8x8 downsampled preview, 62.3 percent semicircle confidence gauge, Medium band badge, and top-3 class probabilities" width="880" />

</div>

---

## 📑 Table of Contents

- [💡 About](#-about)
- [✨ Key Features](#-key-features)
- [⚙️ How It Works](#️-how-it-works)
- [📸 Screenshots](#-screenshots)
- [📊 Results](#-results)
- [🧰 Tech Stack](#-tech-stack)
- [🗂️ Project Structure](#️-project-structure)
- [🚀 Quick Start](#-quick-start)
- [🔌 API Reference](#-api-reference)
- [☁️ Deployment](#️-deployment)
- [🧪 Testing](#-testing)
- [⚠️ Limitations & Future Scope](#️-limitations--future-scope)
- [👤 Author](#-author)
- [📄 License](#-license)

---

## 💡 About

Manual entry of handwritten digits from forms, checks, and paper logs is slow and expensive, while blind full automation is risky because even a 99% accurate model still misclassifies messy handwriting silently.

**DigitVision** bridges both worlds with a **predict + confidence + action** workflow. Every prediction uses calibrated class probabilities (`argmax(predict_proba)`) to decide whether a digit should be auto-accepted, queued for a quick visual check, or routed to manual entry—capturing every test-set error before it reaches downstream systems.

---

## ✨ Key Features

- ✏️ **Live Drawing Prediction:** Sketch freehand on desktop or mobile (mouse, touch, stylus) with 400ms debounced auto-prediction, Undo/Clear, brush slider, live `8x8` preview, and an optional `8x8` Grid Mode.
- 🚦 **Confidence Bands (High / Medium / Low):** Routes every score into clear, color-and-icon labelled operational actions (`>= 0.90`, `0.60–0.90`, `< 0.60`).
- 📂 **Batch CSV Scoring:** Drag and drop any `p0..p63` CSV to inspect summary counts, accuracy (when `label` is provided), the 10 least-confident rows, and download scored results.
- 🧑‍💻 **Human Review Queue:** Inspect `8x8` thumbnails, confirm or override digits, toggle `Open` / `Checked` / `Closed` status chips persisted in SQLite, filter by band/status, and export verified CSVs.
- 📈 **Interactive Model Analytics:** Compare 6 cross-validated models, scrub Gaussian noise (`σ = 0–5`), explore the `10x10` confusion matrix, and simulate confidence thresholds live.
- 🌓 **Light & Dark Mode:** Respects system `prefers-color-scheme`, saves preference in `localStorage`, and collapses cleanly into a mobile bottom tab bar at `375px`.
- 🔌 **Validated REST API:** JSON and CSV endpoints backed by strict `[0, 16]` input checks and parameterised SQLite queries.

---

## ⚙️ How It Works

```mermaid
flowchart LR
    A["✏️ Draw / Upload<br/>(224x224 Canvas or CSV)"] --> B["📐 Preprocess<br/>(Crop, Centre, 8x8, ÷ 16)"]
    B --> C["🧠 RBF SVM<br/>(predict_proba)"]
    C --> D{"🎯 Confidence<br/>max(proba)"}
    D -->|">= 0.90"| E["✅ High<br/>Auto-accept the digit"]
    D -->|"0.60 – 0.90"| F["⚠️ Medium<br/>Quick visual check by a reviewer"]
    D -->|"< 0.60"| G["🛑 Low<br/>Manual entry by a reviewer"]
```

| Confidence Band | Threshold | Indicator | Recommended Action |
| :--- | :--- | :---: | :--- |
| **High** | `>= 0.90` | 🟢 `✓ High` | Auto-accept the digit |
| **Medium** | `0.60 – 0.90` | 🟡 `! Medium` | Quick visual check by a reviewer |
| **Low** | `< 0.60` | 🔴 `✕ Low` | Manual entry by a reviewer |

---

## 📸 Screenshots

| Desktop Light (`1280px`) | Desktop Dark (`1280px`) |
| :---: | :---: |
| <img src="docs/screenshots/dashboard-desktop-light.png" alt="DigitVision Home dashboard in light mode showing scored counts, interactive doughnut chart, and workflow steps" width="440" /> | <img src="docs/screenshots/dashboard-desktop-dark.png" alt="DigitVision Home dashboard in dark mode" width="440" /> |

| Mobile Light (`375px`) | Mobile Dark (`375px`) |
| :---: | :---: |
| <img src="docs/screenshots/dashboard-mobile-light.png" alt="DigitVision mobile dashboard at 375px width with bottom tab navigation" width="240" /> | <img src="docs/screenshots/recognise-mobile-dark.png" alt="DigitVision mobile Recognise page in dark mode at 375px width" width="240" /> |

<details>
<summary>🖼️ View more desktop views (Recognise Dark, Batch CSV, Review Queue, Interactive Models)</summary>

| Recognise Dark (`1280px`) | Interactive Models (`1280px`) |
| :---: | :---: |
| <img src="docs/screenshots/recognise-desktop-dark.png" alt="Recognise page in dark mode with drawn digit 7 and confidence gauge" width="440" /> | <img src="docs/screenshots/models-desktop.png" alt="Models analytics page with comparison chart, noise slider, confusion matrix, and threshold simulator" width="440" /> |

| Batch CSV Scoring (`1280px`) | Human Review Queue (`1280px`) |
| :---: | :---: |
| <img src="docs/screenshots/batch-desktop.png" alt="Batch CSV scoring results showing 360 scored rows and least-confident items" width="440" /> | <img src="docs/screenshots/review-desktop.png" alt="Review queue showing 8x8 thumbnails, status chips, and digit override controls" width="440" /> |

</details>

---

## 📊 Results

Trained on `sklearn.datasets.load_digits` (`1,797` `8x8` images, pixel values `0–16`) with a stratified 80/20 split (`1,437` train / `360` test, `random_state=42`) and 5-fold `StratifiedKFold` CV using `argmax(predict_proba)`:

| Model | 5-Fold CV Accuracy | Test Accuracy | Macro F1 | Test Errors | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 96.52% ± 0.73% | 95.56% | 0.9549 | 16 / 360 | — |
| KNN (`k=3`) | 98.68% ± 0.56% | 98.61% | 0.9859 | 5 / 360 | — |
| Random Forest (`300` trees) | 97.49% ± 0.78% | 96.94% | 0.9689 | 11 / 360 | — |
| MLP `(64,)` | 97.50% ± 0.99% | 98.06% | 0.9804 | 7 / 360 | — |
| **SVM (RBF, default)** | **98.96% ± 0.38%** | **98.89%** | **0.9888** | **4 / 360** | **✅ Yes** |
| Tuned SVM (`C=10, gamma=0.1`) | 99.10% ± 0.35% | 99.17% | 0.9916 | 3 / 360 | — |

**Why default SVM (RBF) was chosen:** The selection rule only accepts the GridSearch-tuned SVM if its CV accuracy beats default SVM by more than one CV standard deviation. Here the gain (`+0.14%`) is smaller than one CV std (`0.38%`), so the simpler default RBF SVM is retained to avoid overfitting a small validation split.

### 🎯 Confidence Band Outcomes (`360` Test Images)

| Band | Count | Share of Test Set | Precision / Accuracy | Errors Captured |
| :--- | :---: | :---: | :---: | :---: |
| **High (`>= 0.90`)** | 311 | 86.39% | **100.00%** | 0 errors let through |
| **Medium (`0.60 – 0.90`)** | 37 | 10.28% | **100.00%** | 0 errors |
| **Low (`< 0.60`)** | 12 | 3.33% | 66.67% | **All 4 test errors** (`4 / 4`) |

### 🛡️ Noise Robustness (`/16` Scaler vs `StandardScaler`)

Uniform `FunctionTransformer(x / 16)` keeps zero-variance image borders intact, whereas `StandardScaler` divides noise on blank border pixels by near-zero standard deviations:

<details>
<summary>📉 View Gaussian noise benchmark table (σ = 0.0 to 5.0) & diagnostic chart</summary>

| Gaussian Noise `σ` | SVM + `FunctionTransformer (/16)` | SVM + `StandardScaler` | Mean Confidence (`/16`) |
| :---: | :---: | :---: | :---: |
| `0.0` | **98.89%** | 97.50% | 93.84% |
| `0.5` | **98.89%** | 27.22% | 93.51% |
| `1.0` | **98.61%** | 15.00% | 92.69% |
| `2.0` | **98.61%** | 11.11% | 90.08% |
| `3.0` | **97.78%** | 10.56% | 85.41% |
| `4.0` | **93.33%** | 10.56% | 77.83% |
| `5.0` | **90.00%** | 10.56% | 68.47% |

<img src="reports/noise_robustness.png" alt="Noise robustness line chart showing FunctionTransformer scaling maintaining 90 percent accuracy at sigma 5 while StandardScaler drops below 30 percent at sigma 0.5" width="760" />

</details>

> **Honest note on limitations:** Accuracy (`98.89%`) is measured on the clean, centered `8x8` UCI optical test split (`360` images). Freehand mouse or finger strokes drawn at arbitrary scale, thickness, or tilt can score lower after downsampling to `8x8`.

---

## 🧰 Tech Stack

| Layer | Tools |
| :--- | :--- |
| **ML & Data** | Python 3.11+, NumPy `2.4.6`, Pandas `3.1.2`, scikit-learn `1.9.1`, SciPy `1.17.1`, joblib `1.6.0`, Matplotlib `3.11.2` |
| **Backend API** | Flask `3.1.3`, Gunicorn `27.0.1` (`--workers 1 --threads 4`), SQLite (parameterised SQL) |
| **Frontend UI** | Vanilla HTML5 (Jinja2), CSS3 (variables, light/dark themes, 8px grid), Vanilla JS (Pointer Canvas, SVG charts, zero CDNs) |
| **Testing & CI** | pytest `9.2.0` (`19` tests), GitHub Actions (`ubuntu-latest`, Python 3.11) |
| **Deployment** | Render Free Web Service (`render.yaml`, `Procfile`), Hugging Face Spaces Docker SDK (`Dockerfile`, port `7860`) |

---

## 🗂️ Project Structure

```text
Digitvision/
├── app/
│   ├── __init__.py          # Flask app factory, DB init, startup model loading
│   ├── db.py                # Parameterised SQLite queries (predictions, reviews, feedback)
│   ├── services.py          # Pixel validation, argmax(predict_proba), batch & review logic
│   ├── routes.py            # Web pages (/, /predict, /batch, /review, /models, /about) & API
│   ├── static/
│   │   ├── css/style.css    # Design system, light/dark themes, responsive 375px layout
│   │   └── js/              # common.js (theme, toasts, tour) & app.js (canvas, charts, CRUD)
│   └── templates/           # Jinja2 templates (base + 6 interactive pages)
├── ml/
│   ├── prep.py              # Stratified 80/20 load_digits split, /16 scaler, CSV export
│   ├── train.py             # 6-model 5-fold CV comparison, selection rule, metrics.json
│   ├── evaluate.py          # Generates 10 EDA & evaluation PNGs in reports/
│   └── noise_test.py        # Gaussian sigma 0-5 robustness benchmark vs StandardScaler
├── models/
│   ├── digit_model.joblib   # Committed scikit-learn Pipeline (scaler + RBF SVM)
│   └── metrics.json         # Precomputed CV/test metrics, confusion matrix, noise & thresholds
├── data/
│   └── digits_batch.csv     # 360-row held-out test set (p0..p63 + label)
├── docs/screenshots/        # Desktop & mobile, light & dark UI screenshots
├── reports/                 # Offline Matplotlib diagnostic charts (PNG)
├── spaces/README_HEADER.md  # Hugging Face Spaces Docker YAML frontmatter snippet
├── tests/test_api.py        # 19 pytest cases covering API, DB, ML reload, and UI routes
├── .github/workflows/ci.yml # Automated pytest workflow on push/PR to main
├── Dockerfile               # Python 3.11-slim image compatible with port 7860 & Render
├── Procfile                 # Gunicorn process command for free-tier memory
├── render.yaml              # Render Blueprint (plan: free, /health check, autoDeploy)
├── requirements.txt         # Pinned production and test dependencies
├── wsgi.py                  # WSGI entry point exposing Flask app
└── LICENSE                  # MIT License
```

---

## 🚀 Quick Start

<details open>
<summary><strong>Windows (PowerShell)</strong></summary>

```powershell
git clone https://github.com/adarshmichael/Digitvision.git
cd Digitvision
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: re-run ML training & chart generation (trained model is already committed)
python -m ml.prep
python -m ml.train
python -m ml.evaluate
python -m ml.noise_test

# Run tests and start local app
pytest -v
python wsgi.py
```

</details>

<details>
<summary><strong>macOS / Linux (Bash)</strong></summary>

```bash
git clone https://github.com/adarshmichael/Digitvision.git
cd Digitvision
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Optional: re-run ML training & chart generation (trained model is already committed)
python -m ml.prep
python -m ml.train
python -m ml.evaluate
python -m ml.noise_test

# Run tests and start local app
pytest -v
python wsgi.py
```

</details>

Open `http://127.0.0.1:5000` in your browser once running.

---

## 🔌 API Reference

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /health` | Service health check returning `{"status": "ok"}` |
| `POST /api/predict` | Score 64 pixel values (`0–16`), store in SQLite, return digit, confidence, band, action, top 3 |
| `POST /api/predict_batch` | Score uploaded CSV (`p0..p63`, optional `label`), return band counts, accuracy, 10 least-confident rows |
| `GET /api/history` | Return up to 20 latest predictions from SQLite |
| `GET /api/metrics` | Return precomputed model comparison, confusion matrix, noise, and threshold data (`metrics.json`) |
| `GET /api/sample` | Return a random `8x8` test digit and true label from `data/digits_batch.csv` |
| `GET / POST /api/feedback` | Save or inspect user Yes/No prediction feedback in SQLite |
| `GET / POST /api/review` | List (`?band=`, `?status=`) or update review items (`Open`, `Checked`, `Closed`) |
| `GET /api/review/export` | Download verified review queue records as CSV |

### Example 1: Predict a Single Digit (`POST /api/predict`)

```bash
curl -X POST https://digitvision-99x8.onrender.com/api/predict \
  -H "Content-Type: application/json" \
  -d '{"image_id":"sample-0","pixels":[0,0,5,13,9,1,0,0,0,0,13,15,10,15,5,0,0,3,15,2,0,11,8,0,0,4,12,0,0,8,8,0,0,5,8,0,0,9,8,0,0,4,11,0,1,12,7,0,0,2,14,5,10,12,0,0,0,0,6,13,10,0,0,0]}'
```

Sample JSON response:
```json
{
  "id": 1,
  "review_id": null,
  "image_id": "sample-0",
  "digit": 0,
  "confidence": 0.987649,
  "band": "High",
  "action": "Auto-accept the digit",
  "status": "Auto-accepted",
  "top3": [
    { "digit": 0, "probability": 0.987649 },
    { "digit": 6, "probability": 0.002914 },
    { "digit": 5, "probability": 0.002411 }
  ],
  "created_at": "2026-12-03T18:58:00+00:00"
}
```

### Example 2: Score a Batch CSV (`POST /api/predict_batch`)

```bash
curl -X POST https://digitvision-99x8.onrender.com/api/predict_batch \
  -F "file=@data/digits_batch.csv"
```

Sample JSON response (truncated `least_confident` & `results` arrays):
```json
{
  "total": 360,
  "band_summary": { "High": 311, "Medium": 37, "Low": 12 },
  "accuracy": 0.988889,
  "errors": 4,
  "least_confident": [
    {
      "row_index": 228,
      "digit": 5,
      "confidence": 0.329359,
      "band": "Low",
      "action": "Manual entry by a reviewer",
      "true_label": 1,
      "correct": false
    }
  ]
}
```

---

## ☁️ Deployment

### 1. Render (Primary — Free Web Service Blueprint)

Live deployment: **https://digitvision-99x8.onrender.com**

1. Sign in to [Render Dashboard](https://dashboard.render.com/) and open **Blueprints -> New Blueprint Instance**.
2. Connect **`adarshmichael/Digitvision`** (`main` branch).
3. Render automatically reads [`render.yaml`](render.yaml):
   - `plan: free`, `autoDeploy: true`, `healthCheckPath: /health`
   - `buildCommand: pip install -r requirements.txt` *(no training at deploy time; `models/digit_model.joblib` is committed)*
   - `startCommand: gunicorn wsgi:app --workers 1 --threads 4 --bind 0.0.0.0:$PORT`
4. Click **Apply** and wait ~2 minutes for `/health` to go green.
5. *(Optional free keep-warm)* Point a free [UptimeRobot](https://uptimerobot.com/) monitor at `https://digitvision-99x8.onrender.com/health` every 5 minutes to reduce cold starts (free instances may still restart or sleep periodically).

### 2. Hugging Face Spaces (Backup — Free Docker SDK)

<details>
<summary>🤗 Deploy on Hugging Face Spaces using the included Dockerfile (port 7860)</summary>

1. Create a new Space on [Hugging Face](https://huggingface.co/spaces) and choose **Docker** as the SDK.
2. Push this repository (`Dockerfile` exposes port `7860`, runs `gunicorn --workers 1 --threads 4`, and makes `/app/instance` writable for non-root containers).
3. Prepend the YAML header block from [`spaces/README_HEADER.md`](spaces/README_HEADER.md) to the Space's `README.md`.

</details>

---

## 🧪 Testing

Run the full automated suite with `pytest`:

```bash
pytest -v
```

- **Local suite (`tests/test_api.py`):** **19 / 19 tests passing** — covering clean/hard/blank predictions, 400 validation (`10` pixels, empty body, value `99`, non-numeric), `360`-row batch scoring (`accuracy ~ 0.9889`, bands sum to `360`), malformed CSV 400 checks, prediction history, deterministic inference, reloaded `joblib` model accuracy, `/api/metrics`, `/api/sample`, `/api/feedback`, `/api/review` + CSV export, and all UI pages returning HTTP `200`.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Runs `pytest -v` on Python `3.11` (`ubuntu-latest`) on every push and pull request to `main`.

---

## ⚠️ Limitations & Future Scope

### Current Limitations
- **Small `8x8` training resolution:** Trained on 1,797 `8x8` UCI optical digit samples, so off-center, skewed, or thin freehand strokes can degrade confidence.
- **Small held-out test set (`360` images):** `4` misclassifications occur on the test set (`98.89%` accuracy), though all `4` are isolated in the `Low (< 0.60)` band.
- **Ephemeral SQLite storage:** On Render's free tier, `DB_PATH` (`instance/digitvision.db`) resets whenever the container redeploys or restarts.
- **No authentication / RBAC:** Single-workspace prototype without reviewer login or audit accounts.

### Future Scope
- 🧠 Upgrade the classifier to a lightweight CNN trained on `28x28` MNIST/EMNIST data.
- 🖼️ Add deskewing, stroke-thickness normalization, and morphological preprocessing before downsampling.
- 🔢 Support multi-digit segmentation for full check amounts or postal codes.
- 🔐 Add user login and role-based access control (Operator vs Admin/Reviewer).
- 🗄️ Replace local ephemeral SQLite with a persistent free-tier hosted database (e.g., **Turso** libSQL or **Neon** Postgres).

---

## 👤 Author

**Adarsha Sigirevu**  
B.Tech CSE (AI & ML), SVCET  
AI Intern at Codec Technologies  

- GitHub: [@adarshmichael](https://github.com/adarshmichael)

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for full details.

<div align="center">

⭐ **If you found DigitVision helpful, please star this repo!** ⭐

</div>
