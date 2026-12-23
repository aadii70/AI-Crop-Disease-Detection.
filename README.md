# AI-Based Crop Disease Detection System

Detect crop leaf diseases from a photo and get practical, multilingual (English, Hindi,
Marathi) disease information. The project compares three trained models — a **Custom CNN**,
**MobileNetV2** and **EfficientNetB0** — on real PlantVillage leaf images, selects the best
model from validation and test results, and serves it through a FastAPI backend and a
React frontend.

> This is decision support software. It is not a replacement for a local agricultural
> extension officer. Always confirm a diagnosis before using any pesticide.

---

## Features

- **Real predictions only.** The backend loads a trained `.keras` model and returns real
  model probabilities. There are no random or fake predictions. If no trained model exists,
  the API returns HTTP 503.
- **Three models compared:** Custom CNN (from scratch), MobileNetV2 and EfficientNetB0
  (ImageNet transfer learning + fine-tuning).
- **Full evaluation:** accuracy, top-3 accuracy, macro/weighted precision, recall, F1,
  per-class metrics, confusion matrix and training curves.
- **Best-model selection** from validation accuracy and held-out test results
  (`0.4 × val accuracy + 0.4 × test accuracy + 0.2 × test F1-macro`).
- **Uncertain-result warnings.** Low confidence, look-alike predictions, blurry, dark or
  bright images, and unsupported files produce warnings instead of a confident diagnosis.
- **Disease knowledge base** with description, symptoms, causes, severity, prevention,
  organic treatment, chemical treatment (no dosage instructions) and fertilizer advice.
- **English / Hindi / Marathi** UI, disease details and PDF reports.
- **Prediction history** in SQLite, dashboard statistics from real history, and PDF reports.
- **Two-image comparison** of two leaf photos.
- **Optional Firebase Authentication** (email/password). Without Firebase settings the app
  runs in local mode with no login.
- **Mobile-responsive** React UI with camera capture on phones.

---

## Project structure

```
.
├── dataset/                  # Created locally, not committed (see .gitignore)
│   ├── raw/plantvillage/color/<Class>/   # PlantVillage colour images
│   ├── train/ validation/ test/           # 70 / 15 / 15 split, crop/disease class folders
│   └── manifests/            # manifest.csv + enriched reference metadata
├── models/
│   ├── cnn_model/            # model.keras, class_names.json, metrics.json, curves
│   ├── mobilenet_model/
│   ├── efficientnet_model/
│   └── best_model/           # copy of the selected best model
├── training/
│   ├── data.py               # dataset loading and augmentation
│   ├── models.py             # the three architectures
│   ├── train.py              # training (frozen head stage + fine-tune stage)
│   ├── evaluate.py           # metrics, confusion matrix, per-class CSV
│   ├── select_best.py        # comparison table and best model selection
│   ├── hpo.py                # optional small hyperparameter search
│   └── utils.py              # metrics, plots, JSON helpers
├── notebooks/model_training.ipynb
├── scripts/
│   ├── download_dataset.py   # downloads PlantVillage colour images
│   ├── prepare_dataset.py    # validate, remove duplicates, split, copy
│   ├── build_disease_kb.py   # builds data/diseases.json from data/kb/*
│   └── download_images.py    # links supplied metadata rows to real images
├── data/
│   ├── kb/                   # knowledge base source files (EN + HI + MR)
│   ├── diseases.json         # generated knowledge base
│   └── reference/            # the supplied reference CSV files (metadata only)
├── backend/
│   ├── app.py                # FastAPI app (also serves frontend/dist when built)
│   ├── prediction.py         # model loading and prediction
│   ├── preprocessing.py      # image validation, quality checks
│   ├── disease_info.py       # knowledge base access + localization
│   ├── report.py             # PDF reports (ReportLab)
│   ├── database.py           # SQLite history and dashboard stats
│   ├── auth.py               # local mode / optional Firebase mode
│   └── routes/               # health, predict, diseases, crops, history, model_performance
├── frontend/                 # React + Vite UI (Detect, Compare, Dashboard, History, Diseases, Model)
├── reports/                  # real evaluation reports, figures, comparison tables
├── tests/                    # API tests (pytest)
├── requirements.txt
└── .env.example
```

---

## Dataset

### What is used for training

Training uses **real PlantVillage leaf images** — the `mohanty/PlantVillage` dataset on
Hugging Face (colour images, 38 classes, 14 crops, CC BY-SA 3.0). The 38 classes include
12 healthy and 26 diseased classes across Apple, Blueberry, Cherry, Corn (maize), Grape,
Orange, Peach, Pepper (bell), Potato, Raspberry, Soybean, Squash, Strawberry and Tomato.

The reference files supplied for this project (`data/reference/*.csv`) are **metadata
only**:

- `fruit_disease_metadata_10000.csv` — 10,000 rows marked *"Synthetic prototype metadata;
  not a verified field observation"* and with an empty `image_path`.
- `crop_disease_metadata_10000.csv` — a Markdown table with synthetic prototype rows and an
  empty `image_path`.
- `maharashtra_fruits_diseases_50plus.csv` and `pesticide_recommendations.csv` — short
  reference tables (general guidance, no dosage).

They contain no leaf images and are **not** used as training data. `scripts/download_images.py`
links their rows to real PlantVillage images of the same class for traceability
(`dataset/manifests/`).

### Download and prepare

```bash
# 1. Download PlantVillage colour images (~2 GB) to dataset/raw/plantvillage/color
python scripts/download_dataset.py

# 2. Validate images, remove corrupt files and exact duplicates, cap per class,
#    and create a stratified 70 / 15 / 15 train / validation / test split.
#    --max-per-class 120 keeps CPU training practical (~4,560 images).
#    Use --max-per-class 0 for the full dataset (~54,000 images).
python scripts/prepare_dataset.py --max-per-class 120 --clean

# 3. (Optional) Link the supplied reference metadata to real images
python scripts/download_images.py
```

`scripts/prepare_dataset.py` checks every image, removes exact MD5 duplicates, samples at
most N images per class, and copies files into `dataset/{train,validation,test}/<Class>/`.
It writes `dataset/manifests/manifest.csv` and `reports/dataset_stats.json`.

---

## Training and evaluation

From the project root, with the Python environment from `requirements.txt`:

```bash
# Train (epochs are for the frozen-head stage; fine-tune epochs for transfer models)
python -m training.train --architecture cnn --epochs 5 --batch-size 32
python -m training.train --architecture mobilenet --epochs 3 --fine-tune-epochs 1
python -m training.train --architecture efficientnet --epochs 2 --fine-tune-epochs 1

# Evaluate on the held-out test split
python -m training.evaluate --architecture cnn --split test
python -m training.evaluate --architecture mobilenet --split test
python -m training.evaluate --architecture efficientnet --split test

# Rank models and copy the winner to models/best_model/
python -m training.select_best
```

What the training script does:

1. Loads `dataset/train`, `dataset/validation`, `dataset/test` with augmentation on the
   training split only (random flip, rotation, zoom, shift, brightness, contrast).
2. For MobileNetV2 / EfficientNetB0: freezes the ImageNet backbone and trains the new
   classification head, then unfreezes the last 20 backbone layers and fine-tunes with a
   lower learning rate (1e-4). BatchNorm layers stay frozen during fine-tuning.
3. Evaluates on the test split and saves the model, class names, history, curves and
   metrics to `models/<arch>_model/` and `reports/<arch>/`.

Optional small hyperparameter search (CPU-friendly, random search over learning rate,
dropout and fine-tune depth):

```bash
python -m training.hpo --architecture mobilenet --trials 3 --epochs 2 --fine-tune-epochs 1
```

All models take float images in **[0, 255]** with shape `224×224×3`. Each model contains
its own rescaling/normalization layers, so the backend sends the same input to every model.

---

## Evaluation results

All numbers below are measured on the held-out **test split** (684 images, 18 per class,
38 classes) from the prepared subset. Training ran on **CPU only** with seed 42.

### Setup

- Dataset subset: at most **120 images per class** (`prepare_dataset.py --max-per-class 120`):
  3,192 train / 684 validation / 684 test images.
- The Custom CNN trained from scratch for 5 epochs. MobileNetV2 trained 3 epochs with a
  frozen backbone + 1 fine-tune epoch. EfficientNetB0 trained 2 epochs + 1 fine-tune epoch.
- Input: 224×224 RGB, float images in [0, 255]; each model has its own rescaling layers.

### Model comparison

| Model | Trainable params | Epochs | Best val acc | Test acc | Top-3 acc | Precision (macro) | Recall (macro) | F1 (macro) | Train time | Selection score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 464,454 | 5 | 0.4386 | 0.4547 | 0.7325 | 0.5149 | 0.4547 | 0.4239 | 1,985 s | 0.4421 |
| MobileNetV2 | 1,243,558 | 4 | 0.8377 | 0.8406 | 0.9576 | 0.8730 | 0.8406 | 0.8332 | 494 s | 0.8380 |
| **EfficientNetB0 (selected)** | 1,391,446 | 3 | 0.8377 | **0.8538** | 0.9576 | 0.8745 | 0.8538 | 0.8502 | 500 s | **0.8466** |

Selection score = `0.4 × best val accuracy + 0.4 × test accuracy + 0.2 × test F1-macro`.

**Selected model: EfficientNetB0** (`models/best_model/`). The API loads this model by
default when `ACTIVE_MODEL=best`.

### Notes and limits

- These results use a **120-image-per-class subset** for CPU training, not the full
  54,000-image PlantVillage set. Expect different numbers on the full data.
- Training used a single seed and few epochs. No repeated runs were done.
- The Custom CNN trained from scratch is weak on fine-grained classes. The two transfer
  models are much stronger.
- Full reports are in `reports/`: `model_comparison.csv`, `<arch>/metrics.json`,
  `<arch>/per_class_metrics.csv`, `<arch>/classification_report.csv`,
  `<arch>/test_predictions.csv`, confusion matrices and `figures/*_training_curves.png`.

### Reproduce

```bash
python scripts/prepare_dataset.py --max-per-class 120 --clean
python -m training.train --architecture cnn --epochs 5 --batch-size 32
python -m training.train --architecture mobilenet --epochs 3 --fine-tune-epochs 1 --batch-size 32
python -m training.train --architecture efficientnet --epochs 2 --fine-tune-epochs 1 --batch-size 32
python -m training.evaluate --architecture cnn --split test
python -m training.evaluate --architecture mobilenet --split test
python -m training.evaluate --architecture efficientnet --split test
python -m training.select_best
```

---

## Run the app locally

### 1. Backend (FastAPI)

```bash
# Windows (Git Bash / PowerShell) or Linux / macOS
python -m pip install -r requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

- API docs (Swagger): http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/api/health
- If `frontend/dist` exists, the backend also serves the UI at http://127.0.0.1:8000/

Copy `.env.example` to `.env` to change limits, thresholds or to enable Firebase. Never
commit `.env`.

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev          # http://127.0.0.1:5173 (proxies /api to http://127.0.0.1:8000)
```

To serve the UI from the backend instead (single server):

```bash
cd frontend
npm run build        # writes frontend/dist
# then start uvicorn again and open http://127.0.0.1:8000/
```

### 3. Tests

```bash
python -m pytest tests -q
```

Prediction tests use a real test-split image and are skipped when no trained model exists.

### VS Code

1. Open the project folder in VS Code.
2. Create a Python environment and install requirements:
   `python -m venv .venv`, then `.venv\Scripts\activate` (Windows) or
   `source .venv/bin/activate`, then `pip install -r requirements.txt`.
3. Select the `.venv` interpreter (`Ctrl+Shift+P` → *Python: Select Interpreter*).
4. Open a terminal and start the API: `uvicorn backend.app:app --host 127.0.0.1 --port 8000`.
5. In a second terminal: `cd frontend`, `npm install`, `npm run dev`, then open
   http://127.0.0.1:5173.
6. Optional: open `notebooks/model_training.ipynb` and select the `.venv` kernel to run the
   training steps interactively.
7. For debugging, use the VS Code Run and Debug panel with a FastAPI or Python configuration
   and module `uvicorn` with arguments `backend.app:app --host 127.0.0.1 --port 8000`.

---

## API reference

Base path: `/api`

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service status, model readiness, class/crop counts, auth mode |
| GET | `/config` | Public client config (languages, thresholds, auth mode) |
| POST | `/predict` | Upload a leaf image (`file`), optional `lang` (en/hi/mr), `top_k` (1–5) |
| POST | `/compare` | Upload two images (`file_a`, `file_b`) and compare results |
| GET | `/crops?lang=` | Supported crops with class lists |
| GET | `/diseases?lang=&crop=&include_healthy=` | Disease list |
| GET | `/diseases/{class_name}?lang=` | Full disease information |
| GET | `/history?limit=&offset=&status=` | Prediction history (per user) |
| GET | `/history/{id}` | One prediction with localized disease info |
| GET | `/history/{id}/image` | Stored leaf image |
| GET | `/history/{id}/report.pdf?lang=` | PDF report (Devanagari font if available) |
| GET | `/dashboard` | Counts, averages and distribution from real history |
| GET | `/model-performance?architecture=` | Real evaluation metrics, per-class table, confusion matrix |
| GET | `/model-performance/figure/{name}.png` | Training curves / confusion matrix image |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -F "file=@dataset/test/Tomato___Late_blight/<image>.JPG" -F "lang=en" -F "top_k=3"
```

The response contains `status` (`healthy` / `diseased` / `uncertain`), crop, disease,
confidence, top predictions, warnings, model information, image quality checks, history ID
and PDF report URL. Prediction is rejected with a clear error for unsupported, corrupt or
too-small images.

---

## Multilingual support

- UI strings: `frontend/src/i18n.js` (English, Hindi, Marathi).
- Disease details: `data/kb/part*.json` → `data/diseases.json`. Each class has English
  fields plus Hindi (`hi`) and Marathi (`mr`) crop, disease, description and symptoms.
  Missing translations fall back to English and are reported in `fallback_fields`.
- PDF: ReportLab uses the Windows `Nirmala.ttf` font (or a Noto/Lohit Devanagari font on
  Linux) for Hindi/Marathi. If no Devanagari font is found, the PDF falls back to English.

Rebuild the knowledge base after editing `data/kb/*.json`:

```bash
python scripts/build_disease_kb.py --check
python scripts/build_disease_kb.py
```

---

## Optional Firebase Authentication

Local mode is the default (no login; history is tagged `local-user`). To enable Firebase:

1. Create a Firebase project and enable **Authentication → Email/Password**.
2. Download the service account JSON and save it **outside the repository**.
3. Put these values in `.env` (never commit them):

```
FIREBASE_CREDENTIALS_PATH=C:/path/outside/repo/serviceAccount.json
FIREBASE_PROJECT_ID=your-project-id
FIREBASE_API_KEY=...
FIREBASE_AUTH_DOMAIN=your-project.firebaseapp.com
FIREBASE_APP_ID=...
FIREBASE_WEB_PROJECT_ID=your-project-id
```

The frontend then shows a sign-in form and sends `Authorization: Bearer <id-token>` to the
API; the backend verifies the token with Firebase Admin SDK.

---

## Safety and limits

- Predictions are only for the 38 trained PlantVillage classes. Other crops, other diseases
  and non-leaf images are out of scope. Low-confidence results return an *uncertain*
  warning instead of a diagnosis.
- Chemical treatment entries name example active ingredients only. They are **not** dosage
  recommendations. Always read and follow the product label and local rules.
- The supplied metadata CSVs are synthetic prototype data and are not used for training.
- Real accuracy depends on the image (single leaf, sharp, well lit) and the crop. Check the
  evaluation section above for measured numbers.

## Model storage (Git LFS)

Trained `.keras` models are stored with **Git LFS** (`.gitattributes`). After cloning:

```bash
git lfs install
git lfs pull
```

Dataset images, uploaded leaf photos, the SQLite database and `.env` are not committed.

## Credits

- PlantVillage dataset: Hughes & Salathé (2015), `mohanty/PlantVillage`, CC BY-SA 3.0.
- Transfer-learning backbones: MobileNetV2 (Sandler et al., 2018) and EfficientNet
  (Tan & Le, 2019) via `tf.keras.applications`.
