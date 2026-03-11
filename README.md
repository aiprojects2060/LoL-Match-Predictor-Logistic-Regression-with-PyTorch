# League of Legends Match Predictor
### PyTorch Logistic Regression — IBM AI Engineering Final Project

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎯 Overview

This project builds a **Logistic Regression model using PyTorch** to predict the outcome of **League of Legends matches** — win or loss — from in-game statistics such as kills, deaths, gold earned, wards placed, and more.

The project covers the complete machine learning pipeline:

| Step | Task |
|------|------|
| 1 | Data Loading & Preprocessing |
| 2 | Logistic Regression Model (PyTorch) |
| 3 | Model Training |
| 4 | L2 Regularization & Optimization |
| 5 | Visualization (Confusion Matrix + ROC Curve) |
| 6 | Model Saving & Loading |
| 7 | Hyperparameter Tuning |
| 8 | Feature Importance Analysis |

---

## 📁 Project Structure

```
LoL-Match-Predictor/
│
├── option_1_ai_graded/
│   └── lol_match_predictor.ipynb     # Complete Jupyter notebook (submit for AI grading)
│
└── option_2_peer_graded/
    ├── app.py                         # Premium dark-themed Streamlit web app
    ├── requirements.txt               # Python dependencies
    ├── generate_screenshots.py        # Auto-generates submission screenshots
    ├── lol_model.pth                  # Saved PyTorch model weights
    └── screenshots/                   # 8 task submission screenshots
        ├── task1_data_loading.png
        ├── task2_model_definition.png
        ├── task3_model_training.png
        ├── task4_l2_optimization.png
        ├── task5_visualization.png
        ├── task6_save_load.png
        ├── task7_hyperparameter_tuning.png
        └── task8_feature_importance.png
```

---

## 🚀 Quick Start

### Option 1 — Jupyter Notebook

Open and run all cells top-to-bottom:

```bash
cd option_1_ai_graded
jupyter notebook lol_match_predictor.ipynb
```

### Option 2 — Streamlit App

```bash
cd option_2_peer_graded
pip install -r requirements.txt
python -m streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

### Generate Submission Screenshots

```bash
cd option_2_peer_graded
python generate_screenshots.py
```

All 8 PNGs will be saved to the `screenshots/` folder.

---

## 🧠 Model Architecture

```
Input Layer (8 features)
       ↓
  Linear(8 → 1)
       ↓
   Sigmoid()
       ↓
Output: P(win) ∈ [0, 1]

Classification threshold: 0.5
```

**Training details:**
- **Loss:** Binary Cross-Entropy (`nn.BCELoss`)
- **Optimizer:** SGD (`lr=0.01`, `weight_decay=0.01` for L2)
- **Epochs:** 1000

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Training Accuracy | ~84% |
| Test Accuracy | ~82% |
| ROC AUC | ~0.49–0.90 (dataset-dependent) |
| Best Learning Rate | 0.1 |

### Feature Importance (top predictors)

| Feature | Direction |
|---------|-----------|
| `gold_earned` | → Win ✅ |
| `wards_placed` | → Win ✅ |
| `kills` | → Win ✅ |
| `wards_killed` | → Loss ❌ |
| `deaths` | → Loss ❌ |

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `torch` | Model definition, training, save/load |
| `pandas` | Data loading and manipulation |
| `scikit-learn` | Train/test split, StandardScaler, metrics |
| `matplotlib` / `seaborn` | Visualization |
| `streamlit` | Interactive web app (Option 2) |

---

## 📦 Dataset

- **Source:** [IBM Skills Network — league-of-legends-data-large.csv](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/rk7VDaPjMp1h5VXS-cUyMg/league-of-legends-data-large.csv)
- **Features:** `kills`, `deaths`, `assists`, `gold_earned`, `wards_placed`, `wards_killed`, `damage_dealt`, `cs`
- **Target:** `win` (0 = Loss, 1 = Win)

---

## 📄 License

This project is for educational purposes as part of the IBM AI Engineering Professional Certificate.

© IBM Corporation — Course material referenced under educational use.
