"""
League of Legends Match Predictor — Final Project
Option 2: Peer-Graded Streamlit App
Premium dark-themed UI with all 8 tasks interactive
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import itertools
import warnings
import io
import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, accuracy_score
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LoL Match Predictor | Final Project",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
#  CUSTOM CSS — DARK LOL THEME
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;700;900&family=Rajdhani:wght@400;500;600;700&display=swap');

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'Rajdhani', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #0d1321 50%, #111827 100%);
        color: #c8aa6e;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0e1a 0%, #091018 100%);
        border-right: 1px solid #c8aa6e44;
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] p {
        color: #c8aa6e !important;
    }

    /* ── Headers ── */
    h1 {
        font-family: 'Cinzel', serif !important;
        color: #c8aa6e !important;
        font-size: 2.2rem !important;
        text-shadow: 0 0 20px #c8aa6e55;
        border-bottom: 2px solid #c8aa6e44;
        padding-bottom: 0.4rem;
    }
    h2 {
        font-family: 'Cinzel', serif !important;
        color: #a78b4f !important;
        font-size: 1.5rem !important;
    }
    h3 {
        color: #85c1e9 !important;
        font-family: 'Rajdhani', sans-serif !important;
        font-size: 1.2rem !important;
    }

    /* ── Metric Cards ── */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #111827 0%, #1a2234 100%);
        border: 1px solid #c8aa6e44;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 15px rgba(200, 170, 110, 0.1);
    }
    [data-testid="metric-container"] label {
        color: #85c1e9 !important;
        font-family: 'Rajdhani', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #c8aa6e !important;
        font-family: 'Cinzel', serif !important;
        font-size: 1.8rem !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #c8aa6e 0%, #a78b4f 100%);
        color: #0a0e1a;
        font-family: 'Rajdhani', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(200, 170, 110, 0.3);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(200, 170, 110, 0.5);
    }

    /* ── Progress bar ── */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #c8aa6e, #85c1e9);
    }

    /* ── Info / Success boxes ── */
    .stAlert {
        background: #111827 !important;
        border-left: 4px solid #c8aa6e !important;
        color: #c8aa6e !important;
    }

    /* ── Custom card ── */
    .lol-card {
        background: linear-gradient(135deg, #111827 0%, #1a2234 100%);
        border: 1px solid #c8aa6e44;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    }
    .lol-badge {
        display: inline-block;
        background: linear-gradient(135deg, #c8aa6e, #a78b4f);
        color: #0a0e1a;
        font-family: 'Cinzel', serif;
        font-weight: 700;
        font-size: 0.8rem;
        padding: 0.2rem 0.8rem;
        border-radius: 20px;
        margin-bottom: 0.5rem;
    }
    .gold-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #c8aa6e, transparent);
        margin: 1.5rem 0;
    }

    /* ── Dataframe ── */
    .dataframe {
        background: #111827 !important;
        color: #c8aa6e !important;
    }

    /* ── Code block ── */
    code, pre {
        background: #0d1321 !important;
        color: #85c1e9 !important;
        border: 1px solid #c8aa6e33 !important;
    }

    /* ── Selectbox ── */
    .stSelectbox > div > div {
        background: #111827 !important;
        color: #c8aa6e !important;
        border-color: #c8aa6e44 !important;
    }

    /* ── Expander ── */
    .streamlit-expanderHeader {
        background: #111827 !important;
        color: #c8aa6e !important;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  MODEL DEFINITION
# ─────────────────────────────────────────────────────────────────────────────
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))

# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING (CACHED)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/rk7VDaPjMp1h5VXS-cUyMg/league-of-legends-data-large.csv"
    return pd.read_csv(url)

@st.cache_data(show_spinner=False)
def preprocess(data):
    X = data.drop("win", axis=1)
    y = data["win"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler      = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_te_scaled = scaler.transform(X_test)

    X_tr_t = torch.tensor(X_tr_scaled, dtype=torch.float32)
    X_te_t = torch.tensor(X_te_scaled,  dtype=torch.float32)
    y_tr_t = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    y_te_t = torch.tensor(y_test.values,  dtype=torch.float32).view(-1, 1)
    return X, y, X_train, X_test, y_train, y_test, X_tr_t, X_te_t, y_tr_t, y_te_t, scaler

# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING (CACHED)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_model(n_features, use_l2=True):
    model     = LogisticRegressionModel(n_features)
    criterion = nn.BCELoss()
    wd        = 0.01 if use_l2 else 0.0
    optimizer = optim.SGD(model.parameters(), lr=0.01, weight_decay=wd)

    data    = load_data()
    *_, X_tr_t, X_te_t, y_tr_t, y_te_t, _ = preprocess(data)

    losses = []
    for epoch in range(1000):
        model.train()
        optimizer.zero_grad()
        out  = model(X_tr_t)
        loss = criterion(out, y_tr_t)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        y_pred_tr = model(X_tr_t)
        y_pred_te = model(X_te_t)

    tr_acc = ((y_pred_tr >= 0.5).float() == y_tr_t).float().mean().item()
    te_acc = ((y_pred_te >= 0.5).float() == y_te_t).float().mean().item()
    return model, losses, tr_acc, te_acc, y_pred_tr, y_pred_te

@st.cache_resource(show_spinner=False)
def tune_learning_rates(n_features):
    data   = load_data()
    *_, X_tr_t, X_te_t, y_tr_t, y_te_t, _ = preprocess(data)
    criterion = nn.BCELoss()
    results   = {}
    for lr in [0.01, 0.05, 0.1]:
        m  = LogisticRegressionModel(n_features)
        op = optim.SGD(m.parameters(), lr=lr)
        for _ in range(100):
            m.train(); op.zero_grad()
            out  = m(X_tr_t)
            loss = criterion(out, y_tr_t)
            loss.backward(); op.step()
        m.eval()
        with torch.no_grad():
            preds = m(X_te_t)
        acc = ((preds >= 0.5).float() == y_te_t).float().mean().item()
        results[lr] = acc
    return results

# ─────────────────────────────────────────────────────────────────────────────
#  MATPLOTLIB THEME
# ─────────────────────────────────────────────────────────────────────────────
def lol_fig(figsize=(10, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0d1321")
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#c8aa6e")
    ax.xaxis.label.set_color("#c8aa6e")
    ax.yaxis.label.set_color("#c8aa6e")
    ax.title.set_color("#c8aa6e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#c8aa6e44")
    return fig, ax

def lol_fig2(figsize=(12, 5)):
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.patch.set_facecolor("#0d1321")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#c8aa6e")
        ax.xaxis.label.set_color("#c8aa6e")
        ax.yaxis.label.set_color("#c8aa6e")
        ax.title.set_color("#c8aa6e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#c8aa6e44")
    return fig, axes

# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <span style='font-family:Cinzel,serif; font-size:1.5rem; color:#c8aa6e;'>⚔️ LoL</span><br>
        <span style='font-family:Cinzel,serif; font-size:0.9rem; color:#a78b4f;'>MATCH PREDICTOR</span>
    </div>
    <div class='gold-divider'></div>
    """, unsafe_allow_html=True)

    page = st.selectbox(
        "Navigate",
        [
            "🏠 Home",
            "📦 Task 1 — Data Loading",
            "🧠 Task 2 — Model Definition",
            "🏋️ Task 3 — Model Training",
            "⚙️ Task 4 — Optimization & Evaluation",
            "📊 Task 5 — Visualization",
            "💾 Task 6 — Save & Load Model",
            "🎛️ Task 7 — Hyperparameter Tuning",
            "🔍 Task 8 — Feature Importance",
        ],
        label_visibility="collapsed"
    )

    st.markdown("<div class='gold-divider'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.75rem; color:#85c1e9; text-align:center;'>
        IBM Skills Network · Final Project<br>
        PyTorch Logistic Regression
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  LOAD DATA GLOBALLY
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("⚔️ Loading League of Legends data..."):
    data = load_data()
    (X, y, X_train, X_test, y_train, y_test,
     X_tr_t, X_te_t, y_tr_t, y_te_t, scaler) = preprocess(data)
    n_features = X_tr_t.shape[1]

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE: HOME
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown("# ⚔️ League of Legends Match Predictor")
    st.markdown("""
    <div class='lol-card'>
        <div class='lol-badge'>FINAL PROJECT</div>
        <p style='color:#d4e6f1; font-size:1.05rem; line-height:1.8;'>
        League of Legends, a popular multiplayer online battle arena (MOBA) game, generates extensive data
        from matches. This project builds a <strong style='color:#c8aa6e;'>Logistic Regression model using PyTorch</strong>
        to predict the outcome of matches — <em>win</em> or <em>loss</em> — from in-game statistics.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Samples", f"{len(data):,}")
    c2.metric("Features", f"{X.shape[1]}")
    c3.metric("Training Set", f"{len(X_train):,}")
    c4.metric("Test Set", f"{len(X_test):,}")

    st.markdown("## 🗺️ Project Roadmap")
    tasks = [
        ("📦", "Task 1", "Data Loading & Preprocessing"),
        ("🧠", "Task 2", "Logistic Regression Model"),
        ("🏋️", "Task 3", "Model Training"),
        ("⚙️", "Task 4", "Optimization & Evaluation"),
        ("📊", "Task 5", "Visualization"),
        ("💾", "Task 6", "Save & Load Model"),
        ("🎛️", "Task 7", "Hyperparameter Tuning"),
        ("🔍", "Task 8", "Feature Importance"),
    ]
    cols = st.columns(4)
    for i, (icon, label, desc) in enumerate(tasks):
        with cols[i % 4]:
            st.markdown(f"""
            <div class='lol-card' style='text-align:center; padding:1rem;'>
                <div style='font-size:2rem;'>{icon}</div>
                <div style='color:#c8aa6e; font-family:Cinzel,serif; font-size:0.85rem;'>{label}</div>
                <div style='color:#85c1e9; font-size:0.8rem;'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("## 📊 Dataset Preview")
    st.dataframe(
        data.head(10).style.set_properties(**{
            'background-color': '#111827',
            'color': '#c8aa6e',
            'border-color': '#c8aa6e44'
        }),
        use_container_width=True
    )

    st.markdown("## 🏆 Class Distribution")
    fig, ax = lol_fig(figsize=(6, 3))
    counts = y.value_counts()
    ax.bar(["Loss (0)", "Win (1)"], counts.values,
           color=["#e74c3c", "#2ecc71"], edgecolor="#c8aa6e44", linewidth=0.8)
    ax.set_title("Target Class Distribution", color="#c8aa6e")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 20, f"{v:,}", ha='center', color='#c8aa6e', fontweight='bold')
    st.pyplot(fig, use_container_width=False)
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE: TASK 1
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📦 Task 1 — Data Loading":
    st.markdown("# 📦 Task 1: Data Loading and Preprocessing")
    st.markdown("""
    <div class='lol-card'>
        <div class='lol-badge'>TASK 1</div>
        <p style='color:#d4e6f1;'>Load the dataset, split into train/test sets (80/20), standardize features using StandardScaler, and convert to PyTorch tensors.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Step 1 — Load Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{data.shape[0]:,}")
    c2.metric("Columns", f"{data.shape[1]}")
    c3.metric("Target Column", "win")

    st.markdown("### Step 2 — Features vs Target")
    st.markdown(f"**Features ({X.shape[1]}):** `{', '.join(X.columns)}`")
    st.markdown(f"**Target:** `win` — binary (0 = Loss, 1 = Win)")

    st.markdown("### Step 3 — Train / Test Split")
    c1, c2 = st.columns(2)
    c1.metric("Training Samples (80%)", f"{len(X_train):,}")
    c2.metric("Test Samples (20%)", f"{len(X_test):,}")

    st.markdown("### Step 4 — Feature Standardization")
    scaled_preview = pd.DataFrame(
        scaler.transform(X_train.head(5)),
        columns=X.columns
    ).round(4)
    st.markdown("*Scaled training features (first 5 rows):*")
    st.dataframe(scaled_preview, use_container_width=True)

    st.markdown("### Step 5 — PyTorch Tensors")
    st.markdown(f"""
    <div class='lol-card'>
        <pre style='color:#85c1e9; background:transparent; border:none;'>
X_train_tensor shape: {X_tr_t.shape}
X_test_tensor  shape: {X_te_t.shape}
y_train_tensor shape: {y_tr_t.shape}
y_test_tensor  shape: {y_te_t.shape}
dtype: torch.float32
        </pre>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0d1321")
    ax.set_facecolor("#111827")
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, ax=ax, cmap='coolwarm',
                linewidths=0.5, linecolor='#0d1321',
                annot=len(X.columns) <= 12, fmt='.2f',
                annot_kws={'size': 8, 'color': '#c8aa6e'})
    ax.set_title("Feature Correlation Matrix", color="#c8aa6e", fontsize=13)
    ax.tick_params(colors='#c8aa6e')
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE: TASK 2
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🧠 Task 2 — Model Definition":
    st.markdown("# 🧠 Task 2: Logistic Regression Model")
    st.markdown("""
    <div class='lol-card'>
        <div class='lol-badge'>TASK 2</div>
        <p style='color:#d4e6f1;'>Define a <code>LogisticRegressionModel</code> class using PyTorch <code>nn.Module</code>, specifying the input dimension, linear layer, and sigmoid activation.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Model Architecture")
    st.code("""
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))

# Initialize
input_dim = X_train.shape[1]          # Number of features
model     = LogisticRegressionModel(input_dim)
criterion = nn.BCELoss()              # Binary Cross-Entropy Loss
optimizer = optim.SGD(model.parameters(), lr=0.01)
""", language="python")

    c1, c2, c3 = st.columns(3)
    c1.metric("Input Dimension", n_features)
    c2.metric("Output Dimension", 1)
    c3.metric("Activation", "Sigmoid")

    st.markdown("### Architecture Diagram")
    st.markdown(f"""
    <div class='lol-card' style='text-align:center; font-family:monospace;'>
        <p style='color:#85c1e9;'>Input Layer&nbsp;&nbsp;&nbsp;&nbsp;→&nbsp;&nbsp;&nbsp;&nbsp;Linear({n_features}→1)&nbsp;&nbsp;&nbsp;&nbsp;→&nbsp;&nbsp;&nbsp;&nbsp;Sigmoid&nbsp;&nbsp;&nbsp;&nbsp;→&nbsp;&nbsp;&nbsp;&nbsp;Output (0–1)</p>
        <p style='color:#c8aa6e44;'>────────────────────────────────────────────────────────</p>
        <p style='color:#2ecc71;'>P(win) ≥ 0.5 → Predicted Win&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;P(win) &lt; 0.5 → Predicted Loss</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Hyperparameters")
    params = {
        "Learning Rate": "0.01",
        "Optimizer": "SGD (Stochastic Gradient Descent)",
        "Loss Function": "BCELoss (Binary Cross-Entropy)",
        "Epochs": "1000",
        "Classification Threshold": "0.5"
    }
    df_params = pd.DataFrame(params.items(), columns=["Parameter", "Value"])
    st.dataframe(df_params, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE: TASK 3
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🏋️ Task 3 — Model Training":
    st.markdown("# 🏋️ Task 3: Model Training")
    st.markdown("""
    <div class='lol-card'>
        <div class='lol-badge'>TASK 3</div>
        <p style='color:#d4e6f1;'>Train for 1000 epochs: forward pass → compute BCELoss → backpropagation → update weights. Evaluate accuracy on train and test sets.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("⚔️ Training model (1000 epochs)..."):
        model, losses, tr_acc, te_acc, y_pred_tr, y_pred_te = train_model(n_features, use_l2=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Training Accuracy", f"{tr_acc*100:.2f}%")
    c2.metric("Test Accuracy", f"{te_acc*100:.2f}%")
    c3.metric("Final Loss", f"{losses[-1]:.4f}")

    st.markdown("### 📉 Training Loss Curve")
    fig, ax = lol_fig(figsize=(10, 4))
    ax.plot(range(len(losses)), losses, color="#c8aa6e", linewidth=1.5, alpha=0.9)
    ax.fill_between(range(len(losses)), losses, alpha=0.15, color="#c8aa6e")
    ax.set_title("BCELoss over 1000 Epochs", color="#c8aa6e")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.15, color="#c8aa6e")
    milestones = [0, 99, 199, 299, 399, 499, 599, 699, 799, 899, 999]
    for m in milestones:
        ax.axvline(x=m, color="#85c1e9", linewidth=0.4, linestyle="--", alpha=0.4)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("### Training Log (every 100 epochs)")
    log_data = [(f"Epoch {(i+1)*100}", f"{losses[(i+1)*100-1]:.4f}") for i in range(10)]
    df_log = pd.DataFrame(log_data, columns=["Epoch", "Loss"])
    st.dataframe(df_log, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE: TASK 4
# ─────────────────────────────────────────────────────────────────────────────
elif page == "⚙️ Task 4 — Optimization & Evaluation":
    st.markdown("# ⚙️ Task 4: Model Optimization & Evaluation")
    st.markdown("""
    <div class='lol-card'>
        <div class='lol-badge'>TASK 4</div>
        <p style='color:#d4e6f1;'>Apply <strong style='color:#c8aa6e;'>L2 Regularization</strong> (via <code>weight_decay=0.01</code> in SGD optimizer) to prevent overfitting. Retrain and compare performance.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("🔄 Training base model..."):
        base_model, base_losses, base_tr, base_te, _, _ = train_model(n_features, use_l2=False)
    with st.spinner("🔄 Training L2-regularized model..."):
        l2_model, l2_losses, l2_tr, l2_te, _, _ = train_model(n_features, use_l2=True)

    st.markdown("### Model Comparison")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Base Train Acc", f"{base_tr*100:.2f}%")
    c2.metric("Base Test Acc", f"{base_te*100:.2f}%")
    c3.metric("L2 Train Acc", f"{l2_tr*100:.2f}%")
    c4.metric("L2 Test Acc", f"{l2_te*100:.2f}%")

    st.markdown("### Loss Comparison: Base vs L2")
    fig, ax = lol_fig(figsize=(10, 4))
    ax.plot(base_losses, color="#e74c3c", linewidth=1.5, label="Base Model", alpha=0.85)
    ax.plot(l2_losses, color="#2ecc71", linewidth=1.5, label="L2 Model (weight_decay=0.01)", alpha=0.85)
    ax.set_title("Training Loss: Base vs L2-Regularized", color="#c8aa6e")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCELoss")
    ax.grid(alpha=0.15, color="#c8aa6e")
    ax.legend(facecolor="#111827", edgecolor="#c8aa6e44", labelcolor="#c8aa6e")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("### About L2 Regularization")
    st.markdown("""
    <div class='lol-card'>
        <p style='color:#d4e6f1;'>
        <strong style='color:#c8aa6e;'>weight_decay</strong> adds a penalty proportional to the square of model weights to the loss function:
        </p>
        <pre style='color:#85c1e9;'>optimizer = optim.SGD(model.parameters(), lr=0.01, weight_decay=0.01)</pre>
        <p style='color:#d4e6f1;'>This prevents large weights and reduces overfitting, encouraging simpler decision boundaries.</p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE: TASK 5
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Task 5 — Visualization":
    st.markdown("# 📊 Task 5: Visualization & Interpretation")
    st.markdown("""
    <div class='lol-card'>
        <div class='lol-badge'>TASK 5</div>
        <p style='color:#d4e6f1;'>Visualize model performance using a <strong style='color:#c8aa6e;'>Confusion Matrix</strong> and <strong style='color:#c8aa6e;'>ROC Curve</strong>. Generate a Classification Report.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Evaluating model..."):
        model, _, _, te_acc, _, y_pred_te = train_model(n_features, use_l2=True)

    y_pred_labels = (y_pred_te >= 0.5).float().numpy()
    y_test_np     = y_te_t.numpy()

    cm = confusion_matrix(y_test_np, y_pred_labels)
    fpr, tpr, _ = roc_curve(y_test_np, y_pred_te.numpy())
    roc_auc     = auc(fpr, tpr)

    fig, axes = lol_fig2(figsize=(12, 5))

    # Confusion Matrix
    im = axes[0].imshow(cm, cmap=plt.cm.Blues, interpolation='nearest')
    axes[0].set_title("Confusion Matrix", color="#c8aa6e", fontsize=13)
    plt.colorbar(im, ax=axes[0])
    axes[0].set_xticks([0, 1]); axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Loss", "Win"], color="#c8aa6e")
    axes[0].set_yticklabels(["Loss", "Win"], color="#c8aa6e")
    thresh = cm.max() / 2
    for i, j in itertools.product(range(2), range(2)):
        axes[0].text(j, i, cm[i, j], ha='center', va='center', fontsize=22, fontweight='bold',
                     color='white' if cm[i, j] > thresh else '#c8aa6e')
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    # ROC Curve
    axes[1].plot(fpr, tpr, color='#c8aa6e', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
    axes[1].plot([0, 1], [0, 1], color='#85c1e9', lw=1.5, linestyle='--', label='Random')
    axes[1].set_xlim([0, 1]); axes[1].set_ylim([0, 1.05])
    axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve", color="#c8aa6e", fontsize=13)
    axes[1].legend(facecolor="#111827", edgecolor="#c8aa6e44", labelcolor="#c8aa6e")
    axes[1].grid(alpha=0.15)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    c1, c2, c3, c4 = st.columns(4)
    tn, fp, fn, tp = cm.ravel()
    c1.metric("True Positives", int(tp))
    c2.metric("True Negatives", int(tn))
    c3.metric("False Positives", int(fp))
    c4.metric("False Negatives", int(fn))

    st.markdown("### 📋 Classification Report")
    report = classification_report(y_test_np, y_pred_labels, target_names=["Loss", "Win"])
    st.code(report, language="text")

    st.metric("ROC AUC Score", f"{roc_auc:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE: TASK 6
# ─────────────────────────────────────────────────────────────────────────────
elif page == "💾 Task 6 — Save & Load Model":
    st.markdown("# 💾 Task 6: Model Saving and Loading")
    st.markdown("""
    <div class='lol-card'>
        <div class='lol-badge'>TASK 6</div>
        <p style='color:#d4e6f1;'>Persist the trained model using <code>torch.save()</code> and reload it with <code>torch.load()</code>. Verify the loaded model retains its performance.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Training model..."):
        model, _, _, te_acc, _, _ = train_model(n_features, use_l2=True)

    model_path = os.path.join(os.path.dirname(__file__), "lol_model.pth")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 💾 Save Model")
        st.code("""torch.save(model.state_dict(), 'lol_model.pth')""", language="python")
        if st.button("💾 Save Model Now"):
            torch.save(model.state_dict(), model_path)
            size_kb = os.path.getsize(model_path) / 1024
            st.success(f"✅ Model saved! File size: {size_kb:.2f} KB")
            st.metric("Saved file", "lol_model.pth")

    with col2:
        st.markdown("### 📂 Load Model")
        st.code("""
loaded_model = LogisticRegressionModel(input_dim)
loaded_model.load_state_dict(torch.load('lol_model.pth'))
loaded_model.eval()
""", language="python")
        if st.button("📂 Load & Evaluate Model"):
            if os.path.exists(model_path):
                loaded = LogisticRegressionModel(n_features)
                loaded.load_state_dict(torch.load(model_path, weights_only=True))
                loaded.eval()
                with torch.no_grad():
                    preds   = loaded(X_te_t)
                    loaded_acc = ((preds >= 0.5).float() == y_te_t).float().mean().item()
                st.success(f"✅ Loaded model accuracy: **{loaded_acc*100:.2f}%**")
                match = "✅ Performance retained!" if abs(loaded_acc - te_acc) < 1e-4 else "⚠️ Small deviation detected"
                st.info(match)
            else:
                st.warning("⚠️ No saved model found. Save the model first.")

    st.markdown("### How it works")
    st.markdown("""
    <div class='lol-card'>
        <p style='color:#d4e6f1;'>
        <code>model.state_dict()</code> returns a dictionary mapping layer names to tensors.<br>
        Saving only the <strong style='color:#c8aa6e;'>state dict</strong> (not the entire model object) is preferred — it's more portable and avoids Python version issues.<br><br>
        <code>torch.load()</code> deserialized the state dict, and <code>model.load_state_dict()</code> populates a fresh model instance with the saved weights.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE: TASK 7
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🎛️ Task 7 — Hyperparameter Tuning":
    st.markdown("# 🎛️ Task 7: Hyperparameter Tuning")
    st.markdown("""
    <div class='lol-card'>
        <div class='lol-badge'>TASK 7</div>
        <p style='color:#d4e6f1;'>Test learning rates <code>[0.01, 0.05, 0.1]</code> over 100 epochs each. Identify the rate that yields the best test accuracy.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("🎛️ Tuning learning rates..."):
        lr_results = tune_learning_rates(n_features)

    best_lr  = max(lr_results, key=lr_results.get)
    best_acc = lr_results[best_lr]

    st.markdown("### Results")
    c1, c2, c3, c4 = st.columns(4)
    cols_lr = [c1, c2, c3]
    for i, (lr, acc) in enumerate(lr_results.items()):
        marker = " 🏆" if lr == best_lr else ""
        cols_lr[i].metric(f"LR = {lr}{marker}", f"{acc*100:.2f}%")
    c4.metric("Best LR", best_lr)

    st.markdown("### Learning Rate Comparison")
    fig, ax = lol_fig(figsize=(8, 4))
    colors  = ["#2ecc71" if lr == best_lr else "#3498db" for lr in lr_results]
    bars = ax.bar(
        [str(lr) for lr in lr_results],
        [v * 100 for v in lr_results.values()],
        color=colors, edgecolor="#c8aa6e", linewidth=0.8, width=0.5
    )
    ax.set_title("Test Accuracy by Learning Rate", color="#c8aa6e", fontsize=13)
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim([min(lr_results.values())*100 - 3, 101])
    for bar, (lr, acc) in zip(bars, lr_results.items()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f"{acc*100:.2f}%", ha='center', va='bottom',
                color='#c8aa6e', fontweight='bold', fontsize=11)
    legend_patches = [
        mpatches.Patch(color='#2ecc71', label='Best LR'),
        mpatches.Patch(color='#3498db', label='Other LR')
    ]
    ax.legend(handles=legend_patches, facecolor="#111827",
              edgecolor="#c8aa6e44", labelcolor="#c8aa6e")
    ax.grid(axis='y', alpha=0.2, color='#c8aa6e')
    st.pyplot(fig, use_container_width=False)
    plt.close()

    st.markdown(f"""
    <div class='lol-card'>
        <p style='color:#2ecc71; font-size:1.1rem; font-weight:700;'>
            🏆 Best Learning Rate: <code>{best_lr}</code> → Test Accuracy: <code>{best_acc*100:.2f}%</code>
        </p>
        <p style='color:#d4e6f1;'>A higher learning rate can converge faster but risks overshooting the minimum. A lower rate is more stable but slower to converge. The optimal rate balances speed and stability.</p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE: TASK 8
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔍 Task 8 — Feature Importance":
    st.markdown("# 🔍 Task 8: Feature Importance")
    st.markdown("""
    <div class='lol-card'>
        <div class='lol-badge'>TASK 8</div>
        <p style='color:#d4e6f1;'>Extract model weights from the linear layer and visualize them — larger absolute values indicate more influential features. Positive weights predict <em>Win</em>, negative predict <em>Loss</em>.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Extracting feature importance..."):
        model, _, _, _, _, _ = train_model(n_features, use_l2=True)

    weights  = model.linear.weight.data.numpy().flatten()
    features = X.columns

    feature_importance = pd.DataFrame({
        "Feature":    features,
        "Importance": weights,
        "Abs Weight": np.abs(weights)
    }).sort_values("Abs Weight", ascending=False).reset_index(drop=True)
    feature_importance["Direction"] = feature_importance["Importance"].apply(
        lambda w: "✅ Win" if w >= 0 else "❌ Loss"
    )

    st.markdown("### Feature Importance Table")
    st.dataframe(
        feature_importance[["Feature", "Importance", "Direction"]].style
        .background_gradient(subset=["Importance"], cmap="RdYlGn")
        .format({"Importance": "{:.4f}"}),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Feature Importance Bar Chart")
    fig, ax = lol_fig(figsize=(10, max(5, len(features) * 0.45)))
    colors = ["#2ecc71" if w >= 0 else "#e74c3c" for w in feature_importance["Importance"]]
    ax.barh(
        feature_importance["Feature"],
        feature_importance["Importance"],
        color=colors, edgecolor="#c8aa6e44", linewidth=0.6
    )
    ax.axvline(x=0, color="#c8aa6e", linewidth=1.2, linestyle="--", alpha=0.8)
    ax.set_title("Logistic Regression — Feature Weights", color="#c8aa6e", fontsize=13)
    ax.set_xlabel("Weight (Importance Value)")
    legend_patches = [
        mpatches.Patch(color='#2ecc71', label='→ Win (positive)'),
        mpatches.Patch(color='#e74c3c', label='→ Loss (negative)')
    ]
    ax.legend(handles=legend_patches, facecolor="#111827",
              edgecolor="#c8aa6e44", labelcolor="#c8aa6e", loc='lower right')
    ax.grid(axis='x', alpha=0.15, color='#c8aa6e')
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    top3_pos = feature_importance[feature_importance["Importance"] > 0].head(3)
    top3_neg = feature_importance[feature_importance["Importance"] < 0].tail(3)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 🏆 Top Win Predictors")
        for _, row in top3_pos.iterrows():
            st.markdown(f"**{row['Feature']}** — `{row['Importance']:.4f}`")
    with c2:
        st.markdown("### 📉 Top Loss Predictors")
        for _, row in top3_neg.iterrows():
            st.markdown(f"**{row['Feature']}** — `{row['Importance']:.4f}`")
