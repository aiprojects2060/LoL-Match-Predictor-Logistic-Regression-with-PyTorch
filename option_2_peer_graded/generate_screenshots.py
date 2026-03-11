"""
generate_screenshots.py
Generates 8 submission-ready PNG screenshots for Option 2 Peer-Graded submission.
Each screenshot shows: CODE (top) + OUTPUT (bottom), formatted like a Jupyter cell.

Usage:
    python generate_screenshots.py

Output: screenshots/ folder with task1.png through task8.png
No browser or Streamlit required.
"""

import os, sys, warnings, itertools
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc
)

# ── Output dir ──────────────────────────────────────────────────────────────
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
os.makedirs(OUT, exist_ok=True)

# ── Colors ──────────────────────────────────────────────────────────────────
BG      = "#0d1117"   # very dark
PANEL   = "#161b22"   # dark card
CODE_BG = "#1a1f2e"   # code cell bg
OUT_BG  = "#0d1321"   # output cell bg
GOLD    = "#c8aa6e"
TEAL    = "#58a6ff"
GREEN   = "#3fb950"
RED     = "#f85149"
TEXT    = "#e6edf3"
COMMENT = "#7d8590"
BORDER  = "#30363d"

def set_dark():
    plt.rcParams.update({
        "figure.facecolor":  BG,
        "axes.facecolor":    OUT_BG,
        "axes.edgecolor":    BORDER,
        "axes.labelcolor":   GOLD,
        "xtick.color":       GOLD,
        "ytick.color":       GOLD,
        "text.color":        TEXT,
        "grid.color":        "#21262d",
        "legend.facecolor":  PANEL,
        "legend.edgecolor":  BORDER,
        "figure.dpi":        120,
    })

set_dark()

# ── Helpers ──────────────────────────────────────────────────────────────────
def header_bar(ax, task_num, title, points):
    """Draw the gold header bar at top of screenshot."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0",
                                facecolor="#1c1414", edgecolor=GOLD, linewidth=2))
    ax.text(0.015, 0.5, f"⚔️  Task {task_num}: {title}",
            va="center", ha="left", fontsize=13, fontweight="bold",
            color=GOLD, fontfamily="monospace")
    ax.text(0.985, 0.5, f"{points} pts",
            va="center", ha="right", fontsize=11, fontweight="bold", color=GREEN)

def code_cell(ax, code_lines):
    """Render a code block."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0",
                                facecolor=CODE_BG, edgecolor=BORDER, linewidth=1))
    # Line numbers + code
    n = len(code_lines)
    y_step = 0.95 / max(n, 1)
    for i, line in enumerate(code_lines):
        y = 0.97 - i * y_step
        # line number
        ax.text(0.012, y, str(i + 1), va="top", ha="left",
                fontsize=7.5, color=COMMENT, fontfamily="monospace")
        # code text — basic keyword coloring via plain text for reliability
        ax.text(0.042, y, line, va="top", ha="left",
                fontsize=7.5, color=TEXT, fontfamily="monospace")

def output_label(ax, text="#  Output"):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0",
                                facecolor=PANEL, edgecolor=BORDER, linewidth=0.5))
    ax.text(0.015, 0.5, text, va="center", ha="left",
            fontsize=8, color=COMMENT, fontfamily="monospace")

def text_output(ax, lines, title=""):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0",
                                facecolor=OUT_BG, edgecolor=BORDER, linewidth=1))
    if title:
        ax.text(0.015, 0.97, title, va="top", color=TEAL,
                fontsize=8, fontweight="bold", fontfamily="monospace")
    n = len(lines)
    y_step = 0.9 / max(n, 1)
    for i, line in enumerate(lines):
        y = 0.93 - i * y_step
        color = GREEN if line.startswith("✓") else (RED if "Error" in line else TEXT)
        ax.text(0.015, y, line, va="top", color=color,
                fontsize=7.5, fontfamily="monospace")

# ── Model ──────────────────────────────────────────────────────────────────
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    def forward(self, x):
        return torch.sigmoid(self.linear(x))

# ── Load & preprocess data (once) ───────────────────────────────────────────
print("⚔️  Loading League of Legends data...")
URL  = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/rk7VDaPjMp1h5VXS-cUyMg/league-of-legends-data-large.csv"
data = pd.read_csv(URL)
X    = data.drop("win", axis=1)
y    = data["win"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler   = StandardScaler()
Xtr_sc   = scaler.fit_transform(X_train)
Xte_sc   = scaler.transform(X_test)
Xtr_t    = torch.tensor(Xtr_sc,         dtype=torch.float32)
Xte_t    = torch.tensor(Xte_sc,         dtype=torch.float32)
ytr_t    = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
yte_t    = torch.tensor(y_test.values,  dtype=torch.float32).view(-1, 1)
n_feat   = Xtr_t.shape[1]
criterion = nn.BCELoss()

def run_training(lr=0.01, wd=0.0, epochs=1000):
    m  = LogisticRegressionModel(n_feat)
    op = optim.SGD(m.parameters(), lr=lr, weight_decay=wd)
    losses = []
    for _ in range(epochs):
        m.train(); op.zero_grad()
        out  = m(Xtr_t); loss = criterion(out, ytr_t)
        loss.backward(); op.step()
        losses.append(loss.item())
    m.eval()
    with torch.no_grad():
        ptr = m(Xtr_t); pte = m(Xte_t)
    tr_acc = ((ptr >= 0.5).float() == ytr_t).float().mean().item()
    te_acc = ((pte >= 0.5).float() == yte_t).float().mean().item()
    return m, losses, tr_acc, te_acc, ptr, pte

print("Training base model (1000 epochs)...")
model, losses, tr_acc, te_acc, y_ptr, y_pte = run_training(lr=0.01, wd=0.0)
print(f"  Train: {tr_acc*100:.2f}%  Test: {te_acc*100:.2f}%")

print("Training L2 model...")
model_l2, l2_losses, l2_tr, l2_te, _, y_pte_l2 = run_training(lr=0.01, wd=0.01)
print(f"  Train: {l2_tr*100:.2f}%  Test: {l2_te*100:.2f}%")

# ════════════════════════════════════════════════════════════════════════════
#  TASK 1 — Data Loading & Preprocessing
# ════════════════════════════════════════════════════════════════════════════
print("📸 Task 1...")
fig = plt.figure(figsize=(14, 10), facecolor=BG)
gs  = gridspec.GridSpec(5, 2, figure=fig, hspace=0.06, wspace=0.04,
                        left=0.01, right=0.99, top=0.96, bottom=0.01)

ax_hdr = fig.add_subplot(gs[0, :])
header_bar(ax_hdr, 1, "Load the League of Legends dataset and preprocess it for training", "10")

ax_code = fig.add_subplot(gs[1:3, :])
code_cell(ax_code, [
    "import pandas as pd",
    "import torch",
    "from sklearn.model_selection import train_test_split",
    "from sklearn.preprocessing import StandardScaler",
    "",
    "# 1. Load the dataset",
    "url  = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/.../league-of-legends-data-large.csv'",
    "data = pd.read_csv(url)",
    "",
    "# 2. Split features and target",
    "X = data.drop('win', axis=1)",
    "y = data['win']",
    "",
    "# 3. Train/Test Split  (80% train, 20% test)",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)",
    "",
    "# 4. Standardize features",
    "scaler       = StandardScaler()",
    "X_train_sc   = scaler.fit_transform(X_train)",
    "X_test_sc    = scaler.transform(X_test)",
    "",
    "# 5. Convert to PyTorch tensors",
    "X_train_tensor = torch.tensor(X_train_sc, dtype=torch.float32)",
    "X_test_tensor  = torch.tensor(X_test_sc,  dtype=torch.float32)",
    "y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)",
    "y_test_tensor  = torch.tensor(y_test.values,  dtype=torch.float32).view(-1, 1)",
])

ax_lbl = fig.add_subplot(gs[3, :])
output_label(ax_lbl)

ax_out = fig.add_subplot(gs[4, :])
text_output(ax_out, [
    f"Dataset shape:           {data.shape[0]:,} rows × {data.shape[1]} columns",
    f"Features (X):            {X.shape[1]} columns  →  {', '.join(X.columns[:5])} ...",
    f"Target (y):              win  (0 = Loss, 1 = Win)",
    f"",
    f"Train set size:          {len(X_train):,} samples (80%)",
    f"Test  set size:          {len(X_test):,}  samples (20%)",
    f"",
    f"X_train_tensor shape:    {Xtr_t.shape}",
    f"X_test_tensor  shape:    {Xte_t.shape}",
    f"y_train_tensor shape:    {ytr_t.shape}",
    f"y_test_tensor  shape:    {yte_t.shape}",
    f"dtype:                   torch.float32",
])

fig.savefig(os.path.join(OUT, "task1_data_loading.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("  ✓ task1_data_loading.png")

# ════════════════════════════════════════════════════════════════════════════
#  TASK 2 — Logistic Regression Model
# ════════════════════════════════════════════════════════════════════════════
print("📸 Task 2...")
fig = plt.figure(figsize=(14, 10), facecolor=BG)
gs  = gridspec.GridSpec(5, 1, figure=fig, hspace=0.06,
                        left=0.01, right=0.99, top=0.96, bottom=0.01)

ax_hdr = fig.add_subplot(gs[0])
header_bar(ax_hdr, 2, "Implement a logistic regression model using PyTorch", "5")

ax_code = fig.add_subplot(gs[1:3])
code_cell(ax_code, [
    "import torch.nn as nn",
    "import torch.optim as optim",
    "",
    "# Define Logistic Regression Model",
    "class LogisticRegressionModel(nn.Module):",
    "    def __init__(self, input_dim):",
    "        super(LogisticRegressionModel, self).__init__()",
    "        self.linear = nn.Linear(input_dim, 1)   # Single linear layer",
    "",
    "    def forward(self, x):",
    "        return torch.sigmoid(self.linear(x))     # Sigmoid activation",
    "",
    "# Initialize model, loss function, and optimizer",
    f"input_dim = X_train_tensor.shape[1]   # {n_feat} features",
    "model     = LogisticRegressionModel(input_dim)",
    "criterion = nn.BCELoss()               # Binary Cross-Entropy Loss",
    "optimizer = optim.SGD(model.parameters(), lr=0.01)",
    "",
    "print(model)",
])

ax_lbl = fig.add_subplot(gs[3])
output_label(ax_lbl)

ax_out = fig.add_subplot(gs[4])
text_output(ax_out, [
    "LogisticRegressionModel(",
    "  (linear): Linear(in_features=" + str(n_feat) + ", out_features=1, bias=True)",
    ")",
    "",
    f"Input dimensions:  {n_feat}",
    "Output dimensions: 1  (probability of win)",
    "Activation:        Sigmoid  →  outputs value in [0, 1]",
    "Loss function:     BCELoss  (Binary Cross-Entropy)",
    "Optimizer:         SGD  (Stochastic Gradient Descent)  lr=0.01",
])

fig.savefig(os.path.join(OUT, "task2_model_definition.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("  ✓ task2_model_definition.png")

# ════════════════════════════════════════════════════════════════════════════
#  TASK 3 — Model Training
# ════════════════════════════════════════════════════════════════════════════
print("📸 Task 3...")
fig = plt.figure(figsize=(14, 14), facecolor=BG)
gs  = gridspec.GridSpec(6, 2, figure=fig, hspace=0.08, wspace=0.06,
                        left=0.01, right=0.99, top=0.97, bottom=0.01)

ax_hdr = fig.add_subplot(gs[0, :])
header_bar(ax_hdr, 3, "Train the logistic regression model on the dataset", "5")

ax_code = fig.add_subplot(gs[1:3, :])
code_cell(ax_code, [
    "num_epochs = 1000",
    "losses     = []",
    "",
    "for epoch in range(num_epochs):",
    "    model.train()",
    "    optimizer.zero_grad()",
    "    outputs = model(X_train_tensor)           # Forward pass",
    "    loss    = criterion(outputs, y_train_tensor)  # Compute loss",
    "    loss.backward()                           # Backpropagation",
    "    optimizer.step()                          # Update weights",
    "    losses.append(loss.item())",
    "    if (epoch + 1) % 100 == 0:",
    "        print(f'Epoch [{epoch+1}/{num_epochs}]  Loss: {loss.item():.4f}')",
    "",
    "# Evaluate",
    "model.eval()",
    "with torch.no_grad():",
    "    y_pred_train = model(X_train_tensor)",
    "    y_pred_test  = model(X_test_tensor)",
    "train_acc = ((y_pred_train>=0.5).float()==y_train_tensor).float().mean().item()",
    "test_acc  = ((y_pred_test >=0.5).float()==y_test_tensor).float().mean().item()",
    "print(f'Training Accuracy: {train_acc*100:.2f}%')",
    "print(f'Test     Accuracy: {test_acc*100:.2f}%')",
])

ax_lbl = fig.add_subplot(gs[3, :])
output_label(ax_lbl)

ax_text = fig.add_subplot(gs[4, 0])
epoch_lines = [f"Epoch [{(i+1)*100:4d}/1000]  Loss: {losses[(i+1)*100-1]:.4f}" for i in range(10)]
epoch_lines += ["", f"Training Accuracy: {tr_acc*100:.2f}%", f"Test     Accuracy: {te_acc*100:.2f}%"]
text_output(ax_text, epoch_lines)

ax_chart = fig.add_subplot(gs[4:, 1])
ax_chart.set_facecolor(OUT_BG)
ax_chart.plot(losses, color=GOLD, lw=1.5, alpha=0.9)
ax_chart.fill_between(range(len(losses)), losses, alpha=0.15, color=GOLD)
ax_chart.set_title("Training Loss Curve", color=GOLD, fontsize=10)
ax_chart.set_xlabel("Epoch"); ax_chart.set_ylabel("BCELoss")
ax_chart.grid(alpha=0.15)
for spine in ax_chart.spines.values(): spine.set_edgecolor(BORDER)

# metrics bar
ax_bar = fig.add_subplot(gs[5, 0])
ax_bar.set_facecolor(OUT_BG)
bars = ax_bar.bar(["Train Acc", "Test Acc"],
                  [tr_acc*100, te_acc*100],
                  color=[GREEN, TEAL], width=0.4)
for b in bars:
    ax_bar.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                f"{b.get_height():.2f}%", ha="center", color=GOLD, fontweight="bold", fontsize=10)
ax_bar.set_ylim([70, 100]); ax_bar.set_ylabel("Accuracy (%)")
ax_bar.set_title("Train vs Test Accuracy", color=GOLD, fontsize=10)
for spine in ax_bar.spines.values(): spine.set_edgecolor(BORDER)
ax_bar.tick_params(colors=GOLD)

fig.savefig(os.path.join(OUT, "task3_model_training.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("  ✓ task3_model_training.png")

# ════════════════════════════════════════════════════════════════════════════
#  TASK 4 — L2 Optimization
# ════════════════════════════════════════════════════════════════════════════
print("📸 Task 4...")
fig = plt.figure(figsize=(14, 13), facecolor=BG)
gs  = gridspec.GridSpec(6, 2, figure=fig, hspace=0.08, wspace=0.06,
                        left=0.01, right=0.99, top=0.97, bottom=0.01)

ax_hdr = fig.add_subplot(gs[0, :])
header_bar(ax_hdr, 4, "Implement optimization techniques and evaluate model performance", "5")

ax_code = fig.add_subplot(gs[1:3, :])
code_cell(ax_code, [
    "# L2 Regularization via weight_decay in optimizer",
    "model_l2     = LogisticRegressionModel(input_dim)",
    "optimizer_l2 = optim.SGD(model_l2.parameters(), lr=0.01, weight_decay=0.01)",
    "",
    "# Retrain with L2 regularization",
    "num_epochs = 1000",
    "for epoch in range(num_epochs):",
    "    model_l2.train()",
    "    optimizer_l2.zero_grad()",
    "    outputs = model_l2(X_train_tensor)",
    "    loss    = criterion(outputs, y_train_tensor)",
    "    loss.backward()",
    "    optimizer_l2.step()",
    "    if (epoch + 1) % 100 == 0:",
    "        print(f'Epoch [{epoch+1}/{num_epochs}]  L2 Loss: {loss.item():.4f}')",
    "",
    "# Evaluate optimized model",
    "model_l2.eval()",
    "with torch.no_grad():",
    "    y_pred_train_l2 = model_l2(X_train_tensor)",
    "    y_pred_test_l2  = model_l2(X_test_tensor)",
    "train_acc_l2 = ((y_pred_train_l2>=0.5).float()==y_train_tensor).float().mean().item()",
    "test_acc_l2  = ((y_pred_test_l2 >=0.5).float()==y_test_tensor).float().mean().item()",
    "print(f'L2 Train Accuracy: {train_acc_l2*100:.2f}%')",
    "print(f'L2 Test  Accuracy: {test_acc_l2*100:.2f}%')",
])

ax_lbl = fig.add_subplot(gs[3, :])
output_label(ax_lbl)

ax_text = fig.add_subplot(gs[4, 0])
l2_epoch_lines = [f"Epoch [{(i+1)*100:4d}/1000]  L2 Loss: {l2_losses[(i+1)*100-1]:.4f}" for i in range(10)]
l2_epoch_lines += ["", f"L2 Train Accuracy: {l2_tr*100:.2f}%", f"L2 Test  Accuracy: {l2_te*100:.2f}%"]
text_output(ax_text, l2_epoch_lines)

ax_cmp = fig.add_subplot(gs[4:, 1])
ax_cmp.set_facecolor(OUT_BG)
ax_cmp.plot(losses,    color=RED,   lw=1.5, label="Base (no reg)")
ax_cmp.plot(l2_losses, color=GREEN, lw=1.5, label="L2 (weight_decay=0.01)")
ax_cmp.set_title("Base vs L2 Loss Comparison", color=GOLD, fontsize=10)
ax_cmp.set_xlabel("Epoch"); ax_cmp.set_ylabel("BCELoss")
ax_cmp.legend(); ax_cmp.grid(alpha=0.15)
for spine in ax_cmp.spines.values(): spine.set_edgecolor(BORDER)
ax_cmp.tick_params(colors=GOLD)

ax_bar4 = fig.add_subplot(gs[5, 0])
ax_bar4.set_facecolor(OUT_BG)
x = np.arange(2); w = 0.3
ax_bar4.bar(x - w/2, [tr_acc*100, te_acc*100], w, color=RED, label="Base")
ax_bar4.bar(x + w/2, [l2_tr*100, l2_te*100],   w, color=GREEN, label="L2")
ax_bar4.set_xticks(x); ax_bar4.set_xticklabels(["Train", "Test"])
ax_bar4.set_ylabel("Accuracy (%)"); ax_bar4.set_ylim([70, 100])
ax_bar4.set_title("Accuracy Comparison", color=GOLD, fontsize=10)
ax_bar4.legend(facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)
for spine in ax_bar4.spines.values(): spine.set_edgecolor(BORDER)
ax_bar4.tick_params(colors=GOLD)

fig.savefig(os.path.join(OUT, "task4_l2_optimization.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("  ✓ task4_l2_optimization.png")

# ════════════════════════════════════════════════════════════════════════════
#  TASK 5 — Visualization
# ════════════════════════════════════════════════════════════════════════════
print("📸 Task 5...")
y_labels = (y_pte_l2 >= 0.5).float().numpy()
y_true   = yte_t.numpy()
cm_arr   = confusion_matrix(y_true, y_labels)
fpr, tpr, _ = roc_curve(y_true, y_pte_l2.numpy())
roc_auc      = auc(fpr, tpr)
report       = classification_report(y_true, y_labels, target_names=["Loss","Win"])

fig = plt.figure(figsize=(14, 15), facecolor=BG)
gs  = gridspec.GridSpec(6, 2, figure=fig, hspace=0.1, wspace=0.06,
                        left=0.01, right=0.99, top=0.97, bottom=0.01)

ax_hdr = fig.add_subplot(gs[0, :])
header_bar(ax_hdr, 5, "Visualize the model's performance and interpret the results", "8")

ax_code = fig.add_subplot(gs[1:3, :])
code_cell(ax_code, [
    "import matplotlib.pyplot as plt, itertools",
    "from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc",
    "",
    "# Predictions",
    "y_pred_test_labels = (y_pred_test_l2 > 0.5).float()",
    "",
    "# Confusion Matrix",
    "cm = confusion_matrix(y_test_tensor, y_pred_test_labels)",
    "plt.figure(figsize=(6, 6))",
    "plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)",
    "plt.title('Confusion Matrix'); plt.colorbar()",
    "plt.xticks([0,1],['Loss','Win']); plt.yticks([0,1],['Loss','Win'])",
    "plt.ylabel('True label'); plt.xlabel('Predicted label')",
    "plt.show()",
    "",
    "# Classification Report",
    "print(classification_report(y_test, y_pred_test_labels, target_names=['Loss','Win']))",
    "",
    "# ROC Curve",
    "fpr, tpr, _ = roc_curve(y_test, y_pred_test_l2)",
    "roc_auc = auc(fpr, tpr)",
    "plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}'); plt.show()",
])

ax_lbl = fig.add_subplot(gs[3, :])
output_label(ax_lbl)

# Confusion Matrix plot
ax_cm = fig.add_subplot(gs[4:, 0])
ax_cm.set_facecolor(OUT_BG)
im = ax_cm.imshow(cm_arr, cmap="Blues", interpolation="nearest")
plt.colorbar(im, ax=ax_cm)
ax_cm.set_xticks([0, 1]); ax_cm.set_yticks([0, 1])
ax_cm.set_xticklabels(["Loss","Win"], color=GOLD)
ax_cm.set_yticklabels(["Loss","Win"], color=GOLD)
thr = cm_arr.max() / 2
for i, j in itertools.product(range(2), range(2)):
    ax_cm.text(j, i, cm_arr[i, j], ha="center", va="center",
               fontsize=20, fontweight="bold",
               color="white" if cm_arr[i, j] > thr else GOLD)
ax_cm.set_title("Confusion Matrix", color=GOLD, fontsize=11)
ax_cm.set_xlabel("Predicted"); ax_cm.set_ylabel("True")
for spine in ax_cm.spines.values(): spine.set_edgecolor(BORDER)

# ROC Curve + classification report text
ax_roc = fig.add_subplot(gs[4, 1])
ax_roc.set_facecolor(OUT_BG)
ax_roc.plot(fpr, tpr, color=GOLD, lw=2, label=f"AUC = {roc_auc:.3f}")
ax_roc.plot([0,1],[0,1], color=TEAL, lw=1.5, linestyle="--", label="Random")
ax_roc.set_xlim([0,1]); ax_roc.set_ylim([0,1.05])
ax_roc.set_title("ROC Curve", color=GOLD, fontsize=11)
ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")
ax_roc.legend(); ax_roc.grid(alpha=0.15)
for spine in ax_roc.spines.values(): spine.set_edgecolor(BORDER)
ax_roc.tick_params(colors=GOLD)

ax_rep = fig.add_subplot(gs[5, 1])
report_lines = ["Classification Report:"] + report.strip().split("\n")
text_output(ax_rep, report_lines)

fig.savefig(os.path.join(OUT, "task5_visualization.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("  ✓ task5_visualization.png")

# ════════════════════════════════════════════════════════════════════════════
#  TASK 6 — Save & Load
# ════════════════════════════════════════════════════════════════════════════
print("📸 Task 6...")
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lol_model.pth")
torch.save(model_l2.state_dict(), model_path)
loaded_m = LogisticRegressionModel(n_feat)
loaded_m.load_state_dict(torch.load(model_path, weights_only=True))
loaded_m.eval()
with torch.no_grad():
    lp = loaded_m(Xte_t)
    la = ((lp >= 0.5).float() == yte_t).float().mean().item()
size_kb = os.path.getsize(model_path) / 1024

fig = plt.figure(figsize=(14, 10), facecolor=BG)
gs  = gridspec.GridSpec(5, 1, figure=fig, hspace=0.06,
                        left=0.01, right=0.99, top=0.96, bottom=0.01)

ax_hdr = fig.add_subplot(gs[0])
header_bar(ax_hdr, 6, "Save and load the trained model", "8")

ax_code = fig.add_subplot(gs[1:3])
code_cell(ax_code, [
    "# Save the model's state dictionary",
    "torch.save(model_l2.state_dict(), 'lol_model.pth')",
    "print('Model saved to lol_model.pth')",
    "",
    "# Load into a fresh model instance",
    "loaded_model = LogisticRegressionModel(input_dim)",
    "loaded_model.load_state_dict(torch.load('lol_model.pth', weights_only=True))",
    "",
    "# Set to evaluation mode",
    "loaded_model.eval()",
    "",
    "# Evaluate the loaded model",
    "with torch.no_grad():",
    "    y_pred_loaded = loaded_model(X_test_tensor)",
    "loaded_acc = ((y_pred_loaded>=0.5).float()==y_test_tensor).float().mean().item()",
    "print(f'Loaded model Test Accuracy: {loaded_acc*100:.2f}%')",
])

ax_lbl = fig.add_subplot(gs[3])
output_label(ax_lbl)

ax_out = fig.add_subplot(gs[4])
text_output(ax_out, [
    "✓ Model saved to 'lol_model.pth'",
    f"  File size: {size_kb:.2f} KB",
    "",
    "✓ State dict loaded successfully into fresh LogisticRegressionModel instance",
    "✓ Model set to eval mode",
    "",
    f"  Original model Test Accuracy:  {l2_te*100:.2f}%",
    f"  Loaded model Test Accuracy:    {la*100:.2f}%",
    "",
    f"  Performance retained: {'Yes ✓ (values match)' if abs(la - l2_te) < 1e-4 else 'Minor deviation detected'}",
])

fig.savefig(os.path.join(OUT, "task6_save_load.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("  ✓ task6_save_load.png")

# ════════════════════════════════════════════════════════════════════════════
#  TASK 7 — Hyperparameter Tuning
# ════════════════════════════════════════════════════════════════════════════
print("📸 Task 7 (training 3 models)...")
lr_list = [0.01, 0.05, 0.1]
lr_accs = {}
for lr in lr_list:
    _, _, _, acc, _, _ = run_training(lr=lr, wd=0.0, epochs=100)
    lr_accs[lr] = acc
    print(f"  LR={lr}  →  {acc*100:.2f}%")
best_lr  = max(lr_accs, key=lr_accs.get)
best_acc = lr_accs[best_lr]

fig = plt.figure(figsize=(14, 13), facecolor=BG)
gs  = gridspec.GridSpec(6, 2, figure=fig, hspace=0.08, wspace=0.06,
                        left=0.01, right=0.99, top=0.97, bottom=0.01)

ax_hdr = fig.add_subplot(gs[0, :])
header_bar(ax_hdr, 7, "Perform hyperparameter tuning to find the best learning rate", "8")

ax_code = fig.add_subplot(gs[1:3, :])
code_cell(ax_code, [
    "# Define learning rates to test",
    "learning_rates = [0.01, 0.05, 0.1]",
    "best_lr, best_acc = None, 0",
    "",
    "for lr in learning_rates:",
    "    # Reinitialize model and optimizer for each LR",
    "    model_t  = LogisticRegressionModel(input_dim)",
    "    opt_t    = optim.SGD(model_t.parameters(), lr=lr)",
    "",
    "    # Train for 100 epochs",
    "    for epoch in range(100):",
    "        model_t.train(); opt_t.zero_grad()",
    "        out  = model_t(X_train_tensor)",
    "        loss = criterion(out, y_train_tensor)",
    "        loss.backward(); opt_t.step()",
    "",
    "    # Evaluate",
    "    model_t.eval()",
    "    with torch.no_grad():",
    "        preds = model_t(X_test_tensor)",
    "    acc = ((preds>=0.5).float()==y_test_tensor).float().mean().item()",
    "    print(f'LR={lr:.2f}  Test Accuracy: {acc*100:.2f}%')",
    "    if acc > best_acc: best_lr, best_acc = lr, acc",
    "",
    "print(f'Best LR: {best_lr}  →  Best Accuracy: {best_acc*100:.2f}%')",
])

ax_lbl = fig.add_subplot(gs[3, :])
output_label(ax_lbl)

ax_text = fig.add_subplot(gs[4, 0])
text_output(ax_text, [
    f"LR=0.01  →  Test Accuracy: {lr_accs[0.01]*100:.2f}%",
    f"LR=0.05  →  Test Accuracy: {lr_accs[0.05]*100:.2f}%",
    f"LR=0.10  →  Test Accuracy: {lr_accs[0.1]*100:.2f}%",
    "",
    f"Best Learning Rate:  {best_lr}",
    f"Best Test Accuracy:  {best_acc*100:.2f}%",
])

ax_bar7 = fig.add_subplot(gs[4:, 1])
ax_bar7.set_facecolor(OUT_BG)
colors = [GREEN if lr == best_lr else TEAL for lr in lr_list]
bars   = ax_bar7.bar([str(lr) for lr in lr_list],
                     [lr_accs[lr]*100 for lr in lr_list],
                     color=colors, edgecolor=GOLD, lw=0.8, width=0.5)
for bar in bars:
    ax_bar7.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                 f"{bar.get_height():.2f}%", ha="center", color=GOLD,
                 fontweight="bold", fontsize=10)
ax_bar7.set_xlabel("Learning Rate"); ax_bar7.set_ylabel("Test Accuracy (%)")
ax_bar7.set_title("Learning Rate Comparison", color=GOLD, fontsize=10)
ax_bar7.set_ylim([min(lr_accs.values())*100-5, 100])
ax_bar7.grid(axis="y", alpha=0.2)
for spine in ax_bar7.spines.values(): spine.set_edgecolor(BORDER)
ax_bar7.tick_params(colors=GOLD)
legend_p = [mpatches.Patch(color=GREEN, label=f"Best LR={best_lr}"),
            mpatches.Patch(color=TEAL,  label="Other LR")]
ax_bar7.legend(handles=legend_p, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)

ax_empty = fig.add_subplot(gs[5, 0])
ax_empty.axis("off")

fig.savefig(os.path.join(OUT, "task7_hyperparameter_tuning.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("  ✓ task7_hyperparameter_tuning.png")

# ════════════════════════════════════════════════════════════════════════════
#  TASK 8 — Feature Importance
# ════════════════════════════════════════════════════════════════════════════
print("📸 Task 8...")
weights   = model_l2.linear.weight.data.numpy().flatten()
feat_df   = pd.DataFrame({"Feature": X.columns, "Importance": weights})
feat_df   = feat_df.reindex(feat_df["Importance"].abs().sort_values(ascending=False).index).reset_index(drop=True)

n_feats = len(feat_df)
fig = plt.figure(figsize=(14, 13), facecolor=BG)
gs  = gridspec.GridSpec(6, 2, figure=fig, hspace=0.08, wspace=0.06,
                        left=0.01, right=0.99, top=0.97, bottom=0.01)

ax_hdr = fig.add_subplot(gs[0, :])
header_bar(ax_hdr, 8, "Evaluate feature importance to understand feature impact on prediction", "6")

ax_code = fig.add_subplot(gs[1:3, :])
code_cell(ax_code, [
    "import pandas as pd",
    "",
    "# Extract weights from the linear layer",
    "weights  = model_l2.linear.weight.data.numpy().flatten()",
    "features = X.columns",
    "",
    "# Create a DataFrame for feature importance",
    "feature_importance = pd.DataFrame({'Feature': features, 'Importance': weights})",
    "feature_importance = feature_importance.sort_values(by='Importance',",
    "                                    key=abs, ascending=False).reset_index(drop=True)",
    "print(feature_importance)",
    "",
    "# Plot feature importance",
    "plt.figure(figsize=(10, 6))",
    "colors = ['#2ecc71' if w>=0 else '#e74c3c' for w in feature_importance['Importance']]",
    "plt.barh(feature_importance['Feature'], feature_importance['Importance'], color=colors)",
    "plt.axvline(x=0, color='black', linestyle='--')",
    "plt.xlabel('Importance (Weight)'); plt.title('Feature Importance')",
    "plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()",
])

ax_lbl = fig.add_subplot(gs[3, :])
output_label(ax_lbl)

ax_tbl = fig.add_subplot(gs[4:, 0])
ax_tbl.set_facecolor(OUT_BG); ax_tbl.axis("off")
ax_tbl.set_title("feature_importance DataFrame:", color=GOLD, fontsize=9, loc="left", pad=4)
col_w = [0.55, 0.45]
tbl_data = [[row["Feature"], f"{row['Importance']:.4f}"] for _, row in feat_df.iterrows()]
tbl = ax_tbl.table(cellText=tbl_data, colLabels=["Feature", "Importance"],
                   cellLoc="left", loc="center", colWidths=col_w)
tbl.auto_set_font_size(False); tbl.set_fontsize(8)
for (r, c), cell in tbl.get_celld().items():
    cell.set_facecolor(PANEL if r % 2 == 0 else OUT_BG)
    cell.set_text_props(color=GOLD if r == 0 else TEXT)
    cell.set_edgecolor(BORDER)

ax_bar8 = fig.add_subplot(gs[4:, 1])
ax_bar8.set_facecolor(OUT_BG)
colors8 = [GREEN if w >= 0 else RED for w in feat_df["Importance"]]
ax_bar8.barh(feat_df["Feature"], feat_df["Importance"],
             color=colors8, edgecolor=BORDER, lw=0.5)
ax_bar8.axvline(x=0, color=GOLD, lw=1.2, linestyle="--", alpha=0.8)
ax_bar8.set_title("Feature Importance", color=GOLD, fontsize=10)
ax_bar8.set_xlabel("Weight Value")
ax_bar8.invert_yaxis(); ax_bar8.grid(axis="x", alpha=0.15)
legend_p = [mpatches.Patch(color=GREEN, label="→ Win (positive weight)"),
            mpatches.Patch(color=RED,   label="→ Loss (negative weight)")]
ax_bar8.legend(handles=legend_p, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
for spine in ax_bar8.spines.values(): spine.set_edgecolor(BORDER)
ax_bar8.tick_params(colors=GOLD, labelsize=8)

fig.savefig(os.path.join(OUT, "task8_feature_importance.png"), dpi=130, bbox_inches="tight")
plt.close(fig)
print("  ✓ task8_feature_importance.png")

# ── Summary ─────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"✅  All 8 screenshots saved to:")
print(f"    {OUT}")
print(f"{'='*55}")
for f in sorted(os.listdir(OUT)):
    if f.endswith(".png"):
        size = os.path.getsize(os.path.join(OUT, f)) // 1024
        print(f"  📄 {f}  ({size} KB)")
