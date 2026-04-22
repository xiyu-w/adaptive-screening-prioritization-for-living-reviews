"""
MLP vs LR comparison
Tests if neural network improves over logistic regression
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ----
# CONFIG
# ----
HISTORICAL_FILE = "HISTORICAL_FILE.csv"
NEW_FILE = "2025_FILE.csv"

TITLE_COL = "TITLE_COL"
ABSTRACT_COL = "ABSTRACT_COL"
LABEL_COL = "LABEL_COL"

# ----
# MLP Architecture
# ----
class MLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden1=256, hidden2=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden2, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def train_mlp(X_train, y_train, X_test, input_dim, epochs=50, lr=0.001):
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

    X_tr = torch.FloatTensor(X_train)
    y_tr = torch.FloatTensor(y_train)
    X_te = torch.FloatTensor(X_test)

    model = MLPClassifier(input_dim)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    dataset = TensorDataset(X_tr, y_tr)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(X_te)
        scores = torch.sigmoid(logits).numpy()
    return scores

# ----
# Evaluation Helpers
# ----
def compute_recall_at_k(y_true, y_scores, pcts):
    n = len(y_true)
    ranked_idx = np.argsort(y_scores)[::-1]
    ranked_labels = y_true[ranked_idx]
    total_rel = y_true.sum()
    results = {}
    for pct in pcts:
        k = int(n * pct)
        results[pct] = ranked_labels[:k].sum() / total_rel
    return results

def compute_wss95(y_true, y_scores):
    n = len(y_true)
    ranked_idx = np.argsort(y_scores)[::-1]
    ranked_labels = y_true[ranked_idx]
    total_rel = y_true.sum()
    cumsum = np.cumsum(ranked_labels)
    target = int(np.ceil(total_rel * 0.95))
    idx_95 = np.searchsorted(cumsum, target)
    return 1 - (idx_95 + 1) / n

# ----
# Load and Prepare Data
# ----
df_hist = pd.read_csv(HISTORICAL_FILE)
df_new = pd.read_csv(NEW_FILE)

for df in [df_hist, df_new]:
    df[ABSTRACT_COL] = df[ABSTRACT_COL].fillna("")
    df[TITLE_COL] = df[TITLE_COL].fillna("")
    df["text"] = df[TITLE_COL] + " " + df[ABSTRACT_COL]

print(f"Historical: {len(df_hist)} records, {df_hist[LABEL_COL].sum()} included ({df_hist[LABEL_COL].mean():.2%})")
print(f"New (2025): {len(df_new)} records, {df_new[LABEL_COL].sum()} included ({df_new[LABEL_COL].mean():.2%})")

# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000, stop_words="english",
    ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True
)
X_hist = vectorizer.fit_transform(df_hist["text"]).toarray()
y_hist = df_hist[LABEL_COL].values
X_new = vectorizer.transform(df_new["text"]).toarray()
y_new = df_new[LABEL_COL].values

pcts = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

# ----
# Cross-Validation: LR vs MLP
# ----
print(f"\n{'='*60}")
print("CROSS-VALIDATION: LR vs MLP")
print(f"{'='*60}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_recall_folds, mlp_recall_folds = [], []
lr_wss_folds, mlp_wss_folds = [], []

for fold, (train_idx, test_idx) in enumerate(skf.split(X_hist, y_hist)):
    X_tr, X_te = X_hist[train_idx], X_hist[test_idx]
    y_tr, y_te = y_hist[train_idx], y_hist[test_idx]

    # LR
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0, random_state=42)
    clf.fit(X_tr, y_tr)
    lr_scores = clf.predict_proba(X_te)[:, 1]
    lr_recall_folds.append(compute_recall_at_k(y_te, lr_scores, pcts))
    lr_wss_folds.append(compute_wss95(y_te, lr_scores))

    # MLP
    mlp_scores = train_mlp(X_tr, y_tr, X_te, input_dim=5000, epochs=50)
    mlp_recall_folds.append(compute_recall_at_k(y_te, mlp_scores, pcts))
    mlp_wss_folds.append(compute_wss95(y_te, mlp_scores))

    print(f"Fold {fold+1}: LR WSS@95={lr_wss_folds[-1]*100:.1f}%, MLP WSS@95={mlp_wss_folds[-1]*100:.1f}%")

print(f"\nAVERAGES:")
print(f"{'':15} {'LR':>10} {'MLP':>10}")
for pct in pcts:
    lr_avg = np.mean([f[pct] for f in lr_recall_folds])
    mlp_avg = np.mean([f[pct] for f in mlp_recall_folds])
    print(f"  Recall@{int(pct*100)}%: {lr_avg:>9.1%} {mlp_avg:>9.1%}")
print(f"  WSS@95:    {np.mean(lr_wss_folds)*100:>8.1f}% {np.mean(mlp_wss_folds)*100:>8.1f}%")

# ----
# Cross-Temporal Deployment: LR vs MLP
# ----
print(f"\n{'='*60}")
print("CROSS-TEMPORAL DEPLOYMENT (2020 → 2025)")
print(f"{'='*60}")

clf_final = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0, random_state=42)
clf_final.fit(X_hist, y_hist)
lr_deploy_scores = clf_final.predict_proba(X_new)[:, 1]
lr_deploy_recall = compute_recall_at_k(y_new, lr_deploy_scores, pcts)
lr_deploy_wss = compute_wss95(y_new, lr_deploy_scores)

mlp_deploy_scores = train_mlp(X_hist, y_hist, X_new, input_dim=5000, epochs=50)
mlp_deploy_recall = compute_recall_at_k(y_new, mlp_deploy_scores, pcts)
mlp_deploy_wss = compute_wss95(y_new, mlp_deploy_scores)

print(f"{'':15} {'LR':>10} {'MLP':>10}")
for pct in pcts:
    print(f"  Recall@{int(pct*100)}%: {lr_deploy_recall[pct]:>9.1%} {mlp_deploy_recall[pct]:>9.1%}")
print(f"  WSS@95:    {lr_deploy_wss*100:>8.1f}% {mlp_deploy_wss*100:>8.1f}%")

# ----
# Comparison Plot
# ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

x = np.arange(len(pcts))
width = 0.35
lr_cv = [np.mean([f[p] for f in lr_recall_folds]) for p in pcts]
mlp_cv = [np.mean([f[p] for f in mlp_recall_folds]) for p in pcts]
labels = [f"Top {int(p*100)}%" for p in pcts]

ax1.bar(x - width/2, lr_cv, width, label="Logistic Regression", color="#2196F3", alpha=0.8, edgecolor="black", linewidth=0.5)
ax1.bar(x + width/2, mlp_cv, width, label="MLP", color="#4CAF50", alpha=0.8, edgecolor="black", linewidth=0.5)
for i, (v1, v2) in enumerate(zip(lr_cv, mlp_cv)):
    ax1.text(i - width/2, v1 + 0.02, f"{v1:.1%}", ha="center", fontsize=8)
    ax1.text(i + width/2, v2 + 0.02, f"{v2:.1%}", ha="center", fontsize=8)
ax1.set_xlabel("Proportion Screened")
ax1.set_ylabel("Recall")
ax1.set_title(f"Cross-Validation (within 2020)\nLR WSS@95={np.mean(lr_wss_folds)*100:.1f}%  |  MLP WSS@95={np.mean(mlp_wss_folds)*100:.1f}%")
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_ylim(0, 1.2)
ax1.legend()
ax1.grid(True, alpha=0.3, axis="y")

lr_dep = [lr_deploy_recall[p] for p in pcts]
mlp_dep = [mlp_deploy_recall[p] for p in pcts]
ax2.bar(x - width/2, lr_dep, width, label="Logistic Regression", color="#2196F3", alpha=0.8, edgecolor="black", linewidth=0.5)
ax2.bar(x + width/2, mlp_dep, width, label="MLP", color="#4CAF50", alpha=0.8, edgecolor="black", linewidth=0.5)
for i, (v1, v2) in enumerate(zip(lr_dep, mlp_dep)):
    ax2.text(i - width/2, v1 + 0.02, f"{v1:.1%}", ha="center", fontsize=8)
    ax2.text(i + width/2, v2 + 0.02, f"{v2:.1%}", ha="center", fontsize=8)
ax2.set_xlabel("Proportion Screened")
ax2.set_ylabel("Recall")
ax2.set_title(f"Cross-Temporal Deploy (2020→2025)\nLR WSS@95={lr_deploy_wss*100:.1f}%  |  MLP WSS@95={mlp_deploy_wss*100:.1f}%")
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.set_ylim(0, 1.2)
ax2.legend()
ax2.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("lr_vs_mlp_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: lr_vs_mlp_comparison.png")
print("Done!")
