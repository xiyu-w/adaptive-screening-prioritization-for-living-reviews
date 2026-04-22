"""
SPECTER embedding experiment
Replaces TF-IDF with pretrained sentence embeddings
pip install sentence-transformers before running
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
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
# CONFIG — Update path to match your local setup
# ----
HISTORICAL_FILE = r"C:\Users\Xiyu Wang\OneDrive - purdue.edu\Desktop\Courses\2026 spring\HISTORICAL_FILE.csv"
NEW_FILE = r"C:\Users\Xiyu Wang\OneDrive - purdue.edu\Desktop\Courses\2026 spring\2025_FILE.csv"

# ----
# STEP 1: Load Data
# ----
df_hist = pd.read_csv(HISTORICAL_FILE)
df_new = pd.read_csv(NEW_FILE)

for df in [df_hist, df_new]:
    df['ABSTRACT_COL'] = df['ABSTRACT_COL'].fillna('')
    df['TITLE_COL'] = df['TITLE_COL'].fillna('')
    df['text'] = df['TITLE_COL'] + ' ' + df['ABSTRACT_COL']

print(f"Historical: {len(df_hist)} records, {df_hist['LABEL_COL'].sum()} included")
print(f"New (2025): {len(df_new)} records, {df_new['LABEL_COL'].sum()} included")

y_hist = df_hist['LABEL_COL'].values
y_new = df_new['LABEL_COL'].values

# ----
# STEP 2: Generate SPECTER Embeddings
# This is the ONLY part that differs from the TF-IDF pipeline.
# Instead of TfidfVectorizer, we use a pre-trained Transformer.
# ----
print("\nLoading SPECTER model (first run downloads ~400MB)...")
model = SentenceTransformer('allenai-specter')

print("Encoding historical abstracts (may take a few minutes)...")
X_hist_spec = model.encode(df_hist['text'].tolist(), show_progress_bar=True, batch_size=64)

print("Encoding new abstracts...")
X_new_spec = model.encode(df_new['text'].tolist(), show_progress_bar=True, batch_size=64)

print(f"SPECTER embedding shape: historical {X_hist_spec.shape}, new {X_new_spec.shape}")
# Should be (3620, 768) and (1302, 768)

# Save embeddings so you don't have to re-encode next time
np.save('X_hist_specter.npy', X_hist_spec)
np.save('X_new_specter.npy', X_new_spec)
print("Embeddings saved to .npy files.")

# ----
# STEP 3: MLP Definition (identical to CP2)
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
# STEP 4: Evaluation Helpers (identical to CP2)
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

pcts = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
input_dim = X_hist_spec.shape[1]  # 768

# ----
# STEP 5: Cross-Validation — SPECTER + LR vs SPECTER + MLP
# ----
print(f"\n{'='*60}")
print("CROSS-VALIDATION: SPECTER Embeddings")
print(f"{'='*60}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

spec_lr_recall_folds = []
spec_mlp_recall_folds = []
spec_lr_wss_folds = []
spec_mlp_wss_folds = []

for fold, (train_idx, test_idx) in enumerate(skf.split(X_hist_spec, y_hist)):
    X_tr, X_te = X_hist_spec[train_idx], X_hist_spec[test_idx]
    y_tr, y_te = y_hist[train_idx], y_hist[test_idx]

    # SPECTER + LR
    clf = LogisticRegression(class_weight='balanced', max_iter=1000, C=1.0, random_state=42)
    clf.fit(X_tr, y_tr)
    lr_scores = clf.predict_proba(X_te)[:, 1]
    spec_lr_recall_folds.append(compute_recall_at_k(y_te, lr_scores, pcts))
    spec_lr_wss_folds.append(compute_wss95(y_te, lr_scores))

    # SPECTER + MLP
    mlp_scores = train_mlp(X_tr, y_tr, X_te, input_dim=input_dim, epochs=50)
    spec_mlp_recall_folds.append(compute_recall_at_k(y_te, mlp_scores, pcts))
    spec_mlp_wss_folds.append(compute_wss95(y_te, mlp_scores))

    print(f"Fold {fold+1}: LR WSS@95={spec_lr_wss_folds[-1]*100:.1f}%, MLP WSS@95={spec_mlp_wss_folds[-1]*100:.1f}%")

print(f"\nSPECTER CV AVERAGES:")
print(f"{'':15} {'LR':>10} {'MLP':>10}")
for pct in pcts:
    lr_avg = np.mean([f[pct] for f in spec_lr_recall_folds])
    mlp_avg = np.mean([f[pct] for f in spec_mlp_recall_folds])
    print(f"  Recall@{int(pct*100)}%: {lr_avg:>9.1%} {mlp_avg:>9.1%}")
print(f"  WSS@95:    {np.mean(spec_lr_wss_folds)*100:>8.1f}% {np.mean(spec_mlp_wss_folds)*100:>8.1f}%")

# ----
# STEP 6: Cross-Temporal Deployment — SPECTER + LR vs SPECTER + MLP
# ----
print(f"\n{'='*60}")
print("CROSS-TEMPORAL DEPLOYMENT: SPECTER Embeddings (2020 → 2025)")
print(f"{'='*60}")

# SPECTER + LR
clf_final = LogisticRegression(class_weight='balanced', max_iter=1000, C=1.0, random_state=42)
clf_final.fit(X_hist_spec, y_hist)
spec_lr_deploy_scores = clf_final.predict_proba(X_new_spec)[:, 1]
spec_lr_deploy_recall = compute_recall_at_k(y_new, spec_lr_deploy_scores, pcts)
spec_lr_deploy_wss = compute_wss95(y_new, spec_lr_deploy_scores)

# SPECTER + MLP
spec_mlp_deploy_scores = train_mlp(X_hist_spec, y_hist, X_new_spec, input_dim=input_dim, epochs=50)
spec_mlp_deploy_recall = compute_recall_at_k(y_new, spec_mlp_deploy_scores, pcts)
spec_mlp_deploy_wss = compute_wss95(y_new, spec_mlp_deploy_scores)

print(f"{'':15} {'LR':>10} {'MLP':>10}")
for pct in pcts:
    print(f"  Recall@{int(pct*100)}%: {spec_lr_deploy_recall[pct]:>9.1%} {spec_mlp_deploy_recall[pct]:>9.1%}")
print(f"  WSS@95:    {spec_lr_deploy_wss*100:>8.1f}% {spec_mlp_deploy_wss*100:>8.1f}%")

# ----
# STEP 7: Full Comparison Table (all 8 combinations)
# ----
# TF-IDF results from CP2 (hardcoded for comparison)
tfidf_lr_cv_wss = 64.1
tfidf_mlp_cv_wss = 38.9
tfidf_lr_deploy_wss = 63.8
tfidf_mlp_deploy_wss = 41.9

tfidf_lr_cv_r30 = 91.1
tfidf_mlp_cv_r30 = 77.1
tfidf_lr_deploy_r30 = 85.7
tfidf_mlp_deploy_r30 = 63.6

spec_lr_cv_wss = np.mean(spec_lr_wss_folds) * 100
spec_mlp_cv_wss = np.mean(spec_mlp_wss_folds) * 100
spec_lr_deploy_wss_val = spec_lr_deploy_wss * 100
spec_mlp_deploy_wss_val = spec_mlp_deploy_wss * 100

spec_lr_cv_r30 = np.mean([f[0.30] for f in spec_lr_recall_folds]) * 100
spec_mlp_cv_r30 = np.mean([f[0.30] for f in spec_mlp_recall_folds]) * 100
spec_lr_deploy_r30 = spec_lr_deploy_recall[0.30] * 100
spec_mlp_deploy_r30 = spec_mlp_deploy_recall[0.30] * 100

print(f"\n{'='*70}")
print("FULL COMPARISON: 4 Models × 2 Evaluations")
print(f"{'='*70}")
print(f"{'Model':<25} {'CV WSS@95':>12} {'Deploy WSS@95':>15} {'CV R@30%':>10} {'Deploy R@30%':>14}")
print(f"{'-'*70}")
print(f"{'TF-IDF + LR':<25} {tfidf_lr_cv_wss:>11.1f}% {tfidf_lr_deploy_wss:>14.1f}% {tfidf_lr_cv_r30:>9.1f}% {tfidf_lr_deploy_r30:>13.1f}%")
print(f"{'TF-IDF + MLP':<25} {tfidf_mlp_cv_wss:>11.1f}% {tfidf_mlp_deploy_wss:>14.1f}% {tfidf_mlp_cv_r30:>9.1f}% {tfidf_mlp_deploy_r30:>13.1f}%")
print(f"{'SPECTER + LR':<25} {spec_lr_cv_wss:>11.1f}% {spec_lr_deploy_wss_val:>14.1f}% {spec_lr_cv_r30:>9.1f}% {spec_lr_deploy_r30:>13.1f}%")
print(f"{'SPECTER + MLP':<25} {spec_mlp_cv_wss:>11.1f}% {spec_mlp_deploy_wss_val:>14.1f}% {spec_mlp_cv_r30:>9.1f}% {spec_mlp_deploy_r30:>13.1f}%")

# ----
# STEP 8: Comparison Plot
# ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

models = ['TF-IDF\n+ LR', 'TF-IDF\n+ MLP', 'SPECTER\n+ LR', 'SPECTER\n+ MLP']
cv_wss = [tfidf_lr_cv_wss, tfidf_mlp_cv_wss, spec_lr_cv_wss, spec_mlp_cv_wss]
deploy_wss = [tfidf_lr_deploy_wss, tfidf_mlp_deploy_wss, spec_lr_deploy_wss_val, spec_mlp_deploy_wss_val]

colors = ['#2196F3', '#2196F3', '#FF9800', '#FF9800']
hatches = ['', '//', '', '//']

x = np.arange(len(models))
width = 0.55

# Left: WSS@95
bars1 = ax1.bar(x, cv_wss, width, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
for bar, h in zip(bars1, hatches):
    bar.set_hatch(h)
for bar, v in zip(bars1, cv_wss):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{v:.1f}%', ha='center', fontsize=10, fontweight='bold')
ax1.set_ylabel('WSS@95 (%)', fontsize=12)
ax1.set_title('Cross-Validation (within 2020)', fontsize=13)
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=10)
ax1.set_ylim(0, 80)
ax1.grid(True, alpha=0.3, axis='y')

# Right: Deployment WSS@95
bars2 = ax2.bar(x, deploy_wss, width, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
for bar, h in zip(bars2, hatches):
    bar.set_hatch(h)
for bar, v in zip(bars2, deploy_wss):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{v:.1f}%', ha='center', fontsize=10, fontweight='bold')
ax2.set_ylabel('WSS@95 (%)', fontsize=12)
ax2.set_title('Cross-Temporal Deploy (2020 → 2025)', fontsize=13)
ax2.set_xticks(x)
ax2.set_xticklabels(models, fontsize=10)
ax2.set_ylim(0, 80)
ax2.grid(True, alpha=0.3, axis='y')

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#2196F3', label='TF-IDF features'),
                   Patch(facecolor='#FF9800', label='SPECTER embeddings'),
                   Patch(facecolor='white', edgecolor='black', hatch='//', label='MLP classifier'),
                   Patch(facecolor='white', edgecolor='black', label='LR classifier')]
fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=10, bbox_to_anchor=(0.5, -0.02))

plt.suptitle('WSS@95 Comparison: Text Representation × Classifier', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('full_comparison_wss95.png', dpi=150, bbox_inches='tight')
plt.close()
print('\nSaved: full_comparison_wss95.png')

# ---- Recall@30% comparison ----
cv_r30 = [tfidf_lr_cv_r30, tfidf_mlp_cv_r30, spec_lr_cv_r30, spec_mlp_cv_r30]
deploy_r30 = [tfidf_lr_deploy_r30, tfidf_mlp_deploy_r30, spec_lr_deploy_r30, spec_mlp_deploy_r30]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

bars1 = ax1.bar(x, cv_r30, width, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
for bar, h in zip(bars1, hatches):
    bar.set_hatch(h)
for bar, v in zip(bars1, cv_r30):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{v:.1f}%', ha='center', fontsize=10, fontweight='bold')
ax1.set_ylabel('Recall@30% (%)', fontsize=12)
ax1.set_title('Cross-Validation (within 2020)', fontsize=13)
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=10)
ax1.set_ylim(0, 105)
ax1.grid(True, alpha=0.3, axis='y')

bars2 = ax2.bar(x, deploy_r30, width, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
for bar, h in zip(bars2, hatches):
    bar.set_hatch(h)
for bar, v in zip(bars2, deploy_r30):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{v:.1f}%', ha='center', fontsize=10, fontweight='bold')
ax2.set_ylabel('Recall@30% (%)', fontsize=12)
ax2.set_title('Cross-Temporal Deploy (2020 → 2025)', fontsize=13)
ax2.set_xticks(x)
ax2.set_xticklabels(models, fontsize=10)
ax2.set_ylim(0, 105)
ax2.grid(True, alpha=0.3, axis='y')

fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=10, bbox_to_anchor=(0.5, -0.02))
plt.suptitle('Recall@30% Comparison: Text Representation × Classifier', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('full_comparison_recall30.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: full_comparison_recall30.png')

print("\nDone! Check the plots and the comparison table above.")
