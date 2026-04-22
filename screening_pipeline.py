"""
Screening pipeline - baseline model
TF-IDF + Logistic Regression with cross-validation
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use('Agg')  # use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ----
# CONFIG — Update these to match your setup
# ----
HISTORICAL_FILE = "HISTORICAL_FILE.csv"  # your historical data CSV
# NEW_FILE = "new_search_2025.csv"       # uncomment when ready

TITLE_COL = "TITLE_COL"
ABSTRACT_COL = "ABSTRACT_COL"
LABEL_COL = "LABEL_COL"

# ----
# load data
# ----
df = pd.read_csv(HISTORICAL_FILE)
df[ABSTRACT_COL] = df[ABSTRACT_COL].fillna("")
df[TITLE_COL] = df[TITLE_COL].fillna("")
df["text"] = df[TITLE_COL] + " " + df[ABSTRACT_COL]

print(f"Total records: {len(df)}")
print(f"Included: {(df[LABEL_COL]==1).sum()}, Excluded: {(df[LABEL_COL]==0).sum()}")
print(f"Inclusion rate: {df[LABEL_COL].mean():.2%}")

# ----
# tfidf
# ----
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2),       # unigrams + bigrams
    min_df=2,
    max_df=0.95,
    sublinear_tf=True         # apply log normalization
)
X = vectorizer.fit_transform(df["text"])
y = df[LABEL_COL].values
print(f"TF-IDF matrix: {X.shape}")

# ----
# cross validation
# ----
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

all_recall = []       # store Recall@K for each fold
all_wss = []          # store WSS@95 for each fold
all_y_true = []       # store all test labels (for combined discovery curve)
all_y_scores = []     # store all test scores (for combined discovery curve)

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Train logistic regression with balanced class weights
    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        C=1.0,
        random_state=42
    )
    clf.fit(X_train, y_train)

    # Get predicted inclusion probabilities
    y_scores = clf.predict_proba(X_test)[:, 1]

    # ---- Compute Recall@K ----
    n_test = len(y_test)
    ranked_idx = np.argsort(y_scores)[::-1]     # rank by score descending
    ranked_labels = y_test[ranked_idx]
    total_rel = y_test.sum()

    fold_recall = {}
    for pct in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        k = int(n_test * pct)
        rec = ranked_labels[:k].sum() / total_rel
        fold_recall[pct] = rec

    all_recall.append(fold_recall)

    # ---- Compute WSS@95 ----
    cumsum = np.cumsum(ranked_labels)
    target = int(np.ceil(total_rel * 0.95))
    idx_95 = np.searchsorted(cumsum, target)
    prop_screened = (idx_95 + 1) / n_test
    all_wss.append(1 - prop_screened)

    # Store for combined plot
    all_y_true.extend(y_test)
    all_y_scores.extend(y_scores)

    # Print fold results
    print(f"\nFold {fold+1}: {n_test} records ({y_test.sum()} positive)")
    for pct, rec in fold_recall.items():
        print(f"  Recall@{int(pct*100)}%: {rec:.3f}")
    print(f"  WSS@95: {(1-prop_screened)*100:.1f}% work saved")

# ----
# average results
# ----
print(f"\n{'='*60}")
print("AVERAGE RESULTS ACROSS 5 FOLDS")
print(f"{'='*60}")
for pct in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
    vals = [f[pct] for f in all_recall]
    print(f"  Recall@{int(pct*100)}%: {np.mean(vals):.3f} +/- {np.std(vals):.3f}")

print(f"\n  WSS@95: {np.mean(all_wss)*100:.1f}% +/- {np.std(all_wss)*100:.1f}%")

# ----
# plot discovery curve
# ----
all_y_true = np.array(all_y_true)
all_y_scores = np.array(all_y_scores)

ranked_idx = np.argsort(all_y_scores)[::-1]
ranked_labels = all_y_true[ranked_idx]
cum_rel = np.cumsum(ranked_labels)
total_rel = all_y_true.sum()
recall_curve = cum_rel / total_rel
prop_screened = np.arange(1, len(all_y_true) + 1) / len(all_y_true)

plt.figure(figsize=(8, 5))
plt.plot(prop_screened * 100, recall_curve * 100,
         label="Model-Ranked", linewidth=2, color="#2196F3")
plt.plot(prop_screened * 100, prop_screened * 100,
         "--", label="Random Screening", linewidth=1.5, color="gray")
plt.axhline(y=95, color="red", linestyle=":", alpha=0.7, label="95% Recall Target")
plt.xlabel("% of Records Screened", fontsize=12)
plt.ylabel("% of Relevant Records Found", fontsize=12)
plt.title("Discovery Curve (5-Fold Cross-Validation)", fontsize=13)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.xlim(0, 100)
plt.ylim(0, 105)
plt.tight_layout()
plt.savefig("discovery_curve_cv.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: discovery_curve_cv.png")

# ----
# plot recall bar chart
# ----
pcts = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
means = [np.mean([f[p] for f in all_recall]) for p in pcts]
stds = [np.std([f[p] for f in all_recall]) for p in pcts]
labels = [f"Top {int(p*100)}%" for p in pcts]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, means, yerr=stds, capsize=5,
               color="#2196F3", alpha=0.8, edgecolor="black", linewidth=0.5)
for bar, m in zip(bars, means):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f"{m:.1%}", ha="center", va="bottom", fontsize=10)
plt.xlabel("Proportion of Records Screened", fontsize=12)
plt.ylabel("Recall", fontsize=12)
plt.title("Average Recall@K (5-Fold Cross-Validation)", fontsize=13)
plt.ylim(0, 1.15)
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("recall_at_k_cv.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: recall_at_k_cv.png")

# ----
# STEP 7 (OPTIONAL): Deploy on New Data
# Uncomment this section when you have the new data ready
# ----
# df_new = pd.read_csv(NEW_FILE)
# df_new[ABSTRACT_COL] = df_new[ABSTRACT_COL].fillna("")
# df_new[TITLE_COL] = df_new[TITLE_COL].fillna("")
# df_new["text"] = df_new[TITLE_COL] + " " + df_new[ABSTRACT_COL]
#
# # Train final model on ALL historical data
# clf_final = LogisticRegression(
#     class_weight="balanced", max_iter=1000, C=1.0, random_state=42
# )
# clf_final.fit(X, y)
#
# # Apply to new data using the SAME vectorizer
# X_new = vectorizer.transform(df_new["text"])
# scores_new = clf_final.predict_proba(X_new)[:, 1]
#
# df_new["inclusion_score"] = scores_new
# df_new["rank"] = df_new["inclusion_score"].rank(ascending=False).astype(int)
# df_new = df_new.sort_values("rank").reset_index(drop=True)
#
# # If labels available, evaluate
# if LABEL_COL in df_new.columns:
#     y_new = df_new[LABEL_COL].values
#     n_new = len(y_new)
#     ranked_idx_new = np.argsort(scores_new)[::-1]
#     ranked_labels_new = y_new[ranked_idx_new]
#     total_rel_new = y_new.sum()
#
#     print(f"\nNEW DATA RESULTS ({n_new} records, {total_rel_new} relevant):")
#     for pct in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
#         k = int(n_new * pct)
#         rec = ranked_labels_new[:k].sum() / total_rel_new
#         print(f"  Recall@{int(pct*100)}%: {rec:.3f}")
#
# # Save ranked output
# df_new.to_csv("ranked_new_records.csv", index=False)
# print("Saved: ranked_new_records.csv")

print("\nDone!")
