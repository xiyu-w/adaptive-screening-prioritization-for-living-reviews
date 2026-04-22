"""
Screening assistant web app
streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import io
import time

# ----
# PAGE CONFIG
# ----
st.set_page_config(
    page_title="SR Screening Assistant",
    page_icon="🔬",
    layout="wide"
)

# ----
# HEADER
# ----
st.title("🔬 Adaptive Screening Assistant")
st.markdown("**For Systematic Review Updates** — Upload your historical screening data and new search results. "
            "The app trains a classifier on your past decisions and ranks new records by inclusion probability.")

st.divider()

# ----
# SIDEBAR - INSTRUCTIONS
# ----
with st.sidebar:
    st.header("📋 How to Use")
    st.markdown("""
    **Step 1:** Upload your **historical screening CSV**  
    - Must contain: title, abstract, and label columns  
    - Labels: 1 = included, 0 = excluded  
    
    **Step 2:** Upload your **new search results CSV**  
    - Must contain: title and abstract columns  
    - Labels are optional (for evaluation only)  
    
    **Step 3:** Select column names and click **Run**  
    
    **Step 4:** Download the ranked results
    """)
    
    st.divider()
    st.header("⚙️ Model Settings")
    
    representation = st.radio(
        "Text representation",
        ["TF-IDF (fast, best for recent updates)", "SPECTER (slower, best for older reviews)"],
        index=0,
        help="TF-IDF matches exact words — best when the time gap is small. SPECTER understands meaning — better when terminology may have shifted over many years."
    )
    use_specter = "SPECTER" in representation
    
    if not use_specter:
        max_features = st.slider("TF-IDF max features", 1000, 10000, 5000, step=1000)
    else:
        max_features = 5000  # not used but keeps variable defined
    
    c_param = st.select_slider("Regularization (C)", options=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0], value=1.0)
    recall_target = st.slider("Recall target (%)", 80, 99, 95, step=5)
    
    if use_specter:
        st.info("SPECTER uses a pre-trained Transformer model for scientific papers. First run downloads ~400MB.")

# ----
# FILE UPLOAD
# ----
col1, col2 = st.columns(2)

with col1:
    st.subheader("📁 Historical Screening Data")
    hist_file = st.file_uploader("Upload CSV with past screening decisions", type="csv", key="hist")

with col2:
    st.subheader("📁 New Search Results")
    new_file = st.file_uploader("Upload CSV with new records to screen", type="csv", key="new")

if hist_file is not None and new_file is not None:
    # Load data
    df_hist = pd.read_csv(hist_file)
    df_new = pd.read_csv(new_file)
    
    st.divider()
    st.subheader("🔧 Column Mapping")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        title_col = st.selectbox("Title column", df_hist.columns.tolist())
    with col2:
        abstract_col = st.selectbox("Abstract column", df_hist.columns.tolist(), 
                                     index=min(1, len(df_hist.columns)-1))
    with col3:
        label_col = st.selectbox("Label column (historical)", df_hist.columns.tolist(),
                                  index=min(2, len(df_hist.columns)-1))
    
    # Check if new data has labels
    has_new_labels = label_col in df_new.columns
    if has_new_labels:
        st.info(f"✅ Label column '{label_col}' found in new data — evaluation metrics will be computed.")
    
    # Data preview
    with st.expander("Preview historical data"):
        st.dataframe(df_hist.head(5))
    with st.expander("Preview new data"):
        st.dataframe(df_new.head(5))
    
    # Data summary
    n_hist = len(df_hist)
    n_included = int(df_hist[label_col].sum())
    n_excluded = n_hist - n_included
    inclusion_rate = n_included / n_hist
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Historical Records", f"{n_hist:,}")
    col2.metric("Included", f"{n_included:,} ({inclusion_rate:.1%})")
    col3.metric("Excluded", f"{n_excluded:,}")
    col4.metric("New Records", f"{len(df_new):,}")
    
    st.divider()
    
    # ----
    # RUN MODEL
    # ----
    if st.button("🚀 Train Model & Rank New Records", type="primary", use_container_width=True):
        
        with st.spinner("Training model on your historical data..."):
            start_time = time.time()
            
            # Prepare text
            df_hist[abstract_col] = df_hist[abstract_col].fillna("")
            df_hist[title_col] = df_hist[title_col].fillna("")
            df_hist["_text"] = df_hist[title_col] + " " + df_hist[abstract_col]
            
            df_new[abstract_col] = df_new[abstract_col].fillna("")
            df_new[title_col] = df_new[title_col].fillna("")
            df_new["_text"] = df_new[title_col] + " " + df_new[abstract_col]
            
            y_train = df_hist[label_col].values
            
            if use_specter:
                # SPECTER embeddings
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError:
                    st.error("❌ Please install sentence-transformers: `pip install sentence-transformers`")
                    st.stop()
                
                with st.spinner("Loading SPECTER model and encoding abstracts (this may take a few minutes)..."):
                    encoder = SentenceTransformer('allenai-specter')
                    X_train = encoder.encode(df_hist["_text"].tolist(), show_progress_bar=False, batch_size=64)
                    X_new = encoder.encode(df_new["_text"].tolist(), show_progress_bar=False, batch_size=64)
                rep_name = "SPECTER"
            else:
                # TF-IDF
                vectorizer = TfidfVectorizer(
                    max_features=max_features,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True
                )
                X_train = vectorizer.fit_transform(df_hist["_text"])
                X_new = vectorizer.transform(df_new["_text"])
                rep_name = "TF-IDF"
            
            # Train
            clf = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=c_param,
                random_state=42
            )
            clf.fit(X_train, y_train)
            
            # Predict
            scores = clf.predict_proba(X_new)[:, 1]
            
            train_time = time.time() - start_time
        
        st.success(f"✅ Model trained in {train_time:.2f} seconds! (Representation: {rep_name} + Logistic Regression)")
        
        # Add results to new dataframe
        df_results = df_new.copy()
        df_results["inclusion_score"] = scores
        df_results["rank"] = df_results["inclusion_score"].rank(ascending=False).astype(int)
        df_results = df_results.sort_values("rank").reset_index(drop=True)
        
        # ----
        # RESULTS
        # ----
        st.divider()
        st.header("📊 Results")
        
        # Compute priority subset
        n_new = len(df_new)
        ranked_idx = np.argsort(scores)[::-1]
        
        if has_new_labels:
            y_new = df_new[label_col].values
            ranked_labels = y_new[ranked_idx]
            total_rel = y_new.sum()
            
            # Find subset size for target recall
            cumsum = np.cumsum(ranked_labels)
            target_count = int(np.ceil(total_rel * (recall_target / 100)))
            subset_idx = np.searchsorted(cumsum, target_count)
            subset_size = subset_idx + 1
            wss = 1 - subset_size / n_new
            
            # Metrics
            st.subheader(f"Performance at {recall_target}% Recall Target")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Priority Subset Size", f"{subset_size:,} of {n_new:,}")
            col2.metric("Screening Reduction", f"{wss:.1%}")
            col3.metric(f"WSS@{recall_target}", f"{wss*100:.1f}%")
            col4.metric("Relevant in New Data", f"{int(total_rel):,} ({total_rel/n_new:.1%})")
            
            # Recall@K table
            st.subheader("Recall@K")
            recall_data = []
            for pct in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
                k = int(n_new * pct)
                rec = ranked_labels[:k].sum() / total_rel
                recall_data.append({
                    "Screened": f"Top {int(pct*100)}%",
                    "Records": f"{k:,}",
                    "Relevant Found": f"{int(ranked_labels[:k].sum())} / {int(total_rel)}",
                    "Recall": f"{rec:.1%}"
                })
            st.dataframe(pd.DataFrame(recall_data), use_container_width=True, hide_index=True)
            
            # Discovery curve
            st.subheader("Discovery Curve")
            cum_rel = np.cumsum(ranked_labels)
            recall_curve = cum_rel / total_rel
            prop_screened = np.arange(1, n_new + 1) / n_new
            
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(prop_screened * 100, recall_curve * 100, 
                    label="Model-Ranked", linewidth=2, color="#2196F3")
            ax.plot(prop_screened * 100, prop_screened * 100, 
                    "--", label="Random Screening", linewidth=1.5, color="gray")
            ax.axhline(y=recall_target, color="red", linestyle=":", 
                       alpha=0.7, label=f"{recall_target}% Recall Target")
            ax.set_xlabel("% of Records Screened")
            ax.set_ylabel("% of Relevant Records Found")
            ax.set_title("Discovery Curve")
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 105)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
        else:
            # No labels - just show ranking
            st.info("ℹ️ No labels in new data — showing rankings only (no evaluation metrics).")
            
            # Recommended subset size based on historical inclusion rate
            estimated_relevant = int(n_new * inclusion_rate)
            recommended_k = min(n_new, int(n_new * 0.3))  # suggest top 30%
            
            col1, col2 = st.columns(2)
            col1.metric("Estimated Relevant (based on historical rate)", 
                        f"~{estimated_relevant:,}")
            col2.metric("Recommended Screening Subset (Top 30%)", 
                        f"{recommended_k:,} records")
        
        # ----
        # RANKED OUTPUT TABLE
        # ----
        st.subheader("📋 Ranked Records")
        st.markdown("Records sorted by inclusion probability (highest first).")
        
        display_cols = ["rank", "inclusion_score", title_col, abstract_col]
        if has_new_labels:
            display_cols.insert(2, label_col)
        
        st.dataframe(
            df_results[display_cols].head(50),
            use_container_width=True,
            hide_index=True
        )
        
        if len(df_results) > 50:
            st.caption(f"Showing top 50 of {len(df_results):,} records. Download full results below.")
        
        # ----
        # DOWNLOAD
        # ----
        st.subheader("💾 Download Results")
        
        csv_buffer = io.StringIO()
        df_results.to_csv(csv_buffer, index=False)
        
        st.download_button(
            label="📥 Download Ranked Results (CSV)",
            data=csv_buffer.getvalue(),
            file_name="ranked_screening_results.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True
        )

else:
    # Show placeholder
    st.markdown("---")
    st.markdown("### 👆 Upload both files to get started")
    st.markdown("""
    **Expected CSV format:**
    
    | Title | Abstract | Label |
    |-------|----------|-------|
    | Paper title here... | Abstract text here... | 1 |
    | Another paper... | Another abstract... | 0 |
    
    - **Label**: 1 = included in review, 0 = excluded
    - Labels are required for historical data, optional for new data
    """)
