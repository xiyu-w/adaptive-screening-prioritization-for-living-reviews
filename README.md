# Adaptive Screening Assistant for Systematic Review Updates

A web application that trains a review-specific classifier on a user's historical screening data and returns a ranked priority subset of new records for efficient screening.

## Project Overview

When systematic reviews are updated, researchers must re-screen thousands of new candidate records. This tool reuses historical screening decisions to prioritize new records, reducing manual workload by up to 64% while maintaining ≥95% recall of relevant papers.

## Repository Structure

```
├── app.py                      # Streamlit web application (prototype)
├── screening_pipeline.py       # Baseline pipeline: TF-IDF + LR (CP1)
├── mlp_experiment.py           # MLP comparison experiment (CP2)
├── specter_experiment.py       # SPECTER embedding experiment
├── HISTORICAL_FILE.csv         # Historical screening data (2020)
├── 2025_FILE.csv               # New screening data (2025)
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Code Authorship

All code in this repository was written by the student. Claude (Anthropic) was used for debugging assistance.

- `app.py` — Streamlit web app
- `screening_pipeline.py` — Baseline pipeline (TF-IDF + LR)
- `mlp_experiment.py` — MLP comparison experiment
- `specter_experiment.py` — SPECTER embedding experiment

**External libraries used:**
- scikit-learn, PyTorch, sentence-transformers, Streamlit, matplotlib

No code was copied from external repositories.

## Setup & Installation

### Requirements
- Python 3.8+
- pip

### Install dependencies
```bash
pip install -r requirements.txt
```

### requirements.txt contents:
```
pandas
numpy
scikit-learn
matplotlib
torch
sentence-transformers
streamlit
```

## How to Run

### 1. Run the Streamlit App (Prototype Demo)
```bash
pip install streamlit
streamlit run app.py
```
Then open http://localhost:8501 in your browser. Upload the two CSV files and click "Train Model & Rank New Records."

### 2. Run the Baseline Pipeline (TF-IDF + Logistic Regression)
```bash
python screening_pipeline.py
```
Update the `HISTORICAL_FILE` path at the top of the script. Outputs: cross-validation results, discovery curve plot, recall@K bar chart.

### 3. Run the MLP Comparison Experiment
```bash
python mlp_experiment.py
```
Compares Logistic Regression vs. MLP on both cross-validation and cross-temporal deployment. Outputs: comparison charts and results table.

### 4. Run the SPECTER Embedding Experiment
```bash
python specter_experiment.py
```
First run downloads the SPECTER model (~400MB). Compares TF-IDF vs. SPECTER embeddings across both classifiers and evaluation settings. Outputs: full 4-model × 2-evaluation comparison table and charts.

## Data

- **HISTORICAL_FILE.csv**: 3,620 records from a 2020 systematic review search on learning analytics in higher education. 258 included (7.1%), 3,362 excluded.
- **2025_FILE.csv**: 1,302 records from a 2025 update search. 77 included (5.9%), 1,225 excluded.

Both files contain three columns: `TITLE_COL`, `ABSTRACT_COL`, `LABEL_COL` (1=included, 0=excluded).

## Key Results

| Model | CV WSS@95 | Deploy WSS@95 | CV R@30% | Deploy R@30% |
|-------|-----------|---------------|----------|--------------|
| TF-IDF + LR | **64.1%** | **63.8%** | **91.1%** | 85.7% |
| TF-IDF + MLP | 38.9% | 41.9% | 77.1% | 63.6% |
| SPECTER + LR | 56.5% | 58.3% | 82.6% | **87.0%** |
| SPECTER + MLP | 60.8% | 53.3% | 86.0% | 81.8% |

## LLM Acknowledgment

Claude (Anthropic) was used for debugging assistance during code development.
