# ExplainSpam AI

> **"Understanding Every Prediction."**

An **Explainable AI (XAI) educational platform** for NLP spam classification — built as a Diploma AIML portfolio project.

> ⚠️ **This is NOT a spam detector.**
> The goal is to transparently explain *how* and *why* a machine learning model classifies messages — making the ML decision-making process visible, understandable, and educational.

---

## Table of Contents

- [Project Goal](#project-goal)
- [Workflow](#workflow)
- [Dataset](#dataset)
- [Machine Learning Models](#machine-learning-models)
- [Explainable AI Features](#explainable-ai-features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Screenshots](#screenshots)
- [Future Work](#future-work)

---

## Project Goal

Standard spam detectors give you a label: **Spam** or **Ham**.

**ExplainSpam AI** goes further. For every message, it answers:

| Question | What ExplainSpam AI Shows |
|----------|--------------------------|
| *What happened to my text?* | Step-by-step preprocessing pipeline |
| *Which words mattered?* | Real TF-IDF weights per token |
| *Why did the model decide this?* | Model coefficients / log-probabilities |
| *What patterns were detected?* | Transparent regex-based rules |
| *What would change the result?* | Counterfactual "What If" analysis |
| *How confident is the model?* | Plain-English confidence interpretation |

The application demonstrates **Explainable Machine Learning** in a way that is appropriate for a portfolio, interview, or academic review.

---

## Workflow

```
User enters a message
        │
        ▼
┌─────────────────────────────────┐
│  Stage 1   │  Input Message     │
├─────────────────────────────────┤
│  Stage 2   │  Preprocessing     │  Lowercase → Punctuation → Stopwords → Lemmatize
├─────────────────────────────────┤
│  Stage 3   │  Text Statistics   │  Words, Chars, Lexical Diversity, Reading Time
├─────────────────────────────────┤
│  Stage 4   │  TF-IDF Keywords   │  Real term weights from the trained vectorizer
├─────────────────────────────────┤
│  Stage 5   │  Pattern Analysis  │  9 transparent rule-based checks (regex)
├─────────────────────────────────┤
│  Stage 6   │  Model Prediction  │  Spam/Ham + probability scores
├─────────────────────────────────┤
│  Stage 7   │  Why? (XAI Core)   │  Model coefficients / log-probs per token
├─────────────────────────────────┤
│  Stage 8   │  What If...?       │  Counterfactual token-level suggestions
├─────────────────────────────────┤
│  Stage 9   │  Confidence        │  Plain-English interpretation of probability
├─────────────────────────────────┤
│  Stage 10  │  Final Summary     │  Classification + key reasons + recommendation
└─────────────────────────────────┘
```

---

## Dataset

**SMS Spam Collection Dataset**

| Property | Value |
|----------|-------|
| Source | UCI Machine Learning Repository |
| Total Messages | 5,574 |
| Ham (Legitimate) | 4,825 |
| Spam | 747 |
| Encoding | latin-1 |
| Columns Used | `Category`, `Message` |

Unnamed/extra columns are automatically dropped at load time.

---

## Machine Learning Models

### Text Preprocessing Pipeline

```
Raw Text
   └─► Lowercase
         └─► Punctuation Removal
               └─► Stopword Removal  (NLTK English stopwords)
                     └─► Lemmatization  (WordNetLemmatizer)
                           └─► Final Tokens
```

### Feature Engineering

- **TF-IDF Vectorizer** (`max_features=5000`, `ngram_range=(1,2)`, `sublinear_tf=True`)
- Vocabulary built on training data only (no data leakage)

### Classifiers

| Model | Why Included |
|-------|-------------|
| **Multinomial Naive Bayes** | Fast, interpretable, log-probabilities per feature |
| **Logistic Regression** | Coefficients directly measure feature importance |

**Auto-selection**: The model with the higher **weighted F1 score** on the held-out test set is automatically selected.

### Why These Models for XAI?

Both Naive Bayes and Logistic Regression are **intrinsically interpretable** — they expose their internal weights/probabilities directly, which is what the explanation engine uses. No post-hoc approximation (like LIME or SHAP) is needed.

---

## Explainable AI Features

### 1. Step-by-Step Preprocessing Display
Every transformation from raw text to model input is shown interactively.

### 2. TF-IDF Term Weights
For each token in the input message that exists in the model's vocabulary, its real TF-IDF weight (TF × IDF) is computed and displayed.

### 3. Model Evidence (Why This Prediction?)
- **Logistic Regression**: Displays the actual `coef_` value for each token
- **Naive Bayes**: Displays the `feature_log_prob_[spam] - feature_log_prob_[ham]` difference
- Only tokens present in the input message are shown — no fabrication

### 4. Counterfactual Analysis ("What If...?")
- For spam predictions: lists spam-associated tokens that could be removed to shift the classification
- For ham predictions: lists spam-associated terms that, if added, would increase spam probability
- All suggestions come from the model's top-ranked terms

### 5. Transparent Pattern Detection
Nine regex-based rules detect specific text patterns with full transparency:
- URL/Link, Phone Number, Money Reference, Reward Language, Urgency Language
- OTP Reference, Password Request, Banking Terms, Promotional Language
- Each shows the **exact text match** that triggered it

### 6. Confidence Interpretation
Probability scores are translated into plain English explanations with threshold-based reasoning.

### 7. Model Explorer
Displays the top 30 spam-associated and top 30 ham-associated terms extracted directly from the trained model's parameters.

### 8. Model Benchmarks
Full evaluation metrics with educational glossary:
- Accuracy, Precision, Recall, F1, ROC AUC
- Confusion Matrix (True Positive, False Positive, False Negative, True Negative)
- Model comparison table

---

## Project Structure

```
MAIL HAM OR SPAM DETECTOR/
│
├── explainspam_ai.py           ← Main terminal application
├── explainspam_ai.ipynb        ← Jupyter notebook version
├── ham_or_spam_mail.csv        ← SMS Spam Collection dataset
├── requirements.txt            ← Python dependencies
├── README.md                   ← This file
├── PROJECT_DOCUMENTATION.md    ← Deep technical documentation
└── PROJECT_SUMMARY.md          ← Portfolio executive summary
```

---

## Installation

### Prerequisites
- Python 3.8+
- pip

### Steps

```bash
# 1. Navigate to project directory
cd "MAIL HAM OR SPAM DETECTOR"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the application
python explainspam_ai.py
```

The application will automatically:
- Download required NLTK resources on first run
- Train both models on the dataset
- Display model comparison and auto-select the best model

---

## Usage

### Main Menu Options

```
[1]  Analyze a Message          ← Enter any message for full XAI analysis
[2]  Model Explorer             ← View top spam/ham words from the trained model
[3]  Model Benchmarks           ← Accuracy, F1, Confusion Matrix, ROC AUC
[4]  Preset Demo Messages       ← 5 ready-to-run examples
[5]  About ExplainSpam AI
[0]  Exit
```

### Preset Demos

| Demo | Expected Label |
|------|---------------|
| Lottery Scam | SPAM |
| Bank OTP Phishing | SPAM |
| Personal Conversation | HAM |
| Shopping Promotion | SPAM |
| Meeting Reminder | HAM |

### Jupyter Notebook

```bash
jupyter notebook explainspam_ai.ipynb
```

Run all cells sequentially. The notebook mirrors the terminal application in an interactive, section-by-section format.

---

## Screenshots

*The terminal interface uses Rich for professional formatting with color-coded panels, tables, and progress indicators.*

**Main Menu** — Clean, structured navigation  
**Stage 7 (Why?)** — Model coefficients per token, clearly sourced  
**Model Explorer** — 30 spam + 30 ham words with relative importance bars  
**Benchmarks** — Side-by-side model comparison with confusion matrices

---

## XAI Principles Enforced

| ✅ What ExplainSpam AI Does | ❌ What It Deliberately Avoids |
|-----------------------------|-------------------------------|
| Shows real TF-IDF weights | Fabricated confidence scores |
| Uses actual model coefficients | Emotion or sentiment estimation |
| Transparent regex patterns | Psychology or formality detection |
| Plain-English probability explanation | Invented threat intelligence |
| Real model vocabulary | Post-hoc approximations without disclosure |

---

## Future Work

- [ ] **SHAP Integration** — Add SHAP values as an alternative explanation layer
- [ ] **LIME Explanations** — Local Interpretable Model-agnostic Explanations
- [ ] **Web Interface** — Flask/Streamlit dashboard for browser-based access
- [ ] **Multi-language Support** — Extend to non-English spam datasets
- [ ] **Live Training Visualization** — Show model learning curves during training
- [ ] **Adversarial Examples** — Demonstrate how small perturbations affect predictions
- [ ] **Batch Analysis** — Analyze CSV files of messages in bulk
- [ ] **Export Reports** — PDF/HTML export of analysis results

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `pandas` | Dataset loading and manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | TF-IDF, models, metrics |
| `nltk` | Tokenization, stopwords, lemmatization |
| `rich` | Professional terminal UI |
| `matplotlib` | Reserved for chart export |

---

*ExplainSpam AI — Built for Diploma AIML Portfolio*  
*"Understanding Every Prediction."*
