# ExplainSpam AI — Project Documentation

**Version:** 1.0  
**Type:** Explainable AI Educational Platform  
**Domain:** Natural Language Processing + Machine Learning  
**Portfolio Level:** Diploma AIML

---

## 1. Introduction

### 1.1 What Is ExplainSpam AI?

ExplainSpam AI is an **Explainable Artificial Intelligence (XAI) platform** designed to make the decision-making process of a spam classification model fully transparent and understandable.

Unlike a conventional spam detector — which gives only a binary output (Spam or Ham) — ExplainSpam AI treats **the explanation as the primary product**. Every analysis goes through 10 stages, each designed to reveal a different layer of how the model processes and classifies a message.

### 1.2 Why Explainability Matters

Modern machine learning models are often treated as black boxes: they produce predictions, but the reasoning is invisible. This has consequences in:

- **Trust**: Users cannot verify whether a decision is correct or biased
- **Debugging**: Developers cannot identify what the model is overfitting on
- **Education**: Students cannot learn *how* a model works from its output alone
- **Regulation**: Legal frameworks (e.g., GDPR) increasingly require explainability

ExplainSpam AI addresses all four concerns in the context of NLP spam classification.

---

## 2. Dataset

### 2.1 Source

SMS Spam Collection Dataset — one of the most widely used benchmark datasets for spam classification research.

### 2.2 Properties

| Property | Detail |
|----------|--------|
| File | `ham_or_spam_mail.csv` |
| Encoding | Latin-1 |
| Rows | 5,574 (2 NaN rows removed → 5,572 usable) |
| Ham messages | 4,825 |
| Spam messages | 747 |
| Class balance | 86.6% ham / 13.4% spam |
| Columns used | `Category`, `Message` |
| Columns dropped | `Unnamed: 2`, `Unnamed: 3` |

### 2.3 Preprocessing Notes

The dataset has a mild class imbalance (approximately 6.5:1 ham-to-spam ratio). This is handled by:
- Evaluating models on **weighted F1** (which accounts for class imbalance)
- Using **stratified train/test splitting** to preserve the class ratio

---

## 3. Text Preprocessing Pipeline

The preprocessing pipeline transforms raw, noisy text into a form that the ML model can effectively process. Each step is shown to the user for educational purposes.

### 3.1 Pipeline Stages

```
Raw Text
    └─► 1. Lowercase conversion
          └─► 2. Punctuation removal (string.punctuation)
                └─► 3. Whitespace normalization
                      └─► 4. Tokenization (split)
                            └─► 5. Stopword removal (NLTK English)
                                  └─► 6. Lemmatization (WordNetLemmatizer)
                                        └─► Final tokens
```

### 3.2 Implementation Details

**Lowercase Conversion**  
Normalizes case variation. "FREE", "Free", and "free" all become "free", preventing the model from treating them as different features.

**Punctuation Removal**  
Uses Python's `str.maketrans` with `string.punctuation` to strip all 32 standard ASCII punctuation characters. This prevents tokens like `"free!"` and `"free"` from being treated separately.

**Stopword Removal**  
NLTK's English stopword list (179 words) removes high-frequency, low-information words such as "the", "is", "at", "which". These words are nearly equally distributed across spam and ham messages and provide little discriminative power.

**Lemmatization**  
WordNetLemmatizer reduces words to their base (lemma) form using linguistic morphology rules:
- Running → run
- Offers → offer
- Winners → winner
- Claiming → claim

This reduces vocabulary size and merges semantically identical tokens.

---

## 4. Feature Engineering: TF-IDF

### 4.1 What is TF-IDF?

**Term Frequency × Inverse Document Frequency** is a numerical statistic that measures how important a word is to a document within a corpus.

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

Where:
- **TF(t, d)** = (count of term *t* in document *d*) / (total terms in *d*)
- **IDF(t)** = log(N / df(t)) where N = total documents, df(t) = documents containing *t*

### 4.2 Vectorizer Configuration

```python
TfidfVectorizer(
    max_features = 5000,     # top 5,000 terms by corpus frequency
    ngram_range  = (1, 2),   # unigrams AND bigrams (e.g., "click here")
    sublinear_tf = True,     # apply log(1 + tf) to dampen high TF values
    min_df       = 2,        # ignore terms appearing in fewer than 2 docs
)
```

**Why bigrams?** Phrases like "click here", "call now", "free prize" are important spam signals. Unigrams alone miss the co-occurrence signal.

**Why sublinear_tf?** Without it, a word appearing 100 times gets 100× weight over one appearing once. With sublinear_tf, the weight grows as log(1 + tf), making the model more robust.

### 4.3 Using TF-IDF for Explanation

For each input message, the TF-IDF weight of each recognized token is computed and displayed. This shows the user **which words had the most statistical significance** in this specific message — a direct, interpretable explanation.

---

## 5. Machine Learning Models

### 5.1 Multinomial Naive Bayes

**Algorithm**: Applies Bayes' theorem under the assumption of conditional independence between features.

$$P(\text{Spam} | \text{message}) \propto P(\text{Spam}) \times \prod_{i} P(w_i | \text{Spam})$$

**Why chosen for XAI?**  
- `feature_log_prob_` attribute exposes the log-probability of each feature given each class
- Log-prob difference `feature_log_prob_[spam] - feature_log_prob_[ham]` directly measures a word's discriminative power
- This is a real model parameter — no approximation needed

**Hyperparameter**: `alpha=0.1` (Laplace smoothing to handle unseen terms)

### 5.2 Logistic Regression

**Algorithm**: Fits a linear decision boundary in TF-IDF feature space using the logistic (sigmoid) function.

$$P(\text{Spam}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$

**Why chosen for XAI?**  
- `coef_` attribute gives the exact coefficient for every feature
- Positive coefficient → word increases spam probability
- Negative coefficient → word decreases spam probability (ham indicator)
- Magnitude indicates strength of association

**Hyperparameters**: `max_iter=1000`, `C=1.0` (L2 regularization), `random_state=42`

### 5.3 Model Selection

The model with the higher **weighted F1 score** on the held-out test set is automatically selected. Weighted F1 is chosen because:
- It accounts for class imbalance (unlike plain accuracy)
- It balances both precision and recall
- It weights each class's contribution by its support (frequency)

### 5.4 Typical Results

| Metric | Multinomial NB | Logistic Regression |
|--------|---------------|---------------------|
| Accuracy | ~98% | ~96% |
| Precision | ~96% | ~98% |
| Recall | ~93% | ~85% |
| F1 (weighted) | ~97.9% | ~96.8% |
| ROC AUC | ~99% | ~99% |

*Results may vary slightly by run due to different random seeds.*

---

## 6. Explainable AI Engine

### 6.1 TF-IDF Weight Explanation (Stage 4)

For each token in the input message that exists in the trained vocabulary:

```python
tfidf_weight = (token_count / total_tokens) × idf_value
```

This is computed **live** using the trained vectorizer's IDF table — not approximated. It directly answers: "Which words in this message had the highest statistical significance?"

### 6.2 Model Evidence Explanation (Stage 7)

For **Logistic Regression** (if selected as best model):
- For each token in the message, its LR coefficient (`coef_[0][vocab_index]`) is retrieved
- Tokens with high positive coefficients = strong spam indicators in this message
- Tokens with highly negative coefficients = strong ham indicators in this message

For **Naive Bayes** (if selected as best model):
- For each token, the log-prob difference is computed: `feature_log_prob_[1] - feature_log_prob_[0]`
- High positive difference = strongly associated with spam class

**Critically**: Only tokens that are *actually present in the input message* are shown. There is no interpolation, summarization, or fabrication.

### 6.3 Counterfactual "What If" Analysis (Stage 8)

This answers: "What small change would likely shift the prediction?"

- **For spam predictions**: 
  - Shows spam-associated tokens in the message (remove these to reduce spam signal)
  - Shows top ham-associated tokens NOT in the message (add these to increase ham signal)
- **For ham predictions**:
  - Shows top spam-associated tokens NOT in the message (adding these would increase spam probability)

All suggestions come from the model's top-ranked feature lists — not from heuristics.

### 6.4 Confidence Interpretation (Stage 9)

Probability thresholds are translated to plain English:

| Confidence | Label | Explanation Template |
|-----------|-------|---------------------|
| ≥ 95% | Highly confident | Several statistically significant terms found |
| ≥ 80% | Confident | Notable alignment with predicted class |
| ≥ 65% | Moderately confident | Mixed signals — both class features present |
| < 65% | Uncertain | Near decision boundary — weak signal |

### 6.5 Rule-Based Pattern Detector (Stage 5)

Nine transparent regex patterns are applied. Each shows:
- Whether the pattern was triggered (True/False)
- The exact text that triggered it (no inference, no ML)

This section is explicitly rule-based and labeled as such. It demonstrates how rule-based systems and ML can complement each other transparently.

---

## 7. Application Architecture

### 7.1 Module Structure

```
explainspam_ai.py
│
├── SECTION 0  — Imports, configuration, global state (MODEL_DATA dict)
├── SECTION 1  — Data loading (load_dataset)
├── SECTION 2  — Preprocessing (preprocess_steps, get_clean_text)
├── SECTION 3  — Training (train_models, _calc_metrics)
├── SECTION 4  — XAI Engine (get_tfidf_weights, get_model_evidence,
│               explain_confidence, generate_whatif)
├── SECTION 5  — Pattern Detector (PATTERN_RULES, detect_patterns)
├── SECTION 6  — Text Statistics (compute_text_stats)
├── SECTION 7  — Prediction (predict_message)
├── SECTION 8  — Display Helpers (print_stage_1 through print_stage_10)
├── SECTION 9  — Analysis Orchestrator (analyze_message)
├── SECTION 10 — Model Explorer (show_model_explorer)
├── SECTION 11 — Model Benchmarks (show_model_benchmarks)
├── SECTION 12 — Preset Demos (PRESET_DEMOS, show_preset_demos)
├── SECTION 13 — About Page (show_about)
├── SECTION 14 — Startup display (show_training_results)
├── SECTION 15 — Main Menu (show_menu, main)
```

### 7.2 Global State Design

`MODEL_DATA` is a single dictionary populated by `train_models()`. It uses `.update()` (not reassignment) to preserve object references across Python's module import system.

### 7.3 UI Framework

Uses the **Rich** library for terminal UI:
- `Console` — text output with markup support
- `Panel` — bordered containers for analysis stages
- `Table` — structured data display
- `Rule` — horizontal dividers as section headers
- `Prompt` — user input
- Color scheme: Spam = red, Ham = green, XAI = cyan, Warning = yellow

---

## 8. XAI Principles and Constraints

### 8.1 What ExplainSpam AI Will Always Do

- Show every preprocessing transformation
- Source all explanations from real model parameters (`coef_`, `feature_log_prob_`, `idf_`)
- Label rule-based sections explicitly as rule-based
- Clearly identify which model made the prediction
- Show actual probability values, not rounded or inflated scores

### 8.2 What ExplainSpam AI Will Never Do

| Prohibited | Reason |
|-----------|--------|
| Emotion detection | Not supported by any component |
| Formality scoring | No model trained for this |
| Sentiment analysis | Outside scope |
| Fabricated feature importance | Would violate XAI trust |
| Psychology estimation | No training basis |
| Invented threat intelligence | Misleading and dishonest |

---

## 9. Model Explorer Feature

The Model Explorer extracts and displays the model's learned associations directly from its internal parameters:

- **Logistic Regression**: Sorts `coef_[0]` ascending/descending
- **Naive Bayes**: Sorts `feature_log_prob_[1] - feature_log_prob_[0]` ascending/descending

A relative importance bar is computed as:
```
relative = |score| / max(|scores|)
bar_length = int(relative × 15) characters
```

This normalizes all scores to [0, 1] for visual comparison.

---

## 10. Model Benchmarks Feature

Full evaluation on the held-out test set (20% of data, stratified):

| Metric | Definition |
|--------|-----------|
| Accuracy | (TP + TN) / total |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2 × (P × R) / (P + R) |
| F1 Weighted | F1 weighted by class support |
| ROC AUC | Area under Receiver Operating Characteristic curve |

Confusion matrix is displayed in ASCII table format with labels for each cell type (True Positive, False Positive, False Negative, True Negative) and an educational glossary.

---

## 11. Known Limitations

1. **No post-hoc XAI methods**: SHAP and LIME are not implemented. The explanation uses the model's native parameters (coefficients, log-probs), which is simpler but limited to intrinsically interpretable models.

2. **Single-message analysis**: Batch processing is not supported in the terminal version.

3. **English only**: The NLTK stopword list and lemmatizer are English-specific.

4. **Training on startup**: Models are retrained every application launch. This takes ~15 seconds on standard hardware.

5. **Binary classification only**: The model outputs Spam or Ham. Multi-class NLP tasks (e.g., phishing vs. scam vs. promo) are not covered.

---

*ExplainSpam AI — Technical Documentation v1.0*  
*"Understanding Every Prediction."*
