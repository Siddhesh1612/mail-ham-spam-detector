#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║              ExplainSpam AI  —  "Understanding Every Prediction."              ║
║                                                                                ║
║  An Explainable AI Educational Platform for NLP Spam Classification           ║
║  Built for Diploma AIML Portfolio  |  Author: ExplainSpam AI Project           ║
╚══════════════════════════════════════════════════════════════════════╝

This application is NOT focused on classifying spam.
It explains HOW and WHY a machine learning model reached its decision.
Prediction is only one stage. Explanation is the main product.
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 0 — IMPORTS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

import os
import re
import sys
import time
import warnings
import string
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)
from sklearn.preprocessing import LabelEncoder

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.rule import Rule
from rich.prompt import Prompt
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.style import Style
from rich.align import Align
from rich import box
from rich.padding import Padding

warnings.filterwarnings("ignore")

# ─── Console & Theme ─────────────────────────────────────────────────────────
console = Console(width=100)

SPAM_STYLE    = "bold red"
HAM_STYLE     = "bold green"
XAI_STYLE     = "bold cyan"
INFO_STYLE    = "bold yellow"
HEADER_STYLE  = "bold white"
DIM_STYLE     = "dim white"
ACCENT_STYLE  = "bold magenta"
WARN_STYLE    = "yellow"

# ─── Dataset path ────────────────────────────────────────────────────────────
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ham_or_spam_mail.csv")

# ─── NLTK Downloads ──────────────────────────────────────────────────────────
def _ensure_nltk():
    for pkg in ["punkt", "stopwords", "wordnet", "punkt_tab", "omw-1.4"]:
        try:
            if pkg == "stopwords":
                stopwords.words("english")
            elif pkg == "wordnet":
                WordNetLemmatizer().lemmatize("test")
            elif pkg in ("punkt", "punkt_tab"):
                word_tokenize("test")
        except LookupError:
            nltk.download(pkg, quiet=True)

# ─── Global state ────────────────────────────────────────────────────────────
MODEL_DATA = {}   # populated by train_models()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset() -> pd.DataFrame:
    """Load the SMS Spam Collection dataset, drop unnamed columns, clean labels."""
    df = pd.read_csv(DATASET_PATH, encoding="latin-1")
    df = df[["Category", "Message"]].copy()
    df.dropna(inplace=True)
    df["label"] = (df["Category"].str.lower().str.strip() == "spam").astype(int)
    return df

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — TEXT PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

_lemmatizer  = None
_stop_words  = None

def _get_nlp_tools():
    global _lemmatizer, _stop_words
    if _lemmatizer is None:
        _lemmatizer = WordNetLemmatizer()
        _stop_words = set(stopwords.words("english"))
    return _lemmatizer, _stop_words

def preprocess_steps(text: str) -> dict:
    """
    Return every intermediate step of the preprocessing pipeline.
    Used both for training and for the educational step-by-step display.
    """
    lemmatizer, stop_words = _get_nlp_tools()

    step_original   = text
    step_lower      = text.lower()

    # Remove punctuation but keep spaces
    step_cleaned    = step_lower.translate(str.maketrans("", "", string.punctuation))
    # Remove extra whitespace
    step_cleaned    = re.sub(r"\s+", " ", step_cleaned).strip()

    # Tokenize
    tokens_raw      = step_cleaned.split()

    # Remove stopwords
    tokens_no_stop  = [t for t in tokens_raw if t not in stop_words and len(t) > 1]

    # Lemmatize
    tokens_lemma    = [lemmatizer.lemmatize(t) for t in tokens_no_stop]

    return {
        "original"         : step_original,
        "lowercase"        : step_lower,
        "cleaned"          : step_cleaned,
        "stopwords_removed": " ".join(tokens_no_stop),
        "lemmatized"       : " ".join(tokens_lemma),
        "final_tokens"     : tokens_lemma,
    }

def get_clean_text(text: str) -> str:
    """Return only the final cleaned text string (for model input)."""
    return preprocess_steps(text)["lemmatized"]

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — TF-IDF + MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_models():
    """
    Train MultinomialNB and LogisticRegression.
    Auto-select the best model by weighted F1.
    Populate MODEL_DATA with everything needed for XAI explanations.
    """
    global MODEL_DATA

    console.print()

    # ── Step 1: Load & clean ─────────────────────────────────────────────────
    console.print("  [cyan]⟳  Loading and cleaning dataset...[/cyan]")
    df = load_dataset()
    df["clean_text"] = df["Message"].apply(get_clean_text)

    X = df["clean_text"].to_numpy(dtype=str)
    y = df["label"].to_numpy(dtype=int)

    # ── Step 2: Train/test split ─────────────────────────────────────────────
    console.print("  [cyan]⟳  Splitting into train/test sets...[/cyan]")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Step 3: TF-IDF ───────────────────────────────────────────────────────
    console.print("  [cyan]⟳  Fitting TF-IDF vectorizer...[/cyan]")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    vocab     = vectorizer.get_feature_names_out()
    idf_vals  = vectorizer.idf_

    # ── Step 4: Multinomial Naive Bayes ──────────────────────────────────────
    console.print("  [cyan]⟳  Training Multinomial Naive Bayes...[/cyan]")
    nb_model = MultinomialNB(alpha=0.1)
    nb_model.fit(X_train_tfidf, y_train)
    nb_pred  = nb_model.predict(X_test_tfidf)
    nb_prob  = nb_model.predict_proba(X_test_tfidf)
    nb_metrics = _calc_metrics(y_test, nb_pred, nb_prob[:, 1])

    # ── Step 5: Logistic Regression ──────────────────────────────────────────
    console.print("  [cyan]⟳  Training Logistic Regression...[/cyan]")
    lr_model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr_model.fit(X_train_tfidf, y_train)
    lr_pred  = lr_model.predict(X_test_tfidf)
    lr_prob  = lr_model.predict_proba(X_test_tfidf)
    lr_metrics = _calc_metrics(y_test, lr_pred, lr_prob[:, 1])

    # ── Step 6: Model selection ───────────────────────────────────────────────
    console.print("  [cyan]⟳  Selecting best model by F1 score...[/cyan]")
    if lr_metrics["f1_weighted"] >= nb_metrics["f1_weighted"]:
        best_model   = lr_model
        best_name    = "Logistic Regression"
        best_metrics = lr_metrics
        best_type    = "lr"
    else:
        best_model   = nb_model
        best_name    = "Multinomial Naive Bayes"
        best_metrics = nb_metrics
        best_type    = "nb"

    # ── Step 7: Compute top spam/ham terms from best model ───────────────────
    if best_type == "lr":
        coefs = lr_model.coef_[0]   # positive = spam, negative = ham
        spam_top_idx = np.argsort(coefs)[-50:][::-1]
        ham_top_idx  = np.argsort(coefs)[:50]
        spam_word_scores = [(vocab[i], float(coefs[i])) for i in spam_top_idx]
        ham_word_scores  = [(vocab[i], float(coefs[i])) for i in ham_top_idx]
    else:
        # NB: log-prob difference between spam class (1) and ham class (0)
        diff = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]
        spam_top_idx = np.argsort(diff)[-50:][::-1]
        ham_top_idx  = np.argsort(diff)[:50]
        spam_word_scores = [(vocab[i], float(diff[i])) for i in spam_top_idx]
        ham_word_scores  = [(vocab[i], float(diff[i])) for i in ham_top_idx]

    console.print(f"  [green]✓  Training complete. Best model: {best_name}[/green]")

    MODEL_DATA.update({
        "vectorizer"       : vectorizer,
        "vocab"            : vocab,
        "idf_vals"         : idf_vals,
        "nb_model"         : nb_model,
        "lr_model"         : lr_model,
        "best_model"       : best_model,
        "best_name"        : best_name,
        "best_type"        : best_type,
        "best_metrics"     : best_metrics,
        "nb_metrics"       : nb_metrics,
        "lr_metrics"       : lr_metrics,
        "spam_word_scores" : spam_word_scores,
        "ham_word_scores"  : ham_word_scores,
        "X_test"           : X_test,
        "y_test"           : y_test,
        "X_test_tfidf"     : X_test_tfidf,
        "df"               : df,
    })

    return MODEL_DATA

def _calc_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy"    : accuracy_score(y_true, y_pred),
        "precision"   : precision_score(y_true, y_pred, zero_division=0),
        "recall"      : recall_score(y_true, y_pred, zero_division=0),
        "f1"          : f1_score(y_true, y_pred, zero_division=0),
        "f1_weighted" : f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "roc_auc"     : roc_auc_score(y_true, y_prob),
        "conf_matrix" : confusion_matrix(y_true, y_pred),
        "y_pred"      : y_pred,
        "y_prob"      : y_prob,
        "y_true"      : y_true,
    }

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — XAI EXPLANATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def get_tfidf_weights_for_message(clean_tokens: list) -> list:
    """
    For each token in the message that exists in the TF-IDF vocabulary,
    return (token, tfidf_weight) sorted by weight descending.
    This uses the IDF values from the trained vectorizer — real model data.
    """
    vectorizer = MODEL_DATA["vectorizer"]
    vocab      = MODEL_DATA["vocab"]
    vocab_set  = set(vocab)
    vocab_idx  = {w: i for i, w in enumerate(vocab)}

    # TF for this message
    token_counts = Counter(clean_tokens)
    total_tokens = max(len(clean_tokens), 1)

    results = []
    for token, count in token_counts.items():
        if token in vocab_set:
            tf  = count / total_tokens
            idf = vectorizer.idf_[vocab_idx[token]]
            results.append((token, round(tf * idf, 4)))

    results.sort(key=lambda x: x[1], reverse=True)
    return results

def get_model_evidence_for_message(clean_tokens: list) -> dict:
    """
    Return which tokens in this message are top spam/ham indicators
    according to the trained model (LR coefficients or NB log-probs).
    Returns real model values — no fabrication.
    """
    spam_scores = {w: s for w, s in MODEL_DATA["spam_word_scores"]}
    ham_scores  = {w: s for w, s in MODEL_DATA["ham_word_scores"]}

    found_spam = []
    found_ham  = []

    for token in set(clean_tokens):
        if token in spam_scores:
            found_spam.append((token, spam_scores[token]))
        if token in ham_scores:
            found_ham.append((token, ham_scores[token]))

    found_spam.sort(key=lambda x: x[1], reverse=True)
    found_ham.sort(key=lambda x: x[1])   # most ham = most negative

    return {
        "spam_evidence": found_spam[:10],
        "ham_evidence" : found_ham[:10],
    }

def explain_confidence(spam_prob: float, prediction: int) -> str:
    """
    Generate a textual explanation of model confidence.
    Based purely on the probability value and what it means statistically.
    """
    conf = spam_prob if prediction == 1 else (1 - spam_prob)

    if conf >= 0.95:
        level = "highly confident"
        reason = ("The message contains several statistically significant terms "
                  "that the model has consistently associated with this class "
                  "during training.")
    elif conf >= 0.80:
        level = "confident"
        reason = ("The message contains notable terms that align well with "
                  "the trained classification boundary.")
    elif conf >= 0.65:
        level = "moderately confident"
        reason = ("The message shares characteristics with both classes. "
                  "Some terms point strongly in one direction, "
                  "but others introduce uncertainty.")
    else:
        level = "uncertain"
        reason = ("The message is close to the decision boundary. "
                  "The vocabulary does not strongly favour either class, "
                  "suggesting it shares features common to both spam and ham.")

    label = "spam" if prediction == 1 else "ham (legitimate)"
    return (
        f"The classifier is [bold]{level}[/bold] in predicting this as [bold]{label}[/bold]. "
        f"{reason}"
    )

def generate_whatif(clean_tokens: list, prediction: int, spam_prob: float) -> dict:
    """
    Generate counterfactual suggestions:
    - If spam: which tokens to remove to reduce spam probability?
    - If ham:  which tokens to add to increase spam probability (educational)?
    Sourced entirely from the trained model's spam/ham word rankings.
    """
    spam_scores = dict(MODEL_DATA["spam_word_scores"][:30])
    ham_scores  = dict(MODEL_DATA["ham_word_scores"][:30])
    token_set   = set(clean_tokens)

    if prediction == 1:   # predicted spam
        # Tokens in message that are known spam indicators → suggest removing
        remove_candidates = [(t, spam_scores[t]) for t in token_set if t in spam_scores]
        remove_candidates.sort(key=lambda x: x[1], reverse=True)

        # Top ham terms NOT in message → suggest adding
        add_candidates = [(t, s) for t, s in MODEL_DATA["ham_word_scores"][:30]
                          if t not in token_set][:5]

        return {
            "mode"             : "spam",
            "remove_tokens"    : [t for t, _ in remove_candidates[:6]],
            "add_tokens"       : [t for t, _ in add_candidates],
            "remove_effect"    : "would reduce spam-associated statistical weight",
            "add_effect"       : "would add ham-associated terms that may shift classification",
        }
    else:   # predicted ham
        # Top spam terms NOT in message → illustrate what would increase spam prob
        add_spam_candidates = [(t, s) for t, s in MODEL_DATA["spam_word_scores"][:30]
                               if t not in token_set][:6]

        # Ham terms in message → removing these reduces ham signal
        remove_ham = [(t, ham_scores[t]) for t in token_set if t in ham_scores][:4]

        return {
            "mode"          : "ham",
            "add_tokens"    : [t for t, _ in add_spam_candidates],
            "remove_tokens" : [t for t, _ in remove_ham],
            "add_effect"    : "would introduce spam-associated vocabulary",
            "remove_effect" : "would reduce ham-associated signal",
        }

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — SUSPICIOUS PATTERN DETECTOR (Transparent Rule-Based)
# ─────────────────────────────────────────────────────────────────────────────

# Each rule is a dict with:
#   name        — display label
#   pattern     — compiled regex
#   extract_fn  — callable(message, regex) → list[str] of clean trigger words

def _extract_fullmatch(message: str, pattern: re.Pattern) -> list:
    """Return the full match strings (not sub-groups) for every occurrence."""
    return list(dict.fromkeys(m.group(0) for m in pattern.finditer(message)))

def _extract_group1(message: str, pattern: re.Pattern) -> list:
    """Return the first captured group for every match (keyword rules)."""
    seen, out = set(), []
    for m in pattern.finditer(message):
        word = m.group(1)
        key  = word.lower()
        if key not in seen:
            seen.add(key)
            out.append(word)
    return out

PATTERN_RULES = [
    {
        # Full URLs with scheme (http/https)
        "name"      : "Contains HTTP/HTTPS URL",
        "pattern"   : re.compile(r"https?://[^\s]+", re.IGNORECASE),
        "extract_fn": _extract_fullmatch,
    },
    {
        # Bare domain links without scheme  (www.example.com  or  example.com)
        # The (?<!://) prevents matching domains that were already captured as http URLs
        "name"      : "Contains Bare Domain Link",
        "pattern"   : re.compile(
            r"(?<!://)(?:www\.\S+|\b[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?"
            r"\.(?:com|net|org|in|io|co|uk|info|biz)\b)",
            re.IGNORECASE,
        ),
        "extract_fn": _extract_fullmatch,
    },
    {
        "name"      : "Contains Phone Number",
        "pattern"   : re.compile(
            r"(?:\+?\d[\d\s\-\(\)]{7,}\d|\b\d{10,}\b)"
        ),
        "extract_fn": _extract_fullmatch,
    },
    {
        # Currency symbols with amounts  OR  high-value money keywords
        "name"      : "Contains Money Reference",
        "pattern"   : re.compile(
            r"(?:[\$£€₹]\s*\d[\d,]*(?:\.\d+)?"   # $500  £1,000
            r"|\d[\d,]*(?:\.\d+)?\s*[\$£€₹]"     # 500$
            r"|\b(?:cash|prize|jackpot|lakh|crore|\d+\s*(?:rs|inr|usd|gbp))\b)",
            re.IGNORECASE,
        ),
        "extract_fn": _extract_fullmatch,
    },
    {
        # Reward & winning vocabulary
        "name"      : "Contains Reward Language",
        "pattern"   : re.compile(
            r"\b(winner|winning|won|selected|congratulations|congrats|reward|awarded"
            r"|gift|lucky|bonus|prize|free|giveaway|jackpot|earn)\b",
            re.IGNORECASE,
        ),
        "extract_fn": _extract_group1,
    },
    {
        "name"      : "Contains Urgency Language",
        "pattern"   : re.compile(
            r"\b(urgent|urgently|immediately|expire|expires|expiring|last chance"
            r"|act now|limited time|limited offer|hurry|deadline|today only"
            r"|don.?t miss|do not miss|only \d+ left)\b",
            re.IGNORECASE,
        ),
        "extract_fn": _extract_group1,
    },
    {
        "name"      : "Contains OTP / Verification Code",
        "pattern"   : re.compile(
            r"\b(otp|one.?time.?password|verification.?code|confirm.?code|auth.?code"
            r"|security.?code|access.?code)\b",
            re.IGNORECASE,
        ),
        "extract_fn": _extract_group1,
    },
    {
        "name"      : "Contains Password Request",
        "pattern"   : re.compile(
            r"\b(password|passcode|pin|credentials|login|log.?in|sign.?in|username)\b",
            re.IGNORECASE,
        ),
        "extract_fn": _extract_group1,
    },
    {
        "name"      : "Contains Banking Terms",
        "pattern"   : re.compile(
            r"\b(bank|account|transaction|transfer|debit|credit|atm|kyc|ifsc"
            r"|upi|balance|statement|neft|rtgs|netbanking|net.?banking)\b",
            re.IGNORECASE,
        ),
        "extract_fn": _extract_group1,
    },
    {
        # Promotional call-to-action vocabulary
        "name"      : "Contains Promotional Language",
        "pattern"   : re.compile(
            r"\b(offer|discount|deal|sale|buy now|purchase|subscribe|click here"
            r"|call now|apply now|get now|grab|shop now|order now|redeem"
            r"|coupon|cashback|refund|off|extra \d+%|\d+%\s*off)\b",
            re.IGNORECASE,
        ),
        "extract_fn": _extract_group1,
    },
]

def detect_patterns(message: str) -> list:
    """
    Apply all rule-based patterns.
    Each result carries the rule name, triggered flag, and the exact
    strings from the message that caused the trigger.
    100% transparent — no ML inference.
    """
    results = []
    for rule in PATTERN_RULES:
        matches = rule["extract_fn"](message, rule["pattern"])
        results.append({
            "name"     : rule["name"],
            "triggered": len(matches) > 0,
            "matches"  : matches[:5],   # at most 5 shown
        })
    return results

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — TEXT STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_text_stats(message: str, tokens: list) -> dict:
    words      = message.split()
    chars      = len(message)
    unique     = set(tokens)
    vocab_size = len(unique)
    total_tok  = len(tokens)
    lex_div    = round(vocab_size / max(total_tok, 1), 3)
    # Average adult reads ~238 words/min
    reading_s  = round((len(words) / 238) * 60, 1)

    return {
        "word_count"      : len(words),
        "char_count"      : chars,
        "vocab_size"      : vocab_size,
        "unique_words"    : len(set(words)),
        "lexical_diversity": lex_div,
        "reading_time_s"  : reading_s,
        "token_freq"      : Counter(tokens).most_common(10),
    }

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

def predict_message(message: str) -> dict:
    """Run message through the best trained model. Return prediction + probabilities."""
    vectorizer  = MODEL_DATA["vectorizer"]
    best_model  = MODEL_DATA["best_model"]

    clean = get_clean_text(message)
    vec   = vectorizer.transform([clean])
    pred  = best_model.predict(vec)[0]
    proba = best_model.predict_proba(vec)[0]

    return {
        "prediction"   : int(pred),
        "label"        : "SPAM" if pred == 1 else "HAM",
        "spam_prob"    : float(proba[1]),
        "ham_prob"     : float(proba[0]),
        "confidence"   : float(max(proba)),
        "model_used"   : MODEL_DATA["best_name"],
    }

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — DISPLAY HELPERS (Rich UI)
# ─────────────────────────────────────────────────────────────────────────────

def print_header():
    console.print()
    header = Text()
    header.append("  ExplainSpam AI  ", style="bold white on dark_blue")
    header.append("  ", style="")
    header.append("\"Understanding Every Prediction.\"", style="italic cyan")

    console.print(Panel(
        Align.center(header),
        subtitle="[dim]Explainable AI Educational Platform  |  NLP + Machine Learning[/dim]",
        border_style="bright_blue",
        padding=(1, 4),
        box=box.DOUBLE_EDGE,
    ))
    console.print()

def print_section_banner(number: str, title: str, color: str = "cyan"):
    console.print()
    console.print(Rule(
        f"  [{color}]STAGE {number}[/{color}]  [bold white]{title}[/bold white]  ",
        style=color,
        align="left",
    ))

def print_stage_1(message: str):
    print_section_banner("1", "INPUT MESSAGE", "bright_blue")
    console.print(Panel(
        f"[white]{message}[/white]",
        title="[bold bright_blue]Original Message[/bold bright_blue]",
        border_style="bright_blue",
        padding=(1, 2),
    ))

def print_stage_2(steps: dict):
    print_section_banner("2", "TEXT PREPROCESSING PIPELINE", "cyan")

    pipeline_steps = [
        ("Original Text",         steps["original"],          "white"),
        ("Lowercase",             steps["lowercase"],          "yellow"),
        ("Punctuation Removed",   steps["cleaned"],            "yellow"),
        ("Stopwords Removed",     steps["stopwords_removed"],  "green"),
        ("Lemmatized",            steps["lemmatized"],         "cyan"),
        ("Final Tokens",          str(steps["final_tokens"]),  "bright_cyan"),
    ]

    arrows = ["", "↓", "↓", "↓", "↓", "↓"]

    table = Table(
        show_header=True,
        header_style="bold cyan",
        border_style="dim cyan",
        box=box.SIMPLE_HEAVY,
        padding=(0, 1),
        expand=True,
    )
    table.add_column("Step", style="bold white", width=24)
    table.add_column("Arrow", style="dim cyan", width=3)
    table.add_column("Result", style="white")

    for (step_name, result, color), arrow in zip(pipeline_steps, arrows):
        table.add_row(step_name, arrow, f"[{color}]{result}[/{color}]")

    console.print(table)
    console.print(
        Panel(
            "[dim]Each step above represents a real NLP transformation. "
            "Stopword removal eliminates common words (the, is, and…) that carry "
            "little discriminative information. Lemmatization reduces words to their "
            "root form (running → run, offers → offer).[/dim]",
            title="[dim cyan]ℹ  Educational Note[/dim cyan]",
            border_style="dim cyan",
            padding=(0, 2),
        )
    )

def print_stage_3(stats: dict):
    print_section_banner("3", "TEXT STATISTICS", "yellow")

    table = Table(
        show_header=True,
        header_style="bold yellow",
        border_style="dim yellow",
        box=box.SIMPLE_HEAVY,
        padding=(0, 2),
    )
    table.add_column("Metric",  style="bold white", width=25)
    table.add_column("Value",   style="yellow")

    table.add_row("Word Count",         str(stats["word_count"]))
    table.add_row("Character Count",    str(stats["char_count"]))
    table.add_row("Vocabulary Size",    str(stats["vocab_size"]))
    table.add_row("Unique Words",       str(stats["unique_words"]))
    table.add_row("Lexical Diversity",  str(stats["lexical_diversity"]) +
                  "  [dim](unique_tokens / total_tokens)[/dim]")
    table.add_row("Estimated Read Time",
                  f"{stats['reading_time_s']}s  [dim](at 238 wpm avg)[/dim]")

    console.print(table)

    if stats["token_freq"]:
        console.print()
        freq_table = Table(
            title="[bold yellow]Token Frequency (Post-Preprocessing)[/bold yellow]",
            show_header=True,
            header_style="bold yellow",
            border_style="dim yellow",
            box=box.SIMPLE_HEAVY,
            padding=(0, 2),
        )
        freq_table.add_column("Token", style="white")
        freq_table.add_column("Count", style="yellow", justify="right")
        for tok, cnt in stats["token_freq"]:
            freq_table.add_row(tok, str(cnt))
        console.print(freq_table)

def print_stage_4(tfidf_weights: list):
    print_section_banner("4", "IMPORTANT KEYWORDS  (TF-IDF)", "magenta")

    if not tfidf_weights:
        console.print("[dim]  No terms from this message appear in the trained vocabulary.[/dim]")
        return

    table = Table(
        title="[bold magenta]TF-IDF Weights — Terms from This Message[/bold magenta]",
        show_header=True,
        header_style="bold magenta",
        border_style="dim magenta",
        box=box.SIMPLE_HEAVY,
        padding=(0, 2),
    )
    table.add_column("Rank",   style="dim white", width=6, justify="right")
    table.add_column("Token",  style="bold white")
    table.add_column("TF-IDF Weight",  style="magenta", justify="right")
    table.add_column("Interpretation", style="dim white")

    for i, (token, weight) in enumerate(tfidf_weights[:15], 1):
        if weight >= 0.3:
            interp = "High importance"
        elif weight >= 0.15:
            interp = "Moderate importance"
        else:
            interp = "Low importance"
        table.add_row(str(i), token, f"{weight:.4f}", interp)

    console.print(table)
    console.print(
        "[dim]  TF-IDF = Term Frequency × Inverse Document Frequency. "
        "Higher weight = this term is frequent here but rare across all training messages.[/dim]"
    )

def print_stage_5(patterns: list):
    print_section_banner("5", "SUSPICIOUS PATTERN ANALYSIS  (Rule-Based)", "red")

    triggered = [p for p in patterns if p["triggered"]]
    clean     = [p for p in patterns if not p["triggered"]]

    console.print(
        f"  [dim]Rule-based detection. Each result shows the [bold]exact text[/bold] "
        f"that triggered the pattern. No ML inference in this section.[/dim]"
    )
    console.print()

    table = Table(
        show_header=True,
        header_style="bold red",
        border_style="dim red",
        box=box.SIMPLE_HEAVY,
        padding=(0, 1),
        expand=True,
    )
    table.add_column("Pattern",      style="bold white", width=32)
    table.add_column("Status",       width=10, justify="center")
    table.add_column("Triggered By", style="yellow")

    for p in patterns:
        if p["triggered"]:
            status  = "[bold red]  TRIGGERED[/bold red]"
            matched = ", ".join([f'[bold yellow]"{m}"[/bold yellow]' for m in p["matches"]])
        else:
            status  = "[dim green]  CLEAR[/dim green]"
            matched = "[dim]—[/dim]"
        table.add_row(p["name"], status, matched)

    console.print(table)

    score = len(triggered)
    if score == 0:
        assessment = "[green]No suspicious patterns detected.[/green]"
    elif score <= 2:
        assessment = f"[yellow]{score} pattern(s) detected. Low-to-moderate concern.[/yellow]"
    elif score <= 5:
        assessment = f"[orange1]{score} patterns detected. Multiple suspicious signals present.[/orange1]"
    else:
        assessment = f"[bold red]{score} patterns detected. High concentration of suspicious signals.[/bold red]"

    console.print()
    console.print(Panel(
        f"  Pattern Score: {score} / {len(patterns)}  |  {assessment}",
        title="[bold red]Pattern Summary[/bold red]",
        border_style="red",
        padding=(0, 2),
    ))

def print_stage_6(pred_result: dict):
    print_section_banner("6", "MODEL PREDICTION", "green" if pred_result["prediction"] == 0 else "red")

    label      = pred_result["label"]
    spam_prob  = pred_result["spam_prob"]
    ham_prob   = pred_result["ham_prob"]
    confidence = pred_result["confidence"]
    model_name = pred_result["model_used"]

    label_style = HAM_STYLE if pred_result["prediction"] == 0 else SPAM_STYLE
    label_icon  = "✓  HAM" if pred_result["prediction"] == 0 else "✗  SPAM"
    border_col  = "green" if pred_result["prediction"] == 0 else "red"

    # Confidence bar
    bar_filled  = int(confidence * 30)
    bar_empty   = 30 - bar_filled
    bar_str     = "█" * bar_filled + "░" * bar_empty

    table = Table(
        show_header=False,
        border_style=f"dim {border_col}",
        box=box.SIMPLE_HEAVY,
        padding=(0, 2),
    )
    table.add_column("Field",  style="bold white", width=24)
    table.add_column("Value")

    table.add_row("Prediction",      f"[{label_style}]  {label_icon}  [/{label_style}]")
    table.add_row("Confidence",      f"[bold]{confidence*100:.1f}%[/bold]  [{border_col}]{bar_str}[/{border_col}]")
    table.add_row("Spam Probability",f"[red]{spam_prob*100:.2f}%[/red]")
    table.add_row("Ham Probability", f"[green]{ham_prob*100:.2f}%[/green]")
    table.add_row("Model Used",      f"[cyan]{model_name}[/cyan]")

    console.print(Panel(
        table,
        title=f"[bold {border_col}]Classification Result[/bold {border_col}]",
        border_style=border_col,
        padding=(1, 2),
    ))

def print_stage_7(evidence: dict, pred_result: dict, tfidf_weights: list):
    print_section_banner("7", "WHY THE MODEL PREDICTED THIS", "cyan")

    prediction  = pred_result["prediction"]
    label       = pred_result["label"]
    model_name  = pred_result["model_used"]
    best_type   = MODEL_DATA["best_type"]

    coeff_label = "LR Coefficient" if best_type == "lr" else "Log-Prob Difference"

    spam_ev = evidence["spam_evidence"]
    ham_ev  = evidence["ham_evidence"]

    console.print(Panel(
        f"[dim]The following explanation is derived entirely from [bold]{model_name}[/bold]'s "
        f"trained parameters and the TF-IDF representation of this message. "
        f"No information is fabricated.[/dim]",
        border_style="dim cyan",
        padding=(0, 2),
    ))
    console.print()

    if prediction == 1:
        # Spam
        if spam_ev:
            console.print(
                f"  [cyan]The classifier identified the following tokens from this message "
                f"that have strong spam-associated statistical weight in the trained model:[/cyan]"
            )
            ev_table = Table(
                show_header=True,
                header_style="bold red",
                border_style="dim red",
                box=box.SIMPLE_HEAVY,
                padding=(0, 2),
            )
            ev_table.add_column("Token",         style="bold white")
            ev_table.add_column(coeff_label,     style="red", justify="right")
            ev_table.add_column("Direction",     style="dim white")

            for token, score in spam_ev:
                ev_table.add_row(token, f"{score:.4f}", "→ Increases spam probability")

            console.print(ev_table)
        else:
            console.print(
                "  [yellow]No individual tokens strongly matched the top spam indicators. "
                "The classification may be driven by bigrams or the combined statistical "
                "pattern of multiple lower-weight tokens.[/yellow]"
            )

        if ham_ev:
            console.print()
            console.print(
                "  [dim]The following tokens in this message have ham-associated weight, "
                "but were outweighed by spam-associated terms:[/dim]"
            )
            for token, score in ham_ev[:4]:
                console.print(f"    [dim green]• {token}  ({score:.4f})[/dim green]")

    else:
        # ── HAM prediction ──────────────────────────────────────────────────
        spam_prob = pred_result["spam_prob"]

        # ── Case A: ham with clear ham signal and no spam signal ─────────────
        if ham_ev and not spam_ev:
            console.print(
                "  [cyan]The classifier identified the following tokens that carry "
                "ham-associated statistical weight, and found no significant "
                "spam-associated vocabulary:[/cyan]"
            )
            ev_table = Table(
                show_header=True,
                header_style="bold green",
                border_style="dim green",
                box=box.SIMPLE_HEAVY,
                padding=(0, 2),
            )
            ev_table.add_column("Token",     style="bold white")
            ev_table.add_column(coeff_label, style="green", justify="right")
            ev_table.add_column("Direction", style="dim white")
            for token, score in ham_ev:
                ev_table.add_row(token, f"{score:.4f}", "→ Reduces spam probability")
            console.print(ev_table)

        # ── Case B: ham despite some spam-associated vocabulary ──────────────
        elif ham_ev and spam_ev:
            console.print(
                "  [cyan]This message contains tokens found in both spam and ham "
                "patterns. The classifier predicted HAM because the ham-associated "
                "signal outweighed the spam-associated signal.[/cyan]"
            )
            console.print()

            # Ham evidence table
            console.print("  [bold green]Ham-associated tokens (pulled classification toward HAM):[/bold green]")
            ev_ham = Table(
                show_header=True,
                header_style="bold green",
                border_style="dim green",
                box=box.SIMPLE_HEAVY,
                padding=(0, 2),
            )
            ev_ham.add_column("Token",     style="bold white")
            ev_ham.add_column(coeff_label, style="green", justify="right")
            ev_ham.add_column("Direction", style="dim white")
            for token, score in ham_ev:
                ev_ham.add_row(token, f"{score:.4f}", "→ Reduces spam probability")
            console.print(ev_ham)

            console.print()
            console.print(
                "  [bold red]Spam-associated tokens present (but insufficient to cross the threshold):[/bold red]"
            )
            ev_spam = Table(
                show_header=True,
                header_style="bold red",
                border_style="dim red",
                box=box.SIMPLE_HEAVY,
                padding=(0, 2),
            )
            ev_spam.add_column("Token",     style="bold white")
            ev_spam.add_column(coeff_label, style="red", justify="right")
            ev_spam.add_column("Why not enough", style="dim white")
            for token, score in spam_ev:
                ev_spam.add_row(
                    token, f"{score:.4f}",
                    "Spam weight present, but net balance favours HAM"
                )
            console.print(ev_spam)

            console.print()
            console.print(Panel(
                f"  [dim]Spam probability reached [bold]{spam_prob*100:.1f}%[/bold] — "
                f"below the 50% decision threshold. "
                f"The spam-associated tokens above did raise the spam score, but the "
                f"ham-associated tokens collectively produced a stronger counter-signal. "
                f"The overall vocabulary context tilted the classifier toward HAM.[/dim]",
                title="[bold yellow]Threshold Analysis[/bold yellow]",
                border_style="dim yellow",
                padding=(0, 2),
            ))

        # ── Case C: no strong signal in either direction ─────────────────────
        elif spam_ev and not ham_ev:
            console.print(
                "  [yellow]The message contains some spam-associated vocabulary:"
                "[/yellow]"
            )
            ev_table = Table(
                show_header=True,
                header_style="bold red",
                border_style="dim red",
                box=box.SIMPLE_HEAVY,
                padding=(0, 2),
            )
            ev_table.add_column("Token",     style="bold white")
            ev_table.add_column(coeff_label, style="red", justify="right")
            ev_table.add_column("Why not enough", style="dim white")
            for token, score in spam_ev:
                ev_table.add_row(
                    token, f"{score:.4f}",
                    "Insufficient to cross the 50% spam threshold alone"
                )
            console.print(ev_table)
            console.print()
            console.print(
                f"  [dim]Spam probability: [bold]{spam_prob*100:.1f}%[/bold]. "
                f"These tokens added some spam weight, but without additional "
                f"co-occurring spam vocabulary, the cumulative score remained below "
                f"the decision boundary. The model requires broader spam-associated "
                f"context — not just isolated keywords — to cross the threshold.[/dim]"
            )

        else:
            console.print(
                "  [yellow]No tokens in this message matched the top spam or ham "
                "indicator lists. The classifier predicted HAM based on the overall "
                "absence of spam-associated vocabulary in the trained feature space.[/yellow]"
            )

    # TF-IDF cross-reference
    if tfidf_weights:
        console.print()
        console.print(
            f"  [dim]Highest TF-IDF weighted terms from this message "
            f"(combined term frequency × document rarity):[/dim]"
        )
        top_tfidf_str = "  " + "   ".join(
            [f"[bold]{t}[/bold] ({w:.3f})" for t, w in tfidf_weights[:6]]
        )
        console.print(top_tfidf_str)

def print_stage_8(whatif: dict, pred_result: dict):
    print_section_banner("8", "WHAT IF...?  (Counterfactual Analysis)", "magenta")

    mode       = whatif["mode"]
    prediction = pred_result["prediction"]

    console.print(Panel(
        "[dim]This section suggests small edits that would likely shift the model's "
        "prediction. All suggestions are sourced directly from the trained model's "
        "top spam/ham-associated terms. This is an educational feature.[/dim]",
        border_style="dim magenta",
        padding=(0, 2),
    ))
    console.print()

    if mode == "spam":
        remove_tokens = whatif["remove_tokens"]
        add_tokens    = whatif["add_tokens"]

        if remove_tokens:
            console.print(
                f"  [magenta]If the following spam-associated words were removed or replaced:[/magenta]"
            )
            for t in remove_tokens:
                console.print(f"    [bold red]— {t}[/bold red]")
            console.print()
            console.print(
                "  [dim]...the message would lose statistical weight associated with spam, "
                "potentially shifting the classifier toward ham.[/dim]"
            )

        if add_tokens:
            console.print()
            console.print(
                "  [magenta]Adding neutral or ham-associated vocabulary such as:[/magenta]"
            )
            for t in add_tokens:
                console.print(f"    [bold green]+ {t}[/bold green]")
            console.print(
                "  [dim]...would introduce ham-associated signal into the message.[/dim]"
            )

    else:  # ham
        add_tokens    = whatif["add_tokens"]
        remove_tokens = whatif["remove_tokens"]

        if add_tokens:
            console.print(
                "  [magenta]If the following spam-associated words were added to this message:[/magenta]"
            )
            for t in add_tokens:
                console.print(f"    [bold red]+ {t}[/bold red]")
            console.print()
            console.print(
                "  [dim]...the message would gain statistical weight associated with spam, "
                "likely increasing its spam probability.[/dim]"
            )

        if remove_tokens:
            console.print()
            console.print(
                "  [magenta]Conversely, removing ham-associated terms such as:[/magenta]"
            )
            for t in remove_tokens:
                console.print(f"    [bold green]— {t}[/bold green]")
            console.print(
                "  [dim]...would reduce the ham-associated signal in this message.[/dim]"
            )

    console.print()
    console.print(
        "  [dim italic]Note: These are statistical tendencies based on training data patterns. "
        "They reflect how the model learned to distinguish classes — not absolute rules.[/dim italic]"
    )

def print_stage_9(pred_result: dict):
    print_section_banner("9", "MODEL CONFIDENCE EXPLANATION", "yellow")

    spam_prob  = pred_result["spam_prob"]
    prediction = pred_result["prediction"]
    confidence = pred_result["confidence"]

    explanation = explain_confidence(spam_prob, prediction)

    # Probability bar chart (text-based)
    spam_bar = int(spam_prob * 40)
    ham_bar  = int((1 - spam_prob) * 40)

    console.print(Panel(
        explanation,
        title="[bold yellow]Confidence Interpretation[/bold yellow]",
        border_style="yellow",
        padding=(1, 2),
    ))
    console.print()

    console.print("  [bold white]Probability Distribution[/bold white]")
    console.print()
    console.print(
        f"  [bold red]SPAM[/bold red]  [red]{'█' * spam_bar}{'░' * (40 - spam_bar)}[/red]  "
        f"[red]{spam_prob*100:.1f}%[/red]"
    )
    console.print(
        f"  [bold green]HAM [/bold green]  [green]{'█' * ham_bar}{'░' * (40 - ham_bar)}[/green]  "
        f"[green]{(1-spam_prob)*100:.1f}%[/green]"
    )
    console.print()
    console.print(
        "  [dim]The model outputs a probability score for each class. "
        "These are calibrated based on the training distribution. "
        "A score above 0.5 is classified as Spam; below 0.5 as Ham.[/dim]"
    )

def print_stage_10(pred_result: dict, patterns: list, evidence: dict, tfidf_weights: list):
    print_section_banner("10", "FINAL SUMMARY", "bright_white")

    label       = pred_result["label"]
    confidence  = pred_result["confidence"]
    spam_prob   = pred_result["spam_prob"]
    prediction  = pred_result["prediction"]
    model_name  = pred_result["model_used"]

    triggered_patterns = [p["name"] for p in patterns if p["triggered"]]
    spam_tokens        = [t for t, _ in evidence["spam_evidence"][:4]]
    ham_tokens         = [t for t, _ in evidence["ham_evidence"][:4]]
    top_keywords       = [t for t, _ in tfidf_weights[:4]]

    # ── Build summary text ───────────────────────────────────────────────────
    border_col = "red" if prediction == 1 else "green"
    label_col  = "red" if prediction == 1 else "green"

    summary_lines = []

    if prediction == 1:
        # Spam summary
        if spam_tokens:
            summary_lines.append(
                f"The message contains [bold]{len(spam_tokens)}[/bold] token(s) with "
                f"spam-associated model weight: [bold red]{', '.join(spam_tokens)}[/bold red]."
            )
        if triggered_patterns:
            summary_lines.append(
                f"[bold]{len(triggered_patterns)}[/bold] rule-based pattern(s) were triggered: "
                f"[yellow]{', '.join(triggered_patterns[:3])}[/yellow]"
                + (" and more." if len(triggered_patterns) > 3 else ".")
            )
        if top_keywords:
            summary_lines.append(
                f"Highest TF-IDF terms: [bold]{', '.join(top_keywords)}[/bold]."
            )
        summary_lines.append(
            f"Based on the above evidence, [bold {label_col}]{model_name}[/bold {label_col}] "
            f"predicts [bold {label_col}]SPAM[/bold {label_col}] with "
            f"[bold]{confidence*100:.1f}%[/bold] confidence."
        )
    else:
        # Ham summary
        if ham_tokens:
            summary_lines.append(
                f"The message contains [bold]{len(ham_tokens)}[/bold] token(s) with "
                f"ham-associated model weight: [bold green]{', '.join(ham_tokens)}[/bold green]."
            )
        if triggered_patterns:
            summary_lines.append(
                f"[bold]{len(triggered_patterns)}[/bold] rule-based pattern(s) were also found: "
                f"[yellow]{', '.join(triggered_patterns[:2])}[/yellow] — "
                f"but these were not sufficient to overcome the ham-associated signal."
            )
        else:
            summary_lines.append(
                "No suspicious patterns were detected in this message."
            )
        summary_lines.append(
            f"Based on the above, [bold {label_col}]{model_name}[/bold {label_col}] "
            f"predicts [bold {label_col}]HAM (Legitimate)[/bold {label_col}] with "
            f"[bold]{confidence*100:.1f}%[/bold] confidence."
        )

    # Recommendation
    if prediction == 1:
        if confidence >= 0.90:
            rec = "[bold red]⚠  High confidence spam. This message exhibits multiple statistical markers of spam.[/bold red]"
        elif confidence >= 0.70:
            rec = "[yellow]⚠  Moderate confidence spam. Review manually for final determination.[/yellow]"
        else:
            rec = "[yellow]⚠  Low-confidence spam classification. Near the decision boundary — exercise caution.[/yellow]"
    else:
        if confidence >= 0.90:
            rec = "[bold green]✓  High confidence legitimate message. Strong ham signal detected.[/bold green]"
        else:
            rec = "[green]✓  Classified as legitimate. Some borderline features present — context recommended.[/green]"

    full_summary = "\n\n".join(summary_lines) + "\n\n" + rec

    console.print(Panel(
        full_summary,
        title=f"[bold {border_col}]  Classification Summary  |  {label}  |  {confidence*100:.1f}% Confidence[/bold {border_col}]",
        border_style=border_col,
        padding=(1, 2),
        box=box.DOUBLE_EDGE,
    ))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — MAIN ANALYSIS ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

def analyze_message(message: str):
    """Run the full 10-stage XAI analysis pipeline on a message."""
    message = message.strip()
    if not message:
        console.print("[red]  ⚠  Empty message. Please enter a valid message.[/red]")
        return

    console.print()
    console.print(Rule("[bold cyan]  Beginning 10-Stage Explainable AI Analysis  ", style="cyan"))

    # ── Stage 1: Input ───────────────────────────────────────────────────────
    print_stage_1(message)

    # ── Stage 2: Preprocessing ───────────────────────────────────────────────
    steps = preprocess_steps(message)
    print_stage_2(steps)

    # ── Stage 3: Stats ───────────────────────────────────────────────────────
    stats = compute_text_stats(message, steps["final_tokens"])
    print_stage_3(stats)

    # ── Stage 4: TF-IDF keywords ─────────────────────────────────────────────
    tfidf_weights = get_tfidf_weights_for_message(steps["final_tokens"])
    print_stage_4(tfidf_weights)

    # ── Stage 5: Pattern detection ───────────────────────────────────────────
    patterns = detect_patterns(message)
    print_stage_5(patterns)

    # ── Stage 6: Prediction ──────────────────────────────────────────────────
    pred_result = predict_message(message)
    print_stage_6(pred_result)

    # ── Stage 7: Why ─────────────────────────────────────────────────────────
    evidence = get_model_evidence_for_message(steps["final_tokens"])
    print_stage_7(evidence, pred_result, tfidf_weights)

    # ── Stage 8: What If ─────────────────────────────────────────────────────
    whatif = generate_whatif(steps["final_tokens"], pred_result["prediction"], pred_result["spam_prob"])
    print_stage_8(whatif, pred_result)

    # ── Stage 9: Confidence explanation ──────────────────────────────────────
    print_stage_9(pred_result)

    # ── Stage 10: Final summary ───────────────────────────────────────────────
    print_stage_10(pred_result, patterns, evidence, tfidf_weights)

    console.print()
    console.print(Rule("[dim]  End of Analysis  ", style="dim"))
    console.print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — MODEL EXPLORER
# ─────────────────────────────────────────────────────────────────────────────

def show_model_explorer():
    console.print()
    console.print(Rule(
        "[bold magenta]  MODEL EXPLORER  —  Top Words Learned by the Model  ",
        style="magenta",
    ))
    console.print()

    best_type  = MODEL_DATA["best_type"]
    best_name  = MODEL_DATA["best_name"]
    coeff_label = "LR Coefficient" if best_type == "lr" else "Log-Prob Difference"

    console.print(Panel(
        f"[dim]The following terms were extracted directly from "
        f"[bold]{best_name}[/bold]'s trained parameters.\n"
        f"These are the words the model learned to associate with each class during training.\n"
        f"[bold]Source:[/bold] {'Model coefficients (coef_)' if best_type == 'lr' else 'Class log-probabilities (feature_log_prob_)'}[/dim]",
        title="[bold magenta]Model Explorer[/bold magenta]",
        border_style="magenta",
        padding=(0, 2),
    ))
    console.print()

    spam_words = MODEL_DATA["spam_word_scores"][:30]
    ham_words  = MODEL_DATA["ham_word_scores"][:30]

    # Normalize scores for relative importance display
    max_spam = max(abs(s) for _, s in spam_words) if spam_words else 1
    max_ham  = max(abs(s) for _, s in ham_words)  if ham_words  else 1

    # Spam table
    spam_table = Table(
        title="[bold red]Top 30 SPAM-Associated Terms[/bold red]",
        show_header=True,
        header_style="bold red",
        border_style="dim red",
        box=box.SIMPLE_HEAVY,
        padding=(0, 1),
    )
    spam_table.add_column("Rank", style="dim white", width=5, justify="right")
    spam_table.add_column("Term", style="bold white")
    spam_table.add_column(coeff_label, style="red", justify="right")
    spam_table.add_column("Relative Importance", style="red")

    for i, (word, score) in enumerate(spam_words, 1):
        rel = abs(score) / max_spam
        bar = "█" * int(rel * 15) + "░" * (15 - int(rel * 15))
        spam_table.add_row(str(i), word, f"{score:.4f}", bar)

    # Ham table
    ham_table = Table(
        title="[bold green]Top 30 HAM-Associated Terms[/bold green]",
        show_header=True,
        header_style="bold green",
        border_style="dim green",
        box=box.SIMPLE_HEAVY,
        padding=(0, 1),
    )
    ham_table.add_column("Rank", style="dim white", width=5, justify="right")
    ham_table.add_column("Term", style="bold white")
    ham_table.add_column(coeff_label, style="green", justify="right")
    ham_table.add_column("Relative Importance", style="green")

    for i, (word, score) in enumerate(ham_words, 1):
        rel = abs(score) / max_ham
        bar = "█" * int(rel * 15) + "░" * (15 - int(rel * 15))
        ham_table.add_row(str(i), word, f"{score:.4f}", bar)

    console.print(spam_table)
    console.print()
    console.print(ham_table)
    console.print()
    console.print(
        f"  [dim]Model: {best_name}  |  "
        f"{'Positive coefficient = spam association; Negative = ham association' if best_type == 'lr' else 'Higher log-prob difference = stronger spam association'}[/dim]"
    )
    console.print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — MODEL BENCHMARKS
# ─────────────────────────────────────────────────────────────────────────────

def show_model_benchmarks():
    console.print()
    console.print(Rule(
        "[bold yellow]  MODEL BENCHMARKS & PERFORMANCE METRICS  ",
        style="yellow",
    ))
    console.print()

    nb_m   = MODEL_DATA["nb_metrics"]
    lr_m   = MODEL_DATA["lr_metrics"]
    best   = MODEL_DATA["best_name"]

    # ── Comparison table ─────────────────────────────────────────────────────
    comp = Table(
        title="[bold yellow]Model Comparison Table[/bold yellow]",
        show_header=True,
        header_style="bold yellow",
        border_style="dim yellow",
        box=box.SIMPLE_HEAVY,
        padding=(0, 2),
    )
    comp.add_column("Metric",           style="bold white", width=22)
    comp.add_column("Multinomial NB",   style="cyan",       justify="right")
    comp.add_column("Logistic Regression", style="magenta", justify="right")
    comp.add_column("Better",           style="green",      justify="center")

    metrics_display = [
        ("Accuracy",      "accuracy"),
        ("Precision",     "precision"),
        ("Recall",        "recall"),
        ("F1 Score",      "f1"),
        ("F1 Weighted",   "f1_weighted"),
        ("ROC AUC",       "roc_auc"),
    ]

    for label, key in metrics_display:
        nb_val  = nb_m[key]
        lr_val  = lr_m[key]
        better  = "NB ←" if nb_val > lr_val else ("LR ←" if lr_val > nb_val else "Tie")
        nb_str  = f"{nb_val:.4f}"
        lr_str  = f"{lr_val:.4f}"
        comp.add_row(label, nb_str, lr_str, better)

    console.print(comp)
    console.print()

    console.print(Panel(
        f"[bold green]Selected Model:[/bold green]  [bold]{best}[/bold]  "
        f"[dim](auto-selected by highest weighted F1 score)[/dim]",
        border_style="green",
        padding=(0, 2),
    ))
    console.print()

    # ── Confusion matrices ───────────────────────────────────────────────────
    for model_name, metrics in [("Multinomial Naive Bayes", nb_m), ("Logistic Regression", lr_m)]:
        cm = metrics["conf_matrix"]
        tn, fp, fn, tp = cm.ravel()

        cm_table = Table(
            title=f"[bold cyan]Confusion Matrix — {model_name}[/bold cyan]",
            show_header=True,
            header_style="bold cyan",
            border_style="dim cyan",
            box=box.SIMPLE_HEAVY,
            padding=(0, 3),
        )
        cm_table.add_column("",             style="bold white")
        cm_table.add_column("Predicted HAM",   style="green", justify="right")
        cm_table.add_column("Predicted SPAM",  style="red",   justify="right")

        cm_table.add_row("Actual HAM",  f"[bold green]{tn}[/bold green]  (True Negative)",  f"[red]{fp}[/red]  (False Positive)")
        cm_table.add_row("Actual SPAM", f"[red]{fn}[/red]  (False Negative)", f"[bold green]{tp}[/bold green]  (True Positive)")

        console.print(cm_table)
        console.print()

    # ── Metric explanations ──────────────────────────────────────────────────
    console.print(Panel(
        "[bold white]Metric Glossary[/bold white]\n\n"
        "[cyan]Accuracy[/cyan]    — Proportion of all messages classified correctly.\n"
        "[cyan]Precision[/cyan]   — Of messages predicted as spam, how many actually are spam?\n"
        "[cyan]Recall[/cyan]      — Of all actual spam messages, how many did the model detect?\n"
        "[cyan]F1 Score[/cyan]    — Harmonic mean of Precision and Recall. Balances both.\n"
        "[cyan]ROC AUC[/cyan]     — Area under the ROC curve. 1.0 = perfect, 0.5 = random.\n"
        "[cyan]True Positive[/cyan]  — Spam correctly identified as spam.\n"
        "[cyan]False Positive[/cyan] — Ham incorrectly flagged as spam (Type I error).\n"
        "[cyan]False Negative[/cyan] — Spam that slipped through as ham (Type II error).",
        title="[bold yellow]Understanding the Metrics[/bold yellow]",
        border_style="dim yellow",
        padding=(1, 2),
    ))
    console.print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 — PRESET DEMO MESSAGES
# ─────────────────────────────────────────────────────────────────────────────

PRESET_DEMOS = [
    {
        "name"   : "Lottery Scam",
        "label"  : "SPAM",
        "message": (
            "CONGRATULATIONS! You have been selected as our LUCKY WINNER! "
            "Claim your prize of $5000 NOW. Call us immediately at +1-800-555-0199 "
            "or click here: www.lotto-winner.com. Offer expires TODAY!"
        ),
    },
    {
        "name"   : "Bank OTP Phishing",
        "label"  : "SPAM",
        "message": (
            "URGENT: Your bank account has been suspended. "
            "To verify your identity, please share your OTP and PIN immediately. "
            "Call our security team at 1800-123-4567. Do NOT ignore this message."
        ),
    },
    {
        "name"   : "Personal Conversation",
        "label"  : "HAM",
        "message": (
            "Hey! Are you coming to the party tonight? "
            "Let me know if you need a ride. See you there!"
        ),
    },
    {
        "name"   : "Shopping Promotion",
        "label"  : "SPAM",
        "message": (
            "Flat 70% OFF on all products this weekend only! "
            "Use code FREE50 to get an extra discount. "
            "Shop now at www.megasale.in before the offer expires!"
        ),
    },
    {
        "name"   : "Meeting Reminder",
        "label"  : "HAM",
        "message": (
            "Hi, just a reminder that our team meeting is scheduled for tomorrow "
            "at 10am in conference room B. Please bring your project updates."
        ),
    },
]

def show_preset_demos():
    console.print()
    console.print(Rule(
        "[bold bright_blue]  PRESET DEMO MESSAGES  ",
        style="bright_blue",
    ))
    console.print()

    table = Table(
        show_header=True,
        header_style="bold bright_blue",
        border_style="dim bright_blue",
        box=box.SIMPLE_HEAVY,
        padding=(0, 1),
    )
    table.add_column("No.", style="dim white", width=5, justify="right")
    table.add_column("Demo Name",    style="bold white", width=24)
    table.add_column("Expected",     style="white",      width=8, justify="center")
    table.add_column("Preview",      style="dim white")

    for i, demo in enumerate(PRESET_DEMOS, 1):
        exp_col = "red" if demo["label"] == "SPAM" else "green"
        table.add_row(
            str(i),
            demo["name"],
            f"[{exp_col}]{demo['label']}[/{exp_col}]",
            demo["message"][:60] + "...",
        )

    console.print(table)
    console.print()

    choice = Prompt.ask(
        "[bright_blue]  Select a demo to analyze (1-5) or press Enter to return[/bright_blue]",
        default="",
    )

    if choice.strip() in [str(i) for i in range(1, 6)]:
        idx  = int(choice.strip()) - 1
        demo = PRESET_DEMOS[idx]
        console.print()
        console.print(Panel(
            f"[bold]Demo:[/bold] {demo['name']}  |  "
            f"[bold]Expected:[/bold] {'[red]SPAM[/red]' if demo['label'] == 'SPAM' else '[green]HAM[/green]'}",
            border_style="bright_blue",
            padding=(0, 2),
        ))
        analyze_message(demo["message"])

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13 — ABOUT PAGE
# ─────────────────────────────────────────────────────────────────────────────

def show_about():
    console.print()
    console.print(Rule("[bold white]  About ExplainSpam AI  ", style="white"))
    console.print()

    about_text = (
        "[bold white]ExplainSpam AI[/bold white]  —  \"Understanding Every Prediction.\"\n\n"

        "[cyan]Purpose[/cyan]\n"
        "ExplainSpam AI is an [bold]Explainable AI (XAI) educational platform[/bold], "
        "not a spam detector. Its primary goal is to transparently explain HOW and WHY "
        "a machine learning classifier reaches its decision on any given message.\n\n"

        "[cyan]Dataset[/cyan]\n"
        "SMS Spam Collection Dataset — 5,574 real SMS messages "
        "(4,825 ham + 747 spam).\n\n"

        "[cyan]Machine Learning Pipeline[/cyan]\n"
        "• Text Cleaning: Lowercase → Punctuation Removal → Stopword Removal → Lemmatization\n"
        "• Feature Engineering: TF-IDF (max 5,000 features, uni+bigrams)\n"
        "• Models: Multinomial Naive Bayes + Logistic Regression\n"
        "• Selection: Auto-selected by weighted F1 score\n\n"

        "[cyan]Explainable AI Features[/cyan]\n"
        "• 10-stage analysis pipeline for every message\n"
        "• Real TF-IDF weights shown per token\n"
        "• Model coefficient / log-probability explanations\n"
        "• Counterfactual 'What If' analysis\n"
        "• Transparent rule-based pattern detection (9 patterns)\n"
        "• Confidence interpretation in plain English\n\n"

        "[cyan]XAI Principles[/cyan]\n"
        "✓  All explanations derived from real model parameters\n"
        "✓  No fabricated percentages or invented intelligence\n"
        "✓  No emotion, psychology, or formality estimation\n"
        "✓  Full preprocessing pipeline shown step-by-step\n\n"

        "[dim]Built for Diploma AIML Portfolio  |  "
        "NLP + Machine Learning + Explainable AI[/dim]"
    )

    console.print(Panel(
        about_text,
        title="[bold white]ExplainSpam AI — Project Overview[/bold white]",
        border_style="white",
        padding=(1, 3),
        box=box.DOUBLE_EDGE,
    ))
    console.print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 14 — STARTUP & MODEL TRAINING DISPLAY
# ─────────────────────────────────────────────────────────────────────────────

def show_training_results():
    """Display model comparison after training."""
    nb_m   = MODEL_DATA["nb_metrics"]
    lr_m   = MODEL_DATA["lr_metrics"]
    best   = MODEL_DATA["best_name"]

    console.print()
    comp = Table(
        title="[bold cyan]Model Training Complete — Performance Comparison[/bold cyan]",
        show_header=True,
        header_style="bold cyan",
        border_style="dim cyan",
        box=box.SIMPLE_HEAVY,
        padding=(0, 2),
    )
    comp.add_column("Metric",              style="bold white", width=18)
    comp.add_column("Multinomial NB",      style="cyan",       justify="right")
    comp.add_column("Logistic Regression", style="magenta",    justify="right")

    for label, key in [("Accuracy", "accuracy"), ("Precision", "precision"),
                        ("Recall", "recall"), ("F1 Score", "f1"),
                        ("F1 Weighted", "f1_weighted"), ("ROC AUC", "roc_auc")]:
        comp.add_row(label, f"{nb_m[key]:.4f}", f"{lr_m[key]:.4f}")

    console.print(comp)
    console.print()
    console.print(Panel(
        f"[bold green]✓  Auto-Selected Model:[/bold green]  [bold white]{best}[/bold white]  "
        f"[dim](highest weighted F1 score)[/dim]",
        border_style="green",
        padding=(0, 2),
    ))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 15 — MAIN MENU
# ─────────────────────────────────────────────────────────────────────────────

def show_menu() -> str:
    console.print()
    menu = Table(
        show_header=False,
        border_style="dim bright_blue",
        box=box.SIMPLE_HEAVY,
        padding=(0, 3),
        expand=False,
    )
    menu.add_column("Key",  style="bold cyan",  width=5)
    menu.add_column("Option", style="white")

    menu.add_row("[1]", "Analyze a Message  [dim](10-Stage XAI Pipeline)[/dim]")
    menu.add_row("[2]", "Model Explorer  [dim](Top Spam/Ham Words from Model)[/dim]")
    menu.add_row("[3]", "Model Benchmarks  [dim](Accuracy, F1, Confusion Matrix)[/dim]")
    menu.add_row("[4]", "Preset Demo Messages  [dim](5 ready-to-run examples)[/dim]")
    menu.add_row("[5]", "About ExplainSpam AI")
    menu.add_row("[0]", "Exit")

    console.print(Align.center(
        Panel(
            menu,
            title="[bold bright_blue]  ExplainSpam AI  —  Main Menu  [/bold bright_blue]",
            border_style="bright_blue",
            padding=(1, 2),
            box=box.DOUBLE_EDGE,
        )
    ))

    choice = Prompt.ask(
        "\n  [bold cyan]Select option[/bold cyan]",
        choices=["0", "1", "2", "3", "4", "5"],
        default="1",
    )
    return choice

def main():
    console.clear()
    print_header()

    # ── NLTK setup ───────────────────────────────────────────────────────────
    console.print("  [dim]Checking NLTK resources...[/dim]")
    _ensure_nltk()
    console.print("  [dim green]✓  NLTK resources ready.[/dim green]")
    console.print()

    # ── Train models ─────────────────────────────────────────────────────────
    console.print(Panel(
        "[dim]Training models on the SMS Spam Collection dataset. "
        "This runs once at startup and takes a few seconds.[/dim]",
        border_style="dim cyan",
        padding=(0, 2),
    ))
    train_models()
    show_training_results()

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        choice = show_menu()

        if choice == "1":
            console.print()
            console.print(Rule("[dim]  Enter your message (Email/SMS) below  ", style="dim"))
            console.print(
                "  [dim]Type or paste any message. "
                "Press Enter to run the full 10-stage XAI analysis.[/dim]"
            )
            console.print()
            message = Prompt.ask("  [bold cyan]Message[/bold cyan]")
            analyze_message(message)

        elif choice == "2":
            show_model_explorer()

        elif choice == "3":
            show_model_benchmarks()

        elif choice == "4":
            show_preset_demos()

        elif choice == "5":
            show_about()

        elif choice == "0":
            console.print()
            console.print(Panel(
                "[bold white]Thank you for using ExplainSpam AI.[/bold white]\n"
                "[dim]\"Understanding Every Prediction.\"[/dim]",
                border_style="bright_blue",
                padding=(1, 4),
            ))
            console.print()
            break

        # Pause before returning to menu
        if choice in ("1", "2", "3", "5"):
            Prompt.ask(
                "\n  [dim]Press Enter to return to the main menu[/dim]",
                default="",
            )

if __name__ == "__main__":
    main()
