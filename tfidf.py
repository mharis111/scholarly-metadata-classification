# ===========================================
# TF-IDF + Linear SVM baselines (3 tasks)
# ===========================================
import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import precision_score, recall_score

# -------------------------
# 1) Config
# -------------------------
CSV_PATH = "updated_papers_final_datset.csv"   # adjust if needed
OUT_DIR = "./tfidf_svm_models"
RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGETS = ["industry", "application_area", "method"]
TEXT_COLS = ["title", "abstract"]

os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------
# 2) Utilities
# -------------------------
def normalize_label(x: str) -> str:
    """Basic normalization to reduce trivial label noise."""
    if pd.isna(x):
        return x
    x = str(x).strip().lower()
    # collapse multiple spaces
    x = re.sub(r"\s+", " ", x)
    # normalize hyphens/spaces variants a bit
    x = x.replace("multi-method", "multimethod")
    x = x.replace("agent-based", "agent based")
    x = x.replace("discrete-event", "discrete event")
    x = x.replace("system-dynamics", "system dynamics")
    return x

def collapse_rare_classes(y: pd.Series, min_count: int = 2, other_label: str = "__other__"):
    vc = y.value_counts(dropna=False)
    rare = vc[vc < min_count].index
    return y.where(~y.isin(rare), other_label)

def build_text(df: pd.DataFrame) -> pd.Series:
    """Concatenate title + abstract into one input string."""
    title = df["title"].fillna("").astype(str)
    abstract = df["abstract"].fillna("").astype(str)
    text = (title + " [SEP] " + abstract).str.strip()
    # optional light cleanup
    text = text.str.replace(r"\s+", " ", regex=True)
    return text

def train_and_eval_single_task(df: pd.DataFrame, y_col: str):
    # filter rows with valid labels
    d = df.dropna(subset=["text", y_col]).copy()
    d = d[d[y_col].astype(str).str.strip() != ""].copy()

    # labels (normalized + collapse rare) MUST be based on d (filtered)
    y = d[y_col].astype(str).fillna("__missing__")
    y = collapse_rare_classes(y, min_count=2, other_label="__other__")

    # text aligned with y
    X = d["text"].astype(str).values

    print("\n" + "-"*80)
    print(f"Task: {y_col}")
    print("Total usable rows:", len(d))
    print("Label counts (top 20):")
    print(y.value_counts().head(20))
    print("Min class count:", y.value_counts().min())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y.values,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y.values
    )

    print("Train unique classes:", len(set(y_train)))
    print("Test unique classes:", len(set(y_test)))
    print("Classes missing from test:", set(y_train) - set(y_test))

    # ---- Upgraded features: word + character n-grams ----
    word_tfidf = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )

    pipe = Pipeline([
        ("feats", FeatureUnion([
            ("word", word_tfidf),
            ("char", char_tfidf),
        ])),
        ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE))
    ])

    # ---- Small grid (fast) tuned for macro-F1 ----
    param_grid = {
        "feats__word__ngram_range": [(1, 1), (1, 2)],
        "feats__word__min_df": [1, 2, 3],
        "feats__char__ngram_range": [(3, 5), (4, 6)],
        "clf__C": [0.1, 0.3, 1, 3, 10],
    }

    scorer = make_scorer(f1_score, average="macro", zero_division=0)

    min_class_count = y.value_counts().min()
    cv_folds = max(2, min(5, int(min_class_count)))  # <= min class count, at least 2

    print("Using CV folds:", cv_folds)

    gs = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="f1_macro",   # <-- multiclass safe
        cv=cv_folds,          # <-- safe for rare classes
        n_jobs=-1,
        verbose=0,
        error_score="raise"   # raise immediately if something else is wrong
    )
    gs.fit(X_train, y_train)


    best = gs.best_estimator_
    print("\nBest CV Macro-F1:", round(gs.best_score_, 4))
    print("Best params:", gs.best_params_)

    # ---- Evaluate on held-out test ----

    y_pred = best.predict(X_test)

    labels = sorted(set(y_train) | set(y_test))

    acc = accuracy_score(y_test, y_pred)
    macro = f1_score(y_test, y_pred, average="macro", labels=labels, zero_division=0)
    micro = f1_score(y_test, y_pred, average="micro", labels=labels, zero_division=0)

    macro_p = precision_score(y_test, y_pred, average="macro", labels=labels, zero_division=0)
    macro_r = recall_score(y_test, y_pred, average="macro", labels=labels, zero_division=0)

    micro_p = precision_score(y_test, y_pred, average="micro", labels=labels, zero_division=0)
    micro_r = recall_score(y_test, y_pred, average="micro", labels=labels, zero_division=0)


    print("\n" + "="*80)
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)} | #classes: {len(set(y))}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1:  {macro:.4f}")
    print(f"Micro-F1:  {micro:.4f}")
    print(f"Macro-Precision: {macro_p:.4f}")
    print(f"Macro-Recall:    {macro_r:.4f}")
    print(f"Micro-Precision: {micro_p:.4f}")
    print(f"Micro-Recall:    {micro_r:.4f}")
    print("\nClassification report:")
    # include labels even if missing in test, for consistent reporting
    labels = sorted(set(y_train) | set(y_test))
    print(classification_report(y_test, y_pred, labels=labels, digits=4, zero_division=0))

    return best


# -------------------------
# 3) Load data
# -------------------------
df = pd.read_csv(CSV_PATH, sep=";", encoding="utf-8", engine="python")

# basic sanity
missing_cols = [c for c in TEXT_COLS + TARGETS if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing expected columns: {missing_cols}\nFound: {list(df.columns)}")

# normalize labels
for c in TARGETS:
    df[c] = df[c].apply(normalize_label)

for c in TARGETS:
    print(f"\n=== Unique values in `{c}` ===")
    print(sorted(df[c].dropna().unique()))

# build input text
df["text"] = build_text(df)

print("Loaded rows:", len(df))
print("Columns:", list(df.columns))

# -------------------------
# 4) Train & evaluate for each target
# -------------------------
models = {}
for tgt in TARGETS:
    model = train_and_eval_single_task(df, tgt)
    models[tgt] = model

    # save the full pipeline (vectorizer + classifier)
    out_path = os.path.join(OUT_DIR, f"tfidf_linearsvc_{tgt}.joblib")
    joblib.dump(model, out_path)
    print(f"Saved: {out_path}")

print("\nDone. Models saved in:", OUT_DIR)