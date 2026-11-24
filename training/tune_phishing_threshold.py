
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline


BASE = Path(__file__).resolve().parent
MERGED_FILE = BASE / "data" / "merged_features_final.xlsx"
EXTERNAL_FILE = BASE / "external_validation.csv"

RESULT_FILE = BASE / "threshold_tuning_results.csv"
THRESHOLD_FILE = BASE / "selected_threshold.txt"

FEATURES = [
    "url_length",
    "hostname_length",
    "subdomain_count",
    "digit_count",
    "digit_ratio",
    "host_digit_ratio",
    "dot_count",
    "hyphen_count",
    "question_count",
    "equals_count",
    "slash_count",
    "at_count",
    "percent_count",
]


def parse_url(value):
    url = str(value).strip()
    if not url or url.lower() == "nan":
        raise ValueError("An empty URL was found.")

    parse_value = url if "://" in url else "http://" + url
    parsed = urlsplit(parse_value)
    host = (parsed.hostname or "").lower()

    if not host:
        raise ValueError(f"Could not parse hostname from: {url}")

    return url, host


def extract_features(value):
    url, host = parse_url(value)
    digits_url = sum(c.isdigit() for c in url)
    digits_host = sum(c.isdigit() for c in host)
    labels = host.split(".")

    return {
        "url_length": len(url),
        "hostname_length": len(host),
        "subdomain_count": max(len(labels) - 2, 0),
        "digit_count": digits_url,
        "digit_ratio": digits_url / max(len(url), 1),
        "host_digit_ratio": digits_host / max(len(host), 1),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "question_count": url.count("?"),
        "equals_count": url.count("="),
        "slash_count": url.count("/"),
        "at_count": url.count("@"),
        "percent_count": url.count("%"),
    }


def normalized_url(value):
    return str(value).strip().rstrip("/").lower()


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def split_external_by_hostname(X, y, groups):
    # Reserve 20% of hostnames for the final test.
    first_split = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=42
    )
    remaining_idx, test_idx = next(
        first_split.split(X, y, groups=groups)
    )

    # Of the remaining 80%, reserve 25% for validation.
    # This gives approximately 60% train, 20% validation, 20% test.
    remaining_groups = groups.iloc[remaining_idx]
    second_split = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=43
    )
    train_pos, val_pos = next(
        second_split.split(
            X.iloc[remaining_idx],
            y.iloc[remaining_idx],
            groups=remaining_groups,
        )
    )

    train_idx = remaining_idx[train_pos]
    val_idx = remaining_idx[val_pos]

    return train_idx, val_idx, test_idx


def evaluate_at_threshold(y_true, probabilities, threshold, name):
    predictions = (probabilities >= threshold).astype(int)
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])

    return {
        "evaluation": name,
        "threshold": float(threshold),
        "rows": len(y_true),
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "phishing_precision": precision_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "phishing_recall": recall_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "phishing_f1": f1_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "legitimate_recall": recall_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "actual_legitimate_pred_legitimate": int(cm[0, 0]),
        "actual_legitimate_pred_phishing": int(cm[0, 1]),
        "actual_phishing_pred_legitimate": int(cm[1, 0]),
        "actual_phishing_pred_phishing": int(cm[1, 1]),
    }


print("Loading datasets...")
base_df = pd.read_excel(MERGED_FILE)
ext_df = pd.read_csv(EXTERNAL_FILE)

# Original dataset labels: legitimate=0, phishing=1.
label_map = {
    "legitimate": 0,
    "phishing": 1,
    "0": 0,
    "1": 1,
}

base_df = base_df.dropna(subset=["url", "label"]).copy()
base_df["url"] = base_df["url"].astype(str).str.strip()
base_df["label"] = (
    base_df["label"].astype(str).str.strip().str.lower().map(label_map)
)
if base_df["label"].isna().any():
    raise ValueError("Unknown label found in the Excel dataset.")

base_df["label"] = base_df["label"].astype(int)
base_df = base_df.drop_duplicates(subset=["url"]).reset_index(drop=True)

columns = {str(c).strip().lower(): c for c in ext_df.columns}
if "url" not in columns or "verdict" not in columns:
    raise ValueError(
        "external_validation.csv must contain URL and verdict columns."
    )

ext_df = ext_df.dropna(
    subset=[columns["url"], columns["verdict"]]
).copy()
ext_df["url"] = ext_df[columns["url"]].astype(str).str.strip()
ext_df["label"] = pd.to_numeric(
    ext_df[columns["verdict"]], errors="coerce"
)
ext_df = ext_df[ext_df["label"].isin([0, 1])].copy()
ext_df["label"] = ext_df["label"].astype(int)
ext_df = ext_df[ext_df["url"] != ""]
ext_df = ext_df.drop_duplicates(subset=["url"]).reset_index(drop=True)

# Exclude exact URL overlap between the two sources.
base_url_keys = set(base_df["url"].map(normalized_url))
ext_df = ext_df[
    ~ext_df["url"].map(normalized_url).isin(base_url_keys)
].reset_index(drop=True)

print("Extracting URL features...")
base_X = pd.DataFrame(
    [extract_features(url) for url in base_df["url"]]
)
ext_X = pd.DataFrame(
    [extract_features(url) for url in ext_df["url"]]
)

base_y = base_df["label"].reset_index(drop=True)
ext_y = ext_df["label"].reset_index(drop=True)
ext_groups = ext_df["url"].map(lambda url: parse_url(url)[1])

train_idx, val_idx, test_idx = split_external_by_hostname(
    ext_X, ext_y, ext_groups
)

train_hosts = set(ext_groups.iloc[train_idx])
val_hosts = set(ext_groups.iloc[val_idx])
test_hosts = set(ext_groups.iloc[test_idx])

# Defensive checks: hostname groups must not overlap.
assert train_hosts.isdisjoint(val_hosts)
assert train_hosts.isdisjoint(test_hosts)
assert val_hosts.isdisjoint(test_hosts)

# Exclude original-source records whose hostnames appear in the
# validation or test groups. This prevents those hostnames from
# entering model training through the original Excel dataset.
protected_hosts = val_hosts | test_hosts
base_hosts = base_df["url"].map(
    lambda url: parse_url(url)[1]
)
base_keep = ~base_hosts.isin(protected_hosts)

base_X_train = base_X.loc[base_keep].reset_index(drop=True)
base_y_train = base_y.loc[base_keep].reset_index(drop=True)

ext_X_train = ext_X.iloc[train_idx].reset_index(drop=True)
ext_y_train = ext_y.iloc[train_idx].reset_index(drop=True)

X_val = ext_X.iloc[val_idx].reset_index(drop=True)
y_val = ext_y.iloc[val_idx].reset_index(drop=True)

X_test = ext_X.iloc[test_idx].reset_index(drop=True)
y_test = ext_y.iloc[test_idx].reset_index(drop=True)

if y_val.nunique() < 2 or y_test.nunique() < 2:
    raise ValueError(
        "Validation or test data contains only one class. "
        "A meaningful threshold evaluation is not possible."
    )

# Train using the original source plus external training hostnames.
X_train = pd.concat(
    [base_X_train, ext_X_train], ignore_index=True
)
y_train = pd.concat(
    [base_y_train, ext_y_train], ignore_index=True
)

print(f"\nOriginal-source training rows retained: {len(base_X_train):,}")
print(f"External training rows: {len(ext_X_train):,}")
print(f"Validation rows: {len(X_val):,}")
print(f"Final test rows: {len(X_test):,}")
print(f"Validation hostnames: {len(val_hosts):,}")
print(f"Final test hostnames: {len(test_hosts):,}")

print("\nTraining the model...")
model = make_model()
model.fit(X_train, y_train)

# Select threshold on validation data only.
val_probabilities = model.predict_proba(X_val)[:, 1]

candidates = np.arange(0.10, 0.91, 0.01)
threshold_rows = []

for threshold in candidates:
    row = evaluate_at_threshold(
        y_val, val_probabilities, threshold, "validation"
    )
    threshold_rows.append(row)

threshold_table = pd.DataFrame(threshold_rows)

# Prefer the highest balanced accuracy among thresholds that retain
# at least 90% phishing recall on validation data.
eligible = threshold_table[
    threshold_table["phishing_recall"] >= 0.90
]

if not eligible.empty:
    best_row = eligible.sort_values(
        ["balanced_accuracy", "legitimate_recall"],
        ascending=False,
    ).iloc[0]
    selection_rule = (
        "Best validation balanced accuracy with phishing recall >= 0.90"
    )
else:
    best_row = threshold_table.sort_values(
        ["balanced_accuracy", "phishing_recall"],
        ascending=False,
    ).iloc[0]
    selection_rule = (
        "No threshold met 90% validation phishing recall; "
        "selected by balanced accuracy, then phishing recall"
    )

selected_threshold = float(best_row["threshold"])

print(f"\nThreshold selection rule: {selection_rule}")
print(f"Selected threshold: {selected_threshold:.2f}")
print(
    f"Validation balanced accuracy: "
    f"{best_row['balanced_accuracy']:.4f}"
)
print(
    f"Validation phishing recall: "
    f"{best_row['phishing_recall']:.4f}"
)
print(
    f"Validation legitimate recall: "
    f"{best_row['legitimate_recall']:.4f}"
)

# The test set is evaluated only after the threshold has been selected.
test_probabilities = model.predict_proba(X_test)[:, 1]

results = [
    evaluate_at_threshold(
        y_test, test_probabilities, 0.50,
        "Final test, default threshold 0.50"
    ),
    evaluate_at_threshold(
        y_test, test_probabilities, selected_threshold,
        "Final test, validation-selected threshold"
    ),
]

results_df = pd.DataFrame(results)
results_df.to_csv(RESULT_FILE, index=False)
THRESHOLD_FILE.write_text(
    f"{selected_threshold:.2f}\n", encoding="utf-8"
)

print("\n" + "=" * 76)
print("FINAL TEST RESULTS")
print("=" * 76)
print(results_df.to_string(index=False))
print(f"\nResults saved to: {RESULT_FILE}")
print(f"Selected threshold saved to: {THRESHOLD_FILE}")
print(
    "\nReminder: the threshold was selected using validation data, "
    "not final test data. The external dataset has already been "
    "examined, so these results are still developmental, not a "
    "fully independent real-world evaluation."
)
