
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline


BASE = Path(__file__).resolve().parent

MERGED_FILE = BASE / "data" / "merged_features_final.xlsx"
EXTERNAL_FILE = BASE / "external_validation.csv"
THRESHOLD_FILE = BASE / "selected_threshold.txt"
OUTPUT_FILE = BASE / "phishing_candidate.joblib"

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


def main():
    if not THRESHOLD_FILE.exists():
        raise FileNotFoundError(
            "selected_threshold.txt was not found. "
            "Run tune_phishing_threshold.py first."
        )

    threshold = float(THRESHOLD_FILE.read_text(
        encoding="utf-8"
    ).strip())

    if not 0.0 < threshold < 1.0:
        raise ValueError("The saved threshold must be between 0 and 1.")

    print("Loading datasets...")
    base_df = pd.read_excel(MERGED_FILE)
    ext_df = pd.read_csv(EXTERNAL_FILE)

    label_map = {
        "legitimate": 0,
        "phishing": 1,
        "0": 0,
        "1": 1,
    }

    base_df = base_df.dropna(subset=["url", "label"]).copy()
    base_df["url"] = base_df["url"].astype(str).str.strip()
    base_df["label"] = (
        base_df["label"].astype(str).str.strip().str.lower()
        .map(label_map)
    )

    if base_df["label"].isna().any():
        raise ValueError("Unknown label found in the Excel dataset.")

    base_df["label"] = base_df["label"].astype(int)
    base_df = base_df.drop_duplicates(
        subset=["url"]
    ).reset_index(drop=True)

    columns = {
        str(c).strip().lower(): c for c in ext_df.columns
    }
    if "url" not in columns or "verdict" not in columns:
        raise ValueError(
            "external_validation.csv must have URL and verdict columns."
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
    ext_df = ext_df.drop_duplicates(
        subset=["url"]
    ).reset_index(drop=True)

    base_url_keys = set(base_df["url"].map(normalized_url))
    ext_df = ext_df[
        ~ext_df["url"].map(normalized_url).isin(base_url_keys)
    ].reset_index(drop=True)

    print("Extracting URL features...")
    base_X = pd.DataFrame([
        extract_features(url) for url in base_df["url"]
    ])
    ext_X = pd.DataFrame([
        extract_features(url) for url in ext_df["url"]
    ])

    base_y = base_df["label"].reset_index(drop=True)
    ext_y = ext_df["label"].reset_index(drop=True)
    ext_groups = ext_df["url"].map(
        lambda url: parse_url(url)[1]
    )

    # Reproduce the same deterministic train/validation/test split
    # used by tune_phishing_threshold.py.
    first_split = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=42
    )
    remaining_idx, test_idx = next(
        first_split.split(ext_X, ext_y, groups=ext_groups)
    )

    second_split = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=43
    )
    remaining_groups = ext_groups.iloc[remaining_idx]
    train_pos, val_pos = next(
        second_split.split(
            ext_X.iloc[remaining_idx],
            ext_y.iloc[remaining_idx],
            groups=remaining_groups,
        )
    )

    train_idx = remaining_idx[train_pos]
    val_idx = remaining_idx[val_pos]

    train_hosts = set(ext_groups.iloc[train_idx])
    val_hosts = set(ext_groups.iloc[val_idx])
    test_hosts = set(ext_groups.iloc[test_idx])

    assert train_hosts.isdisjoint(val_hosts)
    assert train_hosts.isdisjoint(test_hosts)
    assert val_hosts.isdisjoint(test_hosts)

    # Keep validation and final-test hostnames out of original-source
    # training rows, matching the previous evaluation procedure.
    protected_hosts = val_hosts | test_hosts
    base_hosts = base_df["url"].map(
        lambda url: parse_url(url)[1]
    )
    base_keep = ~base_hosts.isin(protected_hosts)

    base_X_train = base_X.loc[base_keep].reset_index(drop=True)
    base_y_train = base_y.loc[base_keep].reset_index(drop=True)

    ext_X_train = ext_X.iloc[train_idx].reset_index(drop=True)
    ext_y_train = ext_y.iloc[train_idx].reset_index(drop=True)

    X_train = pd.concat(
        [base_X_train, ext_X_train], ignore_index=True
    )
    y_train = pd.concat(
        [base_y_train, ext_y_train], ignore_index=True
    )

    print(f"Training rows: {len(X_train):,}")
    print(f"Training legitimate URLs: {(y_train == 0).sum():,}")
    print(f"Training phishing URLs: {(y_train == 1).sum():,}")
    print(f"Decision threshold: {threshold:.2f}")

    model = make_model()
    model.fit(X_train[FEATURES], y_train)

    # Store the complete pipeline, threshold and feature order together.
    package = {
        "model": model,
        "threshold": threshold,
        "features": FEATURES,
        "label_mapping": {
            0: "legitimate",
            1: "phishing",
        },
        "model_type": "RandomForestClassifier",
        "experiment": "cross-source hostname-separated development",
        "random_state": 42,
    }

    joblib.dump(package, OUTPUT_FILE)

    # Verify that the saved package can be loaded.
    loaded = joblib.load(OUTPUT_FILE)

    sample = pd.DataFrame(
        [extract_features("https://example.com")],
        columns=loaded["features"],
    )
    probability = loaded["model"].predict_proba(sample)[0]
    classes = loaded["model"].named_steps["model"].classes_
    phishing_index = list(classes).index(1)
    phishing_probability = float(probability[phishing_index])

    prediction = (
        "phishing"
        if phishing_probability >= loaded["threshold"]
        else "legitimate"
    )

    print("\nCandidate model saved and loaded successfully.")
    print(f"File: {OUTPUT_FILE}")
    print(f"Stored threshold: {loaded['threshold']:.2f}")
    print(
        "Example URL smoke test: https://example.com"
    )
    print(f"Phishing probability: {phishing_probability:.4f}")
    print(f"Threshold-based output: {prediction}")
    print(
        "\nThis smoke test checks that packaging and prediction work. "
        "It does not establish whether the example URL's classification "
        "is correct."
    )


if __name__ == "__main__":
    main()
