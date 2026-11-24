import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

df = pd.read_csv("data/clean/urls_clean_v2.csv")
df = df.drop_duplicates(["hostname", "label"])
both = df.groupby("hostname")["label"].nunique()
df = df[~df["hostname"].isin(both[both > 1].index)]

# cap each (source, label) group so the biggest source does not dominate
parts = []
for _, g in df.groupby(["source", "label"]):
    parts.append(g.sample(min(len(g), 30000), random_state=42))
df = pd.concat(parts).reset_index(drop=True)
print("Rows used:", len(df))
print(df.groupby(["source", "label"]).size())
print()

# split by registered domain: 70% train, 15% validation, 15% test
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
tv_idx, te_idx = next(gss.split(df, groups=df["reg"]))
trainval, test = df.iloc[tv_idx], df.iloc[te_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
tr_idx, va_idx = next(gss2.split(trainval, groups=trainval["reg"]))
train, val = trainval.iloc[tr_idx], trainval.iloc[va_idx]
print("Train:", len(train), " Validation:", len(val), " Test:", len(test))
print()

model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                    sublinear_tf=True, max_features=300000),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
model.fit(train["hostname"], train["label"])


def metrics(y, prob, t):
    pred = (prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pr = tp / (tp + fn) if (tp + fn) else float("nan")
    lr = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    return {"acc": (tp + tn) / len(y), "bal": (pr + lr) / 2, "prec": prec,
            "phish_rec": pr, "legit_rec": lr, "fp": fp, "fn": fn}


def show(name, m):
    print(name, "| acc", round(m["acc"] * 100, 2), "| bal", round(m["bal"] * 100, 2),
          "| phish prec", round(m["prec"] * 100, 2),
          "| phish rec", round(m["phish_rec"] * 100, 2),
          "| legit rec", round(m["legit_rec"] * 100, 2),
          "| false alarms", m["fp"], "| missed", m["fn"])


# choose threshold on VALIDATION only
val_prob = model.predict_proba(val["hostname"])[:, 1]
best_t, best_bal = 0.5, -1
for t in np.arange(0.2, 0.81, 0.05):
    bal = metrics(val["label"], val_prob, t)["bal"]
    print("val threshold", round(t, 2), "balanced acc", round(bal * 100, 2))
    if bal > best_bal:
        best_t, best_bal = round(float(t), 2), bal
print()
print("Chosen threshold:", best_t)
print()

# touch the TEST set once
test_prob = model.predict_proba(test["hostname"])[:, 1]
show("TEST @0.50       ", metrics(test["label"], test_prob, 0.5))
show("TEST @chosen     ", metrics(test["label"], test_prob, best_t))
print()
print("Per source at the chosen threshold:")
for s in sorted(test["source"].unique()):
    sub = test[test["source"] == s]
    show(s.ljust(16), metrics(sub["label"], test_prob[(test["source"] == s).values], best_t))

os.makedirs("models", exist_ok=True)
joblib.dump({"model": model, "threshold": best_t, "input": "hostname",
             "labels": {0: "legitimate", 1: "phishing"}},
            "models/hostname_model.joblib")
print()
print("Saved models/hostname_model.joblib")