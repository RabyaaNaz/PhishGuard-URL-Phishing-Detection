import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

df = pd.read_csv("data/clean/urls_clean_v2.csv")

# hostname-level problem: one row per (hostname, label)
df = df.drop_duplicates(["hostname", "label"])
both = df.groupby("hostname")["label"].nunique()
ambiguous = both[both > 1].index
print("Hostnames with both labels (removed):", len(ambiguous))
df = df[~df["hostname"].isin(ambiguous)]
print("Hostname-level rows:", len(df))
print()

for held_out in ["excel", "external", "phiusiil"]:
    train = df[df["source"] != held_out]
    test = df[df["source"] == held_out]
    n_before = len(test)
    test = test[~test["reg"].isin(set(train["reg"]))]

    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, max_features=300000),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(train["hostname"], train["label"])
    pred = (model.predict_proba(test["hostname"])[:, 1] >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(test["label"], pred).ravel()
    pr = tp / (tp + fn)
    lr = tn / (tn + fp)

    print("#### Held-out source:", held_out, "####")
    print("Test rows:", n_before, "->", len(test), "(unseen registered domains)")
    print("Test legit:", int((test.label == 0).sum()), " phishing:", int((test.label == 1).sum()))
    print("Accuracy:         ", round((tp + tn) / len(test) * 100, 2))
    print("Balanced accuracy:", round((pr + lr) / 2 * 100, 2))
    print("Phishing recall:  ", round(pr * 100, 2))
    print("Legitimate recall:", round(lr * 100, 2))
    print("False alarms:", fp, " Missed phishing:", fn)
    print()