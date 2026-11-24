import joblib
import numpy as np
import pandas as pd
import tldextract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

extractor = tldextract.TLDExtract(suffix_list_urls=())


def registered(host):
    r = extractor(host)
    dom = getattr(r, "top_domain_under_public_suffix", None)
    if dom is None:
        dom = r.registered_domain
    return dom or host


CHECK = [
    "github.com", "google.com", "youtube.com", "microsoft.com", "amazon.com",
    "wikipedia.org", "facebook.com", "stackoverflow.com", "paypal.com",
    "linkedin.com", "apple.com", "netflix.com", "reddit.com", "twitter.com",
    "instagram.com", "dropbox.com", "adobe.com", "zoom.us", "gitlab.com",
    "medium.com", "whatsapp.com", "bbc.co.uk", "nytimes.com", "iitd.ac.in",
    "sbi.co.in", "hdfcbank.com", "flipkart.com", "irctc.co.in",
]

# ---- same data preparation and split as train_final.py
df = pd.read_csv("data/clean/urls_clean_v2.csv")
df = df.drop_duplicates(["hostname", "label"])
both = df.groupby("hostname")["label"].nunique()
df = df[~df["hostname"].isin(both[both > 1].index)]

parts = []
for _, g in df.groupby(["source", "label"]):
    parts.append(g.sample(min(len(g), 30000), random_state=42))
df = pd.concat(parts).reset_index(drop=True)

gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
tv_idx, te_idx = next(gss.split(df, groups=df["reg"]))
trainval, test = df.iloc[tv_idx], df.iloc[te_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
tr_idx, va_idx = next(gss2.split(trainval, groups=trainval["reg"]))
train, val = trainval.iloc[tr_idx], trainval.iloc[va_idx]
print("Existing data -> train:", len(train), " val:", len(val), " test:", len(test))

# ---- Tranco: top 100,000 bare registered domains
tr = pd.read_csv("data/tranco.csv", header=None, names=["rank", "domain"], nrows=100000)
tr = tr.dropna()
tr["domain"] = tr["domain"].str.lower().str.strip()
tr["reg"] = tr["domain"].map(registered)
tr = tr[tr["domain"] == tr["reg"]]
print("Tranco bare domains (top 100k):", len(tr))

phish_counts = df[df["label"] == 1]["reg"].value_counts()
platforms = set(phish_counts[phish_counts >= 5].index)
print("Hosting-platform domains excluded:", len(platforms))

blocked = set(val["reg"]) | set(test["reg"]) | platforms | set(CHECK)
cand = tr[~tr["reg"].isin(blocked)]

# popular hold-out: top-10k domains that the existing training data never saw
famous = cand[(cand["rank"] <= 10000) & (~cand["reg"].isin(set(train["reg"])))]
pop_test = famous.sample(min(2000, len(famous)), random_state=1)
pool = cand[~cand["reg"].isin(set(pop_test["reg"]))]
tr_train = pool.sample(min(25000, len(pool)), random_state=2)
print("Tranco training rows:", len(tr_train), " Popular hold-out rows:", len(pop_test))
print()

# platforms are never allowlisted
allow = tr[~tr["reg"].isin(platforms)].head(5000)["domain"]
allow.to_csv("models/allowlist.txt", index=False, header=False)

extra = pd.DataFrame({"hostname": tr_train["domain"], "label": 0})
train_plus = pd.concat([train[["hostname", "label"]], extra], ignore_index=True)


def build():
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, max_features=300000),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )


def metrics(y, prob, t=0.5):
    pred = (prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pr = tp / (tp + fn)
    lr = tn / (tn + fp)
    return pr, lr, (pr + lr) / 2, fp, fn


def evaluate(name, model):
    prob = model.predict_proba(test["hostname"])[:, 1]
    pr, lr, bal, fp, fn = metrics(test["label"], prob)
    print("====", name, "====")
    print("Existing TEST @0.50 | balanced acc", round(bal * 100, 2),
          "| phishing recall", round(pr * 100, 2),
          "| legit recall", round(lr * 100, 2),
          "| false alarms", fp, "| missed", fn)

    p = model.predict_proba(pop_test["domain"])[:, 1]
    print("Popular hold-out (", len(p), "domains): below 30%:",
          round((p < 0.30).mean() * 100, 1), "% | 30-65%:",
          round(((p >= 0.30) & (p < 0.65)).mean() * 100, 1),
          "% | 65% or more:", round((p >= 0.65).mean() * 100, 1), "%")

    c = model.predict_proba(CHECK)[:, 1]
    print("28-site check list: 65%+:", int((c >= 0.65).sum()),
          "| 30-65%:", int(((c >= 0.30) & (c < 0.65)).sum()),
          "| below 30%:", int((c < 0.30).sum()))
    print()
    return c


m_old = build().fit(train["hostname"], train["label"])
c_old = evaluate("A: current training data", m_old)

m_new = build().fit(train_plus["hostname"], train_plus["label"])
c_new = evaluate("B: plus popular domains", m_new)

out = pd.DataFrame({"hostname": CHECK,
                    "score_A": (c_old * 100).round(1),
                    "score_B": (c_new * 100).round(1)})
print(out.sort_values("score_A", ascending=False).to_string(index=False))

joblib.dump({"model": m_new, "threshold": 0.5, "input": "hostname",
             "labels": {0: "legitimate", 1: "phishing"}},
            "models/hostname_model_v2.joblib")
print()
print("Saved models/hostname_model_v2.joblib and models/allowlist.txt")