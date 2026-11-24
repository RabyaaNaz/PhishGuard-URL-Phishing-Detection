import random

import joblib
import numpy as np
import pandas as pd
import tldextract
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from src.features import EXTRA_BRANDS, lexical_features, load_brands

extractor = tldextract.TLDExtract(suffix_list_urls=())


def registered(host):
    r = extractor(host)
    dom = getattr(r, "top_domain_under_public_suffix", None)
    if dom is None:
        dom = r.registered_domain
    return dom or host


CHECK = ["github.com", "google.com", "youtube.com", "microsoft.com", "amazon.com",
         "wikipedia.org", "facebook.com", "stackoverflow.com", "paypal.com",
         "linkedin.com", "apple.com", "netflix.com", "reddit.com", "twitter.com",
         "instagram.com", "dropbox.com", "adobe.com", "zoom.us", "gitlab.com",
         "medium.com", "whatsapp.com", "bbc.co.uk", "nytimes.com", "iitd.ac.in",
         "sbi.co.in", "hdfcbank.com", "flipkart.com", "irctc.co.in"]
EXAMPLES = ["0nlinesbi.com", "paypa1-login.com", "secure-hdfcbank-verify.xyz",
            "metamaskloginiiu.webflow.io", "onlinesbi.com", "utsa.edu", "smkvbastar.ac.in"]

# ---------- synthetic lookalike generator ----------
TLDS = ["com", "net", "org", "in", "co.in", "xyz", "top", "online", "site", "info", "cfd", "shop"]
WORDS = ["login", "secure", "verify", "account", "update", "support", "wallet",
         "online", "alert", "service", "help", "official"]
SWAP = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5"}


def make_lookalikes(brands, n, seed):
    rng = random.Random(seed)
    out = set()
    while len(out) < n:
        b = rng.choice(brands)
        kind = rng.randrange(5)
        tld, w = rng.choice(TLDS), rng.choice(WORDS)
        if kind == 0:
            spots = [i for i, c in enumerate(b) if c in SWAP]
            if not spots:
                continue
            i = rng.choice(spots)
            name = b[:i] + SWAP[b[i]] + b[i + 1:]
            host = name + "." + tld
        elif kind == 1:
            if len(b) < 5:
                continue
            i = rng.randrange(1, len(b) - 1)
            t = rng.randrange(3)
            if t == 0:
                name = b[:i] + b[i + 1:]
            elif t == 1:
                name = b[:i] + b[i] + b[i:]
            else:
                name = b[:i] + b[i + 1] + b[i] + b[i + 2:]
            if name == b:
                continue
            host = name + "." + tld
        elif kind == 2:
            host = b + "-" + w + "." + tld
        elif kind == 3:
            host = w + "-" + b + "." + tld
        else:
            host = b + "." + w + "-" + rng.choice(WORDS) + "." + tld
        out.add(host)
    return sorted(out)


# ---------- same data preparation and split as before ----------
df = pd.read_csv("data/clean/urls_clean_v2.csv")
df = df.drop_duplicates(["hostname", "label"])
both = df.groupby("hostname")["label"].nunique()
df = df[~df["hostname"].isin(both[both > 1].index)]
parts = [g.sample(min(len(g), 30000), random_state=42) for _, g in df.groupby(["source", "label"])]
df = pd.concat(parts).reset_index(drop=True)

gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
tv_idx, te_idx = next(gss.split(df, groups=df["reg"]))
trainval, test = df.iloc[tv_idx], df.iloc[te_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
tr_idx, va_idx = next(gss2.split(trainval, groups=trainval["reg"]))
train, val = trainval.iloc[tr_idx], trainval.iloc[va_idx]

tr = pd.read_csv("data/tranco.csv", header=None, names=["rank", "domain"], nrows=100000).dropna()
tr["domain"] = tr["domain"].str.lower().str.strip()
tr["reg"] = tr["domain"].map(registered)
tr = tr[tr["domain"] == tr["reg"]]
pc = df[df["label"] == 1]["reg"].value_counts()
platforms = set(pc[pc >= 5].index)
cand = tr[~tr["reg"].isin(set(val["reg"]) | set(test["reg"]) | platforms | set(CHECK))]
famous = cand[(cand["rank"] <= 10000) & (~cand["reg"].isin(set(train["reg"])))]
pop_test = famous.sample(min(2000, len(famous)), random_state=1)
pool = cand[~cand["reg"].isin(set(pop_test["reg"]))]
tr_train = pool.sample(min(25000, len(pool)), random_state=2)

base = pd.concat([train[["hostname", "label", "reg"]],
                  pd.DataFrame({"hostname": tr_train["domain"], "label": 0, "reg": tr_train["reg"]})],
                 ignore_index=True)

# ---------- brands and synthetic lookalikes (train and test use DIFFERENT brands) ----------
brands = load_brands()
train_brands = brands[:5000] + list(EXTRA_BRANDS)
held = set(train_brands)
eval_brands = [b for b in brands[5000:] if b not in held]
syn_train = make_lookalikes(train_brands, 20000, seed=11)
syn_eval = make_lookalikes(eval_brands, 2000, seed=99)
syn_df = pd.DataFrame({"hostname": syn_train, "label": 1, "reg": [registered(h) for h in syn_train]})
aug = pd.concat([base, syn_df], ignore_index=True)
print("train base:", len(base), "| train with lookalikes:", len(aug), "| val:", len(val), "| test:", len(test))

print("Computing features (several minutes)...")
X = {
    "base": lexical_features(base["hostname"], brands),
    "aug": lexical_features(aug["hostname"], brands),
    "val": lexical_features(val["hostname"], brands),
    "test": lexical_features(test["hostname"], brands),
    "pop": lexical_features(pop_test["domain"], brands),
    "check": lexical_features(CHECK, brands),
    "ex": lexical_features(EXAMPLES, brands),
    "syn": lexical_features(syn_eval, brands),
}


def tfidf_lr():
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000),
        LogisticRegression(max_iter=1000, class_weight="balanced"))


def train_combined(data, Xn):
    y = data["label"].values
    lr = tfidf_lr().fit(data["hostname"], y)
    oof = np.zeros(len(data))
    for a, b in GroupKFold(n_splits=5).split(data, groups=data["reg"]):
        m = tfidf_lr().fit(data.iloc[a]["hostname"], y[a])
        oof[b] = m.predict_proba(data.iloc[b]["hostname"])[:, 1]
    stack = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=300,
                                           class_weight="balanced", random_state=42)
    stack.fit(Xn.assign(lr_score=oof), y)
    return lr, stack


def score(lr, stack, hosts, Xn):
    return stack.predict_proba(Xn.assign(lr_score=lr.predict_proba(list(hosts))[:, 1]))[:, 1]


def metrics(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rec, spec = tp / (tp + fn), tn / (tn + fp)
    return rec, spec, (rec + spec) / 2, (tp / (tp + fp) if tp + fp else 0), fp, fn


def report(name, lr, stack):
    pv = score(lr, stack, val["hostname"], X["val"])
    t = max(np.arange(0.2, 0.81, 0.05), key=lambda t: metrics(val["label"].values, pv, t)[2])
    bal_val = metrics(val["label"].values, pv, t)[2]
    pt = score(lr, stack, test["hostname"], X["test"])
    rec, spec, bal, prec, fp, fn = metrics(test["label"].values, pt, t)
    pp = score(lr, stack, pop_test["domain"], X["pop"])
    pch = score(lr, stack, CHECK, X["check"])
    ps = score(lr, stack, syn_eval, X["syn"])
    pe = score(lr, stack, EXAMPLES, X["ex"])
    print()
    print("=====", name, "=====")
    print("threshold chosen on validation:", round(float(t), 2), "| validation balanced acc:", round(bal_val * 100, 1))
    print("REAL TEST SET: balanced acc", round(bal * 100, 1), "| phishing recall", round(rec * 100, 1),
          "| real sites passed", round(spec * 100, 1), "| precision", round(prec * 100, 1),
          "| ROC-AUC", round(roc_auc_score(test["label"].values, pt), 3))
    print("Popular domains wrongly flagged:", round((pp >= t).mean() * 100, 1), "%",
          "| 28-site checklist flagged:", int((pch >= t).sum()), "of 28")
    print("Synthetic lookalikes (unseen brands) detected:", round((ps >= t).mean() * 100, 1), "% (synthetic, not real data)")
    for e, v in zip(EXAMPLES, pe):
        print("   ", e.ljust(30), round(v * 100, 1))
    return t


print("Training A: combined model WITHOUT synthetic lookalikes...")
lrA, stA = train_combined(base, X["base"])
report("A: without lookalikes", lrA, stA)

print("Training B: combined model WITH synthetic lookalikes...")
lrB, stB = train_combined(aug, X["aug"])
tB = report("B: with lookalikes", lrB, stB)

joblib.dump({"lr": lrB, "stack": stB, "brands": brands, "threshold": float(tB)},
            "models/combined_candidate_B.joblib")
print()
print("Saved models/combined_candidate_B.joblib")