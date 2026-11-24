import numpy as np
import pandas as pd
import tldextract
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.features import lexical_features, load_brands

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

# ---- same data preparation and split as before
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

# ---- popular domains from Tranco (extra legitimate training examples + a popular hold-out)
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

train_plus = pd.concat([
    train[["hostname", "label", "reg"]],
    pd.DataFrame({"hostname": tr_train["domain"], "label": 0, "reg": tr_train["reg"]}),
], ignore_index=True)
print("train:", len(train_plus), "val:", len(val), "test:", len(test))

# ---- numeric features (this takes a few minutes)
print("Computing features...")
brands = load_brands()
Xn_train = lexical_features(train_plus["hostname"], brands)
Xn_val = lexical_features(val["hostname"], brands)
Xn_test = lexical_features(test["hostname"], brands)
Xn_pop = lexical_features(pop_test["domain"], brands)
Xn_check = lexical_features(CHECK, brands)
Xn_ex = lexical_features(EXAMPLES, brands)
y_train, y_val, y_test = train_plus["label"].values, val["label"].values, test["label"].values


def tfidf():
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                           sublinear_tf=True, max_features=300000)


def tfidf_lr():
    return make_pipeline(tfidf(), LogisticRegression(max_iter=1000, class_weight="balanced"))


results = {}     # name -> function(hosts, numeric_features) -> probability


def add(name, scorer):
    results[name] = scorer


print("Training models...")
lr = tfidf_lr().fit(train_plus["hostname"], y_train)
add("1 TF-IDF + Logistic Regression", lambda h, X: lr.predict_proba(list(h))[:, 1])

nb = make_pipeline(tfidf(), MultinomialNB(alpha=0.1)).fit(train_plus["hostname"], y_train)
add("2 TF-IDF + Naive Bayes", lambda h, X: nb.predict_proba(list(h))[:, 1])

svm = make_pipeline(tfidf(), CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3))
svm.fit(train_plus["hostname"], y_train)
add("3 TF-IDF + Linear SVM", lambda h, X: svm.predict_proba(list(h))[:, 1])

rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                            n_jobs=-1, random_state=42).fit(Xn_train, y_train)
add("4 Random Forest (name features)", lambda h, X: rf.predict_proba(X)[:, 1])

hgb = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=300,
                                     class_weight="balanced", random_state=42).fit(Xn_train, y_train)
add("5 Gradient Boosting (name features)", lambda h, X: hgb.predict_proba(X)[:, 1])

# combined model: name features + out-of-fold TF-IDF score
oof = np.zeros(len(train_plus))
for a, b in GroupKFold(n_splits=5).split(train_plus, groups=train_plus["reg"]):
    m = tfidf_lr().fit(train_plus.iloc[a]["hostname"], y_train[a])
    oof[b] = m.predict_proba(train_plus.iloc[b]["hostname"])[:, 1]
stack = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=300,
                                       class_weight="balanced", random_state=42)
stack.fit(Xn_train.assign(lr_score=oof), y_train)
add("6 Combined (features + TF-IDF score)",
    lambda h, X: stack.predict_proba(X.assign(lr_score=lr.predict_proba(list(h))[:, 1]))[:, 1])


def metrics(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rec, spec = tp / (tp + fn), tn / (tn + fp)
    return rec, spec, (rec + spec) / 2, (tp / (tp + fp) if tp + fp else 0), fp, fn


rows = []
for name, scorer in results.items():
    pv = scorer(val["hostname"], Xn_val)
    best_t = max(np.arange(0.2, 0.81, 0.05), key=lambda t: metrics(y_val, pv, t)[2])
    pt = scorer(test["hostname"], Xn_test)
    rec, spec, bal, prec, fp, fn = metrics(y_test, pt, best_t)
    pp = scorer(pop_test["domain"], Xn_pop)
    pc_ = scorer(CHECK, Xn_check)
    pe = scorer(EXAMPLES, Xn_ex)
    rows.append({
        "model": name, "threshold": round(float(best_t), 2),
        "balanced_acc": round(bal * 100, 1), "phishing_recall": round(rec * 100, 1),
        "legit_recall": round(spec * 100, 1), "precision": round(prec * 100, 1),
        "roc_auc": round(roc_auc_score(y_test, pt), 3),
        "popular_flagged_%": round((pp >= best_t).mean() * 100, 1),
        "checklist_flagged_of_28": int((pc_ >= best_t).sum()),
    })
    print()
    print(name, "- example addresses (phishing score %):")
    for e, v in zip(EXAMPLES, pe):
        print("   ", e.ljust(30), round(v * 100, 1))

out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print()
print("=== Comparison on the test set (threshold chosen on validation) ===")
print(out.to_string(index=False))
out.to_csv("docs/model_comparison_v3.csv", index=False)
print("Saved docs/model_comparison_v3.csv")