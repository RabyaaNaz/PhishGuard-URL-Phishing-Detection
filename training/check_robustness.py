import os
import warnings
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import tldextract
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from src.features import lexical_features, load_brands
from src.url_features import url_features

warnings.filterwarnings("ignore")
extractor = tldextract.TLDExtract(suffix_list_urls=())
SPECS = [0.90, 0.95, 0.98]


def reg(host):
    r = extractor(host)
    return getattr(r, "top_domain_under_public_suffix", None) or r.registered_domain or host


def get_host(url):
    try:
        u = str(url).strip()
        return (urlsplit(u if "://" in u else "http://" + u).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


own = pd.read_csv("data/own/own_features.csv")

# Name model: public data only, without the own domains and without the external source
pub = pd.read_csv("data/clean/urls_clean_v2.csv")
pub = pub.drop_duplicates(["hostname", "label"])
both = pub.groupby("hostname")["label"].nunique()
pub = pub[~pub["hostname"].isin(both[both > 1].index)]
pub = pub[~pub["reg"].isin(set(own["reg"]))]
pub = pub[pub["source"] != "external"]
pub = pd.concat([g.sample(min(len(g), 30000), random_state=42) for _, g in pub.groupby(["source", "label"])])
print("Name model trained on", len(pub), "public names (external source excluded)")
name_model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000),
    LogisticRegression(max_iter=1000, class_weight="balanced"))
name_model.fit(pub["hostname"], pub["label"])
own["name_score"] = name_model.predict_proba(own["hostname"])[:, 1]

URL = ["url_len", "path_len", "query_len", "n_segments", "n_params", "path_digit_ratio", "path_entropy",
       "n_path_words", "has_script_ext", "has_at", "n_percent", "has_ip_host", "has_port",
       "double_slash_in_path", "longest_segment", "is_home"]
NAME = ["name_score"] + [c for c in own.columns if c.startswith("n_") and c not in URL]
COLS = NAME + URL


def fit_gb(X, y):
    return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=250,
                                          class_weight="balanced", random_state=42).fit(X, y)


def threshold_for(p, y, spec):
    return float(np.quantile(p[y == 0], spec))


def rates(y, p, t):
    pred = p > t
    tp = (pred & (y == 1)).sum(); fn = (~pred & (y == 1)).sum()
    tn = (~pred & (y == 0)).sum(); fp = (pred & (y == 0)).sum()
    return tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)


def split_own(seed):
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    tr, rest = next(g1.split(own, groups=own["reg"]))
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    a, b = next(g2.split(own.iloc[rest], groups=own.iloc[rest]["reg"]))
    return tr, rest[a], rest[b]


# Part 1: train on the own data, test on a separate source
tr, va, te = split_own(0)
model = fit_gb(own.iloc[tr][COLS], own.iloc[tr]["label"].values)
yv = own.iloc[va]["label"].values
pv = model.predict_proba(own.iloc[va][COLS])[:, 1]
thresholds = {s: threshold_for(pv, yv, s) for s in SPECS}

path = "data/external_validation.csv" if os.path.exists("data/external_validation.csv") else "external_validation.csv"
ext = pd.read_csv(path)[["url", "verdict"]].rename(columns={"verdict": "label"}).dropna()
ext["label"] = ext["label"].astype(int)
ext = ext.drop_duplicates("url")
ext["hostname"] = ext["url"].map(get_host).map(lambda h: h[4:] if h.startswith("www.") else h)
ext = ext[ext["hostname"] != ""].copy()
ext["reg"] = ext["hostname"].map(reg)
ext_a = ext[~ext["reg"].isin(set(own["reg"]))].reset_index(drop=True)
ext_b = ext_a[~ext_a["reg"].isin(set(pub["reg"]))].reset_index(drop=True)


def prepare(d):
    brands = load_brands()
    f = lexical_features(d["hostname"], brands).add_prefix("n_")
    u = pd.DataFrame([url_features(x) for x in d["url"]])
    out = pd.concat([f.reset_index(drop=True), u], axis=1)
    out["name_score"] = name_model.predict_proba(d["hostname"])[:, 1]
    return out[COLS]


def show(title, y, p):
    print()
    print("---", title, "| rows:", len(y), "| phishing:", int((y == 1).sum()), "| legitimate:", int((y == 0).sum()),
          "| ROC-AUC:", round(roc_auc_score(y, p), 3))
    for s in SPECS:
        r, sp, pr = rates(y, p, thresholds[s])
        print("   threshold from own validation (target", int(s * 100), "% real passed):",
              "phishing caught", round(r * 100, 1), "% | real passed", round(sp * 100, 1),
              "% | precision", round(pr * 100, 1), "%")


print()
print("=== Part 1: URL model trained on own data, tested on other data ===")
show("Own data, held-out domains", own.iloc[te]["label"].values, model.predict_proba(own.iloc[te][COLS])[:, 1])
Xa = prepare(ext_a)
show("External source (domains not in own data)", ext_a["label"].values, model.predict_proba(Xa)[:, 1])
if len(ext_b) > 50 and ext_b["label"].nunique() == 2:
    Xb = prepare(ext_b)
    show("External source, strict (domains also unseen by the name model)", ext_b["label"].values,
         model.predict_proba(Xb)[:, 1])

# Part 2: dead URLs. Train on all rows or on live rows only; test on live rows
print()
print("=== Part 2: training on all rows versus live rows only (tested on live rows, mean of 3 splits) ===")
res = {"all rows": [], "live rows only": []}
for seed in [0, 1, 2]:
    tr, va, te = split_own(seed)
    for name in res:
        tr_use = tr if name == "all rows" else [i for i in tr if own.iloc[i]["resolves"] == 1]
        m = fit_gb(own.iloc[tr_use][COLS], own.iloc[tr_use]["label"].values)
        v = own.iloc[va][own.iloc[va]["resolves"] == 1]
        t_ = own.iloc[te][own.iloc[te]["resolves"] == 1]
        if v["label"].nunique() < 2 or t_["label"].nunique() < 2:
            continue
        thr = threshold_for(m.predict_proba(v[COLS])[:, 1], v["label"].values, 0.95)
        r, sp, pr = rates(t_["label"].values, m.predict_proba(t_[COLS])[:, 1], thr)
        res[name].append((r, sp, roc_auc_score(t_["label"].values, m.predict_proba(t_[COLS])[:, 1])))
for name, vals in res.items():
    a = np.array(vals)
    print(name.ljust(16), "phishing caught", round(a[:, 0].mean() * 100, 1), "% | real passed",
          round(a[:, 1].mean() * 100, 1), "% | ROC-AUC", round(a[:, 2].mean(), 3)) 