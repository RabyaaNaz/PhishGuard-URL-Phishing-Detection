import os
import warnings
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
import tldextract
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.features import lexical_features, load_brands
from src.url_features import url_features

warnings.filterwarnings("ignore")
extractor = tldextract.TLDExtract(suffix_list_urls=())
SEEDS = [0, 1, 2]
TARGET = 0.95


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
path = "data/external_validation.csv" if os.path.exists("data/external_validation.csv") else "external_validation.csv"
ext = pd.read_csv(path)[["url", "verdict"]].rename(columns={"verdict": "label"}).dropna()
ext["label"] = ext["label"].astype(int)
ext = ext.drop_duplicates("url")
ext["hostname"] = ext["url"].map(get_host).map(lambda h: h[4:] if h.startswith("www.") else h)
ext = ext[ext["hostname"] != ""].copy()
ext["reg"] = ext["hostname"].map(reg)

# Name model: public data only, without any domain that appears in the own or external data
pub = pd.read_csv("data/clean/urls_clean_v2.csv")
pub = pub.drop_duplicates(["hostname", "label"])
both = pub.groupby("hostname")["label"].nunique()
pub = pub[~pub["hostname"].isin(both[both > 1].index)]
pub = pub[pub["source"] != "external"]
pub = pub[~pub["reg"].isin(set(own["reg"]) | set(ext["reg"]))]
pub = pd.concat([g.sample(min(len(g), 30000), random_state=42) for _, g in pub.groupby(["source", "label"])])
print("Name model trained on", len(pub), "public names")
name_model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000),
    LogisticRegression(max_iter=1000, class_weight="balanced"))
name_model.fit(pub["hostname"], pub["label"])

URL = ["url_len", "path_len", "query_len", "n_segments", "n_params", "path_digit_ratio", "path_entropy",
       "n_path_words", "has_script_ext", "has_at", "n_percent", "has_ip_host", "has_port",
       "double_slash_in_path", "longest_segment", "is_home"]
own["name_score"] = name_model.predict_proba(own["hostname"])[:, 1]
NAME = ["name_score"] + [c for c in own.columns if c.startswith("n_") and c not in URL]
COLS = NAME + URL

brands = load_brands()
ext_f = pd.concat([lexical_features(ext["hostname"], brands).add_prefix("n_").reset_index(drop=True),
                   pd.DataFrame([url_features(x) for x in ext["url"]])], axis=1)
ext_f["name_score"] = name_model.predict_proba(ext["hostname"])[:, 1]

a = own[COLS].copy(); a["label"] = own["label"].values; a["reg"] = own["reg"].values; a["origin"] = "own"
b = ext_f[COLS].copy(); b["label"] = ext["label"].values; b["reg"] = ext["reg"].values; b["origin"] = "external"
data = pd.concat([a, b], ignore_index=True)
print("Pooled data:", len(data), "| own:", len(a), "| external:", len(b), "| phishing:", int((data.label == 1).sum()))


def make_models():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Linear SVM": make_pipeline(StandardScaler(), CalibratedClassifierCV(LinearSVC(C=0.3, class_weight="balanced"), cv=3)),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=250,
                                                            class_weight="balanced", random_state=42),
        "Neural network (MLP)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                                                                              early_stopping=True, random_state=42)),
    }


def threshold(p, y, spec=TARGET):
    return float(np.quantile(p[y == 0], spec))


def rates(y, p, t):
    pred = p > t
    rec = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
    spec = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
    return rec, spec


def get_split(seed):
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tv, te = next(g1.split(data, groups=data["reg"]))
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=seed)
    x, y_ = next(g2.split(data.iloc[tv], groups=data.iloc[tv]["reg"]))
    return tv[x], tv[y_], te


rows_setup, rows_model = [], []
t95, t98 = [], []
for seed in SEEDS:
    tr, va, te = get_split(seed)
    tr_df, va_df, te_df = data.iloc[tr], data.iloc[va], data.iloc[te]

    # Setup comparison: own data only versus pooled data
    for setup in ["own data only", "pooled (own + external)"]:
        trn = tr_df if setup.startswith("pooled") else tr_df[tr_df["origin"] == "own"]
        val = va_df if setup.startswith("pooled") else va_df[va_df["origin"] == "own"]
        m = make_models()["Gradient Boosting"].fit(trn[COLS], trn["label"].values)
        t = threshold(m.predict_proba(val[COLS])[:, 1], val["label"].values)
        for origin in ["own", "external"]:
            sub = te_df[te_df["origin"] == origin]
            p = m.predict_proba(sub[COLS])[:, 1]
            rec, spec = rates(sub["label"].values, p, t)
            rows_setup.append({"trained on": setup, "tested on": origin, "recall": rec, "spec": spec,
                               "auc": roc_auc_score(sub["label"].values, p)})

    # Model comparison on pooled data
    for name, mdl in make_models().items():
        m = mdl.fit(tr_df[COLS], tr_df["label"].values)
        pv = m.predict_proba(va_df[COLS])[:, 1]
        t = threshold(pv, va_df["label"].values)
        pt = m.predict_proba(te_df[COLS])[:, 1]
        rec, spec = rates(te_df["label"].values, pt, t)
        r = {"model": name, "recall": rec, "spec": spec, "auc": roc_auc_score(te_df["label"].values, pt)}
        for origin in ["own", "external"]:
            msk = (te_df["origin"] == origin).values
            r["recall_" + origin], r["spec_" + origin] = rates(te_df["label"].values[msk], pt[msk], t)
        rows_model.append(r)
        if name == "Gradient Boosting":
            t95.append(t)
            t98.append(threshold(pv, va_df["label"].values, 0.98))

pd.set_option("display.width", 250)
s = pd.DataFrame(rows_setup).groupby(["trained on", "tested on"]).mean().mul(1).round(3)
s["recall"] = (s["recall"] * 100).round(1)
s["spec"] = (s["spec"] * 100).round(1)
print()
print("=== Own data only versus pooled training (Gradient Boosting, mean of 3 domain-grouped splits) ===")
print("Threshold set on validation data so that about 95% of real sites pass.")
print(s.rename(columns={"recall": "phishing_caught_%", "spec": "real_passed_%"}).to_string())

m_ = pd.DataFrame(rows_model).groupby("model").mean().round(3)
for c in [c for c in m_.columns if c != "auc"]:
    m_[c] = (m_[c] * 100).round(1)
print()
print("=== Model comparison on the pooled data (mean of 3 splits, about 95% of real sites passed) ===")
print(m_.rename(columns={"recall": "caught_%", "spec": "passed_%", "recall_own": "caught_own_%",
                         "spec_own": "passed_own_%", "recall_external": "caught_ext_%",
                         "spec_external": "passed_ext_%"}).to_string())

final = make_models()["Gradient Boosting"].fit(data[COLS], data["label"].values)
os.makedirs("models", exist_ok=True)
joblib.dump({"name_model": name_model, "model": final, "features": COLS,
             "threshold_95": float(np.mean(t95)), "threshold_98": float(np.mean(t98))},
            "models/final_model.joblib")
print()
print("Saved models/final_model.joblib | thresholds (95%, 98% real passed):",
      round(float(np.mean(t95)), 3), round(float(np.mean(t98)), 3))