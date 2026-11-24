import os
import shutil
import warnings
import zlib
from urllib.parse import urlsplit

import joblib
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

NAMED = ["onlinesbi.com", "sbi.co.in", "hdfcbank.com", "icicibank.com", "axisbank.com",
         "paytm.com", "irctc.co.in", "uidai.gov.in", "incometax.gov.in", "flipkart.com",
         "amazon.in", "github.com", "instagram.com", "whatsapp.com", "netflix.com",
         "paypal.com", "microsoft.com", "dropbox.com", "linkedin.com", "wikipedia.org"]
URL = ["url_len", "path_len", "query_len", "n_segments", "n_params", "path_digit_ratio", "path_entropy",
       "n_path_words", "has_script_ext", "has_at", "n_percent", "has_ip_host", "has_port",
       "double_slash_in_path", "longest_segment", "is_home"]


def reg(host):
    r = extractor(host)
    return getattr(r, "top_domain_under_public_suffix", None) or r.registered_domain or host


def get_host(url):
    try:
        u = str(url).strip()
        return (urlsplit(u if "://" in u else "http://" + u).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def is_held(domain):
    return zlib.crc32(reg(domain).encode()) % 5 == 0


if os.path.exists("models/final_model.joblib"):
    shutil.copy("models/final_model.joblib", "models/final_model_old.joblib")

own = pd.read_csv("data/own/own_features.csv")
path = "data/external_validation.csv" if os.path.exists("data/external_validation.csv") else "external_validation.csv"
ext = pd.read_csv(path)[["url", "verdict"]].rename(columns={"verdict": "label"}).dropna()
ext["label"] = ext["label"].astype(int)
ext = ext.drop_duplicates("url")
ext["hostname"] = ext["url"].map(get_host).map(lambda h: h[4:] if h.startswith("www.") else h)
ext = ext[ext["hostname"] != ""].copy()
ext["reg"] = ext["hostname"].map(reg)

allow = set(open("models/allowlist.txt", encoding="utf-8").read().split())
tr = pd.read_csv("data/tranco.csv", header=None, names=["rank", "domain"], nrows=100000).dropna()
tr["domain"] = tr["domain"].str.lower().str.strip()
tr["reg"] = tr["domain"].map(reg)
tr = tr[tr["domain"] == tr["reg"]].reset_index(drop=True)
tr["held"] = tr["domain"].map(is_held)
named_regs = {reg(d) for d in NAMED}
platforms = set(own[own.label == 1]["reg"].value_counts().loc[lambda s: s >= 5].index)
held_regs = set(tr[tr.held]["reg"])

# Name model: public data only, without own, external, held-out popular and named domains
pub = pd.read_csv("data/clean/urls_clean_v2.csv")
pub = pub.drop_duplicates(["hostname", "label"])
both = pub.groupby("hostname")["label"].nunique()
pub = pub[~pub["hostname"].isin(both[both > 1].index)]
pub = pub[pub["source"] != "external"]
pub = pub[~pub["reg"].isin(set(own["reg"]) | set(ext["reg"]) | held_regs | named_regs)]
pub = pd.concat([g.sample(min(len(g), 30000), random_state=42) for _, g in pub.groupby(["source", "label"])])
print("Name model trained on", len(pub), "public names")
name_model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000),
    LogisticRegression(max_iter=1000, class_weight="balanced"))
name_model.fit(pub["hostname"], pub["label"])

brands = load_brands()
n_cols = list(lexical_features(["example.com"], brands).add_prefix("n_").columns)
COLS = ["name_score"] + n_cols + URL


def feats(hosts, urls):
    f = lexical_features(hosts, brands).add_prefix("n_").reset_index(drop=True)
    u = pd.DataFrame([url_features(x) for x in urls])
    out = pd.concat([f, u], axis=1)
    out["name_score"] = name_model.predict_proba(list(hosts))[:, 1]
    return out[COLS]


own["name_score"] = name_model.predict_proba(own["hostname"])[:, 1]
a = own[COLS].copy(); a["label"] = own["label"].values; a["reg"] = own["reg"].values; a["origin"] = "own"
e = feats(list(ext["hostname"]), list(ext["url"]))
e["label"] = ext["label"].values; e["reg"] = ext["reg"].values; e["origin"] = "external"

# Real bare domains as legitimate examples (the held-out part is never used for training)
cand = tr[(~tr.held) & (~tr["reg"].isin(platforms | named_regs))]
tt = cand.sample(min(8000, len(cand)), random_state=5)
t = feats(list(tt["domain"]), ["https://" + d for d in tt["domain"]])
t["label"] = 0; t["reg"] = tt["reg"].values; t["origin"] = "popular_domains"

data = pd.concat([a, e, t], ignore_index=True)
print("Rows before matching:", len(data), "| phishing:", int((data.label == 1).sum()))
print("Share of bare addresses (no path), percent, by class BEFORE matching:")
print((data.groupby("label")["is_home"].mean() * 100).round(1).to_string())


def match_home(d):
    share = d.groupby("label")["is_home"].mean()
    s = share.min()
    parts = []
    for lab, g in d.groupby("label"):
        home, other = g[g.is_home == 1], g[g.is_home == 0]
        if share[lab] > s:
            n_home = int(s * len(other) / (1 - s))
            home = home.sample(min(n_home, len(home)), random_state=1)
        parts += [home, other]
    return pd.concat(parts, ignore_index=True)


data = match_home(data)
print("AFTER matching:", len(data), "rows")
print((data.groupby("label")["is_home"].mean() * 100).round(1).to_string())

g1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
tv, te = next(g1.split(data, groups=data["reg"]))
g2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=0)
x, y_ = next(g2.split(data.iloc[tv], groups=data.iloc[tv]["reg"]))
tr_i, va_i = tv[x], tv[y_]


def gb():
    return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=250,
                                          class_weight="balanced", random_state=42)


def cut(p, y, spec):
    return float(np.quantile(p[y == 0], spec))


pop_eval = tr[(tr.held) & (tr["rank"] > 5000) & (~tr["domain"].isin(allow))]
pop_eval = pop_eval.sample(min(1500, len(pop_eval)), random_state=3)
Xp = feats(list(pop_eval["domain"]), ["https://" + d for d in pop_eval["domain"]])
Xn = feats(NAMED, ["https://" + d for d in NAMED])


def run(cols, name, save=False):
    m = gb().fit(data.iloc[tr_i][cols], data.iloc[tr_i]["label"].values)
    pv = m.predict_proba(data.iloc[va_i][cols])[:, 1]
    yv = data.iloc[va_i]["label"].values
    t95, t98 = cut(pv, yv, 0.95), cut(pv, yv, 0.98)
    print()
    print("=====", name, "| cut-offs: normal", round(t95, 3), "strict", round(t98, 3), "=====")
    test = data.iloc[te]
    pt = m.predict_proba(test[cols])[:, 1]
    for origin in ["own", "external", "popular_domains"]:
        msk = (test["origin"] == origin).values
        y = test["label"].values[msk]
        for lab, tt_ in [("normal", t95), ("strict", t98)]:
            pred = pt[msk] > tt_
            rec = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
            spec = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
            auc = roc_auc_score(y, pt[msk]) if len(set(y)) == 2 else float("nan")
            print("  test:", origin.ljust(16), lab.ljust(7), "phishing caught", round(rec * 100, 1) if (y == 1).any() else "n/a",
                  "| real passed", round(spec * 100, 1), "| ROC-AUC", round(auc, 3))
    pp = m.predict_proba(Xp[cols])[:, 1]
    print("  Held-out real popular domains (", len(pp), "): flagged at normal", round((pp > t95).mean() * 100, 1),
          "% | at strict", round((pp > t98).mean() * 100, 1), "%")
    pn = m.predict_proba(Xn[cols])[:, 1]
    print("  Named real sites flagged at normal:", int((pn > t95).sum()), "of", len(NAMED),
          "| at strict:", int((pn > t98).sum()))
    print("  Named scores (%):", ", ".join(d.split(".")[0] + " " + str(round(s * 100)) for d, s in zip(NAMED, pn)))
    if save:
        final = gb().fit(data[cols], data["label"].values)
        joblib.dump({"name_model": name_model, "model": final, "features": cols,
                     "threshold_95": t95, "threshold_98": t98}, "models/final_model.joblib")
        print("  Saved models/final_model.joblib")


run([c for c in COLS if c != "is_home"], "Final model: without is_home", save=True)