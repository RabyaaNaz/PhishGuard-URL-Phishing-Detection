"""Compare the six candidate models on the untouched rows (reading only)."""
import math

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.brand_features import brand_features
from src.common import address_text
from src.features import lexical_features, load_brands
from src.url_features import url_features

pack = joblib.load("models/candidates_v3.joblib")
name_model = pack["name_model"]
text_model = pack["text_model"]
FEATURE_COLS = pack["features"]
brands = load_brands()
tokens = set(pack["brand_tokens"])

phish = pd.read_csv("data/fresh/final_untouched_phishing_scored.csv")
legit = pd.read_csv("data/fresh/final_untouched_legit_scored.csv")


def clean(url):
    # remove the part after ? and #
    return str(url).split("#")[0].split("?")[0]


def host_of(url):
    if "//" not in url:
        url = "http://" + url
    from urllib.parse import urlparse
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def features(urls):
    urls = [clean(u) for u in urls]
    hosts = [host_of(u) for u in urls]
    f = lexical_features(hosts, brands).add_prefix("n_").reset_index(drop=True)
    u = pd.DataFrame([url_features(x) for x in urls])
    b = brand_features(hosts, tokens)
    out = pd.concat([f, u, b], axis=1)
    out["name_score"] = name_model.predict_proba(hosts)[:, 1]
    out["text"] = [address_text(x) for x in urls]
    return out


def all_scores(df):
    x = df[FEATURE_COLS]
    s2 = pack["gb_best"].predict_proba(x)[:, 1]
    text_score = text_model.predict_proba(df["text"])[:, 1]
    s3 = pack["stack_gb"].predict_proba(x.assign(text_score=text_score))[:, 1]
    s4 = pack["mlp"].predict_proba(x)[:, 1]
    return {
        "1 Boosting (previous setting)": pack["gb_base"].predict_proba(x)[:, 1],
        "2 Boosting (tuned)": s2,
        "3 Stacked (adds full-address text model)": s3,
        "4 Neural network (MLP)": s4,
        "5 Average: tuned boosting + neural network": (s2 + s4) / 2,
        "6 Average: stacked + neural network": (s3 + s4) / 2,
    }


print("Computing features for", len(phish), "phishing and", len(legit), "legitimate rows...")
sp = all_scores(features(phish["url"]))
sl = all_scores(features(legit["url"]))

stacked = "3 Stacked (adds full-address text model)"
diff_p = float(np.abs(sp[stacked] - phish["score"].values).max())
diff_l = float(np.abs(sl[stacked] - legit["score"].values).max())
print("Check against the saved scores of the final model (largest difference):",
      round(diff_p, 8), "(phishing),", round(diff_l, 8), "(legitimate)")
print()

rows = []
for name in sp:
    t95, t98 = pack["cuts"][name]
    y = np.r_[np.ones(len(phish)), np.zeros(len(legit))]
    s = np.r_[sp[name], sl[name]]
    row = {"model": name, "auc": round(roc_auc_score(y, s), 3)}
    for tag, cut in [("normal", t95), ("strict", t98)]:
        row[tag + "_caught_%"] = round(float((sp[name] >= cut).mean()) * 100, 1)
        row[tag + "_false_alarms_%"] = round(float((sl[name] >= cut).mean()) * 100, 1)
    rows.append(row)

res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(res.set_index(res["model"].str[:1]).drop(columns=["model"]).to_string())
res.to_csv("candidates_untouched_results.csv", index=False)
print()
print("Saved candidates_untouched_results.csv in the project folder. No model was trained or changed.")