import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.brand_features import brand_features
from src.common import address_text, get_host
from src.features import lexical_features, load_brands
from src.url_features import url_features

BRANDS = load_brands()
old = joblib.load("models/final_model_FROZEN_stacked.joblib")
new_all = joblib.load("models/candidates_v2.joblib")
new = {
    "name_model": new_all["name_model"],
    "brand_tokens": new_all["brand_tokens"],
    "features": new_all["features"],
    "text_model": new_all["text_model"],
    "model": new_all["stack_gb"],
}


def clean(url):
    return str(url).split("#")[0].split("?")[0]


def score(pkg, urls):
    urls = [clean(u) for u in urls]
    hosts = [get_host(u) for u in urls]
    hosts = [h[4:] if h.startswith("www.") else h for h in hosts]
    f = lexical_features(hosts, BRANDS).add_prefix("n_").reset_index(drop=True)
    u = pd.DataFrame([url_features(x) for x in urls])
    row = pd.concat([f, u, brand_features(hosts, set(pkg["brand_tokens"]))], axis=1)
    row["name_score"] = pkg["name_model"].predict_proba(hosts)[:, 1]
    row = row[pkg["features"]]
    text_score = pkg["text_model"].predict_proba([address_text(x) for x in urls])[:, 1]
    return pkg["model"].predict_proba(row.assign(text_score=text_score))[:, 1]


phish = pd.read_csv("data/fresh/phishing_fresh.csv")["url"].astype(str).tolist()
legit = pd.read_csv("data/fresh/legit_fresh.csv")["url"].astype(str).tolist()
labels = [1] * len(phish) + [0] * len(legit)

print(f"Fresh phishing: {len(phish)} | fresh legitimate: {len(legit)} (model only)")
print("Comparison only: the cut-off is placed on the fresh real sites for each model,")
print("so both models are compared at the same false-alarm rate.")
print()
results = {}
for name, pkg in [("old stacked (frozen)", old), ("new stacked (candidate)", new)]:
    sp, sl = score(pkg, phish), score(pkg, legit)
    results[name] = (sp, sl)
    print(f"{name:<24} ROC-AUC {roc_auc_score(labels, list(sp) + list(sl)):.3f}")
print()
print(f"{'false-alarm rate':<18}" + "".join(f"{n:>28}" for n in results))
for fa in [2, 4, 6, 9]:
    line = f"{str(fa) + '%':<18}"
    for name, (sp, sl) in results.items():
        thr = pd.Series(sl).quantile(1 - fa / 100)
        line += f"{(sp > thr).mean() * 100:>27.1f}%"
    print(line)
print()
print("Numbers show phishing caught (%) when the given share of real sites is flagged.")