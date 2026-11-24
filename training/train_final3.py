import os
import random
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

from src.brand_features import BRAND_COLS, brand_features, make_brand_tokens
from src.features import EXTRA_BRANDS, lexical_features, load_brands
from src.url_features import url_features

warnings.filterwarnings("ignore")
extractor = tldextract.TLDExtract(suffix_list_urls=())

NAMED = ["onlinesbi.com", "sbi.co.in", "hdfcbank.com", "icicibank.com", "axisbank.com",
         "paytm.com", "irctc.co.in", "uidai.gov.in", "incometax.gov.in", "flipkart.com",
         "amazon.in", "github.com", "instagram.com", "whatsapp.com", "netflix.com",
         "paypal.com", "microsoft.com", "dropbox.com", "linkedin.com", "wikipedia.org"]
FAKES = ["0nlinesbi.com", "paypa1-login.com", "paypal.com.secure-update.net", "sbi-secure-login.xyz",
         "hdfcbank-verify.top", "secure-hdfcbank-verify.xyz", "googel.com", "amazon-india-login.top",
         "metamaskloginiiu.webflow.io"]
URL = ["url_len", "path_len", "query_len", "n_segments", "n_params", "path_digit_ratio", "path_entropy",
       "n_path_words", "has_script_ext", "has_at", "n_percent", "has_ip_host", "has_port",
       "double_slash_in_path", "longest_segment", "is_home"]

TLDS = ["com", "net", "org", "in", "co.in", "xyz", "top", "online", "site", "info", "cfd", "shop", "club"]
WORDS = ["login", "secure", "verify", "account", "update", "support", "wallet",
         "online", "alert", "service", "help", "official"]
SWAP = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5"}
PATHS = ["", "", "/login", "/login.php", "/verify/account", "/secure/update", "/signin/confirm.php",
         "/wp-content/auth/index.html", "/account/recover?id="]


def reg(host):
    r = extractor(host)
    return getattr(r, "top_domain_under_public_suffix", None) or r.registered_domain or host


def get_host(url):
    try:
        u = str(url).strip()
        return (urlsplit(u if "://" in u else "http://" + u).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def make_lookalikes(brand_list, n, seed):
    rng = random.Random(seed)
    out = set()
    while len(out) < n:
        b = rng.choice(brand_list)
        kind = rng.randrange(6)
        tld, w, w2 = rng.choice(TLDS), rng.choice(WORDS), rng.choice(WORDS)
        if kind == 0:
            spots = [i for i, c in enumerate(b) if c in SWAP]
            if not spots:
                continue
            i = rng.choice(spots)
            host = b[:i] + SWAP[b[i]] + b[i + 1:] + "." + tld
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
        elif kind == 4:
            host = b + "." + w + "-" + w2 + "." + tld
        else:
            host = b + ".com." + w + "-" + w2 + "." + tld
        out.add(host)
    return sorted(out)


def with_paths(hosts, seed):
    rng = random.Random(seed)
    urls = []
    for h in hosts:
        p = rng.choice(PATHS)
        if p.endswith("="):
            p += str(rng.randrange(10 ** 6, 10 ** 9))
        urls.append("https://" + h + p)
    return urls


def is_held(text):
    return zlib.crc32(text.encode()) % 5 == 0


if os.path.exists("models/final_model.joblib"):
    shutil.copy("models/final_model.joblib", "models/final_model_v2.joblib")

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
tr["held"] = tr["reg"].map(is_held)
named_regs = {reg(d) for d in NAMED}
platforms = set(own[own.label == 1]["reg"].value_counts().loc[lambda s: s >= 5].index)
held_regs = set(tr[tr.held]["reg"])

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
TOKENS = make_brand_tokens(brands)
n_cols = list(lexical_features(["example.com"], brands).add_prefix("n_").columns)
MODEL_URL = [c for c in URL if c != "is_home"]
FEATURE_COLS = ["name_score"] + n_cols + MODEL_URL + BRAND_COLS
FRAME_COLS = FEATURE_COLS + ["is_home"]


def feats(hosts, urls):
    hosts = list(hosts)
    f = lexical_features(hosts, brands).add_prefix("n_").reset_index(drop=True)
    u = pd.DataFrame([url_features(x) for x in urls])
    b = brand_features(hosts, TOKENS)
    out = pd.concat([f, u, b], axis=1)
    out["name_score"] = name_model.predict_proba(hosts)[:, 1]
    return out[FRAME_COLS]


own = own.reset_index(drop=True)
own["name_score"] = name_model.predict_proba(own["hostname"])[:, 1]
a = pd.concat([own[["name_score"] + n_cols + URL].reset_index(drop=True), brand_features(own["hostname"], TOKENS)], axis=1)[FRAME_COLS]
a["label"] = own["label"].values; a["reg"] = own["reg"].values; a["origin"] = "own"
e = feats(ext["hostname"], ext["url"])
e["label"] = ext["label"].values; e["reg"] = ext["reg"].values; e["origin"] = "external"

cand = tr[(~tr.held) & (~tr["reg"].isin(platforms | named_regs))]
tt = cand.sample(min(8000, len(cand)), random_state=5)
t = feats(tt["domain"], ["https://" + d for d in tt["domain"]])
t["label"] = 0; t["reg"] = tt["reg"].values; t["origin"] = "popular_domains"

# Synthetic lookalikes: training brands and held-out brands are kept apart
all_brands = [b for b in brands if len(b) >= 4]
extra = set(EXTRA_BRANDS)
held_brands = [b for b in all_brands if is_held(b) and b not in extra]
held_set = set(held_brands)
train_brands = [b for b in all_brands if b not in held_set]
syn_hosts = make_lookalikes(train_brands, 24000, seed=11)
s = feats(syn_hosts, with_paths(syn_hosts, 1))
s["label"] = 1; s["reg"] = [reg(h) for h in syn_hosts]; s["origin"] = "synthetic"
eval_hosts = make_lookalikes(held_brands, 3000, seed=99)
Xs = feats(eval_hosts, with_paths(eval_hosts, 2))

data = pd.concat([a, e, t, s], ignore_index=True)
print("Rows before matching:", len(data), "| phishing:", int((data.label == 1).sum()))


def match_home(d):
    share = d.groupby("label")["is_home"].mean()
    lo = share.min()
    parts = []
    for lab, g in d.groupby("label"):
        home, other = g[g.is_home == 1], g[g.is_home == 0]
        if share[lab] > lo:
            n_home = int(lo * len(other) / (1 - lo))
            home = home.sample(min(n_home, len(home)), random_state=1)
        parts += [home, other]
    return pd.concat(parts, ignore_index=True)


data = match_home(data)
print("After matching the share of bare addresses:", len(data), "rows")
print((data.groupby("label")["is_home"].mean() * 100).round(1).to_string())

g1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
tv, te = next(g1.split(data, groups=data["reg"]))
g2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=0)
x, y_ = next(g2.split(data.iloc[tv], groups=data.iloc[tv]["reg"]))
tr_i, va_i = tv[x], tv[y_]


def gb():
    return HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=300,
                                          class_weight="balanced", random_state=42)


def cut(p, y, spec):
    return float(np.quantile(p[y == 0], spec))


pop_eval = tr[(tr.held) & (tr["rank"] > 5000) & (~tr["domain"].isin(allow))]
pop_eval = pop_eval.sample(min(1500, len(pop_eval)), random_state=3)
Xp = feats(pop_eval["domain"], ["https://" + d for d in pop_eval["domain"]])
Xn = feats(NAMED, ["https://" + d for d in NAMED])
Xf = feats(FAKES, ["https://" + d for d in FAKES])

m = gb().fit(data.iloc[tr_i][FEATURE_COLS], data.iloc[tr_i]["label"].values)
pv = m.predict_proba(data.iloc[va_i][FEATURE_COLS])[:, 1]
yv = data.iloc[va_i]["label"].values
t95, t98 = cut(pv, yv, 0.95), cut(pv, yv, 0.98)
print()
print("Cut-offs chosen on validation data: normal", round(t95, 3), "| strict", round(t98, 3))
test = data.iloc[te]
pt = m.predict_proba(test[FEATURE_COLS])[:, 1]
for origin in ["own", "external", "popular_domains", "synthetic"]:
    msk = (test["origin"] == origin).values
    y = test["label"].values[msk]
    for lab, c in [("normal", t95), ("strict", t98)]:
        pred = pt[msk] > c
        parts = []
        if (y == 1).any():
            parts.append("phishing caught " + str(round(pred[y == 1].mean() * 100, 1)))
        if (y == 0).any():
            parts.append("real passed " + str(round((~pred[y == 0]).mean() * 100, 1)))
        if len(set(y)) == 2:
            parts.append("ROC-AUC " + str(round(roc_auc_score(y, pt[msk]), 3)))
        print("  test:", origin.ljust(16), lab.ljust(7), " | ".join(parts))

ps = m.predict_proba(Xs[FEATURE_COLS])[:, 1]
print()
print("Synthetic lookalikes of HELD-OUT brands (synthetic data): caught at normal",
      round((ps > t95).mean() * 100, 1), "% | at strict", round((ps > t98).mean() * 100, 1), "%")
pp = m.predict_proba(Xp[FEATURE_COLS])[:, 1]
print("Held-out real popular domains (", len(pp), "): flagged at normal", round((pp > t95).mean() * 100, 1),
      "% | at strict", round((pp > t98).mean() * 100, 1), "%")
pn = m.predict_proba(Xn[FEATURE_COLS])[:, 1]
print("Named real sites flagged at normal:", int((pn > t95).sum()), "of", len(NAMED), "| at strict:", int((pn > t98).sum()))
print("Named real scores (%):", ", ".join(d.split(".")[0] + " " + str(round(v * 100)) for d, v in zip(NAMED, pn)))
pf = m.predict_proba(Xf[FEATURE_COLS])[:, 1]
print("Fake-looking examples (phishing score %):")
for d, v in zip(FAKES, pf):
    print("   ", d.ljust(34), round(v * 100, 1))

final = gb().fit(data[FEATURE_COLS], data["label"].values)
joblib.dump({"name_model": name_model, "model": final, "features": FEATURE_COLS, "brand_tokens": sorted(TOKENS),
             "threshold_95": t95, "threshold_98": t98}, "models/final_model.joblib")
print()
print("Saved models/final_model.joblib (the previous one is kept as models/final_model_v2.joblib)")