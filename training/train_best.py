import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.brand_features import BRAND_COLS, brand_features, make_brand_tokens
from src.common import (FAKES, NAMED, URL, address_text, get_host, is_held,
                        make_lookalikes, reg, with_paths)
from src.features import EXTRA_BRANDS, lexical_features, load_brands
from src.url_features import url_features

warnings.filterwarnings("ignore")
RUN_EXTERNAL_HOLDOUT = True
MAX_POP_FLAGGED = 6.0

# ---------- data preparation ----------
own = pd.read_csv("data/own/own_features.csv").reset_index(drop=True)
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
    urls = list(urls)
    f = lexical_features(hosts, brands).add_prefix("n_").reset_index(drop=True)
    u = pd.DataFrame([url_features(x) for x in urls])
    b = brand_features(hosts, TOKENS)
    out = pd.concat([f, u, b], axis=1)
    out["name_score"] = name_model.predict_proba(hosts)[:, 1]
    out["text"] = [address_text(x) for x in urls]
    return out[FRAME_COLS + ["text"]]


print("Computing features (10-20 minutes)...")
own["name_score"] = name_model.predict_proba(own["hostname"])[:, 1]
a = pd.concat([own[["name_score"] + n_cols + URL], brand_features(own["hostname"], TOKENS)], axis=1)[FRAME_COLS]
a["text"] = own["url"].map(address_text).values
a["label"] = own["label"].values; a["reg"] = own["reg"].values; a["origin"] = "own"

e = feats(ext["hostname"], ext["url"])
e["label"] = ext["label"].values; e["reg"] = ext["reg"].values; e["origin"] = "external"

cand = tr[(~tr.held) & (~tr["reg"].isin(platforms | named_regs))]
tt = cand.sample(min(8000, len(cand)), random_state=5)
t = feats(tt["domain"], ["https://" + d for d in tt["domain"]])
t["label"] = 0; t["reg"] = tt["reg"].values; t["origin"] = "popular_domains"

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

pop_eval = tr[(tr.held) & (tr["rank"] > 5000) & (~tr["domain"].isin(allow))]
pop_eval = pop_eval.sample(min(1500, len(pop_eval)), random_state=3)
Xp = feats(pop_eval["domain"], ["https://" + d for d in pop_eval["domain"]])
Xn = feats(NAMED, ["https://" + d for d in NAMED])
Xf = feats(FAKES, ["https://" + d for d in FAKES])

# ---------- model builders ----------
CONFIGS = [
    dict(max_depth=6, learning_rate=0.06, max_iter=300, min_samples_leaf=20, l2_regularization=0.0),
    dict(max_depth=8, learning_rate=0.05, max_iter=400, min_samples_leaf=40, l2_regularization=1.0),
    dict(max_depth=None, max_leaf_nodes=63, learning_rate=0.05, max_iter=400, min_samples_leaf=30, l2_regularization=2.0),
    dict(max_depth=5, learning_rate=0.10, max_iter=250, min_samples_leaf=20, l2_regularization=0.0),
    dict(max_depth=10, learning_rate=0.04, max_iter=500, min_samples_leaf=50, l2_regularization=3.0),
    dict(max_depth=7, learning_rate=0.08, max_iter=300, min_samples_leaf=100, l2_regularization=1.0),
]


def fit_gb(cfg, X, y):
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=42, **cfg).fit(X, y)


def make_text():
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=250000),
        SGDClassifier(loss="log_loss", alpha=2e-6, class_weight="balanced", max_iter=15, tol=None, random_state=0))


def fit_stack(train_df, cfg):
    train_df = train_df.reset_index(drop=True)
    y = train_df["label"].values
    oof = np.zeros(len(train_df))
    for ia, ib in GroupKFold(n_splits=5).split(train_df, groups=train_df["reg"]):
        m = make_text().fit(train_df.iloc[ia]["text"], y[ia])
        oof[ib] = m.predict_proba(train_df.iloc[ib]["text"])[:, 1]
    text_full = make_text().fit(train_df["text"], y)
    top = fit_gb(cfg, train_df[FEATURE_COLS].assign(text_score=oof), y)
    return text_full, top


def stack_score(text_full, top, f):
    return top.predict_proba(f[FEATURE_COLS].assign(text_score=text_full.predict_proba(f["text"])[:, 1]))[:, 1]


def val_recall(p, y):
    thr = np.quantile(p[y == 0], 0.95)
    return float((p[y == 1] > thr).mean())


# ---------- main split ----------
g1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
tv, te = next(g1.split(data, groups=data["reg"]))
g2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=0)
x_, y_ = next(g2.split(data.iloc[tv], groups=data.iloc[tv]["reg"]))
tr_df, va_df, te_df = data.iloc[tv[x_]].reset_index(drop=True), data.iloc[tv[y_]].reset_index(drop=True), data.iloc[te].reset_index(drop=True)
y_tr, y_va = tr_df["label"].values, va_df["label"].values
print("Train:", len(tr_df), "| validation:", len(va_df), "| test:", len(te_df))

print()
print("=== Tuning Gradient Boosting (validation: phishing caught while 95% of real sites pass) ===")
tune = []
for i, cfg in enumerate(CONFIGS):
    m = fit_gb(cfg, tr_df[FEATURE_COLS], y_tr)
    sc = val_recall(m.predict_proba(va_df[FEATURE_COLS])[:, 1], y_va)
    tune.append(sc)
    print("  setting", i + 1, "->", round(sc * 100, 1), "%")
best_cfg = CONFIGS[int(np.argmax(tune))]
print("Chosen setting:", int(np.argmax(tune)) + 1)

print("Training the candidates...")
gb_base = fit_gb(CONFIGS[0], tr_df[FEATURE_COLS], y_tr)
gb_best = fit_gb(best_cfg, tr_df[FEATURE_COLS], y_tr)
mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                                                     early_stopping=True, random_state=42))
mlp.fit(tr_df[FEATURE_COLS], y_tr)
text_full, stack_gb = fit_stack(tr_df, best_cfg)

SCORERS = {
    "1 Boosting (previous setting)": lambda f: gb_base.predict_proba(f[FEATURE_COLS])[:, 1],
    "2 Boosting (tuned)": lambda f: gb_best.predict_proba(f[FEATURE_COLS])[:, 1],
    "3 Stacked (adds full-address text model)": lambda f: stack_score(text_full, stack_gb, f),
    "4 Neural network (MLP)": lambda f: mlp.predict_proba(f[FEATURE_COLS])[:, 1],
}
SCORERS["5 Average: tuned boosting + neural network"] = lambda f: (SCORERS["2 Boosting (tuned)"](f) + SCORERS["4 Neural network (MLP)"](f)) / 2
SCORERS["6 Average: stacked + neural network"] = lambda f: (SCORERS["3 Stacked (adds full-address text model)"](f) + SCORERS["4 Neural network (MLP)"](f)) / 2

rows, cuts = [], {}
for name, fn in SCORERS.items():
    pv = fn(va_df)
    t95, t98 = float(np.quantile(pv[y_va == 0], 0.95)), float(np.quantile(pv[y_va == 0], 0.98))
    cuts[name] = (t95, t98)
    pt = fn(te_df)
    row = {"model": name, "val_caught": round(val_recall(pv, y_va) * 100, 1)}
    for origin, tag in [("own", "own"), ("external", "ext")]:
        msk = (te_df["origin"] == origin).values
        y = te_df["label"].values[msk]
        pred = pt[msk] > t95
        row[tag + "_caught"] = round(float(pred[y == 1].mean()) * 100, 1)
        row[tag + "_passed"] = round(float((~pred[y == 0]).mean()) * 100, 1)
    row["test_auc"] = round(roc_auc_score(te_df["label"].values, pt), 3)
    row["pop_flagged"] = round(float((fn(Xp) > t95).mean()) * 100, 1)
    row["named_flagged"] = int((fn(Xn) > t95).sum())
    row["fakes_caught_of_9"] = int((fn(Xf) > t95).sum())
    row["synthetic_heldout_caught"] = round(float((fn(Xs) > t95).mean()) * 100, 1)
    rows.append(row)

res = pd.DataFrame(rows)
pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 30)
print()
print("=== Candidates (cut-off set on validation so that 95% of real sites pass) ===")
print(res.drop(columns=["model"]).set_index(res["model"].str[:2]).to_string())
print("Models: " + " | ".join(r["model"] for r in rows))

ok = res[(res["named_flagged"] == 0) & (res["pop_flagged"] <= MAX_POP_FLAGGED)]
if len(ok):
    chosen = ok.sort_values("val_caught", ascending=False).iloc[0]["model"]
else:
    chosen = res.sort_values("val_caught", ascending=False).iloc[0]["model"]
    print("No candidate passed both rules; showing the best on validation.")
print()
print("Chosen on validation and the two rules:", chosen)

# ---------- held-out source check ----------
if RUN_EXTERNAL_HOLDOUT:
    print()
    print("=== Held-out source check: train WITHOUT the external data, test on it ===")
    ne = data[data["origin"] != "external"].reset_index(drop=True)
    ex = data[data["origin"] == "external"].reset_index(drop=True)
    g = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
    ia, ib = next(g.split(ne, groups=ne["reg"]))
    tr2, va2 = ne.iloc[ia].reset_index(drop=True), ne.iloc[ib].reset_index(drop=True)
    gb2_base = fit_gb(CONFIGS[0], tr2[FEATURE_COLS], tr2["label"].values)
    gb2_best = fit_gb(best_cfg, tr2[FEATURE_COLS], tr2["label"].values)
    tf2, st2 = fit_stack(tr2, best_cfg)
    for name, fn in [("Boosting (previous setting)", lambda f: gb2_base.predict_proba(f[FEATURE_COLS])[:, 1]),
                     ("Boosting (tuned)", lambda f: gb2_best.predict_proba(f[FEATURE_COLS])[:, 1]),
                     ("Stacked (with full-address text model)", lambda f: stack_score(tf2, st2, f))]:
        pv = fn(va2)
        thr = float(np.quantile(pv[va2["label"].values == 0], 0.95))
        pe = fn(ex)
        ye = ex["label"].values
        pred = pe > thr
        print("  ", name.ljust(40), "ROC-AUC", round(roc_auc_score(ye, pe), 3),
              "| phishing caught", round(float(pred[ye == 1].mean()) * 100, 1),
              "| real passed", round(float((~pred[ye == 0]).mean()) * 100, 1))

# ---------- save all candidates ----------
joblib.dump({"name_model": name_model, "brand_tokens": sorted(TOKENS), "features": FEATURE_COLS,
             "gb_base": gb_base, "gb_best": gb_best, "mlp": mlp, "text_model": text_full, "stack_gb": stack_gb,
             "cuts": cuts, "chosen": chosen}, "models/candidates.joblib")
print()
print("Saved models/candidates.joblib (models/final_model.joblib was not changed)")