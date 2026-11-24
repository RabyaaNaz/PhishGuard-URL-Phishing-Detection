import warnings

import joblib
import numpy as np
import pandas as pd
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

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2, 3, 4]
MIN_SPECIFICITY = 0.90

own = pd.read_csv("data/own/own_features.csv")
print("Own data:", len(own), "| phishing:", int((own.label == 1).sum()), "| legitimate:", int((own.label == 0).sum()),
      "| rows with a live domain:", int(own.resolves.sum()))

# Name model: trained on the public data only, with every domain from the own data removed
pub = pd.read_csv("data/clean/urls_clean_v2.csv")
pub = pub.drop_duplicates(["hostname", "label"])
both = pub.groupby("hostname")["label"].nunique()
pub = pub[~pub["hostname"].isin(both[both > 1].index)]
pub = pub[~pub["reg"].isin(set(own["reg"]))]
pub = pd.concat([g.sample(min(len(g), 30000), random_state=42) for _, g in pub.groupby(["source", "label"])])
print("Training the name model on", len(pub), "public names...")
name_model = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000),
    LogisticRegression(max_iter=1000, class_weight="balanced"))
name_model.fit(pub["hostname"], pub["label"])
own["name_score"] = name_model.predict_proba(own["hostname"])[:, 1]

# Feature groups. The URL model never sees network facts.
URL = ["url_len", "path_len", "query_len", "n_segments", "n_params", "path_digit_ratio", "path_entropy",
       "n_path_words", "has_script_ext", "has_at", "n_percent", "has_ip_host", "has_port",
       "double_slash_in_path", "longest_segment", "is_home"]
own["age_known"] = (own["age_days"] >= 0).astype(int)
for s in ["valid", "invalid", "no_https"]:
    own["ssl_" + s] = (own["ssl_status"] == s).astype(int)
NET = ["age_days", "age_known", "ssl_days_issued", "ssl_days_expiry", "ssl_valid", "ssl_invalid", "ssl_no_https"]
NAME = ["name_score"] + [c for c in own.columns if c.startswith("n_") and c not in URL]
URL_MODEL_COLS = NAME + URL
FULL_MODEL_COLS = NAME + URL + NET
alive = own[own["resolves"] == 1].reset_index(drop=True)
print("Full model rows (live domains):", len(alive), "| phishing:", int((alive.label == 1).sum()))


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


def pick_threshold(y, p):
    for t in np.arange(0.02, 0.99, 0.01):
        pred = p >= t
        if ((~pred) & (y == 0)).sum() / max((y == 0).sum(), 1) >= MIN_SPECIFICITY:
            return float(t)
    return 0.99


def metrics(y, p, t):
    pred = p >= t
    tp = (pred & (y == 1)).sum(); fn = (~pred & (y == 1)).sum()
    tn = (~pred & (y == 0)).sum(); fp = (pred & (y == 0)).sum()
    rec, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {"recall": rec, "spec": spec, "precision": prec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "bal": (rec + spec) / 2, "auc": roc_auc_score(y, p)}


def run(data, model_name, cols):
    y = data["label"].values
    rows, ths, vrec = [], [], []
    for seed in SEEDS:
        g1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        tv, te = next(g1.split(data, groups=data["reg"]))
        g2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=seed)
        a, b = next(g2.split(data.iloc[tv], groups=data.iloc[tv]["reg"]))
        tr, va = tv[a], tv[b]
        m = make_models()[model_name].fit(data.iloc[tr][cols], y[tr])
        pv = m.predict_proba(data.iloc[va][cols])[:, 1]
        t = pick_threshold(y[va], pv)
        ths.append(t)
        vrec.append(metrics(y[va], pv, t)["recall"])
        rows.append(metrics(y[te], m.predict_proba(data.iloc[te][cols])[:, 1], t))
    return pd.DataFrame(rows), float(np.mean(ths)), float(np.mean(vrec))


def compare(title, data, cols, save_as):
    print()
    print("=== " + title + " ===")
    print("Mean over 5 domain-grouped splits. Threshold set on the validation part so that about 90% of real sites pass.")
    table, ths, vr = [], {}, {}
    for name in make_models():
        r, t, v = run(data, name, cols)
        ths[name], vr[name] = t, v
        table.append({"model": name, "phishing_caught_%": round(r.recall.mean() * 100, 1),
                      "real_passed_%": round(r.spec.mean() * 100, 1), "precision_%": round(r.precision.mean() * 100, 1),
                      "F1_%": round(r.f1.mean() * 100, 1), "balanced_acc_%": round(r.bal.mean() * 100, 1),
                      "ROC_AUC": round(r.auc.mean(), 3), "recall_std": round(r.recall.std() * 100, 1)})
    res = pd.DataFrame(table)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))
    res.to_csv("docs/own_comparison_" + save_as + ".csv", index=False)
    best = max(vr, key=vr.get)
    final = make_models()[best].fit(data[cols], data["label"].values)
    joblib.dump({"model": final, "features": cols, "threshold": ths[best], "model_name": best},
                "models/" + save_as + "_model.joblib")
    print("Best on validation:", best, "| mean threshold:", round(ths[best], 2), "| saved models/" + save_as + "_model.joblib")


compare("URL model (name + URL/path features, all rows)", own, URL_MODEL_COLS, "url")
compare("Full model (adds domain age and certificate, live domains only)", alive, FULL_MODEL_COLS, "full")

print()
print("=== Feature group check (Gradient Boosting, live domains) ===")
groups = {"name only": NAME, "name + URL/path": NAME + URL, "name + network facts": NAME + NET, "all features": FULL_MODEL_COLS}
ab = []
for g, cols in groups.items():
    r, _, _ = run(alive, "Gradient Boosting", cols)
    ab.append({"features": g, "phishing_caught_%": round(r.recall.mean() * 100, 1),
               "real_passed_%": round(r.spec.mean() * 100, 1), "ROC_AUC": round(r.auc.mean(), 3)})
print(pd.DataFrame(ab).to_string(index=False))