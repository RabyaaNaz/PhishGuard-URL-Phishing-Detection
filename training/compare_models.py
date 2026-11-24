import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

df = pd.read_csv("data/clean/urls_clean.csv")
train = df[df["source"] == "excel"]
test = df[df["source"] == "external"]
test = test[~test["hostname"].isin(set(train["hostname"]))]


def host_features(hosts):
    out = pd.DataFrame()
    out["host_length"] = hosts.str.len()
    out["dot_count"] = hosts.str.count(r"\.")
    out["subdomain_count"] = (out["dot_count"] - 1).clip(lower=0)
    out["hyphen_count"] = hosts.str.count("-")
    out["digit_count"] = hosts.str.count(r"\d")
    out["digit_ratio"] = out["digit_count"] / out["host_length"]
    return out


def report(name, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(test["label"], pred).ravel()
    pr = tp / (tp + fn)
    lr = tn / (tn + fp)
    print("====", name, "====")
    print("Accuracy:         ", round((tp + tn) / len(test) * 100, 2))
    print("Balanced accuracy:", round((pr + lr) / 2 * 100, 2))
    print("Phishing recall:  ", round(pr * 100, 2))
    print("Legitimate recall:", round(lr * 100, 2))
    print("False alarms:", fp, " Missed phishing:", fn)
    print()


# Model 1: Random Forest on 6 numeric hostname features
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                            class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(host_features(train["hostname"]), train["label"])
report("Random Forest (hostname numeric features)",
       rf.predict_proba(host_features(test["hostname"]))[:, 1])

# Model 2: character n-gram TF-IDF + Logistic Regression
lr = make_pipeline(
    TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                    sublinear_tf=True, max_features=300000),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
lr.fit(train["hostname"], train["label"])
report("Char TF-IDF + Logistic Regression",
       lr.predict_proba(test["hostname"])[:, 1])

# What did the logistic regression learn?
vec = lr.steps[0][1]
coef = lr.steps[1][1].coef_[0]
names = vec.get_feature_names_out()
order = coef.argsort()
print("Top 25 patterns pushing toward LEGITIMATE:")
print([names[i] for i in order[:25]])
print()
print("Top 25 patterns pushing toward PHISHING:")
print([names[i] for i in order[::-1][:25]])