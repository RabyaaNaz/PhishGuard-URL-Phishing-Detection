import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

df = pd.read_csv("data/clean/urls_clean.csv")

train = df[df["source"] == "excel"]
test = df[df["source"] == "external"]

n_before = len(test)
test = test[~test["hostname"].isin(set(train["hostname"]))]
print("External test rows:", n_before, "-> after removing shared hostnames:", len(test))
print("Test legit:", int((test.label == 0).sum()), " Test phishing:", int((test.label == 1).sum()))
print()


def run(name, column):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, max_features=300000),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(train[column], train["label"])
    prob = model.predict_proba(test[column])[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(test["label"], pred).ravel()

    acc = (tp + tn) / (tp + tn + fp + fn)
    phish_recall = tp / (tp + fn)
    legit_recall = tn / (tn + fp)
    precision = tp / (tp + fp) if (tp + fp) else 0

    print("====", name, "====")
    print("Accuracy:           ", round(acc * 100, 2))
    print("Balanced accuracy:  ", round((phish_recall + legit_recall) / 2 * 100, 2))
    print("Phishing precision: ", round(precision * 100, 2))
    print("Phishing recall:    ", round(phish_recall * 100, 2))
    print("Legitimate recall:  ", round(legit_recall * 100, 2))
    print("False alarms:", fp, " Missed phishing:", fn)
    print()


run("A: hostname only", "hostname")
run("B: full URL", "key")