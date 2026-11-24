import pandas as pd
import tldextract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

# suffix_list_urls=() makes it use the built-in list, so no internet is needed
extractor = tldextract.TLDExtract(suffix_list_urls=())


def registered(host):
    return extractor(host).registered_domain or host


df = pd.read_csv("data/clean/urls_clean.csv")
df["reg"] = df["hostname"].map(registered)


def run(train_source, test_source):
    train = df[df["source"] == train_source]
    test = df[df["source"] == test_source].copy()
    n_before = len(test)
    test = test[~test["reg"].isin(set(train["reg"]))].copy()

    print("#### Train on", train_source, "-> test on", test_source, "####")
    print("Test rows:", n_before, "->", len(test), "after removing shared registered domains")
    print("Test legit:", int((test.label == 0).sum()),
          " Test phishing:", int((test.label == 1).sum()))

    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, max_features=300000),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(train["hostname"], train["label"])
    test["pred"] = (model.predict_proba(test["hostname"])[:, 1] >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(test["label"], test["pred"]).ravel()
    pr = tp / (tp + fn)
    lr = tn / (tn + fp)
    print("Accuracy:         ", round((tp + tn) / len(test) * 100, 2))
    print("Balanced accuracy:", round((pr + lr) / 2 * 100, 2))
    print("Phishing recall:  ", round(pr * 100, 2))
    print("Legitimate recall:", round(lr * 100, 2))
    print("False alarms:", fp, " Missed phishing:", fn)

    print("Domains behind the false alarms:")
    print(test[(test.label == 0) & (test.pred == 1)]["reg"].value_counts().head(8).to_string())
    print("Domains behind the missed phishing:")
    print(test[(test.label == 1) & (test.pred == 0)]["reg"].value_counts().head(8).to_string())
    print()


run("excel", "external")
run("external", "excel")