import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

os.makedirs("docs", exist_ok=True)

# ---- rebuild exactly the same split as train_final.py / train_with_tranco.py
df = pd.read_csv("data/clean/urls_clean_v2.csv")
df = df.drop_duplicates(["hostname", "label"])
both = df.groupby("hostname")["label"].nunique()
df = df[~df["hostname"].isin(both[both > 1].index)]

parts = []
for _, g in df.groupby(["source", "label"]):
    parts.append(g.sample(min(len(g), 30000), random_state=42))
df = pd.concat(parts).reset_index(drop=True)

gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
tv_idx, te_idx = next(gss.split(df, groups=df["reg"]))
test = df.iloc[te_idx].reset_index(drop=True)

pkg = joblib.load("models/hostname_model_v2.joblib")
model = pkg["model"]
y = test["label"].values
prob = model.predict_proba(test["hostname"])[:, 1]

print("Test set:", len(test), "| legitimate:", int((y == 0).sum()),
      "| phishing:", int((y == 1).sum()),
      "| phishing share:", round(y.mean() * 100, 1), "%")
print()


def div(a, b):
    return a / b if b else float("nan")


def metrics_at(y, prob, t):
    pred = (prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = div(tp, tp + fp)
    rec = div(tp, tp + fn)
    spec = div(tn, tn + fp)
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "Accuracy": div(tp + tn, tp + tn + fp + fn),
        "Balanced accuracy": (rec + spec) / 2,
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "False positive rate": div(fp, fp + tn),
        "False negative rate": div(fn, fn + tp),
        "Negative predictive value": div(tn, tn + fn),
        "F1 score": div(2 * prec * rec, prec + rec),
    }


# ---- 1. metrics at the three thresholds the website uses
rows = {}
for t in (0.30, 0.50, 0.65):
    rows["threshold " + str(t)] = metrics_at(y, prob, t)
table = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("=== Threshold-based metrics ===")
print(table.round(4).to_string())
print()

# ---- 2. ROC-AUC
roc_auc = roc_auc_score(y, prob)
print("=== Threshold-independent metric ===")
print("ROC-AUC:", round(roc_auc, 4), "(0.5 = random guessing, 1.0 = perfect)")
print()

# ---- 3. per-source results at threshold 0.50
print("=== Per source at threshold 0.50 ===")
src_rows = {}
for s in sorted(test["source"].unique()):
    m = (test["source"] == s).values
    r = metrics_at(y[m], prob[m], 0.5)
    src_rows[s] = {
        "Rows": int(m.sum()),
        "Balanced accuracy": r["Balanced accuracy"],
        "Precision": r["Precision"],
        "Recall": r["Recall"],
        "Specificity": r["Specificity"],
        "F1": r["F1 score"],
        "ROC-AUC": roc_auc_score(y[m], prob[m]),
    }
print(pd.DataFrame(src_rows).T.round(4).to_string())
print()

# ---- 4. save results and charts
table.round(4).to_csv("docs/final_metrics.csv")

fpr, tpr, _ = roc_curve(y, prob)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label="Model (AUC = " + str(round(roc_auc, 3)) + ")")
plt.plot([0, 1], [0, 1], "--", color="grey", label="Random guessing")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate (recall)")
plt.title("ROC curve")
plt.legend()
plt.tight_layout()
plt.savefig("docs/roc_curve.png", dpi=150)
plt.close()

cm = confusion_matrix(y, (prob >= 0.5).astype(int), labels=[0, 1])
plt.figure(figsize=(4.5, 4))
plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
plt.xticks([0, 1], ["Legitimate", "Phishing"])
plt.yticks([0, 1], ["Legitimate", "Phishing"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion matrix (threshold 0.50)")
plt.tight_layout()
plt.savefig("docs/confusion_matrix.png", dpi=150)
plt.close()

print("Saved: docs/final_metrics.csv, docs/roc_curve.png, docs/confusion_matrix.png")