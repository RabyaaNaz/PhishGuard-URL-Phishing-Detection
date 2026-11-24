import re
import pandas as pd
from urllib.parse import urlparse


def normalize(u):
    u = str(u).strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")


def get_host(norm):
    try:
        return urlparse("http://" + norm).hostname or ""
    except ValueError:
        return ""


def has_path(norm):
    try:
        p = urlparse("http://" + norm)
        return int(p.path not in ("", "/") or bool(p.query))
    except ValueError:
        return 0


# ---- load the two sources, using one label scheme: 0 = legitimate, 1 = phishing
excel = pd.read_excel("data/merged_features_final.xlsx", usecols=["url", "label"])
excel["label"] = excel["label"].map({"legitimate": 0, "phishing": 1})
excel["source"] = "excel"

ext = pd.read_csv("external_validation.csv", usecols=["url", "verdict"])
ext = ext.rename(columns={"verdict": "label"})
ext["source"] = "external"

df = pd.concat([excel, ext], ignore_index=True)
print("Rows loaded:", len(df))

df = df.dropna(subset=["url", "label"])
df["label"] = df["label"].astype(int)

# ---- normalize and clean
df["key"] = df["url"].map(normalize)
df = df[df["key"] != ""]

# drop any URL that appears with conflicting labels
n_labels = df.groupby("key")["label"].nunique()
conflicts = n_labels[n_labels > 1].index
print("URLs with conflicting labels (removed):", len(conflicts))
df = df[~df["key"].isin(conflicts)]

before = len(df)
df = df.drop_duplicates("key")
print("Duplicate URLs removed:", before - len(df))

df["hostname"] = df["key"].map(get_host)
df = df[df["hostname"] != ""]
df["has_path"] = df["key"].map(has_path)

# ---- summary
print()
print("Rows after cleaning:", len(df))
summary = df.groupby(["source", "label"]).agg(
    rows=("key", "size"),
    pct_with_path=("has_path", "mean"),
)
summary["pct_with_path"] = (summary["pct_with_path"] * 100).round(1)
print(summary)

df[["url", "key", "hostname", "label", "source", "has_path"]].to_csv(
    "data/clean/urls_clean.csv", index=False
)
print()
print("Saved data/clean/urls_clean.csv")