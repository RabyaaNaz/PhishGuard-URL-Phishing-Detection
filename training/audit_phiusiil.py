import re
import pandas as pd
from urllib.parse import urlparse

pd.set_option("display.max_colwidth", 100)

df = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"])
print("Rows:", len(df))
print(df["label"].value_counts())
print()

df["https"] = df["URL"].str.lower().str.startswith("https").astype(int)


def norm(u):
    u = str(u).strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")


def has_path(n):
    try:
        p = urlparse("http://" + n)
        return int(p.path not in ("", "/") or bool(p.query))
    except ValueError:
        return 0


df["key"] = df["URL"].map(norm)
df["has_path"] = df["key"].map(has_path)

print("By label (percent):")
s = df.groupby("label").agg(rows=("key", "size"),
                            https=("https", "mean"),
                            has_path=("has_path", "mean"))
s["https"] = (s["https"] * 100).round(1)
s["has_path"] = (s["has_path"] * 100).round(1)
print(s)
print()

for lab in sorted(df["label"].unique()):
    print("=== label", lab, "examples ===")
    print(df[df["label"] == lab]["URL"].sample(12, random_state=1).to_string(index=False))
    print()