import pandas as pd
import hashlib

def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

print("=== external files ===")
a = "external_validation.csv"
b = "external_validation.csv.csv"
print("Identical files:", md5(a) == md5(b))

ext = pd.read_csv(a)
print("Shape:", ext.shape)
print("Columns:", list(ext.columns))
print(ext.head(3).to_string())

print()
print("=== merged_features_final.xlsx ===")
m = pd.read_excel("data/merged_features_final.xlsx")
print("Shape:", m.shape)
print("Columns:", list(m.columns))
print("Label counts:")
print(m["label"].value_counts())
print(m[["url", "label"]].head(3).to_string())
print()
print("Phishing-looking sample (label 1):")
print(m[m["label"] == 1]["url"].head(3).to_string())
print("Legit-looking sample (label 0):")
print(m[m["label"] == 0]["url"].head(3).to_string())