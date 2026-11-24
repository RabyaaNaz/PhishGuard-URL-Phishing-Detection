import pandas as pd

pd.set_option("display.max_colwidth", 100)

m = pd.read_excel("data/merged_features_final.xlsx", usecols=["url", "label"])
ext = pd.read_csv("external_validation.csv")

print("=== EXCEL: legitimate ===")
print(m[m["label"] == "legitimate"]["url"].sample(12, random_state=1).to_string(index=False))
print()
print("=== EXCEL: phishing ===")
print(m[m["label"] == "phishing"]["url"].sample(12, random_state=1).to_string(index=False))
print()
print("=== EXTERNAL: legitimate (0) ===")
print(ext[ext["verdict"] == 0]["url"].sample(12, random_state=1).to_string(index=False))
print()
print("=== EXTERNAL: phishing (1) ===")
print(ext[ext["verdict"] == 1]["url"].sample(12, random_state=1).to_string(index=False))