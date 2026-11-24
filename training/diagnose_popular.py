import joblib
import pandas as pd

pkg = joblib.load("models/hostname_model.joblib")
model = pkg["model"]

df = pd.read_csv("data/clean/urls_clean_v2.csv")

print("=== github.com in the training data ===")
sub = df[df["reg"] == "github.com"]
print("Rows with registered domain github.com:", len(sub))
if len(sub):
    print(sub.groupby(["source", "label"]).size())
    print(sub[["url", "label", "source"]].head(8).to_string(index=False))
print()

popular = [
    "github.com", "google.com", "youtube.com", "microsoft.com", "amazon.com",
    "wikipedia.org", "facebook.com", "stackoverflow.com", "paypal.com",
    "linkedin.com", "apple.com", "netflix.com", "reddit.com", "twitter.com",
    "instagram.com", "dropbox.com", "adobe.com", "zoom.us", "gitlab.com",
    "medium.com", "whatsapp.com", "bbc.co.uk", "nytimes.com", "iitd.ac.in",
    "sbi.co.in", "hdfcbank.com", "flipkart.com", "irctc.co.in",
]
scores = model.predict_proba(popular)[:, 1]
out = pd.DataFrame({"hostname": popular, "phishing_score": (scores * 100).round(1)})
print("=== Scores for well-known domains ===")
print(out.sort_values("phishing_score", ascending=False).to_string(index=False))
print()
print("Flagged at or above 65%:", int((scores >= 0.65).sum()), "of", len(popular))
print("Suspicious (30-65%):    ", int(((scores >= 0.30) & (scores < 0.65)).sum()), "of", len(popular))