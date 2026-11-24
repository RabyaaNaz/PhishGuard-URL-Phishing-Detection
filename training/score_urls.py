from urllib.parse import urlsplit

from src import predict

print("Cut-offs: normal", round(predict.THRESHOLD, 3), "| strict", round(predict.STRICT_THRESHOLD, 3))
while True:
    url = input("Paste an address (empty line to stop): ").strip()
    if not url:
        break
    full = url if "://" in url else "https://" + url
    host = (urlsplit(full).hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    prob, row = predict.phishing_probability(full, host)
    strict_phishing = prob >= predict.STRICT_THRESHOLD
    print("  host:", host)
    print("  phishing score:", round(prob * 100, 1), "%")
    print("  normal:", "PHISHING" if prob >= predict.THRESHOLD else "legit",
          "| strict:", "PHISHING" if strict_phishing else "legit")
    print("  reason:", predict.reasons(row, strict_phishing))