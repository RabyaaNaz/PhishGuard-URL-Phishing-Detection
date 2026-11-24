from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, jsonify, render_template, request

from src.analyze import age_text, gather
from src.predict import STRICT_THRESHOLD, THRESHOLD, phishing_probability, reasons

BASE_DIR = Path(__file__).resolve().parent
ALLOWLIST_PATH = BASE_DIR / "models" / "allowlist.txt"

app = Flask(__name__)

ALLOWLIST = set()
if ALLOWLIST_PATH.exists():
    ALLOWLIST = {
        line.strip().lower()
        for line in ALLOWLIST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

API_CACHE = {}


def parse_url(value):
    url = str(value).strip()
    if not url or url.lower() == "nan":
        raise ValueError("An empty URL was found.")
    if any(char.isspace() for char in url):
        raise ValueError("The URL contains whitespace.")

    parse_value = url if "://" in url else "http://" + url
    parsed = urlsplit(parse_value)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("A valid hostname is required.")
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("The URL contains an invalid port.") from exc

    domain = host.rstrip(".")
    labels = domain.split(".")
    if (
        not domain
        or len(domain) > 253
        or any(
            not label
            or len(label) > 63
            or not label[0].isalnum()
            or not label[-1].isalnum()
            or not all(char.isalnum() or char == "-" for char in label)
            for label in labels
        )
    ):
        raise ValueError("The hostname is invalid.")
    return url, host


def model_host(host):
    host = host.rstrip(".")
    return host[4:] if host.startswith("www.") else host


def decide(full_url, raw_host, google_listed=False, strict=False):
    host = model_host(raw_host)
    prob, row = phishing_probability(full_url, host)

    if google_listed:
        return {"phishing": True, "probability": prob, "show_score": False,
                "reason": "Google Safe Browsing lists this address as unsafe."}
    if host in ALLOWLIST:
        return {"phishing": False, "probability": prob, "show_score": False,
                "reason": "This is a well-known website domain."}

    cut = STRICT_THRESHOLD if strict else THRESHOLD
    phishing = prob >= cut
    return {"phishing": phishing, "probability": prob, "show_score": True,
            "reason": reasons(row, phishing)}


def build_details(result, sb, facts):
    lines = ["Model score: " + str(round(result["probability"] * 100, 1)) + "% phishing probability "
             "(a score of " + str(round(STRICT_THRESHOLD * 100, 1)) + "% or more is called phishing)."]
    status = sb.get("status")
    if status == "listed":
        lines.append("Google Safe Browsing: listed as unsafe.")
    elif status == "not_listed":
        lines.append("Google Safe Browsing: not listed (new sites are often not listed yet).")
    else:
        lines.append("Google Safe Browsing: check not available.")

    if facts:
        if facts.get("resolves") is False:
            lines.append("Domain: this domain name does not exist.")
        else:
            age = facts.get("domain_age_days")
            lines.append("Domain age: " + (age_text(age) if age is not None else "could not be found") + ".")
            ssl_info = facts.get("ssl", {})
            if ssl_info.get("status") == "valid":
                lines.append("Certificate: valid, issued by " + (ssl_info.get("issuer") or "an authority") + ".")
            elif ssl_info.get("status") in ("invalid", "no_https"):
                lines.append("Certificate: problem found (" + str(ssl_info.get("detail", "no secure connection")) + ").")
    return lines


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    submitted_url = ""

    if request.method == "POST":
        submitted_url = request.form.get("url", "").strip()
        if not submitted_url:
            error = "Please enter a URL to analyze."
        elif len(submitted_url) > 4096:
            error = "The URL is too long. Please enter a shorter URL."
        else:
            try:
                url, raw_host = parse_url(submitted_url)
                full_url = url if "://" in url else "https://" + url
                sb, facts = gather(full_url, raw_host)
                # The website uses the strict cut-off, the same as the browser extension.
                result = decide(full_url, raw_host, sb.get("status") == "listed", strict=True)
                result["label"] = "PHISHING" if result["phishing"] else "LEGITIMATE"
                result["kind"] = "danger" if result["phishing"] else "safe"
                result["score"] = round(result["probability"] * 100, 1)
                result["details"] = build_details(result, sb, facts)
            except ValueError as exc:
                error = "We could not analyze this URL. Please check the address and try again."
                app.logger.info("URL validation issue: %s", exc)
            except Exception:
                app.logger.exception("Unexpected URL analysis error")
                error = "An unexpected error occurred during analysis. Please try another URL."

    return render_template("index.html", result=result, error=error, submitted_url=submitted_url)


@app.route("/api/check")
def api_check():
    try:
        url, raw_host = parse_url(request.args.get("url", ""))
    except ValueError:
        return jsonify({"error": "invalid url"}), 400
    strict = request.args.get("mode") == "strict"
    full_url = url if "://" in url else "https://" + url
    key = (full_url, strict)
    if key not in API_CACHE:
        if len(API_CACHE) > 5000:
            API_CACHE.clear()
        result = decide(full_url, raw_host, strict=strict)
        API_CACHE[key] = {
            "verdict": "phishing" if result["phishing"] else "legitimate",
            "probability": round(result["probability"], 4),
            "reason": result["reason"],
        }
    return jsonify(API_CACHE[key])


if __name__ == "__main__":
    app.run(debug=True)