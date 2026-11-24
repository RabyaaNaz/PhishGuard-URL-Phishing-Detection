from concurrent.futures import ThreadPoolExecutor

from src.domain_facts import get_facts
from src.safe_browsing import check_url


def gather(full_url, host):
    """Run the Google check and the domain checks at the same time."""
    pool = ThreadPoolExecutor(max_workers=2)
    f_sb = pool.submit(check_url, full_url)
    f_df = pool.submit(get_facts, host)
    try:
        sb = f_sb.result(timeout=15)
    except Exception:
        sb = {"status": "error", "detail": "timeout"}
    try:
        facts = f_df.result(timeout=20)
    except Exception:
        facts = None
    pool.shutdown(wait=False)
    return sb, facts


def age_text(days):
    if days < 30:
        return str(days) + " days"
    if days < 365:
        return str(days // 30) + " months"
    years = days // 365
    return str(years) + (" year" if years == 1 else " years")


def analyze(model_score, in_allowlist, sb, facts):
    """Combine all evidence into one verdict. Point values are hand-set, not tuned."""
    if facts is None:
        facts = {"resolves": None, "ssl": {"status": "unknown"}, "domain_age_days": None}

    ev = []
    points = 0
    pct = round(model_score * 100, 1)

    # ---- 1. reputation (Google Safe Browsing)
    listed = sb.get("status") == "listed"
    if listed:
        threats = ", ".join(t.replace("_", " ").lower() for t in sb.get("threats", []))
        ev.append({"level": "bad", "title": "Reputation",
                   "text": "Google Safe Browsing lists this address as unsafe (" + threats + ")."})
    elif sb.get("status") == "not_listed":
        ev.append({"level": "ok", "title": "Reputation",
                   "text": "Not on Google Safe Browsing's list of reported sites. This does not prove "
                           "it is safe, because new sites are not listed yet."})
    else:
        ev.append({"level": "info", "title": "Reputation",
                   "text": "The Google Safe Browsing check was not available for this address."})

    # ---- 2. domain facts
    resolves = facts.get("resolves")
    if resolves is False:
        ev.append({"level": "warn", "title": "Domain",
                   "text": "This domain name does not exist (no DNS record was found)."})
    elif resolves is True:
        age = facts.get("domain_age_days")
        if age is None:
            ev.append({"level": "info", "title": "Domain age",
                       "text": "The registration date could not be found for this domain."})
        elif age < 30:
            points += 2
            ev.append({"level": "bad", "title": "Domain age",
                       "text": "Registered only " + age_text(age) + " ago. Very new domains are often used for phishing. (+2)"})
        elif age < 180:
            points += 1
            ev.append({"level": "warn", "title": "Domain age",
                       "text": "Registered " + age_text(age) + " ago. This is a fairly new domain. (+1)"})
        elif age >= 1095:
            if model_score < 0.65:
                points -= 1
                ev.append({"level": "ok", "title": "Domain age",
                           "text": "Registered about " + age_text(age) + " ago, an established domain. (-1)"})
            else:
                ev.append({"level": "info", "title": "Domain age",
                           "text": "Registered about " + age_text(age) + " ago. This is not counted in favor "
                                   "of the site, because the name-pattern model is strongly against it "
                                   "(and the age may belong to a hosting platform, not this site)."})
        else:
            ev.append({"level": "info", "title": "Domain age",
                       "text": "Registered about " + age_text(age) + " ago."})

        ssl_info = facts.get("ssl", {})
        status = ssl_info.get("status")
        if status == "valid":
            ev.append({"level": "ok", "title": "HTTPS certificate",
                       "text": "Valid certificate issued by " + (ssl_info.get("issuer") or "an authority") + "."})
        elif status == "invalid":
            points += 1
            ev.append({"level": "warn", "title": "HTTPS certificate",
                       "text": "Certificate problem: " + str(ssl_info.get("detail", "unknown")) + ". (+1)"})
        elif status == "no_https":
            points += 1
            ev.append({"level": "warn", "title": "HTTPS certificate",
                       "text": "A secure HTTPS connection could not be made. (+1)"})
        else:
            ev.append({"level": "info", "title": "HTTPS certificate",
                       "text": "The certificate could not be checked."})

    # ---- 3. name-pattern machine-learning model
    if in_allowlist:
        ev.append({"level": "ok", "title": "Well-known domain",
                   "text": "This domain is on a list of widely used websites, so the name-pattern model is not used."})
    elif model_score >= 0.90:
        points += 3
        ev.append({"level": "bad", "title": "Name-pattern model",
                   "text": "The domain name very strongly resembles phishing domains in the training data (" + str(pct) + "%). (+3)"})
    elif model_score >= 0.65:
        points += 2
        ev.append({"level": "bad", "title": "Name-pattern model",
                   "text": "The domain name looks like phishing domains in the training data (" + str(pct) + "%). (+2)"})
    elif model_score >= 0.30:
        points += 1
        ev.append({"level": "warn", "title": "Name-pattern model",
                   "text": "The domain name has some phishing-like patterns (" + str(pct) + "%). (+1)"})
    else:
        ev.append({"level": "ok", "title": "Name-pattern model",
                   "text": "The domain name does not look like phishing domains in the training data (" + str(pct) + "%)."})

    points = max(points, 0)

    # ---- verdict
    known = False
    if listed:
        label, kind = "Reported as Unsafe", "danger"
        message = ("Google Safe Browsing lists this address as unsafe. Do not enter passwords "
                   "or personal information on it.")
    elif resolves is False:
        label, kind = "Cannot Verify - Domain Not Found", "warning"
        message = ("This domain does not exist, so it cannot be analyzed further. "
                   "Check the spelling of the address.")
    elif in_allowlist:
        label, kind, known = "Well-Known Domain", "safe", True
        message = ("This domain is on a list of widely used websites. This vouches for the domain "
                   "only, not for every page on it.")
    elif points >= 3:
        label, kind = "Likely Phishing", "danger"
        message = ("Several pieces of evidence point to phishing. Avoid entering personal information "
                   "unless you verify the site another way.")
    elif points >= 1:
        label, kind = "Suspicious - Be Careful", "warning"
        message = ("Some evidence is concerning, but it is not conclusive. Verify the site "
                   "before trusting it.")
    else:
        label, kind = "Likely Legitimate", "safe"
        message = ("No strong warning signs were found. This does not guarantee that the "
                   "website is safe.")

    return {
        "label": label,
        "kind": kind,
        "known": known,
        "message": message,
        "score": round(model_score * 100, 2),
        "evidence": ev,
        "sb_used": sb.get("status") in ("listed", "not_listed"),
    }