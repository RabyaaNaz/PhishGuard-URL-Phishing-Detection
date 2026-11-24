import datetime
import ipaddress
import socket
import ssl

import certifi
import requests
import tldextract

extractor = tldextract.TLDExtract(suffix_list_urls=())


def registered_domain(host):
    r = extractor(host)
    dom = getattr(r, "top_domain_under_public_suffix", None)
    if dom is None:
        dom = r.registered_domain
    return dom or host


def resolve(host):
    """Return a list of IP addresses for the host, or [] if it does not exist."""
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError):
        return []
    return sorted({info[4][0] for info in infos})


def is_public(ip):
    """Safety check: never connect to private or internal addresses."""
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return not (a.is_private or a.is_loopback or a.is_link_local
                or a.is_multicast or a.is_reserved or a.is_unspecified)


def ssl_info(host, ips):
    """Look at the HTTPS certificate. Only connects to public addresses."""
    public_ips = [ip for ip in ips if is_public(ip)]
    if not public_ips:
        return {"status": "skipped", "detail": "no public address"}

    ip = public_ips[0]
    context = ssl.create_default_context(cafile=certifi.where())
    try:
        with socket.create_connection((ip, 443), timeout=5) as sock:
            with context.wrap_socket(sock, server_hostname=host) as ssock:
                cert = ssock.getpeercert()
    except ssl.SSLCertVerificationError as exc:
        return {"status": "invalid", "detail": exc.verify_message}
    except (OSError, ssl.SSLError) as exc:
        return {"status": "no_https", "detail": type(exc).__name__}

    now = datetime.datetime.now(datetime.timezone.utc).timestamp()
    issued = ssl.cert_time_to_seconds(cert["notBefore"])
    expires = ssl.cert_time_to_seconds(cert["notAfter"])
    issuer = ""
    for part in cert.get("issuer", ()):
        for key, value in part:
            if key == "organizationName":
                issuer = value
    return {
        "status": "valid",
        "issuer": issuer,
        "days_since_issued": int((now - issued) / 86400),
        "days_until_expiry": int((expires - now) / 86400),
    }


def domain_age_days(host):
    """Domain age in days from RDAP, or None if it cannot be found."""
    domain = registered_domain(host)
    try:
        r = requests.get("https://rdap.org/domain/" + domain, timeout=8,
                         headers={"Accept": "application/rdap+json"})
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None
    try:
        events = r.json().get("events", [])
    except ValueError:
        return None
    for event in events:
        if event.get("eventAction") == "registration":
            try:
                d = datetime.datetime.fromisoformat(event["eventDate"].replace("Z", "+00:00"))
            except (KeyError, ValueError):
                return None
            if d.tzinfo is None:
                d = d.replace(tzinfo=datetime.timezone.utc)
            return (datetime.datetime.now(datetime.timezone.utc) - d).days
    return None


def get_facts(host):
    ips = resolve(host)
    facts = {"host": host, "resolves": bool(ips)}
    if not ips:
        facts["ssl"] = {"status": "skipped", "detail": "domain does not resolve"}
        facts["domain_age_days"] = domain_age_days(host)
        return facts
    facts["ssl"] = ssl_info(host, ips)
    facts["domain_age_days"] = domain_age_days(host)
    return facts


if __name__ == "__main__":
    for h in ["google.com", "github.com", "example.com",
              "this-domain-does-not-exist-98765.com",
              "expired.badssl.com"]:
        print(h)
        print("   ", get_facts(h))