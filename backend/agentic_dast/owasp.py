"""OWASP API Security Top 10 (2023) knowledge base for step 5 (`plan`).

Self-contained inside agentic-dast (no imports from the root agentic-system repo). Two things live here:

- `API_TOP10`: for each category, a short *reviewer checklist* (what in the code decides whether the weakness is real,
  condensed from the OWASP API Security project) and a *payload catalog* (the concrete probes a tester would send).
  The step-5 agent reads the code and decides which categories apply; it never writes payloads itself — it selects a
  category and a slot, and the deterministic request builder in `plan.py` fills these payloads in.
- `CWE`: the CWE id(s) behind each category, for labelling.

Each payload is `{name, value, where, note}`:
  where = path | query | body | header   — where the value goes in the request
  value may contain `{id}` / `{other}` placeholders that the request builder fills from the session / a sibling id.
"""

from __future__ import annotations

# where a payload is placed in the request
WHERES = ("path", "query", "body", "header")

API_TOP10: dict[str, dict] = {
    "API1": {
        "title": "Broken Object Level Authorization (BOLA)",
        "cwe": ["CWE-639", "CWE-284"],
        "review": (
            "Is an object loaded by an id/key taken from the request (path var, query, body)? After it is loaded, is "
            "ownership/tenant checked against the authenticated principal (user id, company/org id) or is the query "
            "scoped by it (findByIdAndCompanyId)? A role check (@PreAuthorize(hasRole)) is NOT ownership. Follow the "
            "call into the service/repository before deciding."),
        "payloads": [
            {"name": "sibling-id", "value": "{other}", "where": "path",
             "note": "same logged-in user, another object's id -> must be denied if you don't own it"},
            {"name": "id-decrement", "value": "{id_minus_1}", "where": "path", "note": "adjacent id"},
            {"name": "id-increment", "value": "{id_plus_1}", "where": "path", "note": "adjacent id"},
            {"name": "id-zero", "value": "0", "where": "path", "note": "boundary / another tenant's low id"},
            {"name": "enumerate", "value": "{other}", "where": "path",
             "note": "if ids are UUIDs, try a known other-tenant UUID; if sequential, walk the range"},
        ],
    },
    "API2": {
        "title": "Broken Authentication",
        "cwe": ["CWE-287", "CWE-345"],
        "review": (
            "Is the endpoint reachable without a valid token (permitAll, no SecurityFilterChain match)? Is the JWT "
            "signature and expiry actually verified? Are tokens long-lived / not revoked on logout? Is there a weak or "
            "guessable token / reset flow?"),
        "payloads": [
            {"name": "no-token", "value": "", "where": "header", "note": "send the request with no Authorization header"},
            {"name": "expired-token", "value": "{expired}", "where": "header", "note": "reuse an old/expired token"},
            {"name": "alg-none", "value": "{jwt_alg_none}", "where": "header",
             "note": "re-sign the JWT with alg=none / empty signature and see if it is accepted"},
            {"name": "tampered-claims", "value": "{jwt_tampered}", "where": "header",
             "note": "flip a claim (sub/role) without a valid signature"},
        ],
    },
    "API3": {
        "title": "Broken Object Property Level Authorization (BOPLA)",
        "cwe": ["CWE-915", "CWE-213"],
        "review": (
            "Mass assignment: is the request body bound straight onto an entity/model (no DTO), so a client can set "
            "fields it shouldn't (role, isAdmin, approved, companyId, price)? Excessive data exposure: does the response "
            "serialize the whole entity, leaking fields the caller shouldn't see (passwordHash, internal flags)?"),
        "payloads": [
            {"name": "mass-assign-role", "value": {"role": "ADMIN"}, "where": "body", "note": "extra privileged field"},
            {"name": "mass-assign-admin", "value": {"isAdmin": True}, "where": "body", "note": "extra privileged flag"},
            {"name": "mass-assign-tenant", "value": {"companyId": "{other}"}, "where": "body",
             "note": "reassign the object to another tenant"},
            {"name": "mass-assign-state", "value": {"approved": True, "status": "APPROVED"}, "where": "body",
             "note": "skip a workflow/approval step"},
        ],
    },
    "API4": {
        "title": "Unrestricted Resource Consumption",
        "cwe": ["CWE-770", "CWE-400"],
        "review": (
            "Is there a limit on page size / result count / body size / upload size, and a rate limit? Unbounded "
            "`size`/`limit` params, no pagination cap, no multipart size cap, expensive queries without a ceiling."),
        "payloads": [
            {"name": "huge-page-size", "value": "1000000", "where": "query", "note": "param usually size/limit/pageSize"},
            {"name": "negative-page", "value": "-1", "where": "query", "note": "negative/!=int page index"},
            {"name": "flood", "value": "", "where": "header",
             "note": "send the request N times in a tight loop and watch for a 429 / any throttle"},
        ],
    },
    "API5": {
        "title": "Broken Function Level Authorization (BFLA)",
        "cwe": ["CWE-285", "CWE-862"],
        "review": (
            "Can a lower-privileged user call an admin/privileged function? Is the method/class protected "
            "(@PreAuthorize, SecurityFilterChain requestMatchers by role), or only hidden in the UI? Try the admin route "
            "with a normal user's token, and try swapping the HTTP method."),
        "payloads": [
            {"name": "normal-user-token", "value": "", "where": "header",
             "note": "call this (admin) endpoint with a non-admin user's token"},
            {"name": "method-swap", "value": "", "where": "header",
             "note": "if GET is allowed, try POST/PUT/DELETE on the same path"},
        ],
    },
    "API6": {
        "title": "Unrestricted Access to Sensitive Business Flows",
        "cwe": ["CWE-840", "CWE-799"],
        "review": (
            "Does this endpoint drive a business flow that is damaging if automated at scale (purchase, booking, "
            "signup, invite, OTP send)? Is there any anti-automation (rate limit, captcha, one-per-user)?"),
        "payloads": [
            {"name": "automate-flow", "value": "", "where": "header",
             "note": "script the flow at volume and watch for any per-user / rate limit"},
        ],
    },
    "API7": {
        "title": "Server Side Request Forgery (SSRF)",
        "cwe": ["CWE-918"],
        "review": (
            "Does a request value become the scheme/host/port of an outbound call (RestTemplate/WebClient/HttpClient, "
            "image/url fetch, webhook)? Is there a host allow-list applied AFTER URL parsing? Are redirects followed?"),
        "payloads": [
            {"name": "cloud-metadata", "value": "http://169.254.169.254/latest/meta-data/", "where": "query",
             "note": "AWS/GCP metadata endpoint"},
            {"name": "localhost", "value": "http://127.0.0.1:8080/", "where": "query", "note": "internal service"},
            {"name": "file-scheme", "value": "file:///etc/passwd", "where": "query", "note": "local file read"},
            {"name": "internal-host", "value": "http://localhost/actuator/env", "where": "query", "note": "internal admin"},
        ],
    },
    "API8": {
        "title": "Security Misconfiguration",
        "cwe": ["CWE-16", "CWE-209", "CWE-942", "CWE-22", "CWE-89", "CWE-79"],
        "review": (
            "Permissive CORS with credentials, missing/weak authz, verbose errors/stack traces, debug endpoints "
            "(/actuator), default creds. Also where a request value reaches a dangerous sink without a guard: a "
            "filesystem/object-store key (path traversal), SQL/JPQL text (injection), or HTML in a response (XSS)."),
        "payloads": [
            {"name": "path-traversal", "value": "../../../../etc/passwd", "where": "path", "note": "CWE-22"},
            {"name": "path-traversal-enc", "value": "..%2f..%2f..%2fetc%2fpasswd", "where": "path", "note": "encoded CWE-22"},
            {"name": "object-key-escape", "value": "../{other}/secret", "where": "path",
             "note": "object-store key crossing a tenant prefix"},
            {"name": "sqli-boolean", "value": "' OR '1'='1", "where": "query", "note": "CWE-89 boolean"},
            {"name": "sqli-time", "value": "1;SELECT pg_sleep(5)--", "where": "query", "note": "CWE-89 time-based"},
            {"name": "xss-reflected", "value": "<script>alert(1)</script>", "where": "query", "note": "CWE-79"},
            {"name": "cmd-injection", "value": "; id", "where": "query", "note": "CWE-78 if a shell is reached"},
            {"name": "cors-probe", "value": "https://evil.example", "where": "header",
             "note": "set Origin and check Access-Control-Allow-Origin + -Allow-Credentials"},
        ],
    },
    "API9": {
        "title": "Improper Inventory Management",
        "cwe": ["CWE-1059"],
        "review": (
            "Old/undocumented API versions still live (/api/v0, /v1 beside /v2), debug/admin endpoints exposed, "
            "non-prod hosts reachable. Is this path one of several versions, and are old ones still served?"),
        "payloads": [
            {"name": "old-version", "value": "", "where": "path", "note": "swap /v1 -> /v0, /v2 etc. and retry"},
            {"name": "actuator", "value": "", "where": "path", "note": "probe /actuator, /swagger-ui, /v3/api-docs"},
        ],
    },
    "API10": {
        "title": "Unsafe Consumption of APIs",
        "cwe": ["CWE-20"],
        "review": (
            "Does this endpoint consume data from a third-party/upstream API and trust it (no validation, follows its "
            "redirects, passes its data to a sink)? The attack arrives through the trusted upstream."),
        "payloads": [
            {"name": "poison-upstream", "value": "", "where": "body",
             "note": "if an upstream response is trusted, feed malformed/malicious data through it"},
        ],
    },
}

# CWE -> category, for labelling a finding that arrives tagged by CWE instead of API id
CWE: dict[str, str] = {c: api for api, d in API_TOP10.items() for c in d["cwe"]}


def norm_id(api_id: str) -> str:
    """'api1', 'API1:2023', 'API 1' -> 'API1'. Empty/unknown returned upper-stripped (lookup then misses)."""
    s = (api_id or "").upper().replace(" ", "").replace(":2023", "")
    return s if s in API_TOP10 else s


def category(api_id: str) -> dict | None:
    """The catalog entry for an API id like 'API1', tolerant of case/formatting; None if unknown."""
    return API_TOP10.get(norm_id(api_id))


def payloads_for(api_id: str) -> list[dict]:
    d = category(api_id)
    return list(d["payloads"]) if d else []


def catalog_brief() -> str:
    """A compact reference block to hand the agent: id, title, CWE and the review checklist for each category."""
    out = []
    for api, d in API_TOP10.items():
        out.append(f"{api} {d['title']} ({', '.join(d['cwe'])})\n    {d['review']}")
    return "\n".join(out)
