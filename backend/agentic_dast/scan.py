"""Scan pipeline. Step 1: reachability. Step 2: login. Step 3: REST endpoints. Step 4: frontend pages.

Stop rules: bad source / git error, Chromium missing, no LLM when one is needed (both providers down), frontend not
reachable, login not OK (FAILED / BLOCKED / ERROR), grammar download failure, or a crash inside a step -> the scan stops
there (`status: stopped`, `stopped_at`, `reason`); finished steps are kept. A failing LLM call is retried 3x per
provider, then that one item is skipped and the step goes on.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from .browser import Secrets
from .llm import LLM, LLMUnavailable
from .login import Opts, resolve_source, run_login
from .pages import find_pages, folder_routes

GRAMMARS_DIR = Path(__file__).resolve().parents[2] / "grammars"   # tree-sitter grammars, downloaded on first use
RULES_FILE = Path(__file__).resolve().parents[2] / "rules" / "learned.json"   # route patterns the LLM wrote, verified
ROUTE_CONFIG = re.compile(r"(?i)^(web\.xml|struts[\w.-]*\.xml|routes|routes\.(conf|ya?ml|json|txt)|[\w.-]+\.routes)$")
TEST_PATH = re.compile(r"(?i)(^|/)(tests?|__tests__|specs?|e2e|fixtures?)/|\.(spec|test)\.\w+$|_test\.\w+$|Tests?\.\w+$")
VENDOR = re.compile(r"(?i)(^|/)(vendor|third_party|assets|static|public/(js|lib|vendor)|lib/js|bower_components)/")
NOISY_LINE = re.compile(r"(?i)request|response|url|uri|path|route|handler|servlet|listen|server|method|dispatch|strcmp|GET|POST")
SPEC_NAME = re.compile(r"(?i)(openapi|swagger|api[-_]?docs?|^api)[^/]*\.(json|ya?ml)$")
SKIP_DIRS = {"node_modules", "dist", "build", "target", "vendor", ".git", ".venv", "venv", "__pycache__", "coverage"}
HTTP_METHODS = ("get", "post", "put", "patch", "delete", "head", "options")


# ---- step 1 -----------------------------------------------------------------------------------------------------

def reach(url: str, role: str, timeout: float = 5.0) -> dict:
    """Reachable = the server answered at all (401/403/404 still mean it is up)."""
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "agentic-dast"})
        status = urllib.request.urlopen(req, timeout=timeout).status
    except urllib.error.HTTPError as e:
        status = e.code
    except Exception as e:
        reason = getattr(e, "reason", e)
        return {"url": url, "role": role, "ok": False, "error": str(reason)[:120], "ms": round((time.time() - t0) * 1000)}
    return {"url": url, "role": role, "ok": True, "status": status, "ms": round((time.time() - t0) * 1000)}


def origin(url: str) -> str:
    u = urlsplit(url)
    return f"{u.scheme}://{u.netloc}"


# ---- step 3 -----------------------------------------------------------------------------------------------------

SOURCES = ("server", "client", "spec", "rule", "llm")       # where an endpoint was found, in display order


class GrammarError(RuntimeError):
    pass


def key_of(method: str, path: str) -> tuple[str, str]:
    return method, re.sub(r"\{[^}]*\}", "{}", path)


def add_row(rows: dict, method: str, path: str, source: str, at: str):
    e = rows.get(key_of(method, path)) or rows.setdefault(key_of(method, path), {"method": method, "path": path, "server": [], "client": [], "hosts": []})
    if at not in e.setdefault(source, []):
        e[source].append(at)
    return e


def find_endpoints(source: Path, frontend_url: str | None = None, api_url: str | None = None,
                   llm: Opts | None = None, emit: Callable | None = None) -> dict:
    """Step 3: endpoints from code (any language), plus OpenAPI files if the repo has any, plus learned rules,
    plus (with `llm`) the LLM on the gaps. Every endpoint gets a full URL."""
    import dast_core
    emit = emit or (lambda kind, **d: None)
    rep = json.loads(dast_core.endpoints(str(source), str(GRAMMARS_DIR)))
    missing = {k: v["no_grammar"] for k, v in rep["languages"].items() if v.get("no_grammar")}
    if missing:
        raise GrammarError("grammar download failed for " + ", ".join(f"{k} ({n} files)" for k, n in missing.items())
                           + ": internet access is needed the first time a language is scanned (cached in grammars/)")
    if llm:
        llm.llm = llm.llm or LLM(llm.provider, llm.model, emit)
        llm.llm.ensure()                                          # LLMUnavailable: both providers down -> stop
    rows = {key_of(e["method"], e["path"]): e for e in rep["endpoints"]}
    specs = spec_endpoints(source)
    for m, p, at in specs:
        add_row(rows, m, p, "spec", at)
    for m, p, at in folder_routes(source)[1]:                     # Next.js app/**/route.ts, pages/api, SvelteKit +server
        add_row(rows, m, p, "server", at)
    rep["rules_applied"] = apply_rules(source, rows)
    if llm:
        rep["llm"] = llm_fill(source, rep, rows, llm, emit)
        rep["rules_applied"] = apply_rules(source, rows)          # rules learned in this run apply right away
    rep["endpoints"] = list(rows.values())
    rep["spec_files"] = sorted({at.rsplit(":", 1)[0] for _, _, at in specs})
    finish(rep, frontend_url, api_url)
    return rep


def finish(rep: dict, frontend_url: str | None, api_url: str | None):
    # an ANY row from a rule / the LLM / a spec next to specific methods for the same path adds nothing: fold it in
    by_path: dict = {}
    for e in rep["endpoints"]:
        by_path.setdefault(key_of("", e["path"])[1], []).append(e)
    keep = []
    for e in rep["endpoints"]:
        specific = [x for x in by_path[key_of("", e["path"])[1]] if x["method"] != "ANY"]
        if e["method"] == "ANY" and specific and not e.get("server") and not e.get("client"):
            for x in specific:
                for k in ("spec", "rule", "llm"):
                    x.setdefault(k, []).extend(at for at in e.get(k, []) if at not in x.get(k, []))
            continue
        keep.append(e)
    rep["endpoints"] = keep
    for e in rep["endpoints"]:
        e["found_in"] = "+".join(k for k in SOURCES if e.get(k))
    add_urls(rep, frontend_url, api_url)
    rep["endpoints"].sort(key=lambda e: (e["path"].lstrip("…"), e["method"]))


def add_urls(rep: dict, frontend_url: str | None, api_url: str | None):
    """Full URL per endpoint. Base, in order: --api-url, the host the frontend uses for this endpoint, hosts the
    frontend uses elsewhere, server config (port / url, plus context path), the frontend's own origin."""
    eps, hints = rep["endpoints"], rep.get("hints", [])
    seen_hosts = Counter(h for e in eps for h in e.get("hosts", []))
    fe = urlsplit(frontend_url) if frontend_url else None
    host = fe.hostname if fe and fe.hostname else "localhost"
    scheme = fe.scheme if fe else "http"

    def near(kind: str, e: dict) -> dict | None:
        """The hint of this kind closest to the endpoint's code: same folder tree (or the repo root) only."""
        loc = next((at for k in ("server", "rule", "llm", "spec") for at in e.get(k, [])), "")
        parts = loc.rsplit(":", 1)[0].split("/")[:-1]
        best, score = None, -1
        for h in (x for x in hints if x["kind"] == kind):
            hp = h["at"].rsplit(":", 1)[0].split("/")[:-1]
            common = next((i for i, (a, b) in enumerate(zip(hp, parts)) if a != b), min(len(hp), len(parts)))
            if (common == len(hp) or common >= 1) and common > score:      # hint dir is an ancestor, or same tree
                best, score = h, common
        return best

    for e in eps:
        cfg_url, port, base_path = near("url", e), near("port", e), near("base_path", e)
        config = ((cfg_url["value"], f"config {cfg_url['at']}") if cfg_url else
                  (f"{scheme}://{host}:{port['value']}", f"config {port['at']}") if port else None)
        if api_url:
            base, why = origin(api_url), "--api-url"
        elif e.get("hosts"):
            base, why = e["hosts"][0], "frontend code"
        elif seen_hosts:
            base, why = seen_hosts.most_common(1)[0][0], "frontend code (other calls)"
        elif config:
            base, why = config
        elif frontend_url:
            base, why = origin(frontend_url), "frontend origin"
        else:
            base, why = "", "unknown"
        path = e["path"]
        prefix = urlsplit(api_url).path.rstrip("/") if api_url else (base_path["value"] if base_path else "")
        if prefix and not e.get("client") and not path.startswith(prefix + "/") and path != prefix:
            path = prefix + path                     # context path applies to backend routes; client paths already include it
        e["url"] = base + path if not path.startswith("…") else path
        e["base_from"] = why


# ---- learned rules (no LLM needed once a rule exists) ------------------------------------------------------------

def load_rules() -> list[dict]:
    try:
        return json.loads(RULES_FILE.read_text())
    except (OSError, ValueError):
        return []


def code_files(root: Path, exts: set[str]):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
        for f in files:
            p = Path(d) / f
            rel = str(p.relative_to(root))
            if (p.suffix.lower() in exts and not TEST_PATH.search(rel) and ".min." not in f and not VENDOR.search(rel)
                    and p.stat().st_size < 1_000_000):
                yield rel, p


def apply_rules(root: Path, rows: dict) -> int:
    hits = 0
    for rule in load_rules():
        try:
            rx = re.compile(rule["regex"])
        except re.error:
            continue
        for rel, p in code_files(root, set(rule["exts"])):
            for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                m = rx.search(line) if len(line) < 1000 else None
                if m and m.groupdict().get("path"):
                    method = (m.groupdict().get("method") or rule.get("method") or "ANY").upper()
                    add_row(rows, method, normalize(m.group("path")), "rule", f"{rel}:{i}")
                    hits += 1
    return hits


def normalize(path: str) -> str:
    path = re.sub(r"<(?:\w+:)?(\w+)>", r"{\1}", path)
    path = re.sub(r"(^|/):(\w+)", r"\1{\2}", path)
    path = "/" + path.strip().split("?")[0].lstrip("/")
    return path.rstrip("/") or "/"


# ---- the LLM on the gaps ------------------------------------------------------------------------------------------

def ask(llm: LLM, schema, system: str, user: str, emit: Callable, label: str):
    """Structured answer: 3 tries per provider, then the backup provider; raises if both fail (caller skips the item).
    The model's reasoning is shown like the login agent's."""
    out = llm.structured(schema, [("system", system), ("user", user)], label)
    thinking = (out["raw"].additional_kwargs or {}).get("reasoning_content") if out.get("raw") is not None else None
    if thinking:
        emit("thinking", text=f"[{label}] " + " ".join(thinking.split())[:1200])
    return out.get("parsed")


def numbered(lines: list[str], limit: int = 400) -> str:
    """The whole file if small, else windows around request-handling lines."""
    if len(lines) <= limit:
        keep = range(len(lines))
    else:
        marks = [i for i, l in enumerate(lines) if NOISY_LINE.search(l)]
        keep = sorted({j for i in marks for j in range(max(0, i - 15), min(len(lines), i + 16))})[:limit]
    out, last = [], -2
    for i in keep:
        if i != last + 1:
            out.append("...")
        out.append(f"{i + 1}: {lines[i][:300]}")
        last = i
    return "\n".join(out)


def verify(ep, lines: list[str]) -> int | None:
    """The path must really be written in the file near the given line (or at the quoted line). No made-up URLs."""
    static = [s for s in re.split(r"\{[^}]*\}|<[^>]*>|:\w+|\*", ep.path) if s.strip("/")]
    if not static:
        return None                                   # "/" or "/{id}" alone cannot be checked
    near = lambda i: all(s.strip("/") in "\n".join(lines[max(0, i - 3):i + 3]) for s in static)
    if 1 <= ep.line <= len(lines) and near(ep.line - 1):
        return ep.line
    q = ep.quote.strip()[:80]
    for i, l in enumerate(lines):
        if len(q) >= 4 and q in l and near(i):
            return i + 1
    return None


def llm_fill(root: Path, rep: dict, rows: dict, o: Opts, emit: Callable) -> dict:
    from pydantic import BaseModel, Field

    class Ep(BaseModel):
        method: str = Field(description="HTTP method in capitals (GET, POST, ...), or ANY if any method is accepted")
        path: str = Field(description="URL path exactly as written in the code, e.g. /api/users or /users/{id}")
        line: int = Field(description="line number where the path is written")
        quote: str = Field(description="the exact code text of that line")
        side: str = Field(description="server = this code handles requests to the path; client = this code sends them")

    class Eps(BaseModel):
        endpoints: list[Ep]

    class Rule(BaseModel):
        regex: str = Field(description="one Python regular expression with a named group 'path' (and 'method' if written)")

    class Pick(BaseModel):
        file: str = Field(description="one file path from the candidate list, or empty if none")

    model = o.llm
    system = ("You find HTTP endpoints in source code. Report only endpoints whose URL path is literally written in this "
              "code (a string, a route table, or a route config). Never invent paths. If the HTTP method is given by "
              "separate handler functions for one path (e.g. doGet/doPost, get()/post() methods), list one endpoint per "
              "method. If there are none, return an empty list. Keep reasoning short.")
    targets = [(q["file"], q["language"]) for q in rep.get("quiet_files", [])[:15]]
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
        targets += [(str((Path(d) / f).relative_to(root)), "route config") for f in files if ROUTE_CONFIG.match(f)]
    stats = {"files_read": 0, "found": 0, "dropped": 0, "rules_learned": 0, "mounts_applied": 0}
    rules = load_rules()
    for rel, lang in targets[:20]:
        lines = (root / rel).read_text(errors="replace").splitlines()
        emit("llm_file", file=rel, language=lang, lines=len(lines))
        stats["files_read"] += 1
        try:
            res = ask(model, Eps, system, f"File: {rel} ({lang})\n```\n{numbered(lines)}\n```", emit, rel.rsplit("/", 1)[-1])
        except Exception as e:
            emit("llm_error", file=rel, error=f"{type(e).__name__}: {str(e)[:200]}")
            continue
        kept = []
        for ep in (res.endpoints if res else []):
            line = verify(ep, lines)
            if line is None:
                stats["dropped"] += 1
                emit("llm_dropped", file=rel, path=ep.path, why="path not found at the quoted line")
                continue
            method = ep.method.upper() if ep.method.upper() in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS") else "ANY"
            add_row(rows, method, normalize(ep.path), "llm", f"{rel}:{line}")
            kept.append((ep, lines[line - 1]))
            stats["found"] += 1
        emit("llm_found", file=rel, kept=len(kept), endpoints=[f"{ep.method} {ep.path}" for ep, _ in kept][:12])
        if len(kept) >= 2 and Path(rel).suffix:
            rule = learn_rule(model, Rule, kept, lines, Path(rel).suffix.lower(), rel, emit)
            if rule and not any(r["regex"] == rule["regex"] for r in rules):
                rules.append(rule)
                stats["rules_learned"] += 1
    if stats["rules_learned"]:
        RULES_FILE.parent.mkdir(parents=True, exist_ok=True)
        RULES_FILE.write_text(json.dumps(rules, indent=2))
    stats["mounts_applied"] = resolve_mounts(root, rep, rows, model, Pick, emit)
    return stats


def learn_rule(model, Rule, kept, lines, ext: str, rel: str, emit) -> dict | None:
    """Ask for one regex covering the verified lines; keep it only if it finds exactly those paths in the file."""
    examples = "\n".join(q.strip() for _, q in kept[:8])
    try:
        r = ask(model, Rule, "You write precise Python regular expressions for source code lines.",
                f"Write ONE Python regex that matches each of these code lines and captures the URL path in a named "
                f"group `path` (and the HTTP method in a named group `method` if it is written on the line):\n{examples}",
                emit, "rule")
        rx = re.compile(r.regex)
    except Exception:
        return None
    want = {normalize(ep.path) for ep, _ in kept}
    got = {normalize(m.group("path")) for l in lines for m in [rx.search(l)] if m and m.groupdict().get("path")}
    if got != want:
        emit("rule_rejected", regex=r.regex, why=f"finds {len(got)} paths in {rel}, expected {len(want)}")
        return None
    emit("rule_learned", regex=r.regex, ext=ext, saved=str(RULES_FILE))
    return {"regex": r.regex, "exts": [ext], "learned_from": rel, "examples": [q.strip() for _, q in kept[:3]]}


def resolve_mounts(root: Path, rep: dict, rows: dict, model, Pick, emit) -> int:
    """`app.use('/api', usersRouter)`: ask which file defines the router, then prefix that file's routes."""
    files_with_routes = sorted({at.rsplit(":", 1)[0] for e in rows.values() for at in e.get("server", [])})
    applied = 0
    for m in rep.get("mounts", [])[:10]:
        lines = (root / m["file"]).read_text(errors="replace").splitlines()
        imports = "\n".join(l for l in lines[:200] if re.search(r"(?i)\b(import|require|include|from|use)\b", l))[:4000]
        cands = [f for f in files_with_routes if f != m["file"]]
        if not cands:
            continue
        try:
            pick = ask(model, Pick, "You read imports and find which file defines a variable.",
                       f"In {m['file']} line {m['line']}, routes are mounted at '{m['path']}' from `{m['target']}`.\n"
                       f"Imports of that file:\n{imports}\n\nCandidate files:\n" + "\n".join(cands)
                       + f"\n\nWhich candidate file defines `{m['target']}`?", emit, "mount")
        except Exception:
            continue
        if not pick or pick.file not in cands:
            continue
        stem = Path(pick.file).stem.lower()
        if stem not in "\n".join(imports.lower().split()) and stem not in m["target"].lower():
            emit("mount_rejected", target=m["target"], file=pick.file, why="file is not imported there")
            continue
        prefix = "/" + m["path"].strip("/")
        for key, e in list(rows.items()):
            locs = e.get("server", [])
            if locs and all(at.rsplit(":", 1)[0] == pick.file for at in locs) and not e["path"].startswith(prefix + "/"):
                rows.pop(key)
                new = add_row(rows, e["method"], prefix + ("" if e["path"] == "/" else e["path"]), "server", locs[0])
                for k in SOURCES:
                    for at in e.get(k, []):
                        if at not in new.setdefault(k, []):
                            new[k].append(at)
                applied += 1
        emit("mount_applied", prefix=prefix, file=pick.file)
        rep["gaps"] = [g for g in rep["gaps"] if not g.startswith(f"{m['file']}:{m['line']}: mount")]
    return applied


def spec_endpoints(root: Path) -> list[tuple[str, str, str]]:
    """OpenAPI 3 / Swagger 2 files in the repo -> (METHOD, path, file)."""
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            p = Path(d) / f
            if not SPEC_NAME.search(f) or p.stat().st_size > 5_000_000:
                continue
            try:
                text = p.read_text(errors="replace")
                doc = json.loads(text) if f.endswith(".json") else __import__("yaml").safe_load(text)
            except Exception:
                continue
            if not isinstance(doc, dict) or not isinstance(doc.get("paths"), dict) or not ({"openapi", "swagger"} & doc.keys()):
                continue
            base = doc.get("basePath") or ""
            servers = doc.get("servers") or []
            if not base and servers and isinstance(servers[0], dict):
                base = urlsplit(str(servers[0].get("url", ""))).path
            rel = str(p.relative_to(root))
            for path, ops in doc["paths"].items():
                for m in (ops or {}):
                    if m.lower() in HTTP_METHODS:
                        out.append((m.upper(), (base.rstrip("/") + "/" + path.lstrip("/")).rstrip("/") or "/", rel))
    return out


# ---- pipeline ---------------------------------------------------------------------------------------------------

def browser_ok() -> str | None:
    from playwright.sync_api import sync_playwright
    try:
        with sync_playwright() as pw:
            pw.chromium.launch().close()
    except Exception as e:
        return f"Chromium could not start ({str(e).splitlines()[0][:100]}). Run: .venv/bin/playwright install chromium"
    return None


def run_scan(url: str, source: str | Path | None, secrets: Secrets, opts: Opts | None = None,
             on_step: Callable[[str, object], None] | None = None, api_url: str | None = None, llm: bool = False,
             app_urls: dict | None = None) -> dict:
    opts = opts or Opts()
    step = on_step or (lambda name, data: None)
    emit = lambda kind, **d: opts.on_event and opts.on_event(secrets.redact_obj({"kind": kind, **d}))
    res = {"target": url, "status": "running", "stopped_at": None, "reason": None, "source": None,
           "reachability": None, "login": None, "endpoints": None, "pages": None}

    def stop(where: str, why: str) -> dict:
        res.update(status="stopped", stopped_at=where, reason=secrets.redact(why), budget=opts.llm.budget() if opts.llm else {})
        step("stopped", res)
        return res

    try:
        src = resolve_source(source, opts.ref, opts.interactive)
    except ValueError as e:
        return stop("source", str(e))
    res["source"] = str(src) if src else None
    why = browser_ok()
    if why:
        return stop("preflight", why)
    opts.llm = LLM(opts.provider, opts.model, emit)
    if opts.agent_only or llm or not src:                     # the LLM will surely be needed: check it up front
        try:
            opts.llm.ensure()
        except LLMUnavailable as e:
            return stop("preflight", str(e))

    static, static_err = None, None
    try:
        static = find_endpoints(src, url, api_url) if src else None       # offline; gives the API hosts to check
    except Exception as e:
        static_err = f"{type(e).__name__}: {e}"

    targets = [(url, "frontend")]
    apis = {origin(e["url"]): e["base_from"] for e in (static or {}).get("endpoints", []) if e["url"].startswith("http")}
    targets += [(h, f"API ({why.split(' ')[0]})") for h, why in sorted(apis.items()) if h != origin(url)]
    res["reachability"] = [reach(u, role) for u, role in targets]
    step("reachability", res["reachability"])
    if not res["reachability"][0]["ok"]:
        return stop("reachability", f"frontend {url} not reachable: {res['reachability'][0].get('error')}")
    if static_err:
        return stop("endpoints", static_err)

    try:
        res["login"] = run_login(url, src, secrets, opts)
    except Exception as e:
        return stop("login", f"{type(e).__name__}: {e}")
    step("login", res["login"])
    if res["login"]["verdict"] != "OK":
        down = [r["url"] for r in res["reachability"][1:] if not r["ok"]]
        hint = f" (API not reachable: {', '.join(down)})" if down else ""
        return stop("login", f"login {res['login']['verdict']}: {res['login']['reason']}{hint}")

    try:
        res["endpoints"] = find_endpoints(src, url, api_url, opts if llm else None, emit) if (src and llm) else static
    except Exception as e:
        return stop("endpoints", f"{type(e).__name__}: {e}")
    step("endpoints", res["endpoints"])
    try:
        res["pages"] = find_pages(src, res["endpoints"], url, app_urls, opts if llm else None, emit) if src else None
    except Exception as e:
        return stop("pages", f"{type(e).__name__}: {e}")
    step("pages", res["pages"])
    res["status"] = "done"
    res["budget"] = opts.llm.budget() if opts.llm else {}   # tokens/cost spent this scan: ollama is local, cost is always 0
    step("budget", res["budget"])
    return res
