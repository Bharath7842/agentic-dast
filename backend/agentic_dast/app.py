"""CLI and REST API.

    agentic-dast scan      --url URL --source DIR|GIT_URL --user NAME [login options]   # step 1 reachability, 2 login, 3 endpoints
    agentic-dast endpoints --source DIR|GIT_URL [--ref BRANCH]                          # step 3 only (no app needed)
    agentic-dast pages     --source DIR|GIT_URL [--url URL] [--app-url NAME=URL]         # step 4 only: frontend page URLs
    agentic-dast login     --url URL [--source DIR|GIT_URL] --user NAME [--agent] [--headed]
    LLM: --llm-provider ollama|claude-cli [--model M]; the other provider is the backup
    agentic-dast map       --source DIR|GIT_URL                                          # login locators found in source
    agentic-dast serve     [--port 8000]                                                 # POST /scans, GET /scans/{id}

The password comes from DAST_PASSWORD or a hidden prompt, never from the command line.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import textwrap
import threading
import uuid
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .browser import Secrets
from .login import Opts, is_git_url, login_map, resolve_source, run_login
from .pages import find_pages
from .scan import find_endpoints, origin, run_scan

# ---- REST API ---------------------------------------------------------------------------------------------------

api = FastAPI(title="Agentic DAST", version="0.1.0")
JOBS: dict[str, dict] = {}


class ScanIn(BaseModel):
    target_url: str
    source_path: str | None = None          # local folder or git URL (cloned into agentic-dast/repos/)
    source_ref: str | None = None           # git branch / tag / commit
    username: str
    password: str
    llm_provider: str = "ollama"            # ollama | claude-cli (the other one is the backup)
    model: str | None = None
    headed: bool = False
    agent: bool = False                     # LLM agent always logs in; source code is used as hints
    api_url: str | None = None              # base URL of the API, if the source does not show it
    llm: bool = False                       # steps 3-4: let the LLM fill gaps the code scan could not read
    app_urls: dict[str, str] = {}           # frontend app folder name -> base URL, when apps run on different ports


class EndpointsIn(BaseModel):
    source_path: str                        # local folder or git URL
    source_ref: str | None = None
    frontend_url: str | None = None         # used for the base URL when nothing better is known
    api_url: str | None = None
    llm: bool = False                       # let the LLM fill gaps (slower; results are line-verified)
    llm_provider: str = "ollama"
    model: str | None = None


@api.post("/scans")
def create_scan(body: ScanIn) -> dict:
    if body.source_path and not is_git_url(body.source_path) and not Path(body.source_path).is_dir():
        raise HTTPException(400, f"source_path is not a directory or git URL: {body.source_path}")
    job_id = uuid.uuid4().hex[:12]
    job = JOBS[job_id] = {"id": job_id, "status": "running", "target": body.target_url, "events": [], "result": None}
    secrets = Secrets(body.username, body.password)          # held in memory only
    opts = Opts(model=body.model, provider=body.llm_provider, headless=not body.headed, on_event=job["events"].append,
                ref=body.source_ref, agent_only=body.agent)

    def work():
        try:
            job["result"] = run_scan(body.target_url, body.source_path, secrets, opts, api_url=body.api_url, llm=body.llm,
                                     app_urls=body.app_urls)
            job["status"] = job["result"]["status"]          # done | stopped (see stopped_at / reason)
        except Exception as e:                                   # report, never leak secrets in the message
            job["status"], job["error"] = "error", secrets.redact(f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return {"id": job_id, "status": "running"}


@api.post("/endpoints")
def list_endpoints(body: EndpointsIn) -> dict:
    """Step 3 only: REST endpoints in the source code, with full URLs. No running app or login needed."""
    try:
        src = resolve_source(body.source_path, body.source_ref)
    except ValueError as e:
        raise HTTPException(400, str(e))
    try:
        return find_endpoints(src, body.frontend_url, body.api_url, Opts(model=body.model, provider=body.llm_provider) if body.llm else None)
    except Exception as e:                                   # grammar download / no LLM available
        raise HTTPException(503, f"{type(e).__name__}: {e}")


class PagesIn(EndpointsIn):
    app_urls: dict[str, str] = {}


@api.post("/pages")
def list_pages(body: PagesIn) -> dict:
    """Step 4 only: frontend page URLs in the source code (any framework), with access (guards) and full URLs."""
    try:
        src = resolve_source(body.source_path, body.source_ref)
    except ValueError as e:
        raise HTTPException(400, str(e))
    o = Opts(model=body.model, provider=body.llm_provider) if body.llm else None
    try:
        return find_pages(src, find_endpoints(src, body.frontend_url, body.api_url), body.frontend_url, body.app_urls, o)
    except Exception as e:
        raise HTTPException(503, f"{type(e).__name__}: {e}")


@api.get("/scans/{job_id}/pages")
def scan_pages(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "no such scan")
    if job["status"] != "done":
        raise HTTPException(409, f"scan is {job['status']}")
    return job["result"].get("pages") or {"pages": []}


@api.get("/scans/{job_id}/endpoints")
def scan_endpoints(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "no such scan")
    if job["status"] != "done":
        raise HTTPException(409, f"scan is {job['status']}")
    return job["result"]["endpoints"] or {"endpoints": []}


@api.get("/scans/{job_id}")
def get_scan(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(404, "no such scan")
    return JOBS[job_id]


@api.get("/scans")
def list_scans() -> list[dict]:
    return [{"id": j["id"], "status": j["status"], "target": j["target"],
             "verdict": (j["result"] or {}).get("verdict")} for j in JOBS.values()]


# ---- CLI --------------------------------------------------------------------------------------------------------

def print_event(e: dict):
    e = dict(e)                                   # the run keeps the original for result.json
    kind = e.pop("kind")
    e.pop("t", None)
    tty = sys.stderr.isatty()
    dim = (lambda s: f"\033[2m{s}\033[0m") if tty else (lambda s: s)
    if kind == "thinking":                        # the model's reasoning before its next action
        text = textwrap.fill(e["text"], width=110, initial_indent="  💭 ", subsequent_indent="     ")
        line = dim(text)
    elif kind == "tool_call":
        args = ", ".join(f"{k}={json.dumps(v)}" for k, v in e["args"].items())
        line = f"  🔧 {e['name']}({args})"
    elif kind == "tool_result":
        line = dim(f"     → {' '.join(e['out'].split())[:160]}")
    else:
        line = f"[{kind}] " + " ".join(f"{k}={json.dumps(v)[:160]}" for k, v in e.items())
    print(line, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="agentic-dast", description="Agentic DAST")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def source_args(p, required: bool):
        p.add_argument("--source", required=required, help="local folder or git URL (cloned into agentic-dast/repos/)")
        p.add_argument("--ref", help="git branch, tag or commit (git URL only)")
        p.add_argument("--json", action="store_true", help="print the full result as JSON")
        p.add_argument("--api-url", help="base URL of the API (when the source does not show it)")
        p.add_argument("--llm", action="store_true", help="steps 3-4: let the LLM fill gaps the code scan could not read")
        p.add_argument("--app-url", action="append", default=[], metavar="APP=URL",
                       help="base URL of a frontend app (folder name) that runs on another port")
        p.add_argument("--llm-provider", choices=["ollama", "claude-cli"], default="ollama",
                       help="LLM for the agent and --llm (the other provider is used if this one keeps failing)")
        p.add_argument("--model", help="model of that provider (default: gpt-oss:20b / claude-haiku-5-5)")

    def login_args(p):
        p.add_argument("--url", required=True, help="frontend URL of the running app")
        p.add_argument("--user", required=True, help="username or email")
        p.add_argument("--max-actions", type=int, default=Opts.max_actions)
        p.add_argument("--headed", action="store_true", help="show the browser window")
        p.add_argument("--agent", action="store_true", help="always log in with the LLM agent (source code used as hints)")

    sc = sub.add_parser("scan", help="step 1 reachability, step 2 login, step 3 REST endpoints from source")
    source_args(sc, True)
    login_args(sc)
    ep = sub.add_parser("endpoints", help="list REST endpoints found in the source code (any language)")
    source_args(ep, True)
    ep.add_argument("--url", help="frontend URL (used for the base URL when nothing better is known)")
    pg = sub.add_parser("pages", help="list frontend page URLs found in the source code (any framework)")
    source_args(pg, True)
    pg.add_argument("--url", help="frontend URL of the running app")
    lg = sub.add_parser("login", help="log in with a browser agent and verify it")
    source_args(lg, False)
    login_args(lg)
    m = sub.add_parser("map", help="print the login locator map found in the source code")
    source_args(m, True)
    sv = sub.add_parser("serve", help="run the REST API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    try:
        run_cli(a)
    except (ValueError, RuntimeError) as e:       # bad --source, git errors, no LLM available, grammar download failed
        sys.exit(f"error: {e}")


def run_cli(a):
    if a.cmd == "map":
        print(json.dumps(login_map(resolve_source(a.source, a.ref, interactive=True)), indent=2))
        return
    if a.cmd == "serve":
        import uvicorn
        uvicorn.run(api, host=a.host, port=a.port)
        return
    if a.cmd == "pages":
        emit = None if a.json else (lambda kind, **d: print_event({"kind": kind, **d}))
        src = resolve_source(a.source, a.ref, interactive=True)
        o = Opts(model=a.model, provider=a.llm_provider) if a.llm else None
        res = find_pages(src, find_endpoints(src, a.url, a.api_url), a.url, dict(x.split("=", 1) for x in a.app_url), o, emit)
        print(json.dumps(res, indent=2) if a.json else pages_table(res))
        return
    if a.cmd == "endpoints":
        emit = None if a.json else (lambda kind, **d: print_event({"kind": kind, **d}))
        rep = find_endpoints(resolve_source(a.source, a.ref, interactive=True), a.url, a.api_url,
                             Opts(model=a.model, provider=a.llm_provider) if a.llm else None, emit)
        print(json.dumps(rep, indent=2) if a.json else endpoints_table(rep))
        return
    password = os.getenv("DAST_PASSWORD") or getpass.getpass("password: ")
    secrets = Secrets(a.user, password)
    opts = Opts(model=a.model, provider=a.llm_provider, headless=not a.headed, max_actions=a.max_actions,
                on_event=None if a.json else print_event, ref=a.ref, interactive=True, agent_only=a.agent)
    if a.cmd == "login":
        res = run_login(a.url, a.source, secrets, opts)
        res.pop("events", None)
        print(json.dumps(res, indent=2) if a.json else summary(res, a.user, a.url))
        sys.exit(0 if res["verdict"] == "OK" else 1)

    def on_step(name, data):                      # print each step as soon as it is done
        if a.json:
            return
        if name == "reachability":
            print(heading("Step 1: Reachability"))
            print(reach_table(data))
            if data[0]["ok"]:
                print(heading("Step 2: Login"), flush=True)
        elif name == "login" and data:
            data.pop("events", None)
            print(summary(data, a.user, a.url), flush=True)
        elif name == "login":
            print("   skipped (frontend not reachable)", flush=True)
        elif name == "endpoints":
            print(heading("Step 3: REST endpoints in the source code"))
            print(endpoints_table(data) if data else "   no source given", flush=True)
        elif name == "pages":
            print(heading("Step 4: Frontend pages in the source code"))
            print(pages_table(data) if data else "   no source given", flush=True)
        elif name == "stopped":
            print(heading(f"STOPPED at {data['stopped_at']}"))
            print(f"   ❌ {data['reason']}", flush=True)

    res = run_scan(a.url, a.source, secrets, opts, on_step, a.api_url, a.llm, dict(x.split("=", 1) for x in a.app_url))
    if a.json:
        print(json.dumps(res, indent=2, default=str))
    sys.exit(0 if res["status"] == "done" else 1)


def heading(title: str) -> str:
    bar = "━" * max(4, 72 - len(title))
    return f"\n\033[1m━━ {title} {bar}\033[0m" if sys.stdout.isatty() else f"\n== {title} =="


def table(headers: list[str], rows: list[list[str]], widths: list[int]) -> str:
    cut = lambda s, w: s if len(s) <= w else s[: w - 1] + "…"
    w = [min(max([len(h)] + [len(r[i]) for r in rows]), widths[i]) for i, h in enumerate(headers)]
    line = lambda cells: "   " + "  ".join(cut(c, w[i]).ljust(w[i]) for i, c in enumerate(cells)).rstrip()
    return "\n".join([line(headers), "   " + "  ".join("-" * x for x in w)] + [line(r) for r in rows])


def reach_table(results: list[dict]) -> str:
    rows = [[r["url"], r["role"], ("✅ " + str(r["status"])) if r["ok"] else "❌ unreachable", f"{r['ms']} ms",
             r.get("error", "")] for r in results]
    return table(["URL", "ROLE", "STATUS", "TIME", "NOTE"], rows, [45, 18, 16, 8, 50])


def pages_table(res: dict) -> str:
    rows = []
    for r in res["pages"]:
        kind = f"redirect → {r['target']}" if r["kind"] == "redirect" and r.get("target") else r["kind"]
        kind += " (llm)" if r.get("source") == "llm" else ""
        where = r["where"][0].rsplit("/", 1)[-1] + (f" +{len(r['where']) - 1}" if len(r["where"]) > 1 else "") if r["where"] else ""
        rows.append([r["url"] or r["path"], kind, r["access"], Path(r["app"]).name, where])
    counts = Counter(r["kind"] for r in res["pages"])
    acc = Counter("no guard" if r["access"] == "no guard" else r["access"].split(" ")[0] for r in res["pages"] if r["kind"] in ("page", "layout"))
    out = [table(["URL", "KIND", "ACCESS", "APP", "WHERE"], rows, [62, 28, 34, 18, 30]), "",
           f"   {len(res['pages'])} pages: " + ", ".join(f"{v} {k}" for k, v in counts.most_common()),
           "   pages by access: " + ", ".join(f"{v} {k}" for k, v in acc.most_common()),
           "   base URL per app: " + "; ".join(f"{Path(a).name} = {v['base'] or '(unknown)'} ({v['from']})" for a, v in res["apps"].items())]
    out += [f"   note: {n}" for n in res["notes"]]
    out.append("   ACCESS: login = a guard protects it, public = guest-only/open guard, no guard = nothing in the frontend "
               "code blocks it; link only = linked in templates/code but no route found")
    return "\n".join(out)


def endpoints_table(rep: dict) -> str:
    def where(e):
        locs = e.get("server") or e.get("client") or e.get("llm") or e.get("rule") or e.get("spec") or []
        first = locs[0].rsplit("/", 1)[-1] if locs else ""
        return first + (f" +{len(locs) - 1}" if len(locs) > 1 else "")
    eps = rep["endpoints"]
    rows = [[e["method"], e["url"], e["found_in"], where(e)] for e in eps]
    counts = {}
    for e in eps:
        counts[e["found_in"]] = counts.get(e["found_in"], 0) + 1
    langs = ", ".join(f"{k} {v['files']}" for k, v in rep["languages"].items() if v["files"])
    bases = Counter(f"{origin(e['url']) if e['url'].startswith('http') else '(no host)'} from {e['base_from']}" for e in eps)
    out = [table(["METHOD", "URL", "FOUND IN", "WHERE"], rows, [7, 80, 22, 40]), "",
           f"   {len(eps)} endpoints: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())),
           f"   files parsed: {rep['files_parsed']} ({langs})"]
    out.append("   base URL: " + "; ".join(f"{b} ({n})" for b, n in bases.most_common()))
    if rep.get("spec_files"):
        out.append(f"   OpenAPI/Swagger files: {', '.join(rep['spec_files'])}")
    if rep.get("llm"):
        s = rep["llm"]
        out.append(f"   LLM: read {s['files_read']} file(s), kept {s['found']} endpoint(s) (line-verified), dropped {s['dropped']}, "
                   f"learned {s['rules_learned']} rule(s), applied {s['mounts_applied']} mount prefix(es)")
    if rep.get("rules_applied"):
        out.append(f"   learned rules matched {rep['rules_applied']} line(s) (rules/learned.json)")
    out += [f"   note: {g}" for g in rep["gaps"]]
    out.append("   FOUND IN: server = backend route, client = called by frontend code, spec = OpenAPI file, "
               "rule = learned rule, llm = found by the LLM (line verified)")
    return "\n".join(out)


def summary(res: dict, user: str, url: str) -> str:
    """The answer a person wants: can this user log in or not, and why we believe it."""
    color = sys.stdout.isatty()
    paint = lambda code, s: f"\033[{code}m{s}\033[0m" if color else s
    headline = {
        "OK": paint("1;32", f"✅ LOGIN OK: {user} can log in to {url}"),
        "FAILED": paint("1;31", f"❌ LOGIN FAILED: {user} could not log in to {url}"),
        "BLOCKED": paint("1;33", f"⛔ LOGIN BLOCKED: {url} needs CAPTCHA, a one-time code, or SSO"),
    }.get(res["verdict"], paint("1;33", f"❓ LOGIN UNSURE for {user} at {url}"))
    how = "LLM agent" if res["how"] == "agent" else {"fast-path": "direct fill from source (no LLM)"}.get(res["how"], res["how"])
    return "\n".join([
        "",
        headline,
        f"   why:      {res['reason']}",
        f"   landed:   {res['landed']}",
        f"   how:      {how}, {res['seconds']} s",
        f"   details:  {res['artifacts']}/result.json   (screenshot: after_login.png)",
    ])


if __name__ == "__main__":
    main()
