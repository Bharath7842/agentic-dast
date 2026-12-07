"""Login phase: source locator map -> fast path (no LLM) -> LangChain agent -> verify in code.

The agent's own claim is recorded but never decides the verdict: `signals()` checks the browser state itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import Browser, sync_playwright

from .browser import Owner, Secrets, Session, make_tools

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"
REPOS_DIR = Path(__file__).resolve().parents[2] / "repos"      # git sources are cloned here
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "32768"))   # one value for every call, or Ollama reloads the model

ERROR_RE = re.compile(
    r"(?i)\b(invalid|incorrect|wrong|failed|unable to (?:log|sign)|does ?n[o']t match)\b[^.\n]{0,40}\b(password|credential|login|user|e-?mail)"
    r"|\b(password|credentials?)\b[^.\n]{0,20}\b(invalid|incorrect|wrong)\b")
AUTH_URL_RE = re.compile(r"(?i)log-?in|sign-?_?in|auth|session|token")
TOKEN_KEY_RE = re.compile(r"(?i)token|jwt|auth|session|sid|access|refresh|bearer")
CHANGE_PW_RE = re.compile(r"(?i)(create|change|reset|new|set|update|expired)[-_]?password|password[-_]?(change|reset|expired)")

SYSTEM = """You log into a web application in a real browser, using tools. You never see the real credentials:
type the placeholders exactly ({placeholders}); the tools substitute the real values.

How to work:
- Call snapshot() first (goto() if the page is blank or wrong). Every element in it has an id like [ref=e12].
- Point at elements by that id: fill(ref_id="e12", text="{{{{USERNAME}}}}"), fill(ref_id="e15", text="{{{{PASSWORD}}}}"),
  click(ref_id="e20"). The ref_id is always the eN id, never a placeholder.
- Fill the username and password, then click the sign-in button (or press Enter in the password field).
  If only a username field is shown, submit it and continue on the next step. Fill extra fields only with the
  placeholders you were given.
- Never click sign-up, forgot-password, or single-sign-on / social login buttons (Google, Microsoft, Apple, GitHub,
  Okta, SSO, national ID).
- click() and press() return the new page snapshot: read it to see the result.
- Finish with finish(status, reason): logged_in when you see the application after login; failed when the app rejected
  the credentials or you cannot find a login form; blocked when it needs a CAPTCHA, an SMS/email code, or SSO only.
- Be brief. You have at most {max_actions} actions."""


@dataclass
class Opts:
    model: str = os.getenv("DAST_MODEL", "gpt-oss:20b")
    headless: bool = True
    max_actions: int = 20
    runs_dir: Path = RUNS_DIR
    on_event: Callable[[dict], None] | None = None
    ref: str | None = None          # git branch / tag / commit when the source is a git URL
    interactive: bool = False       # let git ask for credentials in the terminal (CLI only)
    agent_only: bool = False        # skip the direct fill: the LLM agent always logs in (source = hints)


@dataclass
class Run:
    secrets: Secrets
    opts: Opts
    out: Path
    events: list = field(default_factory=list)

    def emit(self, kind: str, **data):
        e = self.secrets.redact_obj({"t": round(time.time(), 2), "kind": kind, **data})
        self.events.append(e)
        if self.opts.on_event:
            self.opts.on_event(e)


# Apple Silicon: when started from an Intel (Rosetta) parent such as an x86_64 `uv`, /usr/bin/git's xcrun shim picks
# its x86_64 slice and fails. `arch -arm64` forces the native one.
GIT = ["arch", "-arm64", "git"] if sys.platform == "darwin" and platform.machine() == "arm64" else ["git"]
GIT_URL = re.compile(r"^(https?://|ssh://|git://|file://|[\w.-]+@[\w.-]+:)")


def is_git_url(source: str | Path | None) -> bool:
    return bool(source) and bool(GIT_URL.match(str(source)))


def safe_url(url: str) -> str:
    return re.sub(r"//[^@/]+@", "//***@", url)        # never print tokens embedded in https URLs


def resolve_source(source: str | Path | None, ref: str | None = None, interactive: bool = False) -> Path | None:
    """A local folder is read in place. A git URL is shallow-fetched into agentic-dast/repos/<name>-<hash>/,
    reused (updated) on later runs. Uses the user's own git credentials (SSH keys / credential helper)."""
    if not source:
        return None
    if not is_git_url(source):
        p = Path(source).expanduser()
        if not p.is_dir():
            raise ValueError(f"source is not a directory or git URL: {source}")
        return p
    url = str(source)
    name = re.sub(r"\.git$", "", url.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]) or "repo"
    d = REPOS_DIR / f"{name}-{hashlib.sha1(url.encode()).hexdigest()[:6]}"
    env = {**os.environ, **({} if interactive else {"GIT_TERMINAL_PROMPT": "0"})}

    def git(*args: str):
        p = subprocess.run([*GIT, "-C", str(d), *args], env=env, capture_output=not interactive, text=True, timeout=600)
        if p.returncode:
            raise ValueError(f"git {args[0]} failed for {safe_url(url)}: {(p.stderr or '').strip()[-400:]}")

    d.mkdir(parents=True, exist_ok=True)
    if not (d / ".git").exists():
        git("init", "-q")
        git("remote", "add", "origin", url)
    git("fetch", "-q", "--depth", "1", "origin", ref or "HEAD")       # branch, tag or commit; HEAD = default branch
    git("checkout", "-q", "--force", "FETCH_HEAD")
    git("clean", "-q", "-fdx")                                         # our own clone: drop leftovers of older revisions
    return d


def login_map(source: Path | None) -> dict:
    empty = {"candidates": [], "login_routes": [], "api_routes": [], "success_routes": [], "error_texts": [], "files_scanned": 0}
    if not source:
        return empty
    import dast_core
    return json.loads(dast_core.login_map(str(source)))


def run_login(url: str, source: str | Path | None, secrets: Secrets, opts: Opts | None = None) -> dict:
    opts = opts or Opts()
    run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    r = Run(secrets, opts, opts.runs_dir / run_id)
    r.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if is_git_url(source):
        r.emit("clone", repo=safe_url(str(source)), ref=opts.ref or "default branch")
    source = resolve_source(source, opts.ref, opts.interactive)
    if source:
        r.emit("source", path=str(source))
    lmap = login_map(source)
    r.emit("map", files=lmap["files_scanned"], candidates=len(lmap["candidates"]),
           login_routes=[x["path"] for x in lmap["login_routes"][:5]], success_routes=[x["path"] for x in lmap["success_routes"][:5]])
    http_creds = None
    if http_auth_needed(url):
        http_creds = {"username": secrets.values["USERNAME"], "password": secrets.values["PASSWORD"]}
        r.emit("http_auth", note="server asks for HTTP Basic/Digest auth")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=opts.headless)
        sessions: list[Session] = []
        try:
            if http_creds:
                s = Session(browser, secrets, http_creds)
                sessions.append(s)
                s.goto(url)
                sig, how = http_signals(s), "http-auth"
            else:
                if opts.agent_only:
                    s, sig = None, {"why": [], "note": "direct fill skipped (--agent)"}
                    r.emit("fast_path_skipped", why=[sig["note"]])
                else:
                    s, sig, how = fast_path(browser, url, lmap, r, sessions)
                if s is None:
                    s, sig, how = agent_path(browser, url, source, lmap, r, sessions, sig)
            r.emit("checked", how=how, **{k: v for k, v in sig.items() if k != "network"})
            if sig["logged_in"] and not http_creds:
                sig["protected"] = protected_check(browser, s, url, secrets, sessions)
            verdict, reason = decide(sig, s.claim)
            s.page.screenshot(path=str(r.out / "after_login.png"), full_page=True)
            s.context.storage_state(path=str(r.out / "storage_state.json"))
            recipe = {"login_url": url, "steps": s.trace}
            (r.out / "recipe.json").write_text(json.dumps(recipe, indent=2))
            (r.out / "network.json").write_text(json.dumps(secrets.redact_obj(s.network), indent=2))
        finally:
            for x in sessions:
                x.close()
            browser.close()

    result = secrets.redact_obj({
        "run_id": run_id, "verdict": verdict, "reason": reason, "how": how, "target": url, "landed": sig.get("url"),
        "signals": {k: v for k, v in sig.items() if k != "network"}, "agent_claim": s.claim,
        "recipe": recipe, "seconds": round(time.time() - t0, 1), "artifacts": str(r.out), "events": r.events,
    })
    (r.out / "result.json").write_text(json.dumps(result, indent=2))
    return result


# ---- the three ways in ----------------------------------------------------------------------------------------

def login_urls(url: str, lmap: dict) -> list[str]:
    urls = [url] + [urljoin(url, x["path"]) for x in lmap["login_routes"][:3]]
    return list(dict.fromkeys(urls))


def fast_path(browser: Browser, url: str, lmap: dict, r: Run, sessions: list) -> tuple:
    """Fill the top source candidates on the likely login pages. Zero LLM calls. At most 2 submits (lockout)."""
    submits, why = 0, []
    for cand in lmap["candidates"][:3]:
        if not cand.get("username"):
            why.append(f"{cand['file']}:{cand['line']}: no username field (multi-step?)")
            continue
        for page_url in login_urls(url, lmap):
            if submits >= 2:
                break
            s = Session(browser, r.secrets)
            sessions.append(s)
            s.goto(page_url)
            user = s.find(cand["username"]["locators"])
            pw = s.find(cand["password"]["locators"])
            if not user or not pw:
                why.append(f"{cand['file']}:{cand['line']} fields not found on {s.page.url}")
                continue
            s.fill(user, "{{USERNAME}}")
            s.fill(pw, "{{PASSWORD}}")
            sub = s.find(cand["submit"]["locators"]) if cand.get("submit") else None
            s.click(sub) if sub else s.press(pw, "Enter")
            submits += 1
            sig = signals(s, page_url, lmap)
            r.emit("fast_path", candidate=f"{cand['file']}:{cand['line']}", page=page_url, logged_in=sig["logged_in"],
                   errors=sig["errors"], auth_calls=sig["auth_calls"])
            if sig["logged_in"] or sig["errors"] or sig["auth_rejected"]:
                return s, sig, "fast-path"        # rejected credentials: the agent would not do better
            why.append(f"{cand['file']}:{cand['line']} on {page_url}: submitted, outcome unclear")
    if not lmap["candidates"]:
        why.append("no login form found in source" if lmap["files_scanned"] else "no source given")
    r.emit("fast_path_skipped", why=why)
    return None, {"why": why}, None


def agent_path(browser: Browser, url: str, source: Path | None, lmap: dict, r: Run, sessions: list, fast: dict) -> tuple:
    from langchain.agents import create_agent
    from langchain_ollama import ChatOllama
    from langgraph.errors import GraphRecursionError

    s = Session(browser, r.secrets)
    sessions.append(s)
    s.goto(url)
    o = r.opts
    model = ChatOllama(model=o.model, temperature=0, num_ctx=NUM_CTX, keep_alive="30m",
                       reasoning="low" if "gpt-oss" in o.model else None,
                       base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    owner = Owner()
    agent = create_agent(model, make_tools(s, source, o.max_actions, owner),
                         system_prompt=SYSTEM.format(placeholders=", ".join(r.secrets.placeholders), max_actions=o.max_actions))
    task = agent_task(url, lmap, fast.get("why", []))
    r.emit("agent_start", model=o.model)

    def loop():
        try:
            for chunk in agent.stream({"messages": [{"role": "user", "content": task}]},
                                      {"recursion_limit": 2 * o.max_actions + 5}, stream_mode="updates"):
                for upd in chunk.values():
                    for m in (upd or {}).get("messages", []):
                        thinking = (getattr(m, "additional_kwargs", None) or {}).get("reasoning_content")
                        if thinking:
                            r.emit("thinking", text=" ".join(thinking.split())[:1500])
                        for c in getattr(m, "tool_calls", None) or []:
                            r.emit("tool_call", name=c["name"], args=c["args"])
                        if m.type == "tool":
                            r.emit("tool_result", name=m.name, out=str(m.content)[:300])
                        elif m.type == "ai" and m.content:
                            r.emit("agent_says", text=str(m.content)[:300])
                            if s.claim is None and not getattr(m, "tool_calls", None):
                                s.claim = claim_from_text(str(m.content))   # small models often write the call as text
        except GraphRecursionError:
            r.emit("agent_stopped", why="step limit reached")
        except Exception as e:                           # model/server errors: report, then verify what happened
            r.emit("agent_error", error=f"{type(e).__name__}: {str(e)[:300]}")

    worker = threading.Thread(target=loop, daemon=True)
    worker.start()
    owner.serve_until(worker)                            # browser calls run here, on the Playwright thread
    login_page = s.trace[0]["url"] if s.trace else url
    return s, signals(s, login_page, lmap), "agent"


FINISH_TEXT = re.compile(r"finish\(\s*(?:status\s*=\s*)?[\"']?(logged_in|failed|blocked)[\"']?"
                         r"(?:\s*,\s*(?:reason\s*=\s*)?[\"'](.*?)[\"'])?", re.S)


def claim_from_text(text: str) -> dict | None:
    m = FINISH_TEXT.search(text)
    return {"status": m.group(1), "reason": m.group(2) or "", "from_text": True} if m else None


def agent_task(url: str, lmap: dict, why: list) -> str:
    lines = [f"Log into {url}. The browser is already on that page."]
    if lmap["candidates"]:
        lines.append("Hints from the application's source code (may be outdated; verify with snapshot):")
        for c in lmap["candidates"][:3]:
            f = lambda k: json.dumps(((c.get(k) or {}).get("locators") or [])[:3])
            lines.append(f"- form at {c['file']}:{c['line']} username={f('username')} password={f('password')} submit={f('submit')}"
                         + (f" notes={c['notes']}" if c["notes"] else ""))
    for k, label in (("login_routes", "login page routes"), ("success_routes", "pages after login"), ("api_routes", "login API")):
        if lmap[k]:
            lines.append(f"{label}: {', '.join(x['path'] for x in lmap[k][:5])}")
    if lmap["error_texts"]:
        lines.append(f"login error messages: {lmap['error_texts'][:5]}")
    if why:
        lines.append(f"A direct attempt without you failed: {'; '.join(why[:4])}")
    return "\n".join(lines)


def http_auth_needed(url: str) -> bool:
    try:
        urllib.request.urlopen(url, timeout=5)
    except urllib.error.HTTPError as e:
        h = (e.headers.get("WWW-Authenticate") or "").lower()
        return e.code == 401 and ("basic" in h or "digest" in h)
    except Exception:
        return False
    return False


# ---- verification (code, not the LLM) --------------------------------------------------------------------------

def same_page(a: str, b: str) -> bool:
    pa, pb = urlsplit(a), urlsplit(b)
    return (pa.path.rstrip("/"), pa.fragment.split("?")[0]) == (pb.path.rstrip("/"), pb.fragment.split("?")[0])


def signals(s: Session, login_url: str, lmap: dict) -> dict:
    cookies, keys = s.storage()
    b_cookies, b_keys = s.before or (set(), set())
    new_cookies = sorted(c.split("=")[0] for c in cookies - b_cookies)
    new_keys = sorted(k.split("=")[0] for k in keys - b_keys)
    body = s.visible_text()
    low = body.lower()
    errors = [e for e in lmap["error_texts"] if e.lower() in low] or [m.group(0) for m in ERROR_RE.finditer(body)][:3]
    api = {x["path"].rstrip("/") for x in lmap["api_routes"]}
    calls = [n for n in s.network[s.submit_mark:]
             if n["method"] == "POST" and (AUTH_URL_RE.search(urlsplit(n["url"]).path) or urlsplit(n["url"]).path.rstrip("/") in api)]
    auth_ok = any(200 <= n["status"] < 400 for n in calls)
    auth_rejected = any(n["status"] in (400, 401, 403, 422, 429) for n in calls) and not auth_ok
    token_keys = [k for k in new_keys if TOKEN_KEY_RE.search(k)]
    pw_visible = s.password_visible()
    left = not same_page(s.page.url, login_url)
    change_pw = bool(CHANGE_PW_RE.search(s.page.url))
    session_new = bool(new_cookies or token_keys)
    typed = s.before is not None
    logged_in = typed and not errors and not auth_rejected and (
        (not pw_visible and (session_new or auth_ok or left)) or (change_pw and auth_ok))
    return {"logged_in": logged_in, "url": s.page.url, "left_login_page": left, "password_field_visible": pw_visible,
            "errors": errors, "auth_calls": [f"{n['method']} {urlsplit(n['url']).path} {n['status']}" for n in calls][:5],
            "auth_ok": auth_ok, "auth_rejected": auth_rejected, "new_cookies": new_cookies[:10], "new_token_keys": token_keys[:10],
            "password_change_page": change_pw}


def http_signals(s: Session) -> dict:
    ok = s.last_status is not None and 200 <= s.last_status < 400
    return {"logged_in": ok, "url": s.page.url, "http_status": s.last_status, "errors": [], "auth_ok": ok, "auth_rejected": not ok}


def protected_check(browser: Browser, s: Session, url: str, secrets: Secrets, sessions: list) -> bool | None:
    """Supporting evidence only: open the landing page logged out; a protected page bounces or shows the form."""
    landing = s.page.url
    if same_page(landing, url) and s.password_visible():
        return None
    anon = Session(browser, secrets)
    sessions.append(anon)
    try:
        anon.goto(landing)
    except Exception:
        return None
    return anon.password_visible() or not same_page(anon.page.url, landing)


def decide(sig: dict, claim: dict | None) -> tuple[str, str]:
    if not sig["logged_in"]:
        if claim and claim.get("status") == "blocked":
            return "BLOCKED", claim.get("reason", "login needs CAPTCHA, a one-time code, or SSO")
        if sig.get("errors") or sig.get("auth_rejected"):
            return "FAILED", "credentials rejected: " + "; ".join(sig.get("errors") or sig.get("auth_calls") or [])
        return "FAILED", (claim or {}).get("reason") or "could not complete a login"
    evidence = ([f"login request {', '.join(sig['auth_calls'])}"] if sig.get("auth_ok") and sig.get("auth_calls") else []) \
        + ([f"HTTP {sig['http_status']}"] if sig.get("http_status") else []) \
        + ([f"new cookies {', '.join(sig['new_cookies'])}"] if sig.get("new_cookies") else []) \
        + ([f"new token keys {', '.join(sig['new_token_keys'])}"] if sig.get("new_token_keys") else [])
    note = " (app asks for a password change)" if sig.get("password_change_page") else ""
    if evidence:
        return "OK", f"logged in{note}: " + "; ".join(evidence)
    return "UNSURE", f"page looks logged in{note}, but no successful login request or new session cookie/token was seen"
