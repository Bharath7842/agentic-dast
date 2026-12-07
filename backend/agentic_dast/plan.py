"""Step 5: source-aware OWASP API test plan for ONE backend endpoint.

Given one endpoint (`METHOD /path`), the agent reads the handler source and follows the request input to its sink
(DB/JPA, filesystem/object-store key, outbound call, auth check), and **derives which kinds of tests the endpoint
needs** — it does not walk a fixed checklist. Each derived test is labelled with its OWASP API Security Top 10 (2023)
category and turned into fire-ready HTTP requests using the session captured at login (base host + auth header), with
the attack payload placed in the right slot. Plan only: nothing is sent.

The token is never written by the LLM and never put in plan.json; requests carry `{{ACCESS_TOKEN}}` and the real token
lives only in the gitignored run dir (session.json), exactly like the login step's storage_state.json.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Callable
from urllib.parse import quote, urlsplit

from pydantic import BaseModel, Field, field_validator

from . import owasp
from .browser import Secrets
from .llm import LLM
from .login import Opts, RUNS_DIR, origin, resolve_source, run_login
from .scan import SKIP_DIRS, find_endpoints, key_of

TOKEN = "{{ACCESS_TOKEN}}"
VAR = re.compile(r"\{[^}]+\}|:\w+|<[^>]+>")                 # a path variable: {id} | :id | <id>
METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "ANY")
MAX_PAYLOADS = 10                                            # top N payloads per test, so one test's requests stay reviewable


# ---- the shape of a derived test, shared by the finish() tool and the text-extraction fallback ----------------
# Typed (not stringified-JSON) tool arguments: a tool-calling model is asked to emit normal nested JSON for its
# call, not a JSON array double-encoded into a string. The latter is what made models skip finish() and answer in
# prose instead -- escaping a JSON blob inside a string argument is an unnatural shape for tool calling.

class RuledOutItem(BaseModel):
    category: str = Field(default="", description="OWASP API:2023 id, e.g. API7")
    reason: str = Field(default="", description="why this category does not apply, grounded in the code read")

    @field_validator("category", "reason", mode="before")
    @classmethod
    def _tolerant_str(cls, v):
        return v if isinstance(v, str) else json.dumps(v) if isinstance(v, (dict, list)) else str(v)


def _as_str_list(v):
    """Tolerate the shapes a tool-calling model actually sends instead of a strict list[str]: a single string
    (one item, or several joined by newlines/numbering), a list mixing strings and {"file","line"}-style dicts, or
    one dict directly. Never raise -- an odd shape becomes its str() rather than failing the whole tool call."""
    if v is None:
        return []
    if isinstance(v, str):
        parts = [p.strip(" .") for p in re.split(r"\n+|(?<=\.)\s+(?=\d+[.)])", v) if p.strip(" .")]
        return parts or [v]
    if isinstance(v, dict):
        v = [v]
    if isinstance(v, (list, tuple)):
        out = []
        for item in v:
            if isinstance(item, dict):
                if "file" in item and "line" in item:
                    out.append(f"{item['file']}:{item['line']}")
                else:
                    out.append(json.dumps(item))
            else:
                out.append(str(item))
        return out
    return [str(v)]


class TestItem(BaseModel):
    name: str = Field(description="what to test, e.g. 'IDOR on document id'")
    why: str = Field(description="one-line, code-grounded reason")
    api_category: str = Field(description="OWASP API:2023 id: API1..API10")
    evidence: list[str] = Field(default_factory=list, description="file:line strings that justify it")
    where: str = Field(default="query", description="path | query | body | header")
    param: str = Field(default="", description="the request field/var the tainted input comes from")
    steps: list[str] = Field(default_factory=list)

    @field_validator("evidence", "steps", mode="before")
    @classmethod
    def _tolerant_list(cls, v):
        return _as_str_list(v)

    @field_validator("where", "param", "why", "name", "api_category", mode="before")
    @classmethod
    def _tolerant_str(cls, v):
        return v if isinstance(v, str) else json.dumps(v) if isinstance(v, (dict, list)) else str(v)


class TestsOut(BaseModel):
    tests: list[TestItem] = Field(default_factory=list)
    ruled_out: list[RuledOutItem] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    summary: str = ""

SYSTEM = """You are an application-security reviewer. You are given ONE backend API endpoint and the location of its
handler in the source code. Your job: read the code and decide WHICH KINDS OF SECURITY TESTS THIS ENDPOINT NEEDS, and
why — grounded in what the code actually does.

How to work (use the tools; the source is on disk):
- read_source(file, line): read the handler, then FOLLOW every request input (path variables, query/body params,
  headers, uploaded files) into the services and repositories it calls. Use grep_source(symbol) to jump to a method,
  class, repository query or security config (SecurityFilterChain, @PreAuthorize, permitAll). list_source(dir) to look
  around.
- Trace each input to where it lands: a DB/JPA query, a filesystem or object-store key, an outbound HTTP call, an
  auth/ownership check, or the response body.
- From what you READ, conclude the tests. For each test: name the weakness, give a one-line reason, cite the exact
  file:line that justifies it, and label it with the matching OWASP API:2023 category id (API1..API10). Do NOT propose
  a test you cannot ground in code you read. If a category clearly does not apply, you may note it as ruled out.
- You do NOT write payloads or send requests; the harness attaches payloads for each category and builds the requests.

OWASP API Security Top 10 (2023) — reference (id, title, CWE, what to check in code):
{catalog}

When done, call the finish tool. Its arguments are structured, not a string you compose yourself -- pass them as the
tool call's normal nested arguments, exactly like you already do for read_source's file/line:
- tests: one entry per test you concluded is needed, each with name, why, api_category, evidence (file:line list),
  where, param, steps.
- ruled_out: one entry per category you checked and dismissed, with category and reason.
- trace: short strings, the input->sink path you followed.
- summary: one or two sentences.
You must end by calling finish -- do not just describe the tests in your reply text.
Be concise. You have at most {max_actions} tool calls."""


# ---- endpoint resolution --------------------------------------------------------------------------------------

def parse_endpoint(text: str) -> tuple[str, str]:
    """'GET /api/v1/documents/{id}/download' -> ('GET', '/api/v1/documents/{id}/download'). Method optional."""
    text = (text or "").strip()
    parts = text.split(None, 1)
    if parts and parts[0].upper() in METHODS:
        method, path = parts[0].upper(), (parts[1].strip() if len(parts) > 1 else "")
    else:
        method, path = "", text
    if path and not path.startswith(("/", "http")):
        path = "/" + path
    if path.startswith("http"):
        path = urlsplit(path).path
    return method, path


def match_endpoint(rep: dict, method: str, path: str) -> dict | None:
    want = key_of(method or "", path)
    for e in rep["endpoints"]:
        if key_of(e["method"], e["path"]) == want:
            return e
    for e in rep["endpoints"]:                                  # method unknown / differs: match on path shape
        if key_of("", e["path"])[1] == key_of("", path)[1]:
            return e
    return None


def handler_loc(e: dict) -> str:
    """'file:line' of the server-side handler (fallback to rule/llm/spec), as find_endpoints records it."""
    return next((at for k in ("server", "rule", "llm", "spec") for at in e.get(k, [])), "")


# ---- session for replay ---------------------------------------------------------------------------------------

def load_session(run_dir: Path) -> dict | None:
    f = run_dir / "session.json"
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def session_base(session: dict | None, e: dict, api_url: str | None, frontend_url: str | None) -> str:
    if session and session.get("base_host"):
        return session["base_host"].rstrip("/")
    url = e.get("url") or ""
    if url.startswith("http"):
        return origin(url)
    if api_url:
        return origin(api_url)
    if frontend_url:
        return origin(frontend_url)
    return ""


def auth_header_template(session: dict | None, reveal_token: bool = False) -> tuple[str, str] | None:
    """(header name, value), or None if no auth was captured. By default the value is the {{ACCESS_TOKEN}}
    placeholder (the real token stays only in the gitignored session.json). With `reveal_token=True` — an explicit,
    scoped opt-in for a test environment the caller owns — the real captured value is used instead, so the curl is
    directly runnable. `session['token']` is the full header value already (e.g. "Bearer eyJ...")."""
    if not session or not session.get("auth_header_name"):
        return None
    if reveal_token and session.get("token"):
        return session["auth_header_name"], session["token"]
    scheme = (session.get("auth_scheme") or "").strip()
    return session["auth_header_name"], (f"{scheme} {TOKEN}" if scheme else TOKEN)


# ---- grounding: drop tests the code does not back ------------------------------------------------------------

def ground_tests(root: Path, tests: list[dict], handler_loc: str = "") -> list[dict]:
    """Keep a test only if it points at real code: a cited file:line that resolves (by path, or by basename anywhere
    in the tree) with the line in range. A test whose evidence doesn't resolve falls back to the endpoint's own
    verified handler location, since the agent reviewed that handler. A bad api_category drops the test."""
    index: dict[str, list[str]] = {}

    def build_index():
        for d, _dirs, files in _walk(root):
            for f in files:
                index.setdefault(f, []).append(str((Path(d) / f).relative_to(root)))

    def resolve(ev: str) -> str | None:
        f, _, ln = str(ev).partition(":")
        rel, p = f, (root / f)
        if not p.is_file():
            if not index:
                build_index()
            cands = index.get(Path(f).name) or []
            if not cands:
                return None
            rel, p = cands[0], (root / cands[0])
        if ln.isdigit():
            n = len(p.read_text(errors="replace").splitlines())
            if not (1 <= int(ln) <= n):
                return None
        return f"{rel}:{ln}" if ln.isdigit() else rel

    kept = []
    for t in tests:
        if owasp.category(t.get("api_category")) is None:
            continue
        good = [r for ev in (t.get("evidence") or []) if (r := resolve(ev))]
        if not good and handler_loc:
            good = [handler_loc]
        if good:
            t["evidence"] = good
            t["api_category"] = owasp.norm_id(t["api_category"])
            kept.append(t)
    return kept


# ---- build fire-ready requests (deterministic; no LLM, no token) ---------------------------------------------

class _Ctx(dict):
    def __missing__(self, k):                                   # unknown template var -> a visible placeholder
        return "{{" + k.upper() + "}}"


def _ctx() -> _Ctx:
    return _Ctx(id="1", other="2", id_plus_1="2", id_minus_1="0")


def _render(value, ctx: _Ctx):
    if isinstance(value, dict):
        return {k: (v.format_map(ctx) if isinstance(v, str) else v) for k, v in value.items()}
    return str(value).format_map(ctx)


def _fill_path(path: str, target: str | None, value: str | None) -> str:
    """Fill path vars with the baseline id; if `value` is given, put it in the target var (or append)."""
    ctx = _ctx()
    vars_ = list(VAR.finditer(path))
    if value is not None and not vars_:
        return path.rstrip("/") + "/" + value
    names = [re.sub(r"[{}:<>]", "", m.group(0)) for m in vars_]
    ti = 0
    if target and target in names:
        ti = names.index(target)
    out, last = [], 0
    for i, m in enumerate(vars_):
        out.append(path[last:m.start()])
        if value is not None and i == ti:
            out.append(value)
        else:
            out.append(ctx.get(names[i], "1"))
        last = m.end()
    out.append(path[last:])
    return "".join(out)


def _curl(req: dict) -> str:
    parts = ["curl", "-sS", "-X", req["method"], f"'{req['url']}'"]
    for k, v in req["headers"].items():
        parts += ["-H", f"'{k}: {v}'"]
    if req.get("body") is not None:
        parts += ["--data", f"'{req['body']}'"]
    return " ".join(parts)


def _req(method, base, path, headers, body=None):
    r = {"method": method, "url": base + path, "headers": dict(headers), "body": body}
    r["curl"] = _curl(r)
    return r


def _clean_param(raw: str, maxlen: int = 24) -> str:
    """A short, safe identifier from the model's `param`, or '' if it is descriptive prose, not a name
    (e.g. "id (the stored fileName is the injected value...)" -> too long -> ''). Never used to pick a *slot*,
    only to pick *which* path var / query key / body field a payload goes into."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "", (raw or "").split("(")[0])
    return cleaned if 0 < len(cleaned) <= maxlen else ""


def build_requests(e: dict, session: dict | None, base: str, test: dict, reveal_token: bool = False) -> list[dict]:
    """Turn one derived test into concrete requests: the endpoint, the captured auth, the catalog payloads in the slot.

    The slot (path/query/body/header) always comes from the catalog entry, never from the model's own `where` text:
    a test's category can mix payload kinds (e.g. API8 has path-traversal AND sqli-in-query AND a CORS header probe),
    and the model's one-word guess for "where this test's real input is" does not generalize to every payload in that
    category. The model's `param` is used only to pick *which* path var / query key / body field, when it names one."""
    method = (e["method"] if e["method"] != "ANY" else (test.get("method") or "GET")).upper()
    path = e["path"]
    cat = owasp.norm_id(test.get("api_category"))
    want = set(test.get("payload_names") or [])
    payloads = [p for p in owasp.payloads_for(cat) if not want or p["name"] in want] or owasp.payloads_for(cat)
    payloads = payloads[:MAX_PAYLOADS]                        # top 10 payloads per test
    param = _clean_param(test.get("param") or "")
    ctx = _ctx()
    ah = auth_header_template(session, reveal_token)
    base_headers = {ah[0]: ah[1]} if ah else {}
    reqs = []
    for p in payloads:
        where = p["where"]                             # trust the catalog, not the model's free-text guess
        headers = dict(base_headers)
        body, qs = None, ""
        rendered = _render(p["value"], ctx)
        if where == "path":
            full = _fill_path(path, param or None, rendered if isinstance(rendered, str) else None)
        else:
            full = _fill_path(path, None, None)
            if where == "query" and rendered != "":
                key = param or "q"
                qs = ("&" if "?" in full else "?") + f"{key}={quote(str(rendered), safe='')}"
            elif where == "body":
                body = json.dumps(rendered if isinstance(rendered, dict) else {(param or "value"): rendered})
                headers["Content-Type"] = "application/json"
            elif where == "header":
                headers = _auth_variant(headers, ah, p, rendered)
        r = _req(method, base, full + qs, headers, body)
        r["payload"] = p["name"]
        r["note"] = p.get("note", "")
        reqs.append(r)
    if cat in ("API1", "API5") and base_headers and reqs:                 # prove the control: same request, no auth
        anon = _req(reqs[0]["method"], base, reqs[0]["url"][len(base):],
                    {k: v for k, v in reqs[0]["headers"].items() if k not in base_headers}, reqs[0].get("body"))
        anon["payload"], anon["note"] = "no-auth-control", "same request with the auth header removed: must be rejected"
        reqs.append(anon)
    return reqs


def _auth_variant(headers: dict, ah, payload: dict, rendered) -> dict:
    """header-slot payloads usually manipulate auth (no token / forged token) or add a probe header (Origin)."""
    name = payload["name"]
    if ah and name in ("no-token",):
        return {k: v for k, v in headers.items() if k != ah[0]}
    if ah and name in ("expired-token", "alg-none", "tampered-claims", "normal-user-token"):
        tok = {"expired-token": "{{EXPIRED_TOKEN}}", "alg-none": "{{JWT_ALG_NONE}}",
               "tampered-claims": "{{JWT_TAMPERED}}", "normal-user-token": "{{NORMAL_USER_TOKEN}}"}[name]
        scheme = (ah[1].split(" ", 1)[0] + " ") if " " in ah[1] else ""
        return {**headers, ah[0]: scheme + tok}
    if name == "cors-probe":
        return {**headers, "Origin": str(rendered)}
    return headers


# ---- the reviewer agent ---------------------------------------------------------------------------------------

def _tools(root: Path, holder: dict, budget: dict):
    from langchain_core.tools import tool

    def guard(fn):
        if budget["left"] <= 0:
            return "error: tool budget used up; call finish now"
        budget["left"] -= 1
        return fn()

    @tool
    def read_source(file: str, line: int = 1) -> str:
        """Show the application source around file:line (relative paths as given)."""
        def go():
            p = (root / file).resolve()
            if not root.resolve() in p.parents and p != root.resolve():
                return "error: path outside the source tree"
            if not p.is_file():
                return "error: no such file in the source tree"
            lines = p.read_text(errors="replace").splitlines()
            lo = max(0, int(line) - 26)
            return "\n".join(f"{i + 1}: {t}" for i, t in enumerate(lines[lo:int(line) + 25], lo))
        return guard(go)

    @tool
    def grep_source(symbol: str) -> str:
        """Find where a symbol (method, class, route, repository, annotation) appears in the source. Returns file:line: text."""
        def go():
            hits, pat = [], re.escape(symbol)
            rx = re.compile(pat)
            for d, dirs, files in _walk(root):
                for f in files:
                    rel = str((Path(d) / f).relative_to(root))
                    try:
                        for i, ln in enumerate(Path(d, f).read_text(errors="replace").splitlines(), 1):
                            if rx.search(ln):
                                hits.append(f"{rel}:{i}: {ln.strip()[:160]}")
                                if len(hits) >= 40:
                                    return "\n".join(hits) + "\n(more hits truncated)"
                    except OSError:
                        continue
            return "\n".join(hits) or f"no match for {symbol!r}"
        return guard(go)

    @tool
    def list_source(directory: str = ".") -> str:
        """List files and folders in a source directory (relative path)."""
        def go():
            p = (root / directory).resolve()
            if not p.is_dir():
                return "error: not a directory in the source tree"
            return "\n".join(sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir()
                                    if x.name not in SKIP_DIRS and not x.name.startswith(".")))
        return guard(go)

    @tool(return_direct=True)
    def finish(tests: list[TestItem], ruled_out: list[RuledOutItem] | None = None,
              trace: list[str] | None = None, summary: str = "") -> str:
        """Submit the derived test list: one entry per test you concluded is needed, grounded in code you read."""
        holder["tests"] = [t.model_dump() for t in (tests or [])]
        holder["ruled_out"] = [r.model_dump() for r in (ruled_out or [])]
        holder["trace"] = list(trace or [])
        holder["summary"] = summary if isinstance(summary, str) else str(summary)
        return f"finished: {len(holder['tests'])} test(s)"

    return [read_source, grep_source, list_source, finish]


def _walk(root: Path):
    import os
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
        yield d, dirs, files


def extract_tests(llm: LLM, text: str, e: dict, emit: Callable) -> dict:
    """Small models often answer in prose/tables instead of calling finish(). Convert that final answer into the
    structured test list with one structured-output call (retried + backed up by `llm.structured`)."""
    system = ("Convert a security reviewer's notes about ONE endpoint into JSON. Use only the OWASP API:2023 ids "
              "API1..API10 for api_category. Keep every file:line the notes cite as evidence. Do not invent tests.")
    user = f"Endpoint: {e['method']} {e['path']}\n\nReviewer notes:\n{text[:6000]}"
    out = llm.structured(TestsOut, [("system", system), ("user", user)], label="extract")
    parsed = out.get("parsed")
    if parsed is None:
        return {"tests": [], "ruled_out": [], "trace": [], "summary": ""}
    emit("extracted", tests=len(parsed.tests))
    return {"tests": [t.model_dump() for t in parsed.tests], "ruled_out": [r.model_dump() for r in parsed.ruled_out],
            "trace": list(parsed.trace), "summary": parsed.summary}


def review(root: Path, e: dict, loc: str, llm: LLM, max_actions: int, emit: Callable) -> dict:
    """Run the tool-using reviewer agent; return its raw finish() payload (tests/ruled_out/trace/summary).
    If the model answered in prose instead of calling finish(), extract the tests with a structured pass."""
    from langchain.agents import create_agent
    from langgraph.errors import GraphRecursionError

    holder: dict = {"tests": [], "ruled_out": [], "trace": [], "summary": "", "says": [], "last_finish_args": None}
    budget = {"left": max_actions}
    agent = create_agent(llm.models()[0], _tools(root, holder, budget), middleware=llm.agent_middleware(),
                         system_prompt=SYSTEM.format(catalog=owasp.catalog_brief(), max_actions=max_actions))
    task = (f"Endpoint: {e['method']} {e['path']}\nHandler is at: {loc or '(unknown — grep for the path)'}\n"
            f"Full URL (for context): {e.get('url') or '(unknown)'}\nReview it and decide what to test.")
    emit("agent_start", model=llm.name, endpoint=f"{e['method']} {e['path']}")

    def loop():
        try:
            for chunk in agent.stream({"messages": [{"role": "user", "content": task}]},
                                      {"recursion_limit": 2 * max_actions + 5}, stream_mode="updates"):
                for upd in chunk.values():
                    for m in (upd or {}).get("messages", []):
                        thinking = (getattr(m, "additional_kwargs", None) or {}).get("reasoning_content")
                        if thinking:
                            emit("thinking", text=" ".join(thinking.split())[:1500])
                        for c in getattr(m, "tool_calls", None) or []:
                            emit("tool_call", name=c["name"], args=c["args"])
                            if c["name"] == "finish":          # recovery source if the typed call still fails to validate
                                holder["last_finish_args"] = c["args"]
                        if m.type == "tool":
                            emit("tool_result", name=m.name, out=str(m.content)[:300])
                        elif m.type == "ai":
                            llm.track(None, m)                    # provider read from the message itself
                            if m.content:
                                holder["says"].append(str(m.content))
                                emit("agent_says", text=str(m.content)[:300])
        except GraphRecursionError:
            emit("agent_stopped", why="tool budget reached")
        except Exception as ex:                                  # both providers failed: report, keep what we have
            emit("agent_error", error=f"{type(ex).__name__}: {str(ex)[:300]}")

    worker = threading.Thread(target=loop, daemon=True)
    worker.start()
    worker.join()
    if not holder["tests"]:
        if holder["says"]:                                       # model answered in prose: extract the JSON
            emit("extracting", why="agent did not call finish(); converting its notes to structured tests")
            got = extract_tests(llm, "\n\n".join(holder["says"]), e, emit)
        elif holder["last_finish_args"]:                          # model called finish(), but the args didn't validate
            emit("extracting", why="finish() was called but its arguments did not validate; recovering from the raw call")
            got = extract_tests(llm, json.dumps(holder["last_finish_args"])[:6000], e, emit)
        else:
            got = None
        if got:
            for k in ("tests", "ruled_out", "trace", "summary"):
                holder[k] = got[k] or holder[k]
    return holder


# ---- orchestration --------------------------------------------------------------------------------------------

def acquire_session(root: Path, url: str | None, secrets: Secrets | None, run_id: str | None,
                    opts: Opts, emit: Callable) -> dict | None:
    """Reuse a prior login run's session.json, or log in now for a fresh one. None if neither is available
    (requests are then unauthenticated)."""
    if run_id:
        session = load_session(opts.runs_dir / run_id)
        emit("session", source=f"run {run_id}", captured=bool(session and session.get("auth_header_name")))
        return session
    if url and secrets:
        login = run_login(url, root, secrets, opts)
        emit("login", verdict=login["verdict"], reason=login["reason"])
        if login["verdict"] == "OK":
            return load_session(Path(login["artifacts"]))
        emit("session", source="login", captured=False, note=f"login {login['verdict']}: requests will be unauthenticated")
        return None
    emit("session", source="none", captured=False, note="no --run-id or --url/--user given: requests will be unauthenticated")
    return None


def plan_endpoint(root: Path, e: dict, llm: LLM, opts: Opts, session: dict | None, base: str,
                  reveal_token: bool, emit: Callable) -> dict:
    """Derive the test plan for ONE endpoint: review agent -> grounding -> payloads -> fire-ready requests.
    Returns the per-endpoint plan fields (no run_id/artifacts/session block — the caller adds those)."""
    loc = handler_loc(e)
    emit("endpoint", method=e["method"], path=e["path"], handler=loc, url=e.get("url"))
    raw = review(root, e, loc, llm, opts.max_actions, emit)
    tests = ground_tests(root, raw.get("tests") or [], handler_loc=loc)
    for t in tests:
        cat = owasp.category(t["api_category"])
        t["title"] = cat["title"]
        t["cwe"] = cat["cwe"]
        t["payloads"] = owasp.payloads_for(t["api_category"])
        t["requests"] = build_requests(e, session, base, t, reveal_token)
    emit("endpoint_done", endpoint=f"{e['method']} {e['path']}", tests=len(tests), ruled_out=len(raw.get("ruled_out") or []))
    return {"endpoint": f"{e['method']} {e['path']}", "method": e["method"], "path": e["path"], "url": e.get("url"),
            "handler_loc": loc, "trace": raw.get("trace") or [], "tests": tests,
            "ruled_out": raw.get("ruled_out") or [], "summary": raw.get("summary") or ""}


def run_plan(source, endpoint: str | None, opts: Opts | None = None, emit: Callable | None = None, *,
             url: str | None = None, secrets: Secrets | None = None, api_url: str | None = None,
             run_id: str | None = None, frontend_url: str | None = None, reveal_token: bool = False) -> dict:
    opts = opts or Opts()
    emit = emit or (lambda kind, **d: None)
    root = resolve_source(source, opts.ref, opts.interactive)
    if not root:
        raise ValueError("a --source tree is required for step 5")
    rep = find_endpoints(root, frontend_url or url, api_url, None, emit)

    if not endpoint:
        return {"need_endpoint": True, "endpoints": rep["endpoints"],
                "reason": "pass --endpoint \"METHOD /path\" (one of the endpoints above), or --top N to plan several"}
    method, path = parse_endpoint(endpoint)
    e = match_endpoint(rep, method, path)
    if not e:
        return {"need_endpoint": True, "endpoints": rep["endpoints"],
                "reason": f"no endpoint matches {endpoint!r}; pick one of the {len(rep['endpoints'])} above"}

    plan_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    out = opts.runs_dir / plan_id
    out.mkdir(parents=True, exist_ok=True)
    session = acquire_session(root, url, secrets, run_id, opts, emit)
    if session:
        (out / "session.json").write_text(json.dumps(session, indent=2))     # sensitive; runs/ is gitignored
    base = session_base(session, e, api_url, frontend_url or url)
    if reveal_token:
        emit("reveal_token", why="requests will carry the real captured token, not a placeholder (test env opt-in)")

    llm = (opts.llm or LLM(opts.provider, opts.model, emit)).ensure()
    p = plan_endpoint(root, e, llm, opts, session, base, reveal_token, emit)
    emit("plan_ready", tests=len(p["tests"]), ruled_out=len(p["ruled_out"]))

    plan = {
        **p, "run_id": plan_id, "base_host": base,
        "session": {"captured": bool(session and session.get("auth_header_name")),
                    "base_host": base, "auth_header_name": (session or {}).get("auth_header_name"),
                    "token_ref": "session.json (gitignored)" if session else None},
        "reveal_token": reveal_token, "standard": "OWASP API Security Top 10 (2023)", "artifacts": str(out),
        "budget": llm.budget(),   # tokens/cost this plan spent; ollama is local, cost is always 0
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    (out / "plan.md").write_text(render_markdown(plan))
    return plan


def run_plan_many(source, opts: Opts | None = None, emit: Callable | None = None, *, limit: int = 10,
                  url: str | None = None, secrets: Secrets | None = None, api_url: str | None = None,
                  run_id: str | None = None, frontend_url: str | None = None, reveal_token: bool = False) -> dict:
    """Automatically plan the first `limit` discovered endpoints (one login/session, shared across all of them)."""
    opts = opts or Opts()
    emit = emit or (lambda kind, **d: None)
    root = resolve_source(source, opts.ref, opts.interactive)
    if not root:
        raise ValueError("a --source tree is required for step 5")
    rep = find_endpoints(root, frontend_url or url, api_url, None, emit)
    eps = rep["endpoints"][:max(1, limit)]
    if not eps:
        return {"need_endpoint": True, "endpoints": [], "reason": "no endpoints were found in this source"}

    plan_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    out = opts.runs_dir / plan_id
    out.mkdir(parents=True, exist_ok=True)
    session = acquire_session(root, url, secrets, run_id, opts, emit)
    if session:
        (out / "session.json").write_text(json.dumps(session, indent=2))     # sensitive; runs/ is gitignored
    if reveal_token:
        emit("reveal_token", why="requests will carry the real captured token, not a placeholder (test env opt-in)")

    llm = (opts.llm or LLM(opts.provider, opts.model, emit)).ensure()
    results = []
    for i, e in enumerate(eps, 1):
        emit("endpoint_start", n=i, of=len(eps), endpoint=f"{e['method']} {e['path']}")
        base = session_base(session, e, api_url, frontend_url or url)
        results.append(plan_endpoint(root, e, llm, opts, session, base, reveal_token, emit))

    batch = {
        "run_id": plan_id, "standard": "OWASP API Security Top 10 (2023)", "reveal_token": reveal_token,
        "session": {"captured": bool(session and session.get("auth_header_name")),
                    "auth_header_name": (session or {}).get("auth_header_name"),
                    "token_ref": "session.json (gitignored)" if session else None},
        "count": len(results), "endpoints": results, "artifacts": str(out),
        "budget": llm.budget(),   # tokens/cost across the whole batch; ollama is local, cost is always 0
    }
    emit("batch_ready", endpoints=len(results), tests=sum(len(p["tests"]) for p in results))
    (out / "plan.json").write_text(json.dumps(batch, indent=2))
    (out / "plan.md").write_text(render_markdown_batch(batch))
    return batch


# ---- report ---------------------------------------------------------------------------------------------------

def render_markdown(plan: dict) -> str:
    L = [f"# OWASP API test plan — `{plan['endpoint']}`", ""]
    if plan.get("reveal_token"):
        L += ["> ⚠️ **LIVE TOKEN** — the requests below carry the real, captured access token, not a placeholder. "
              "Do not share this file outside the test environment it was generated for.", ""]
    L += [f"**Standard:** {plan['standard']}  ", f"**URL:** `{plan['url'] or '(unknown host)'}`  ",
          f"**Handler:** `{plan['handler_loc'] or '(unknown)'}`  ",
          f"**Session:** {'captured at login — ' + (plan['session']['auth_header_name'] or 'cookies') if plan['session']['captured'] else 'none (requests are unauthenticated)'}  ",
          ""]
    if plan["summary"]:
        L += ["> " + plan["summary"], ""]
    if plan["trace"]:
        L += ["## Input → sink trace", ""] + [f"- {s}" for s in plan["trace"]] + [""]
    L += ["## 5. Test plan & payloads", ""]
    if not plan["tests"]:
        L += ["_No tests were grounded in the code._", ""]
    for i, t in enumerate(plan["tests"], 1):
        L += [f"### {i}. {t['name']} — {t['api_category']} {t['title']}",
              f"*CWE: {', '.join(t['cwe'])}*", "",
              f"**Why:** {t.get('why', '')}", f"**Evidence:** {', '.join(f'`{e}`' for e in t.get('evidence', []))}", ""]
        if t.get("steps"):
            L += ["**Steps:**"] + [f"{j}. {s}" for j, s in enumerate(t["steps"], 1)] + [""]
        L += ["**Fire-ready requests:**", ""]
        for r in t.get("requests", []):
            L += [f"- `{r['payload']}` — {r['note']}", "", "  ```bash", "  " + r["curl"], "  ```", ""]
    if plan["ruled_out"]:
        L += ["## Ruled out", ""] + [f"- **{r.get('category', '?')}**: {r.get('reason', '')}" for r in plan["ruled_out"]] + [""]
    token_note = ("the real token is embedded above (reveal-token was on)" if plan.get("reveal_token") else
                 "the real token is in the gitignored `session.json`; requests show `{{ACCESS_TOKEN}}`")
    L += ["---", f"_Plan only — no requests were sent. {token_note}._"]
    return "\n".join(L)


def render_markdown_batch(batch: dict) -> str:
    """One combined report for --top N: an index, then each endpoint's section (reusing render_markdown)."""
    sess = batch["session"]
    L = [f"# OWASP API test plan — {batch['count']} endpoint(s)", "",
         f"**Standard:** {batch['standard']}  ",
         f"**Session:** {'captured at login — ' + (sess['auth_header_name'] or 'cookies') if sess['captured'] else 'none (requests are unauthenticated)'}  ",
         ""]
    if batch.get("reveal_token"):
        L += ["> ⚠️ **LIVE TOKEN** — every request below carries the real, captured access token, not a placeholder. "
              "Do not share this file outside the test environment it was generated for.", ""]
    L += ["## Endpoints", ""]
    L += [f"{i}. `{p['endpoint']}` — {len(p['tests'])} test(s)" + (f", {len(p['ruled_out'])} ruled out" if p["ruled_out"] else "")
         for i, p in enumerate(batch["endpoints"], 1)]
    L += [""]
    for i, p in enumerate(batch["endpoints"], 1):
        sub = {**p, "session": sess, "reveal_token": batch.get("reveal_token"), "standard": batch["standard"]}
        body = render_markdown(sub).split("\n")
        if body and body[0].startswith("# OWASP"):            # drop the nested top-level title; keep our own index
            body = body[2:] if len(body) > 1 and body[1] == "" else body[1:]
        L += ["---", "", f"# {i}. `{p['endpoint']}`", ""] + body + [""]
    return "\n".join(L)
