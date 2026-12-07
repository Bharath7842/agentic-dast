"""Playwright session + LangChain tools for the login agent.

Credentials never reach the LLM: the agent types placeholders ({{USERNAME}}, {{PASSWORD}}, {{OTP}}, {{<FIELD>}}),
`Secrets.fill` swaps in the real values at the last moment, and `Secrets.redact` scrubs every tool output and log.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import queue
import re
import struct
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from urllib.parse import urljoin

from langchain_core.tools import tool
from playwright.sync_api import Browser, Error as PWError, Locator, TimeoutError as PWTimeout

BY = ("testid", "label", "placeholder", "role", "text", "css", "ref")
REF = re.compile(r"\be\d+\b")
ELEMENT_INFO = """e => ({tag: e.tagName.toLowerCase(), id: e.id, name: e.getAttribute('name'), testid: e.getAttribute('data-testid'),
  fcn: e.getAttribute('formcontrolname'), ph: e.getAttribute('placeholder'), aria: e.getAttribute('aria-label'),
  type: (e.getAttribute('type') || '').toLowerCase(), role: e.getAttribute('role'),
  text: (e.innerText || e.value || '').trim().replace(/\\s+/g, ' ').slice(0, 60)})"""


def q(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"')
PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def totp(secret: str, step: int = 30, digits: int = 6) -> str:
    """RFC 6238 code for an authenticator-app secret (base32)."""
    s = secret.replace(" ", "").upper()
    key = base64.b32decode(s + "=" * (-len(s) % 8))
    h = hmac.new(key, struct.pack(">Q", int(time.time()) // step), hashlib.sha1).digest()
    o = h[-1] & 0x0F
    return str((struct.unpack(">I", h[o:o + 4])[0] & 0x7FFFFFFF) % 10 ** digits).zfill(digits)


class Secrets:
    def __init__(self, username: str, password: str, fields: dict[str, str] | None = None, totp_secret: str | None = None):
        self.values = {"USERNAME": username, "PASSWORD": password}
        self.values.update({k.upper(): v for k, v in (fields or {}).items()})
        self.totp_secret = totp_secret

    @property
    def placeholders(self) -> list[str]:
        return [f"{{{{{k}}}}}" for k in self.values] + (["{{OTP}}"] if self.totp_secret else [])

    def fill(self, text: str) -> str:
        def sub(m):
            k = m.group(1)
            if k == "OTP" and self.totp_secret:
                return totp(self.totp_secret)
            if k not in self.values:
                raise ValueError(f"unknown placeholder {{{{{k}}}}}; use one of {', '.join(self.placeholders)}")
            return self.values[k]
        return PLACEHOLDER.sub(sub, text)

    def redact(self, text: str) -> str:
        for k, v in sorted(self.values.items(), key=lambda kv: -len(kv[1])):
            if len(v) >= 3:
                text = text.replace(v, f"{{{{{k}}}}}")
        return text

    def redact_obj(self, obj):
        return json.loads(self.redact(json.dumps(obj, default=str)))


class Session:
    """One browser context: page, network log, and a replayable trace of the actions that succeeded."""

    def __init__(self, browser: Browser, secrets: Secrets, http_credentials: dict | None = None):
        self.secrets = secrets
        self.context = browser.new_context(http_credentials=http_credentials, ignore_https_errors=True)
        self.page = self.context.new_page()
        self.network: list[dict] = []
        self.trace: list[dict] = []
        self.before: tuple[set, set] | None = None   # storage right before the password was typed
        self.submit_mark = 0                          # network index at that moment
        self.last_status: int | None = None
        self.claim: dict | None = None                # what the agent said in finish(); never trusted alone
        self.pending: dict = {}                       # in-flight document/xhr/fetch requests -> start time
        self.context.on("response", self._on_response)
        self.context.on("request", self._on_request)
        self.context.on("requestfinished", self._on_done)
        self.context.on("requestfailed", self._on_done)

    def _on_request(self, req):
        if req.resource_type in ("document", "xhr", "fetch"):
            self.pending[req] = time.time()

    def _on_done(self, req):
        self.pending.pop(req, None)

    def _on_response(self, r):
        try:
            rt = r.request.resource_type
            if rt in ("document", "xhr", "fetch"):
                self.network.append({"method": r.request.method, "url": self.secrets.redact(r.url), "status": r.status, "type": rt})
        except PWError:
            pass

    def close(self):
        try:
            self.context.close()
        except PWError:
            pass

    # ---- actions (each successful one is recorded in the trace) ---------------------------------------------
    def settle(self, timeout: float = 15.0, quiet: float = 0.5):
        """Wait until no page request is in flight and the URL is unchanged for `quiet` seconds.
        (Playwright's networkidle is useless after a click: the page has already loaded, but the login call is slow.)"""
        try:
            self.page.wait_for_load_state("load", timeout=timeout * 1000)
        except PWTimeout:
            pass
        end, url, since = time.time() + timeout, self.page.url, time.time()
        while time.time() < end:
            self.page.wait_for_timeout(100)               # pumps Playwright events (time.sleep would not)
            now = time.time()
            busy = any(now - t0 < 10 for t0 in self.pending.values())   # ignore long-polls / streams
            if busy or self.page.url != url:
                url, since = self.page.url, now
            elif now - since >= quiet:
                return

    def goto(self, url: str) -> str:
        url = urljoin(self.page.url if self.page.url.startswith("http") else url, url)
        resp = self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
        self.last_status = resp.status if resp else None
        self.settle()
        self.trace.append({"action": "goto", "url": url})
        return f"ok: status={self.last_status} url={self.page.url}"

    def locate(self, loc: dict, timeout: int = 3000) -> Locator:
        by, v, p = loc.get("by"), loc.get("value", ""), self.page
        if by not in BY:
            raise ValueError(f"locator 'by' must be one of {', '.join(BY)}")
        l = {"testid": lambda: p.get_by_test_id(v), "label": lambda: p.get_by_label(v), "placeholder": lambda: p.get_by_placeholder(v),
             "role": lambda: p.get_by_role(loc.get("role") or "button", name=v), "text": lambda: p.get_by_text(v),
             "css": lambda: p.locator(v), "ref": lambda: p.locator(f"aria-ref={v}")}[by]()
        try:
            l.first.wait_for(state="attached", timeout=timeout)
        except PWTimeout:
            raise LookupError(f"no element matches {loc}")
        for i in range(min(l.count(), 10)):
            if l.nth(i).is_visible():
                return l.nth(i)
        raise LookupError(f"only hidden elements match {loc}")

    def find(self, locators: list[dict]) -> dict | None:
        """First locator (most stable first) that resolves to a visible element."""
        for i, loc in enumerate(locators):
            try:
                self.locate(loc, timeout=3000 if i == 0 else 800)
                return loc
            except (LookupError, ValueError, PWError):
                continue
        return None

    def stable(self, el: Locator, loc: dict) -> dict:
        """Snapshot refs (e12) die with the page. Record a locator that finds the same element on a fresh load."""
        if loc.get("by") != "ref":
            return loc
        i = el.evaluate(ELEMENT_INFO)
        c = []
        if i["testid"]:
            c.append({"by": "testid", "value": i["testid"]})
        if i["id"] and re.fullmatch(r"[A-Za-z][\w-]*", i["id"]):
            c.append({"by": "css", "value": f"#{i['id']}"})
        for k, attr in (("name", "name"), ("fcn", "formcontrolname")):
            if i[k]:
                c.append({"by": "css", "value": f'{i["tag"]}[{attr}="{q(i[k])}"]'})
        if i["ph"]:
            c.append({"by": "placeholder", "value": i["ph"]})
        if i["aria"]:
            c.append({"by": "label", "value": i["aria"]})
        if i["text"] and (i["tag"] in ("button", "a") or i["role"] in ("button", "link") or i["type"] in ("submit", "button")):
            c.append({"by": "role", "role": "link" if i["tag"] == "a" else "button", "value": i["text"]})
        if i["type"] == "password":
            c.append({"by": "css", "value": 'input[type="password"]'})
        if i["type"] == "submit":
            c.append({"by": "css", "value": '[type="submit"]'})
        handle = el.element_handle()
        for cand in c:
            try:
                if self.locate(cand, timeout=300).evaluate("(a, b) => a === b", handle):
                    return cand
            except (LookupError, PWError):
                continue
        return loc                                    # not replayable; replay reports it

    def act(self, loc: dict, step: dict, fn) -> Locator:
        el = self.locate(loc)
        step["locator"] = self.stable(el, loc)
        fn(el)
        self.trace.append(step)
        return el

    def fill(self, loc: dict, text: str) -> str:
        if "{{PASSWORD}}" in text:
            self.before, self.submit_mark = self.storage(), len(self.network)
        self.act(loc, {"action": "fill", "text": text}, lambda el: el.fill(self.secrets.fill(text), timeout=5000))
        return "ok"

    def select(self, loc: dict, option: str) -> str:
        self.act(loc, {"action": "select", "text": option},
                 lambda el: el.select_option(label=self.secrets.fill(option), timeout=5000))
        return "ok"

    def click(self, loc: dict) -> str:
        self.act(loc, {"action": "click"}, lambda el: el.click(timeout=5000))
        self.settle()
        return f"ok: url={self.page.url}"

    def press(self, loc: dict, key: str) -> str:
        self.act(loc, {"action": "press", "key": key}, lambda el: el.press(key, timeout=5000))
        self.settle()
        return f"ok: url={self.page.url}"

    def replay(self, steps: list[dict]) -> str | None:
        """Run a recorded trace; returns the error that stopped it, if any."""
        for st in steps:
            try:
                a = st["action"]
                if a == "goto":
                    self.goto(st["url"])
                elif a in ("fill", "select"):
                    getattr(self, a)(st["locator"], st["text"])
                elif a == "click":
                    self.click(st["locator"])
                elif a == "press":
                    self.press(st["locator"], st["key"])
            except (LookupError, ValueError, PWError) as e:
                return f"{st['action']}: {e}"
        return None

    # ---- observations ---------------------------------------------------------------------------------------
    def snapshot(self, limit: int = 6000) -> str:
        try:
            aria = self.page.locator("body").aria_snapshot(mode="ai", timeout=5000)   # elements carry [ref=eN]
        except PWError as e:
            aria = f"(no accessibility snapshot: {e})"
        return self.secrets.redact(f"URL: {self.page.url}\nTITLE: {self.page.title()}\n{aria}")[:limit]

    def storage(self) -> tuple[set, set]:
        """(cookie name=value pairs, local/sessionStorage key=value pairs) for the current page."""
        cookies = {f"{c['name']}={c['value'][:64]}" for c in self.context.cookies()}
        try:
            keys = self.page.evaluate(
                "() => [localStorage, sessionStorage].flatMap(s => Object.keys(s).map(k => k + '=' + String(s.getItem(k)).slice(0, 64)))")
        except PWError:
            keys = []
        return cookies, set(keys)

    def password_visible(self) -> bool:
        l = self.page.locator("input[type=password]")
        try:
            return any(l.nth(i).is_visible() for i in range(min(l.count(), 5)))
        except PWError:
            return False

    def visible_text(self) -> str:
        try:
            return self.page.inner_text("body", timeout=3000)[:20000]
        except PWError:
            return ""


class Owner:
    """Runs browser calls on the thread that owns Playwright. LangGraph executes sync tools in worker threads,
    and Playwright's sync API only works on the thread that started it."""

    def __init__(self):
        self.thread = threading.current_thread()
        self.q: queue.Queue = queue.Queue()

    def call(self, fn, *a):
        if threading.current_thread() is self.thread:
            return fn(*a)
        f: Future = Future()
        self.q.put((fn, a, f))
        return f.result()

    def serve_until(self, worker: threading.Thread):
        while worker.is_alive() or not self.q.empty():
            try:
                fn, a, f = self.q.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                f.set_result(fn(*a))
            except BaseException as e:
                f.set_exception(e)


def make_tools(s: Session, source_dir: Path | None, max_actions: int, owner: Owner) -> list:
    """LangChain tools bound to one session. Errors come back as text so the model can correct itself."""
    budget = {"left": max_actions}

    def run(fn, *a) -> str:
        if budget["left"] <= 0:
            return "error: action budget used up; call finish now"
        budget["left"] -= 1
        try:
            return s.secrets.redact(str(owner.call(fn, *a)))
        except (LookupError, ValueError, PWError) as e:
            return "error: " + s.secrets.redact(str(e).splitlines()[0][:300])

    @tool
    def goto(url: str) -> str:
        """Open a URL (absolute, or a path relative to the current page)."""
        return run(s.goto, url)

    @tool
    def snapshot() -> str:
        """Accessibility tree of the current page (roles, names, field values) plus URL and title."""
        return owner.call(s.snapshot)

    def ref(r: str, other: str = "") -> tuple[dict | None, str]:
        """Small models sometimes swap arguments or wrap the id ("[ref=e5]"): accept what is unambiguous."""
        if "{{" in r and REF.fullmatch(other.strip()):
            r, other = other, r
        m = REF.search(r)
        return ({"by": "ref", "value": m.group(0)} if m else None), other

    def bad_ref(r: str) -> str:
        return f"error: '{r}' is not a ref. Use the [ref=eN] id of the element from snapshot(), e.g. ref=\"e12\""

    def after(out: str) -> str:
        return out if out.startswith("error") else out + "\n" + owner.call(s.snapshot, 3500)

    @tool
    def fill(ref_id: str, text: str) -> str:
        """Type text into the field with this snapshot ref id (e.g. e12). For secrets type the placeholders,
        e.g. text="{{USERNAME}}" or text="{{PASSWORD}}"."""
        loc, text = ref(ref_id, text)
        return run(s.fill, loc, text) if loc else bad_ref(ref_id)

    @tool
    def select(ref_id: str, option: str) -> str:
        """Choose an option (by its visible label) in the dropdown with this snapshot ref id."""
        loc, option = ref(ref_id, option)
        return run(s.select, loc, option) if loc else bad_ref(ref_id)

    @tool
    def click(ref_id: str) -> str:
        """Click the element with this snapshot ref id. Returns the page snapshot afterwards."""
        loc, _ = ref(ref_id)
        return after(run(s.click, loc)) if loc else bad_ref(ref_id)

    @tool
    def press(ref_id: str, key: str) -> str:
        """Press a key (e.g. Enter) in the element with this snapshot ref id. Returns the page snapshot afterwards."""
        loc, key = ref(ref_id, key)
        return after(run(s.press, loc, key)) if loc else bad_ref(ref_id)

    @tool
    def read_source(file: str, line: int) -> str:
        """Show the application source around file:line (paths as given in the hints)."""
        if not source_dir:
            return "error: no source code was provided"
        root = source_dir.resolve()
        p = (root / file).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            return "error: no such file in the source tree"
        lines = p.read_text(errors="replace").splitlines()
        lo = max(0, line - 26)
        return s.secrets.redact("\n".join(f"{i + 1}: {t}" for i, t in enumerate(lines[lo:line + 25], lo)))

    @tool(return_direct=True)
    def finish(status: str, reason: str) -> str:
        """End the task. status = logged_in | failed | blocked (CAPTCHA, SMS/email code, or SSO-only login)."""
        s.claim = {"status": status, "reason": reason}
        return f"finished: {status}"

    return [snapshot, goto, fill, select, click, press, read_source, finish]
