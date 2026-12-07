"""Playwright session + LangChain tools for the login agent.

Credentials never reach the LLM: the agent types placeholders ({{USERNAME}}, {{PASSWORD}}),
`Secrets.fill` swaps in the real values at the last moment, and `Secrets.redact` scrubs every tool output and log.
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit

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

# request headers that carry an auth token we can replay (lowercased, as Playwright reports them)
AUTH_HEADER_NAME = {"authorization": "Authorization", "x-auth-token": "X-Auth-Token", "x-access-token": "X-Access-Token",
                    "x-api-key": "X-Api-Key", "x-authorization": "X-Authorization"}
AUTH_HEADERS = tuple(AUTH_HEADER_NAME)


# Only username/email + password logins are supported. These end a login attempt as BLOCKED (cancelled):
CAPTCHA = ('iframe[src*="recaptcha/api2/anchor"], iframe[src*="recaptcha/api2/bframe"], iframe[src*="hcaptcha.com"], '
           'iframe[src*="challenges.cloudflare.com"], .g-recaptcha, .h-captcha, .cf-turnstile, img[alt*="captcha" i], '
           'input[name*="captcha" i], input[id*="captcha" i]')
OTP_INPUT = 'input[autocomplete="one-time-code"], input[name*="otp" i], input[id*="otp" i], input[name*="totp" i], input[name*="mfa" i]'
CODE_INPUT = ('input[inputmode="numeric"], input[maxlength="4"], input[maxlength="6"], input[maxlength="8"], '
              'input[name*="code" i], input[id*="code" i], input[placeholder*="code" i]')
OTP_TEXT = re.compile(r"(?i)\b(one[- ]time (?:pass)?code|verification code|enter (?:the )?(?:\d-digit )?code|otp|2fa|two[- ](?:factor|step)|"
                      r"authenticator app|sms code|security code|multi[- ]factor)\b")
IDP_HOST = re.compile(r"(?i)login\.microsoftonline|accounts\.google|okta|auth0|onelogin|pingidentity|amazoncognito|"
                      r"/realms/|/adfs/|/saml|/oauth2?/authorize|/protocol/openid-connect|uaepass|login\.gov")
SSO_TEXT = re.compile(r"(?i)\b(sign in with|log ?in with|continue with|single sign[- ]on|\bsso\b)")
# single-session apps: "you are logged in elsewhere / please log in again" -> log in again
RELOGIN = re.compile(r"(?i)(already (?:logged|signed) in|logged in (?:on|from|elsewhere)|another (?:device|session|browser|location)|"
                     r"session (?:has )?(?:expired|ended|terminated|replaced|timed out)|(?:log|sign) ?in again|re-?login|"
                     r"concurrent (?:login|session)|active session)")


class Secrets:
    def __init__(self, username: str, password: str):
        self.values = {"USERNAME": username, "PASSWORD": password}

    @property
    def placeholders(self) -> list[str]:
        return [f"{{{{{k}}}}}" for k in self.values]

    def fill(self, text: str) -> str:
        def sub(m):
            k = m.group(1)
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

    def __init__(self, browser: Browser, secrets: Secrets, http_credentials: dict | None = None,
                 on_submit: Callable[[], bool] | None = None):
        self.secrets = secrets
        self.on_submit = on_submit or (lambda: True)     # counts login submits; False = attempt limit reached
        self.armed = False                               # a password was typed and not yet submitted
        self.context = browser.new_context(http_credentials=http_credentials, ignore_https_errors=True)
        self.page = self.context.new_page()
        self.network: list[dict] = []
        self.trace: list[dict] = []
        self.before: tuple[set, set] | None = None   # storage right before the password was typed
        self.submit_mark = 0                          # network index at that moment
        self.last_status: int | None = None
        self.claim: dict | None = None                # what the agent said in finish(); never trusted alone
        self.pending: dict = {}                       # in-flight document/xhr/fetch requests -> start time
        self.auth: dict | None = None                 # captured auth for replay: {header, value, scheme, host}
        self.api_hosts: set[str] = set()              # origins of authenticated xhr/fetch calls (API base candidates)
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
                if rt in ("xhr", "fetch"):
                    self._capture_auth(r.request)
        except PWError:
            pass

    def _capture_auth(self, req):
        """Record the auth header and API host from an authenticated API call, so step 5 can replay requests.
        The token is a bearer/session value (not the user's password); it is persisted only to the gitignored run dir."""
        try:
            headers = req.headers or {}                                   # lowercased names in Playwright
        except PWError:
            return
        o = urlsplit(req.url)
        host = f"{o.scheme}://{o.netloc}" if o.scheme and o.netloc else None
        if host and any(headers.get(h) for h in AUTH_HEADERS):
            self.api_hosts.add(host)
        if self.auth is not None:
            return
        for name in AUTH_HEADERS:
            v = headers.get(name)
            if not v:
                continue
            scheme = v.split(" ", 1)[0] if name == "authorization" and " " in v else ""
            self.auth = {"header": AUTH_HEADER_NAME[name], "value": v, "scheme": scheme, "host": host}
            return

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
        try:
            resp = self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
        except PWError:                                 # slow page or one-off network glitch: one retry
            resp = self.page.goto(url, wait_until="domcontentloaded", timeout=45000)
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
            self.before, self.submit_mark, self.armed = self.storage(), len(self.network), True
        self.act(loc, {"action": "fill", "text": text}, lambda el: el.fill(self.secrets.fill(text), timeout=5000))
        return "ok"

    def select(self, loc: dict, option: str) -> str:
        self.act(loc, {"action": "select", "text": option},
                 lambda el: el.select_option(label=self.secrets.fill(option), timeout=5000))
        return "ok"

    def submitting(self):
        """A click/press after typing the password is a login attempt: counted, and refused past the limit."""
        if self.armed:
            if not self.on_submit():
                raise ValueError("login attempt limit reached: no more submits allowed")
            self.armed = False

    def click(self, loc: dict) -> str:
        self.submitting()
        self.act(loc, {"action": "click"}, lambda el: el.click(timeout=5000))
        self.settle()
        return f"ok: url={self.page.url}"

    def press(self, loc: dict, key: str) -> str:
        if key.lower() in ("enter", "return"):
            self.submitting()
        self.act(loc, {"action": "press", "key": key}, lambda el: el.press(key, timeout=5000))
        self.settle()
        return f"ok: url={self.page.url}"

    def blocked(self, target_url: str) -> str | None:
        """Why this page cannot be logged into with username/email + password, or None."""
        p = self.page
        try:
            cap = p.locator(CAPTCHA)
            if any(cap.nth(i).is_visible() for i in range(min(cap.count(), 5))):
                return "CAPTCHA on the login page"
            visible = lambda sel: (lambda l: any(l.nth(i).is_visible() for i in range(min(l.count(), 5))))(p.locator(sel))
            if visible(OTP_INPUT) or (self.before is not None and not self.password_visible()
                                      and OTP_TEXT.search(self.visible_text()) and visible(CODE_INPUT)):
                return "one-time code (OTP / 2FA) required"
        except PWError:
            return None
        here, there = urlsplit(p.url), urlsplit(target_url)
        if here.netloc and here.netloc != there.netloc and IDP_HOST.search(p.url):
            return f"SSO login (redirected to {here.netloc})"
        if self.before is None and not self.password_visible() and SSO_TEXT.search(self.visible_text()):
            pwd_later = p.locator("input[type=email], input[type=text]").count()
            if not pwd_later:
                return "SSO-only login (no username/password form)"
        return None

    def relogin_message(self) -> str | None:
        m = RELOGIN.search(self.visible_text())
        return m.group(0) if m else None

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
