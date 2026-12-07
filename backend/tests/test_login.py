"""Fast path + verification + redaction, against a tiny form-login app (no LLM needed)."""

import json
import secrets as rnd
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import pytest

from agentic_dast.browser import Secrets
from agentic_dast.login import Opts, run_login

USER, PASSWORD = "alice@example.com", "S3cret-Pass!"
FORM = """<!doctype html><html><body><h1>Sign in</h1>{err}
<form action="/login" method="post">
  <label for="email">Email</label><input id="email" name="email" type="email">
  <label for="pw">Password</label><input id="pw" name="password" type="password" minlength="8">
  <button type="submit">Log in</button>
</form></body></html>"""


class App(BaseHTTPRequestHandler):
    sessions: set = set()
    mode = {"captcha": False, "otp": False, "relogin_once": False}
    posts = []

    def log_message(self, *a):
        pass

    def send(self, code, body="", headers=()):
        self.send_response(code)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        sid = (self.headers.get("Cookie") or "").removeprefix("sid=")
        if self.path.startswith("/home"):
            if sid in self.sessions:
                return self.send(200, "<h1>Dashboard</h1><p>Welcome back</p>")
            return self.send(302, headers=[("Location", "/login")])
        extra = '<div class="g-recaptcha" style="width:300px;height:80px">captcha</div>' if self.mode["captcha"] else ""
        self.send(200, FORM.format(err=extra))

    def do_POST(self):
        f = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
        self.posts.append(f.get("password", [""])[0])
        if f.get("email") == [USER] and f.get("password") == [PASSWORD] and self.mode["otp"]:
            return self.send(200, '<h1>Verify</h1><p>Enter the 6-digit verification code</p><input name="otp" autocomplete="one-time-code">')
        if f.get("email") == [USER] and f.get("password") == [PASSWORD] and self.mode["relogin_once"]:
            self.mode["relogin_once"] = False
            return self.send(200, FORM.format(err="<p>You are already logged in on another device. Please log in again.</p>"))
        if f.get("email") == [USER] and f.get("password") == [PASSWORD]:
            sid = rnd.token_hex(8)
            self.sessions.add(sid)
            return self.send(302, headers=[("Location", "/home"), ("Set-Cookie", f"sid={sid}; HttpOnly; Path=/")])
        self.send(200, FORM.format(err='<p class="error">Invalid username or password</p>'))


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), App)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    src = tmp_path_factory.mktemp("src")
    (src / "templates").mkdir()
    (src / "templates" / "login.html").write_text(FORM.format(err=""))
    (src / "routes.py").write_text('app.post("/login")\nreturn redirect("/home")\n')
    yield f"http://127.0.0.1:{srv.server_port}/login", src
    srv.shutdown()


def run(site, tmp_path, password):
    url, src = site
    return run_login(url, src, Secrets(USER, password), Opts(runs_dir=tmp_path))


def test_login_ok_with_fast_path(site, tmp_path):
    res = run(site, tmp_path, PASSWORD)
    assert res["verdict"] == "OK", res["reason"]
    assert res["how"] == "fast-path"
    assert res["landed"].endswith("/home")
    assert res["signals"]["new_cookies"] == ["sid"]
    assert "new cookies sid" in res["reason"]
    assert res["signals"]["protected"] is True
    steps = res["recipe"]["steps"]
    assert [s["action"] for s in steps] == ["goto", "fill", "fill", "click"]
    assert {s.get("text") for s in steps} >= {"{{USERNAME}}", "{{PASSWORD}}"}


def test_wrong_password_fails(site, tmp_path):
    res = run(site, tmp_path, "Wrong-Pass-1")
    assert res["verdict"] == "FAILED"
    assert "Invalid username or password" in res["reason"]


def test_secrets_never_written(site, tmp_path):
    res = run(site, tmp_path, PASSWORD)
    for f in Path(res["artifacts"]).glob("*.json"):
        text = f.read_text()
        assert PASSWORD not in text, f.name
        if f.name != "storage_state.json":           # the session file holds cookies, not the typed values
            assert USER not in text, f.name
    assert PASSWORD not in json.dumps(res)


def test_git_source_clone_update_and_ref(tmp_path, monkeypatch):
    import subprocess
    import agentic_dast.login as login
    monkeypatch.setattr(login, "REPOS_DIR", tmp_path / "repos")
    repo = tmp_path / "upstream"
    git = lambda *a: subprocess.run([*login.GIT, "-C", str(repo), *a], check=True, capture_output=True)
    repo.mkdir()
    git("init", "-q", "-b", "main")
    (repo / "login.html").write_text(FORM.format(err=""))
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "v1")
    url = f"file://{repo}"

    d = login.resolve_source(url)
    assert d.parent == tmp_path / "repos" and d.name.startswith("upstream-")
    assert login.login_map(d)["candidates"][0]["file"] == "login.html"

    (repo / "routes.py").write_text('return redirect("/home")\n')
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "v2")
    git("branch", "old", "HEAD~1")
    assert login.resolve_source(url) == d and (d / "routes.py").exists()          # same folder, updated
    login.resolve_source(url, ref="old")
    assert not (d / "routes.py").exists()                                         # branch checkout, leftovers cleaned
    with pytest.raises(ValueError):
        login.resolve_source(url, ref="no-such-branch")



def test_reachability_up_and_down(site):
    from agentic_dast.scan import reach
    up = reach(site[0], "frontend")
    assert up["ok"] and up["status"] == 200
    down = reach("http://127.0.0.1:9", "frontend", timeout=2)
    assert not down["ok"] and down["error"]


def test_endpoints_from_code_without_spec_then_with_spec(tmp_path):
    from agentic_dast.scan import find_endpoints
    (tmp_path / "app.py").write_text('@app.post("/api/orders")\ndef create(): ...\n\n@app.get("/api/orders/<int:order_id>")\ndef one(order_id): ...\n')
    (tmp_path / "client.js").write_text("const API = 'http://localhost:5000';\nfetch(`${API}/api/orders`, { method: 'POST' });\n")
    rep = find_endpoints(tmp_path)
    got = {(e["method"], e["path"], e["found_in"]) for e in rep["endpoints"]}
    assert ("POST", "/api/orders", "server+client") in got
    assert ("GET", "/api/orders/{order_id}", "server") in got
    assert not rep["spec_files"]

    (tmp_path / "openapi.yaml").write_text("openapi: 3.0.0\npaths:\n  /api/orders:\n    post: {}\n  /api/health:\n    get: {}\n")
    got = {(e["method"], e["path"], e["found_in"]) for e in find_endpoints(tmp_path)["endpoints"]}
    assert ("POST", "/api/orders", "server+client+spec") in got and ("GET", "/api/health", "spec") in got


def test_llm_answers_are_line_verified():
    from types import SimpleNamespace as E
    from agentic_dast.scan import verify
    lines = ['int main() {', '  if (strcmp(uri, "/api/health") == 0) {', '    ok();', '  }']
    assert verify(E(path="/api/health", line=2, quote='strcmp(uri, "/api/health")'), lines) == 2
    assert verify(E(path="/api/health", line=40, quote='strcmp(uri, "/api/health")'), lines) == 2   # wrong line, quote found
    assert verify(E(path="/api/admin/users", line=2, quote="x"), lines) is None                     # made up: dropped
    assert verify(E(path="/{id}", line=2, quote="x"), lines) is None                                # nothing to check


def test_learned_rules_apply_without_llm_and_any_is_folded(tmp_path, monkeypatch):
    import json
    import agentic_dast.scan as scan
    rules = tmp_path / "learned.json"
    rules.write_text(json.dumps([{"regex": r"strcmp\(uri, \"(?P<path>[^\"]+)\"\)", "exts": [".c"], "learned_from": "x"}]))
    monkeypatch.setattr(scan, "RULES_FILE", rules)
    src = tmp_path / "svc"
    (src / "c").mkdir(parents=True)
    (src / "c" / "server.c").write_text('if (strcmp(uri, "/api/health") == 0) {}\nif (strcmp(uri, "/api/items") == 0) {}\n')
    (src / "web").mkdir()
    (src / "web" / "app.py").write_text('@app.get("/api/items")\ndef items(): ...\n\napp.run(port=5001)\n')
    eps = {(e["method"], e["url"], e["found_in"]) for e in scan.find_endpoints(src)["endpoints"]}
    assert ("ANY", "/api/health", "rule") in eps                                   # no port in c/: no host guessed
    assert ("GET", "http://localhost:5001/api/items", "server+rule") in eps        # ANY folded into GET; port of its own service
    assert not any(m == "ANY" and "items" in u for m, u, _ in eps)


def test_folder_routers_pages_and_api_routes(tmp_path):
    from agentic_dast.pages import find_pages
    from agentic_dast.scan import find_endpoints
    files = {
        "web/next.config.js": "module.exports = {}",
        "web/app/page.tsx": "export default function Home() {}",
        "web/app/(marketing)/about/page.tsx": "export default function About() {}",
        "web/app/users/[id]/page.tsx": "export default function User() {}",
        "web/app/api/scans/route.ts": "export async function GET() {}\nexport async function POST() {}",
        "web/pages/legacy.tsx": "export default function Legacy() {}",
        "web/pages/_app.tsx": "x",
        "web/pages/api/health.ts": "export default function handler(req, res) {}",
        "kit/svelte.config.js": "export default {}",
        "kit/src/routes/blog/[slug]/+page.svelte": "<h1/>",
        "kit/src/routes/api/items/+server.ts": "export const GET = () => {}",
        "nuxt/nuxt.config.ts": "export default {}",
        "nuxt/pages/settings/index.vue": "<template/>",
        "remix/remix.config.js": "module.exports = {}",
        "remix/app/routes/orders.$orderId.tsx": "export default function O() {}",
        "remix/app/routes/_index.tsx": "export default function I() {}",
    }
    for name, body in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(body)
    rep = find_endpoints(tmp_path)
    eps = {(e["method"], e["path"]) for e in rep["endpoints"]}
    assert {("GET", "/api/scans"), ("POST", "/api/scans"), ("ANY", "/api/health"), ("GET", "/api/items")} <= eps
    res = find_pages(tmp_path, rep)
    got = {(r["app"], r["path"]) for r in res["pages"]}
    assert {("web", "/"), ("web", "/about"), ("web", "/users/{id}"), ("web", "/legacy"), ("kit", "/blog/{slug}"),
            ("nuxt", "/settings"), ("remix", "/orders/{orderId}"), ("remix", "/")} <= got
    assert not any("_app" in p or "/api" in p for _, p in got)
    assert res["apps"]["web"]["base"] == "http://localhost:3000"           # framework default dev port
    assert res["apps"]["kit"]["base"] == "http://localhost:5173"


def test_wrong_password_three_attempts_then_failed(site, tmp_path):
    App.posts.clear()
    res = run(site, tmp_path, "Wrong-Pass-1")
    assert res["verdict"] == "FAILED" and res["attempts"] == 3 and len(App.posts) == 3
    assert "after 3 attempt" in res["reason"]


def test_captcha_cancels_without_submitting(site, tmp_path):
    App.posts.clear()
    App.mode["captcha"] = True
    try:
        res = run(site, tmp_path, PASSWORD)
    finally:
        App.mode["captcha"] = False
    assert res["verdict"] == "BLOCKED" and "CAPTCHA" in res["reason"] and not App.posts


def test_one_time_code_after_submit_cancels(site, tmp_path):
    App.mode["otp"] = True
    try:
        res = run(site, tmp_path, PASSWORD)
    finally:
        App.mode["otp"] = False
    assert res["verdict"] == "BLOCKED" and "one-time code" in res["reason"] and res["attempts"] == 1


def test_logged_in_elsewhere_logs_in_again(site, tmp_path):
    App.mode["relogin_once"] = True
    res = run(site, tmp_path, PASSWORD)
    assert res["verdict"] == "OK" and res["attempts"] == 2


def test_grammar_download_failure_stops(tmp_path, monkeypatch):
    import json
    import dast_core
    import agentic_dast.scan as scan
    fake = {"root": "", "files_parsed": 0, "languages": {"cobol": {"files": 0, "server_routes": 0, "client_calls": 0, "no_grammar": 4}},
            "endpoints": [], "hints": [], "quiet_files": [], "mounts": [], "pages": [], "gaps": []}
    monkeypatch.setattr(dast_core, "endpoints", lambda *a: json.dumps(fake))
    with pytest.raises(scan.GrammarError, match="cobol"):
        scan.find_endpoints(tmp_path)
