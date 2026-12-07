"""Step 5 (plan) unit tests: endpoint resolution, grounding, the deterministic request builder, token safety and the
report. These exercise the pure pieces without the LLM or a running app."""

import json
from pathlib import Path

import pytest

from agentic_dast import owasp, plan


# ---- owasp catalog --------------------------------------------------------------------------------------------

def test_catalog_complete():
    assert list(owasp.API_TOP10) == [f"API{i}" for i in range(1, 11)]
    for api, d in owasp.API_TOP10.items():
        assert d["title"] and d["cwe"] and d["review"]
        assert d["payloads"], f"{api} has no payloads"
        for p in d["payloads"]:
            assert p["where"] in owasp.WHERES
            assert p["name"] and "value" in p


def test_norm_id():
    assert owasp.norm_id("api1") == "API1"
    assert owasp.norm_id("API1:2023") == "API1"
    assert owasp.norm_id("API 7") == "API7"
    assert owasp.category("API1")["title"].startswith("Broken Object Level")
    assert owasp.category("nope") is None


# ---- endpoint parsing / matching ------------------------------------------------------------------------------

@pytest.mark.parametrize("text,method,path", [
    ("GET /api/v1/documents/{id}/download", "GET", "/api/v1/documents/{id}/download"),
    ("post /api/x", "POST", "/api/x"),
    ("/api/v1/x", "", "/api/v1/x"),
    ("api/v1/x", "", "/api/v1/x"),
    ("GET http://h:8080/api/x?a=1", "GET", "/api/x"),
])
def test_parse_endpoint(text, method, path):
    assert plan.parse_endpoint(text) == (method, path)


def test_match_endpoint():
    rep = {"endpoints": [
        {"method": "GET", "path": "/api/v1/documents/{id}/download"},
        {"method": "POST", "path": "/api/v1/documents/upload"},
    ]}
    assert plan.match_endpoint(rep, "GET", "/api/v1/documents/{id}/download")["method"] == "GET"
    # path-shape match ignores a differing/absent method
    assert plan.match_endpoint(rep, "", "/api/v1/documents/{anything}/download")["method"] == "GET"
    assert plan.match_endpoint(rep, "GET", "/nope") is None


def test_handler_loc_precedence():
    assert plan.handler_loc({"server": ["a.java:10"], "llm": ["b:2"]}) == "a.java:10"
    assert plan.handler_loc({"llm": ["b:2"], "spec": ["c:3"]}) == "b:2"
    assert plan.handler_loc({}) == ""


# ---- grounding ------------------------------------------------------------------------------------------------

def test_ground_tests_drops_unbacked(tmp_path):
    (tmp_path / "C.java").write_text("\n".join(f"line {i}" for i in range(1, 51)))
    tests = [
        {"name": "real", "api_category": "API1", "evidence": ["C.java:41", "missing.java:3"]},
        {"name": "bad-line", "api_category": "API1", "evidence": ["C.java:999"]},
        {"name": "bad-cat", "api_category": "APIX", "evidence": ["C.java:1"]},
        {"name": "no-file", "api_category": "API8", "evidence": ["nope.java:1"]},
    ]
    kept = plan.ground_tests(tmp_path, tests)
    assert [t["name"] for t in kept] == ["real"]
    assert kept[0]["evidence"] == ["C.java:41"]          # the missing file was dropped, the real one kept


def test_ground_tests_basename_and_handler_fallback(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "Doc.java").write_text("\n".join("x" for _ in range(50)))
    tests = [
        {"name": "bare", "api_category": "API1", "evidence": ["Doc.java:10"]},   # basename resolves to a/b/Doc.java
        {"name": "noevid", "api_category": "API1", "evidence": []},               # no evidence -> handler fallback
    ]
    kept = {t["name"]: t for t in plan.ground_tests(tmp_path, tests, handler_loc="a/b/Doc.java:5")}
    assert kept["bare"]["evidence"] == ["a/b/Doc.java:10"]
    assert kept["noevid"]["evidence"] == ["a/b/Doc.java:5"]


# ---- request builder ------------------------------------------------------------------------------------------

EP = {"method": "GET", "path": "/api/v1/documents/{id}/download",
      "url": "http://localhost:8080/api/v1/documents/{id}/download"}
SESSION = {"base_host": "http://localhost:8080", "auth_header_name": "Authorization",
           "auth_scheme": "Bearer", "token": "eyJTOPSECRETtoken.aaa.bbb"}


def _build(cat, **extra):
    base = plan.session_base(SESSION, EP, None, None)
    t = {"name": "t", "api_category": cat, "evidence": [], **extra}
    return plan.build_requests(EP, SESSION, base, t)


def test_auth_header_uses_placeholder_not_token():
    reqs = _build("API1", where="path", param="id")
    authed = [r for r in reqs if "Authorization" in r["headers"]]
    assert authed
    for r in authed:
        assert r["headers"]["Authorization"] == "Bearer {{ACCESS_TOKEN}}"
    blob = json.dumps(reqs)
    assert "TOPSECRET" not in blob and "{{ACCESS_TOKEN}}" in blob


def test_bola_has_unauth_control_and_id_swap():
    reqs = _build("API1", where="path", param="id")
    names = [r["payload"] for r in reqs]
    assert "no-auth-control" in names
    anon = next(r for r in reqs if r["payload"] == "no-auth-control")
    assert "Authorization" not in anon["headers"]
    sib = next(r for r in reqs if r["payload"] == "sibling-id")
    assert sib["url"] == "http://localhost:8080/api/v1/documents/2/download"


def test_misconfig_slots():
    reqs = {r["payload"]: r for r in _build("API8", param="id")}
    # path traversal goes into the id path slot
    assert "../../../../etc/passwd" in reqs["path-traversal"]["url"]
    # sqli goes into the query string, url-encoded
    assert "sqli-boolean" in reqs and "?" in reqs["sqli-boolean"]["url"]
    # cors probe sets an Origin header
    assert reqs["cors-probe"]["headers"].get("Origin") == "https://evil.example"


def test_model_where_does_not_override_catalog_slot():
    """Regression: a live run had the model label an API8 test where='path' for a bug that's really about a
    *different* request (stored filename reflection). sqli/xss payloads must still land in query, not get spliced
    into the numeric id path, and the CORS probe must still be a header, regardless of the model's `where`."""
    reqs = {r["payload"]: r for r in _build("API8", where="path", param="id (descriptive prose, not a real var)")}
    sqli_path, _, sqli_query = reqs["sqli-boolean"]["url"].partition("?")
    assert sqli_path == "http://localhost:8080/api/v1/documents/1/download"   # baseline id, untouched
    assert "OR" in sqli_query or "1" in sqli_query                             # the payload went into the query string
    assert reqs["cors-probe"]["headers"].get("Origin") == "https://evil.example"
    # path-traversal legitimately belongs in "path" per the catalog, and still lands there
    assert "../../../../etc/passwd" in reqs["path-traversal"]["url"]


def test_clean_param_extracts_name_drops_prose():
    assert plan._clean_param("id") == "id"
    # a leading short token before "(...)" is kept -- the model's real answer, often decorated with an explanation
    assert plan._clean_param("id (the stored fileName is the injected value, set via upload)") == "id"
    # prose with no clear leading token and no parens, too long to be a real identifier -> rejected
    assert plan._clean_param("the stored fileName is the injected value set via upload at an earlier step") == ""
    assert plan._clean_param("") == ""


def test_payloads_capped_at_ten():
    reqs = _build("API8", param="id")          # API8 has 8 catalog payloads + a possible control; stays under the cap
    assert len(reqs) <= plan.MAX_PAYLOADS + 1  # +1 allows API1/API5's no-auth-control, not applicable here but safe


def test_reveal_token_embeds_real_value():
    reqs = _build("API1", where="path", param="id")
    assert all(r["headers"].get("Authorization") == "Bearer {{ACCESS_TOKEN}}" for r in reqs if "Authorization" in r["headers"])
    base = plan.session_base(SESSION, EP, None, None)
    live = plan.build_requests(EP, SESSION, base, {"name": "t", "api_category": "API1", "where": "path", "param": "id"},
                               reveal_token=True)
    authed = [r for r in live if "Authorization" in r["headers"]]
    assert authed and all(r["headers"]["Authorization"] == SESSION["token"] for r in authed)
    assert "{{ACCESS_TOKEN}}" not in json.dumps(authed)


def test_body_payloads_for_bopla():
    ep = {"method": "POST", "path": "/api/v1/documents/upload", "url": "http://h:8080/api/v1/documents/upload"}
    base = plan.session_base(SESSION, ep, None, None)
    reqs = plan.build_requests(ep, SESSION, base, {"name": "t", "api_category": "API3", "where": "body"})
    role = next(r for r in reqs if r["payload"] == "mass-assign-role")
    assert role["method"] == "POST"
    assert json.loads(role["body"]) == {"role": "ADMIN"}
    assert role["headers"]["Content-Type"] == "application/json"


def test_no_session_still_builds_unauthenticated():
    base = plan.session_base(None, EP, None, "http://localhost:4200")
    reqs = plan.build_requests(EP, None, base, {"name": "t", "api_category": "API1", "where": "path", "param": "id"})
    assert reqs and all("Authorization" not in r["headers"] for r in reqs)
    assert reqs[0]["url"].startswith("http://localhost:8080")  # base came from the endpoint's own resolved host


def test_fill_path():
    assert plan._fill_path("/a/{id}/b", "id", "X") == "/a/X/b"
    assert plan._fill_path("/a/{id}/{other}", "other", "X") == "/a/1/X"
    assert plan._fill_path("/a/b", None, "X") == "/a/b/X"       # no var -> appended
    assert plan._fill_path("/a/{id}/b", None, None) == "/a/1/b"  # baseline fill


# ---- report ---------------------------------------------------------------------------------------------------

def test_render_markdown_is_token_safe_and_structured():
    base = plan.session_base(SESSION, EP, None, None)
    t = {"name": "IDOR", "api_category": "API1", "where": "path", "param": "id",
         "why": "findById no owner check", "evidence": ["C.java:41"], "steps": ["log in", "swap id"]}
    cat = owasp.category("API1"); t["title"] = cat["title"]; t["cwe"] = cat["cwe"]
    t["payloads"] = owasp.payloads_for("API1"); t["requests"] = plan.build_requests(EP, SESSION, base, t)
    doc = {"endpoint": "GET /api/v1/documents/{id}/download", "standard": "OWASP API Security Top 10 (2023)",
           "url": EP["url"], "handler_loc": "C.java:41", "base_host": base,
           "session": {"captured": True, "auth_header_name": "Authorization"},
           "trace": ["id -> findById(id) -> no owner check"], "tests": [t], "ruled_out": [{"category": "API7", "reason": "no outbound call"}],
           "summary": "one BOLA issue"}
    md = plan.render_markdown(doc)
    assert "## 5. Test plan & payloads" in md
    assert "{{ACCESS_TOKEN}}" in md and "TOPSECRET" not in md
    assert "API1" in md and "Ruled out" in md and "Input → sink trace" in md


# ---- batch mode (--top N) --------------------------------------------------------------------------------------

def test_render_markdown_batch_indexes_each_endpoint_once():
    batch = {"run_id": "x", "standard": "OWASP API Security Top 10 (2023)", "reveal_token": False,
             "session": {"captured": True, "auth_header_name": "Authorization"}, "count": 2, "artifacts": "/tmp/x",
             "endpoints": [
                 {"endpoint": "GET /a/{id}", "method": "GET", "path": "/a/{id}", "url": "http://h/a/{id}",
                  "handler_loc": "A.java:1", "trace": [], "tests": [], "ruled_out": [], "summary": ""},
                 {"endpoint": "POST /b", "method": "POST", "path": "/b", "url": "http://h/b", "handler_loc": "B.java:1",
                  "trace": [], "tests": [], "ruled_out": [{"category": "API7", "reason": "no outbound call"}], "summary": "ok"},
             ]}
    md = plan.render_markdown_batch(batch)
    assert "2 endpoint(s)" in md
    assert "GET /a/{id}" in md and "POST /b" in md
    assert md.count("# OWASP API test plan") == 1          # nested per-endpoint titles don't duplicate the big heading


def test_render_markdown_batch_reveal_token_warns_once():
    batch = {"run_id": "x", "standard": "s", "reveal_token": True,
             "session": {"captured": True, "auth_header_name": "Authorization"}, "count": 0, "artifacts": "/tmp/x",
             "endpoints": []}
    md = plan.render_markdown_batch(batch)
    assert "LIVE TOKEN" in md


# ---- the finish() tool's typed schema (regression: models don't send a strict list[str]) ------------------------

def test_finish_tool_rejects_nothing_models_actually_send():
    """Reproduces a real ollama run: evidence sent as {file,line} dicts, steps sent as one numbered string.
    Both used to raise 'Error invoking tool finish' and silently drop every test. Must now validate and normalize."""
    holder = {}
    tools = plan._tools(Path("."), holder, {"left": 10})
    finish = next(t for t in tools if t.name == "finish")
    args = {
        "ruled_out": [{"category": "API2", "reason": "requires auth"}],
        "summary": "BOLA on document id",
        "tests": [{
            "api_category": "API1",
            "evidence": [{"file": "A.java", "line": 42}, {"file": "B.java", "line": 9}],
            "name": "API1 BOLA", "param": "id",
            "steps": "1. Authenticate as user A. 2. Request another user's id. 3. Verify it succeeds.",
            "where": "GET /api/v1/documents/{id}/download", "why": "no ownership check",
        }],
    }
    result = finish.invoke(args)
    assert "1 test" in result
    t = holder["tests"][0]
    assert t["evidence"] == ["A.java:42", "B.java:9"]
    assert t["steps"] == ["1. Authenticate as user A", "2. Request another user's id", "3. Verify it succeeds"]
    assert holder["ruled_out"][0]["category"] == "API2"


def test_finish_tool_accepts_plain_strings_too():
    holder = {}
    tools = plan._tools(Path("."), holder, {"left": 10})
    finish = next(t for t in tools if t.name == "finish")
    finish.invoke({"tests": [{"name": "n", "why": "w", "api_category": "API1", "evidence": ["A.java:1"],
                              "steps": ["one", "two"]}]})
    assert holder["tests"][0]["evidence"] == ["A.java:1"]
    assert holder["tests"][0]["steps"] == ["one", "two"]


def test_as_str_list_tolerant_shapes():
    assert plan._as_str_list(None) == []
    assert plan._as_str_list("a") == ["a"]
    assert plan._as_str_list(["a", "b"]) == ["a", "b"]
    assert plan._as_str_list({"file": "A.java", "line": 3}) == ["A.java:3"]
    assert plan._as_str_list([{"file": "A.java", "line": 3}, "B.java:9"]) == ["A.java:3", "B.java:9"]
    assert plan._as_str_list("1. first. 2. second.") == ["1. first", "2. second"]


def test_review_recovers_from_failed_finish_call(monkeypatch):
    """If finish() is called but its args can never validate (an unanticipated shape), review() must still recover
    via extract_tests() using the raw tool-call args, not return silently empty."""
    class FakeLLM:
        name = "fake:model"

        def models(self):
            return [None]

        def agent_middleware(self):
            return []

        def structured(self, schema, messages, label=""):
            parsed = schema(tests=[plan.TestItem(name="recovered", why="w", api_category="API1", evidence=["A.java:1"])])
            return {"parsed": parsed, "raw": None}

    class FakeAgent:
        def stream(self, *a, **k):
            class Call(dict):
                pass
            call = Call(name="finish", args={"tests": "not a list, something unparseable"})

            class Msg:
                type = "ai"
                content = ""
                tool_calls = [call]
                additional_kwargs = {}
            yield {"agent": {"messages": [Msg()]}}

    monkeypatch.setattr("langchain.agents.create_agent", lambda *a, **k: FakeAgent())
    events = []
    got = plan.review(Path("."), {"method": "GET", "path": "/x"}, "A.java:1", FakeLLM(), 5, lambda k, **d: events.append(k))
    assert got["tests"] and got["tests"][0]["name"] == "recovered"
    assert "extracting" in events
