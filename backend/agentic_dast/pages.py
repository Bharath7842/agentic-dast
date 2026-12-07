"""Step 4: frontend page URLs, any framework.

Sources, merged into one list:
- router config objects and <Route> tags (Rust, same pass as the endpoint scan): Angular, Vue Router, React Router, ...
- lazy child-route files (`loadChildren: () => import('./admin.routes')`): resolved here, prefix and guards inherited
- folder-based routing (Next.js pages/ and app/, SvelteKit, Nuxt, Remix, Astro, Gatsby): conventions are data below
- server-rendered pages: backend GET routes whose handler renders a view/template
- links and navigation (`routerLink`, `href`, `navigate()`): pages linked but not routed show up as `link only`
- `--llm`: router-like files where nothing was found, line-verified like the endpoint step
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

PAGE_EXT = (".js", ".jsx", ".ts", ".tsx", ".vue", ".svelte", ".astro", ".md", ".mdx")
SKIP_DIRS = {"node_modules", "dist", "build", ".next", ".nuxt", ".svelte-kit", ".git", "coverage", "out", ".output"}
# folder-based routers: marker files -> page roots (relative to the marker's folder) and how files map to URLs
FOLDER_ROUTERS = [
    ("Next.js", ("next.config.js", "next.config.mjs", "next.config.ts"), ("pages", "src/pages"), "pages", 3000),
    ("Next.js", ("next.config.js", "next.config.mjs", "next.config.ts"), ("app", "src/app"), "app", 3000),
    ("SvelteKit", ("svelte.config.js", "svelte.config.ts"), ("src/routes",), "sveltekit", 5173),
    ("Nuxt", ("nuxt.config.ts", "nuxt.config.js"), ("pages", "app/pages"), "pages", 3000),
    ("Remix", ("remix.config.js", "remix.config.mjs"), ("app/routes",), "remix", 3000),
    ("Astro", ("astro.config.mjs", "astro.config.ts", "astro.config.js"), ("src/pages",), "pages", 4321),
    ("Gatsby", ("gatsby-config.js", "gatsby-config.ts"), ("src/pages",), "pages", 8000),
]
# default dev-server ports when nothing is configured
DEV_PORTS = [("angular.json", 4200), ("vite.config.ts", 5173), ("vite.config.js", 5173), ("vite.config.mjs", 5173),
             ("vue.config.js", 8080), ("next.config.js", 3000), ("next.config.mjs", 3000), ("nuxt.config.ts", 3000),
             ("svelte.config.js", 5173), ("astro.config.mjs", 4321), ("gatsby-config.js", 8000)]
API_EXPORT = re.compile(r"export\s+(?:async\s+)?(?:function|const|let)\s+(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\b")
RENDER = re.compile(r"(?i)\b(render(?:_template|_to_response)?\s*\(|res\.render|ModelAndView|TemplateResponse|Inertia::render"
                    r"|return\s+view\s*\(|View\s*\(\s*[\"']|HttpResponseRedirect|templates?/)")
GUEST = re.compile(r"(?i)guest|anon|public|unauth|no.?auth|logged.?out|not.?auth")
ROUTERISH = re.compile(r"(?i)\b(routes?|router|navigate|pathname|page|screen)\b")


def seg(s: str) -> str | None:
    """One folder/file name -> URL segment ('' to skip). [id] / [...slug] / $id / _id -> {param}."""
    if s.startswith("(") and s.endswith(")") or s.startswith("@"):
        return ""                                            # route groups, parallel slots
    m = re.fullmatch(r"\[{1,2}(?:\.\.\.)?(\w+)\]{1,2}", s) or re.fullmatch(r"\$(\w+)", s) or re.fullmatch(r"_(\w+)", s)
    if m:
        return "{" + m.group(1) + "}"
    return None if s.startswith("_") or s.startswith("+") else s


def to_url_path(parts: list[str]) -> str | None:
    out = []
    for p in parts:
        s = seg(p)
        if s is None:
            return None
        if s:
            out.append(s)
    return "/" + "/".join(out)


def folder_routes(root: Path) -> tuple[list[dict], list[tuple[str, str, str]]]:
    """(pages, api routes) from folder-based routers. API routes are (METHOD, path, file:line) for step 3."""
    pages, apis = [], []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for name, markers, roots, style, port in FOLDER_ROUTERS:
            if not set(markers) & set(files):
                continue
            app_dir = Path(d)
            for r in roots:
                base = app_dir / r
                if not base.is_dir():
                    continue
                for fd, fdirs, ffiles in os.walk(base):
                    fdirs[:] = [x for x in fdirs if x not in SKIP_DIRS]
                    rel_dir = Path(fd).relative_to(base).parts
                    for f in ffiles:
                        stem, ext = os.path.splitext(f)
                        file_rel = str((Path(fd) / f).relative_to(root))
                        parts = list(rel_dir)
                        api = None
                        if style == "pages":
                            if ext not in PAGE_EXT or stem.startswith("_"):
                                continue
                            parts += [] if stem == "index" else [stem]
                            api = parts and parts[0] == "api"
                        elif style == "app":
                            if stem == "route" and ext in (".ts", ".js"):
                                api = True
                            elif stem != "page" or ext not in PAGE_EXT:
                                continue
                        elif style == "sveltekit":
                            if stem == "+server":
                                api = True
                            elif stem != "+page" or ext not in (".svelte", ".js", ".ts"):
                                continue
                        elif style == "remix":
                            if ext not in PAGE_EXT:
                                continue
                            flat = [] if stem in ("_index", "index", "route") else [p.rstrip("_") for p in stem.split(".") if p != "_index"]
                            parts = list(rel_dir) + flat
                        path = to_url_path(parts)
                        if path is None:
                            continue
                        if api:
                            text = (Path(fd) / f).read_text(errors="replace")
                            methods = sorted(set(API_EXPORT.findall(text))) or ["ANY"]
                            apis += [(m, path, f"{file_rel}:1") for m in methods]
                        else:
                            pages.append({"path": path.rstrip("/") or "/", "kind": "page", "guards": [], "component": "",
                                          "file": file_rel, "line": 1, "framework": name, "app_dir": str(app_dir.relative_to(root)),
                                          "dev_port": port})
    return pages, apis


def app_of(file: str) -> str:
    """The frontend app a file belongs to: the folder before /src/ (monorepos), else the top folder."""
    m = re.match(r"(.*?)/src/", file)
    return m.group(1) if m else (file.split("/")[0] if "/" in file else ".")


def dev_server(root: Path, app_dir: str) -> tuple[str | None, str]:
    """(port, base path) for a frontend app, from its config files, walking up to the repo root."""
    d = (root / app_dir).resolve()
    name = Path(app_dir).name
    base_path = ""
    index = d / "src" / "index.html"
    if index.is_file():
        m = re.search(r"<base\s+href=[\"']([^\"']+)[\"']", index.read_text(errors="replace"))
        base_path = m.group(1).rstrip("/") if m else ""
    while True:
        for f in ("vite.config.ts", "vite.config.js", "vite.config.mjs", "next.config.js", "next.config.mjs", "angular.json",
                  "nuxt.config.ts", "vue.config.js", "astro.config.mjs", "package.json"):
            p = d / f
            if not p.is_file():
                continue
            text = p.read_text(errors="replace")
            if f == "package.json":
                for script in (json.loads(text).get("scripts") or {}).values() if text.strip().startswith("{") else []:
                    m = re.search(r"(?:--port[= ]|-p\s+)(\d{2,5})", script)
                    if m and (name in script or len(script) < 80):
                        return m.group(1), base_path
                continue
            if f == "angular.json":
                proj = re.search(r'"' + re.escape(name) + r'"\s*:\s*\{.*?"serve"\s*:\s*\{.*?"options"\s*:\s*\{([^}]*)\}', text, re.S)
                m = re.search(r'"port"\s*:\s*(\d{2,5})', proj.group(1) if proj else "")
            else:
                m = re.search(r"\bport\s*[:=]\s*(\d{2,5})", text)
                b = re.search(r"\b(?:base|basePath)\s*:\s*[\"'](/[^\"']*)[\"']", text)
                base_path = base_path or (b.group(1).rstrip("/") if b else "")
            if m:
                return m.group(1), base_path
            default = dict(DEV_PORTS).get(f)
            if default:
                return str(default), base_path
        if d == root.resolve() or d.parent == d:
            return None, base_path
        d = d.parent


def resolve_lazy(raw: list[dict], files: set[str]) -> None:
    """`loadChildren: () => import('./admin/admin.routes')`: prefix that file's top-level routes, inherit guards."""
    for _ in range(5):
        changed = False
        for p in [x for x in raw if x.get("lazy_import") and not x.get("_done")]:
            p["_done"] = True
            target = os.path.normpath(os.path.join(os.path.dirname(p["file"]), p["lazy_import"]))
            cands = [target + e for e in ("", ".ts", ".tsx", ".js", ".jsx", "/index.ts", "/index.js")]
            hit = next((c for c in cands if c in files), None)
            if not hit:
                continue
            for c in raw:
                if c["file"] == hit and c.get("top_level") and c["kind"] != "link" and not c.get("_lazy_from"):
                    c["path"] = (p["path"].rstrip("/") + "/" + c["path"].lstrip("/")).rstrip("/") or "/"
                    c["guards"] = p["guards"] + c["guards"]
                    c["_lazy_from"] = f"{p['file']}:{p['line']}"
                    changed = True
        if not changed:
            break


def norm(path: str) -> str:
    path = re.sub(r"(^|/):(\w+)\??", r"\1{\2}", path)
    path = re.sub(r"\[(?:\.\.\.)?(\w+)\]", r"{\1}", path)
    return path.rstrip("/") or "/"


def access(guards: list[str]) -> str:
    if not guards:
        return "no guard"
    names = ", ".join(dict.fromkeys(guards))
    return f"public ({names})" if all(GUEST.search(g) for g in guards) else f"login ({names})"


def find_pages(root: Path, rep: dict, frontend_url: str | None = None, app_urls: dict | None = None,
               llm=None, emit: Callable | None = None) -> dict:
    """`rep` is the step 3 report (it carries the Rust page scan and the backend endpoints)."""
    emit = emit or (lambda kind, **d: None)
    app_urls = app_urls or {}
    raw = [dict(p) for p in rep.get("pages", [])]
    resolve_lazy(raw, {p["file"] for p in raw})
    folder, _ = folder_routes(root)
    raw += folder
    from_llm = llm_pages(root, raw, llm, emit) if llm else []
    for p in raw + from_llm:
        p.setdefault("app_dir", app_of(p["file"]))

    rows: dict[tuple, dict] = {}
    links = [p for p in raw if p["kind"] == "link"]
    for p in raw:
        if p["kind"] in ("link", "prefix"):
            continue
        path = norm(p["path"])
        key = (p["app_dir"], path, p["kind"])
        r = rows.setdefault(key, {"path": path, "kind": p["kind"], "guards": [], "app": p["app_dir"], "where": [],
                                  "target": norm(p["target"]) if p.get("target") else None, "component": p.get("component", ""),
                                  "framework": p.get("framework", ""), "dev_port": p.get("dev_port"), "linked_from": 0,
                                  "source": p.get("source", "code")})
        r["guards"] += [g for g in p["guards"] if g not in r["guards"]]
        r["where"].append(f"{p['file']}:{p['line']}")

    # server-rendered pages: backend GET routes whose handler renders a view
    for e in (rep.get("endpoints") or []):
        loc = next(iter(e.get("server") or []), None)
        if e["method"] not in ("GET", "ANY") or not loc:
            continue
        f, line = loc.rsplit(":", 1)
        try:
            body = "\n".join((root / f).read_text(errors="replace").splitlines()[int(line):int(line) + 25])
        except OSError:
            continue
        if RENDER.search(body):
            rows[("backend", e["path"], "server page")] = {"path": e["path"], "kind": "server page", "guards": [], "app": "backend",
                                                           "where": [loc], "target": None, "component": "", "framework": "",
                                                           "dev_port": None, "linked_from": 0, "url": e.get("url"), "source": "code"}

    patterns = [(re.compile("^" + re.sub(r"\\\{\w+\\\}", "[^/]+", re.escape(r["path"])) + "$"), r) for r in rows.values()]
    # LLM finds: attach to a known route (any kind, `{param}` aware); only unknown URLs become new rows
    for p in from_llm:
        path = norm(p["path"])
        hit = [r for rx, r in patterns if rx.match(path)]
        for r in hit or [rows.setdefault((p["app_dir"], path, "page"), {
                "path": path, "kind": "page", "guards": [], "app": p["app_dir"], "where": [], "target": None, "component": "",
                "framework": "", "dev_port": None, "linked_from": 0, "source": "llm"})]:
            r["where"].append(f"{p['file']}:{p['line']}")
    # links: count them on matching routes; links to unknown pages become `link only`
    for l in links:
        path = norm(l["path"])
        hit = [r for rx, r in patterns if rx.match(path) and r["kind"] != "redirect"]
        if hit:
            for r in hit:
                r["linked_from"] += 1
        else:
            key = (l.get("app_dir") or app_of(l["file"]), path, "link only")
            r = rows.setdefault(key, {"path": path, "kind": "link only", "guards": [], "app": key[0], "where": [], "target": None,
                                      "component": "", "framework": "", "dev_port": None, "linked_from": 0, "source": "code"})
            r["where"].append(f"{l['file']}:{l['line']}")
            r["linked_from"] += 1

    # full URLs, per app
    apps = sorted({r["app"] for r in rows.values() if r["app"] != "backend"})
    routed = sorted({r["app"] for r in rows.values() if r["app"] != "backend" and r["kind"] != "link only"})
    bases = {}
    for a in apps:
        port, base_path = dev_server(root, a)
        port = port or next((str(r["dev_port"]) for r in rows.values() if r["app"] == a and r.get("dev_port")), None)
        name = Path(a).name
        if name in app_urls or a in app_urls:
            bases[a] = ((app_urls.get(name) or app_urls[a]).rstrip("/"), "--app-url")
        elif frontend_url:
            bases[a] = (f"{urlsplit(frontend_url).scheme}://{urlsplit(frontend_url).netloc}{base_path}", "--url")
        elif port:
            bases[a] = (f"http://localhost:{port}{base_path}", "dev-server config")
        else:
            bases[a] = ("", "unknown")
    for r in rows.values():
        r["access"] = "server" if r["kind"] == "server page" else access(r["guards"])
        if r["kind"] != "server page":
            base, why = bases.get(r["app"], ("", "unknown"))
            r["url"], r["base_from"] = base + ("" if r["path"] == "/" and base else r["path"]), why
        else:
            r["base_from"] = "backend endpoint"
        r.pop("dev_port", None)
    # a layout route whose own URL is served by a child ('' path page or redirect) is not a separate page
    served = {(r["app"], r["path"]) for r in rows.values() if r["kind"] not in ("layout", "link only")}
    out = sorted((r for r in rows.values() if not (r["kind"] == "layout" and (r["app"], r["path"]) in served)),
                 key=lambda r: (r["app"], r["path"], r["kind"]))
    notes = []
    if len(routed) > 1 and frontend_url and not app_urls:
        notes.append(f"{len(routed)} frontend apps ({', '.join(Path(a).name for a in routed)}) all use --url {frontend_url}; "
                     f"if one runs elsewhere: --app-url {Path(routed[-1]).name}=http://localhost:PORT")
    return {"pages": out, "apps": {a: {"base": b, "from": w} for a, (b, w) in bases.items()}, "notes": notes}


def llm_pages(root: Path, raw: list[dict], o, emit: Callable) -> list[dict]:
    """Router-like files where no page was found: the LLM lists page routes; each must be written at its line."""
    from pydantic import BaseModel, Field
    from .llm import LLM
    from .scan import ask, code_files, numbered, verify

    class Pg(BaseModel):
        path: str = Field(description="page URL path exactly as written in the code, e.g. /settings or users/:id")
        line: int = Field(description="line number where the path is written")
        quote: str = Field(description="the exact code text of that line")

    class Pgs(BaseModel):
        pages: list[Pg]

    have = {p["file"] for p in raw}
    cands = []
    for rel, p in code_files(root, set(PAGE_EXT) | {".dart", ".kt", ".swift", ".py", ".rb", ".php", ".java", ".cs"}):
        if rel in have:
            continue
        text = p.read_text(errors="replace")
        score = len(ROUTERISH.findall(text))
        if score >= 4 and re.search(r"[\"'`]/[\w-]", text):
            cands.append((score, rel, text))
    o.llm = o.llm or LLM(o.provider, o.model, emit)
    model, out = o.llm.ensure(), []
    for _, rel, text in sorted(cands, reverse=True)[:10]:
        lines = text.splitlines()
        emit("llm_file", file=rel, step="pages")
        try:
            res = ask(model, Pgs, "You find frontend page routes (screens a user can open by URL) in source code. Report only "
                      "paths literally written in this code; not API endpoints, not asset files. Return an empty list if none.",
                      f"File: {rel}\n```\n{numbered(lines)}\n```", emit, rel.rsplit("/", 1)[-1])
        except Exception as e:
            emit("llm_error", file=rel, error=str(e)[:200])
            continue
        kept = 0
        for pg in (res.pages if res else []):
            line = verify(pg, lines)
            if line:
                out.append({"path": "/" + pg.path.lstrip("/"), "kind": "page", "guards": [], "component": "", "file": rel,
                            "line": line, "source": "llm"})
                kept += 1
        emit("llm_found", file=rel, kept=kept)
    return out
