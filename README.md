# Agentic DAST

Backend only. Python + Rust. Phase 1 of the system: the **login agent**.

Given a target URL, login details and (optionally) the app's source code, it logs into the running app in a real
browser (Playwright Chromium) and **checks in code** whether the login worked. Later phases (crawl, attack) reuse
the saved session and login steps.

## How it works
1. **Source map (Rust, tree-sitter).** It finds login forms in any HTML-family template (JSP, PHP, Jinja, ERB, Razor,
   Vue, Svelte, Angular...) and JSX/TSX, and returns locators for the username field, password field and submit button,
   most stable first. A plain-text scan, which works on any language, finds login routes, post-login redirects and
   login error texts. The source code is optional: it only speeds things up.
2. **Fast path (no LLM).** It fills the top source candidates on the likely login pages. Standard forms log in here in
   about 5 s.
3. **Agent (LangChain + local Ollama `gpt-oss:20b`).** Used when the fast path can't log in or no source was given. It
   reads the page's accessibility snapshot and acts on element ids (`fill(ref_id="e15", text="{{PASSWORD}}")`).
   Each ref is saved as a stable locator, so the steps can be replayed.
4. **Checks in code.** The agent's own claim never decides the result. The checks look at:
   - whether it left the login page and the password field disappeared
   - whether a login error text is showing
   - the login API's HTTP status
   - new session cookies or token-like storage keys
   - whether the landing page is protected when opened logged out

   `OK` needs at least one strong sign: a successful login request, a new session cookie, or a new token key.
   Only one login attempt is made per run, so lockout policies are never triggered by failed tries.

Credentials never reach the LLM: the agent types `{{USERNAME}}`/`{{PASSWORD}}`, the tools substitute the real values,
and every output, event and file is redacted.

## Setup (macOS arm64)
```bash
cd backend
export PATH=$HOME/.cargo/bin:$PATH
arch -arm64 ~/.local/bin/uv sync          # builds the Rust extension (core/) with maturin
.venv/bin/playwright install chromium
```
`/usr/local/bin/uv` on this machine is an Intel build, and running it makes the Rust link step fail. Use the arm64 `uv`
in `~/.local/bin`. After changing Rust code, run `arch -arm64 ~/.local/bin/uv sync --reinstall-package dast-core`.

## When something fails
Only **username/email + password** logins are supported.

| Situation | What happens |
|---|---|
| Bad `--source`, git clone/fetch error | **stop**, with git's message |
| Chromium missing | **stop**: run `.venv/bin/playwright install chromium` |
| LLM needed (`--agent`, `--llm`, no source) but neither provider answers | **stop** before anything runs |
| Frontend not reachable | **stop**; nothing else runs |
| Wrong password | up to **3 login attempts in total** (direct fill + agent together), then **FAILED → stop** |
| "Logged in elsewhere / please log in again" | log in again (counts as one of the 3 attempts) |
| CAPTCHA, one-time code (OTP/2FA), SSO | **BLOCKED → stop at once**, no retry |
| API down while the frontend is up | login result says which API host is not reachable |
| Grammar download fails | **stop** (the first scan of a language needs internet; cached in `grammars/` after) |
| One LLM call fails (steps 3–4) | 3 tries, then the backup provider (3 tries), then that item is skipped |
| Crash inside a step | **stop**; earlier results are kept (`status: stopped`, `stopped_at`, `reason`) |

Exit code 0 only when every step finished.

**LLM providers.** `--llm-provider ollama` (default, `gpt-oss:20b`) or `--llm-provider claude-cli` (Claude through the
Claude Code CLI, `claude-haiku-5-5`). `--model` sets the model of the chosen one. The other provider is the backup when
the chosen one is unavailable or keeps failing. Claude CLI receives page snapshots and code snippets, never
credentials.

## Scan: steps 1–3
```bash
cd backend
DAST_PASSWORD=... uv run agentic-dast scan --url http://localhost:4200 --source /path/to/app --user alice
uv run agentic-dast endpoints --source /path/to/app       # step 3 only; the app does not need to run
```
1. **Reachability.** Checks the frontend URL and every API host found in the frontend code. If the server answers at
   all, even with 401, 403 or 404, it counts as up. If the frontend is down, login is skipped.
2. **Login.** As described below.
3. **REST endpoints from source, in any language.** Grammars for 371 languages are downloaded on first use into
   `grammars/`. Routes are found by one rule: a call, annotation, decorator, attribute or macro named after an HTTP
   method or "route", with a path argument (`@GetMapping`, `router.post`, `[HttpGet]`, `r.GET`, `CROW_ROUTE`,
   `Route::get`, `path()`, ...). Prefixes come from:
   - class-level annotations
   - group variables
   - enclosing route blocks

   Frontend API calls (`http.get`, `fetch`, axios, requests...) are matched to server routes. Base URLs are resolved
   through variables such as `environment.apiUrl`. An OpenAPI/Swagger file is optional; when the repo has one, it adds
   a `spec` source.

   The `FOUND IN` column shows where each endpoint was found:
   - `server`: a backend route
   - `client`: called by frontend code
   - `spec`: an OpenAPI file

   Notes list what the scan couldn't resolve, for example mounts defined in other files, or languages where nothing
   was recognised.

### Step 4: frontend page URLs, any framework
```bash
uv run agentic-dast pages --source /path/to/app --url http://localhost:4200 [--app-url other-app=http://localhost:4201] [--llm]
```
Where the pages come from:
- **Router config objects**, an object with `path` plus `component`/`element`/`children`/`loadChildren`/`redirectTo`:
  Angular, Vue Router, React Router objects. Nested `children` paths are joined, and lazy `loadChildren` files get
  their prefix.
- **`<Route path=...>` tags.**
- **Folder-based routers:** Next.js `pages/` + `app/`, SvelteKit, Nuxt, Remix, Astro, Gatsby. Their API route files
  (`route.ts`, `pages/api`, `+server.ts`) are added to step 3.
- **Server-rendered pages:** backend GET routes whose handler renders a template.
- **Links and navigation:** `routerLink`, `href`, `navigate()`. Links to pages that no route defines show up as
  `link only`.

The `ACCESS` column comes from the guards on each route, including guards inherited from parent routes:
- `login (...)`: a guard protects the page
- `public (guestGuard)`: a guest-only guard
- `no guard`: nothing in the frontend code blocks it

The base URL is chosen per app, in this order: `--app-url APP=URL`, `--url`, the dev-server port in config
(`angular.json`, `vite.config`, package scripts), then the framework's default port. `--llm` reads router-like files
where nothing was found. Its results are line-verified and merged into known routes.

### Full URLs
Every endpoint gets a full URL. The base is chosen in this order:
1. `--api-url`
2. the host the frontend uses for that endpoint
3. hosts the frontend uses elsewhere
4. server config in the same folder tree: `server.port`, `context-path`, `.env PORT`, `app.listen(3000)`,
   `r.Run(":8080")`, `launchSettings`/`appsettings` URLs...
5. the frontend's origin

Each row records which source was used (`base_from` in `--json`). If nothing is known, no host is shown.

### `--llm`: fill the gaps the code scan can't read
```bash
uv run agentic-dast endpoints --source /path/to/app --llm      # also on `scan`
```
1. **What it reads.** Only files that look like HTTP server code but where no route was recognised:
   - handwritten checks: `strcmp(uri, "/x")`, `req.url === "/x"`
   - `@WebServlet`, `do_GET`
   - route config files: `web.xml`, `conf/routes`, `*.routes`
2. **Line check.** For each endpoint, the LLM returns method, path, line and the exact code text. The path must really
   be written at that line, otherwise it is dropped.
3. **Learned rules.** When a pattern repeats, the LLM writes a regex. It is kept only if it finds exactly the verified
   paths, and is saved to `rules/learned.json`. Later scans apply saved rules **without the LLM** (`FOUND IN: rule`).
4. **Router mounts in other files.** For example `app.use('/api/users', usersRouter)`: the LLM picks the file that
   defines the router, the pick is checked against the imports, and the prefix is added to that file's routes.

The LLM's reasoning is printed live, like the login agent's.

### Step 5: OWASP API test plan for one endpoint
```bash
# log in first for a live session, then plan one endpoint:
DAST_PASSWORD=... uv run agentic-dast plan --source /path/to/app --url http://localhost:4200 --user alice \
    --endpoint "GET /api/v1/documents/{id}/download"
# or reuse the session captured by an earlier login run (no re-login):
uv run agentic-dast plan --source /path/to/app --run-id 20261207-150848-060d --endpoint "GET /api/v1/x"
# omit --endpoint to list the endpoints and pick one.
```
A **tool-using reviewer agent** (same machinery as the login agent) reads the handler at its `file:line` from step 3
and **follows the request input through the services and repositories it calls** — `read_source`, `grep_source`,
`list_source` — to decide, from the code, **which kinds of tests the endpoint needs**. It does not walk a fixed list:
categories it finds no support for are reported as `ruled_out`. Each derived test is labelled with its **OWASP API
Security Top 10 (2023)** category and turned into **fire-ready HTTP requests** — full URL, the auth header captured at
login, and the attack payload in the right slot (path / query / body / header), with a copy-paste `curl`. For BOLA/BFLA
it also emits an unauthenticated variant to prove the control. **Plan only: nothing is sent.**

The session is captured at login (step 2): the auth header, token and API base host go to the run's **`session.json`**
(sensitive, gitignored like `storage_state.json`). Plans show `{{ACCESS_TOKEN}}`, never the real token. Each run writes
`runs/<id>/plan.json` and a readable `runs/<id>/plan.md` (§5 is the test plan with payloads).

### REST API
| Endpoint | Does |
|---|---|
| `POST /scans` `{target_url, source_path, username, password, api_url?, llm?, ...}` | steps 1–3 |
| `POST /endpoints` `{source_path, source_ref?, frontend_url?, api_url?, llm?, model?}` | step 3 only, no app or login needed |
| `POST /pages` `{source_path, frontend_url?, app_urls?, llm?}` | step 4 only |
| `POST /plan` `{source_path, endpoint, target_url?, username?, run_id?, api_url?, model?}` | step 5: OWASP API test plan (password from `DAST_PASSWORD` env) |
| `GET /scans/{id}/pages` | page list of a finished scan |
| `GET /scans/{id}` / `GET /scans/{id}/endpoints` | result / only the endpoint list |

## Use
```bash
# what the source scan found
.venv/bin/agentic-dast map --source /path/to/app

# --source also takes a git URL: shallow-fetched into agentic-dast/repos/<name>-<hash>/ and updated on later runs.
# Uses your own git login (SSH keys / credential helper); --ref picks a branch, tag or commit.
.venv/bin/agentic-dast login --url http://localhost:4200 --source https://gitlab.com/team/app.git --ref develop --user alice

# log in. The password comes from DAST_PASSWORD or a hidden prompt, never from the command line
DAST_PASSWORD=... .venv/bin/agentic-dast login --url http://localhost:4200 --source /path/to/app --user alice
    [--agent]                   # always use the LLM agent; the source code becomes its hints
    [--llm-provider ollama|claude-cli] [--model M] [--headed] [--max-actions 20]

# REST API
.venv/bin/agentic-dast serve --port 8000
curl -X POST localhost:8000/scans -H 'content-type: application/json' \
  -d '{"target_url":"http://localhost:4200","source_path":"/path/to/app","username":"alice","password":"..."}'
curl localhost:8000/scans/<id>
```
The exit code is 0 only for `OK`.

The verdict is one of:
- `OK`: logged in
- `FAILED`: credentials rejected, or the login could not be completed
- `BLOCKED`: CAPTCHA, an SMS/email code, or SSO only
- `UNSURE`: the signals disagree

Each run writes to `runs/<id>/`:
- `result.json`: verdict, signals, events
- `recipe.json`: replayable steps, with placeholders only
- `storage_state.json`: the logged-in session. It is sensitive and gitignored
- `network.json`
- screenshots

## Not covered yet
CAPTCHA, SMS/email codes and SSO redirects are reported as `BLOCKED`. Crawling and attacks are later phases.

## Tests
```bash
cd core && arch -arm64 cargo test         # locator map: HTML, JSX, Angular, signup ranking, routes
cd backend && .venv/bin/pytest -q         # fast path, wrong password -> FAILED, no secrets in files, TOTP
```

##sample test 

DAST_PASSWORD='CompanyUser1!' .venv/bin/agentic-dast scan \
    --url http://localhost:4200 --source ~/git-lab/ssir --user mariam_nexacom \
    --agent --llm-provider claude-cli \
    --endpoint "GET /api/v1/documents/{id}/download" --reveal-token