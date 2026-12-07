//! REST endpoint discovery for any language.
//!
//! Grammars come from tree-sitter-language-pack (371 languages, downloaded on first use and cached).
//! Routes are found by one language-agnostic rule: a call / annotation / decorator / attribute / macro whose name
//! says an HTTP method (`GetMapping`, `router.post`, `HttpGet`, `r.GET`, `svr.Post`) or "route" (`RequestMapping`,
//! `Route`, `HandleFunc`, `CROW_ROUTE`, `path`), with a path argument. Prefixes come from class-level annotations,
//! group variables (`g := r.Group("/api")`) and enclosing route/group blocks. Client calls (`http.get`, `fetch`,
//! axios, requests...) are collected too, with base URLs resolved through variables (`environment.apiUrl`).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;
use tree_sitter::{Language, Node, Parser};
use tree_sitter_language_pack as tslp;

#[derive(Serialize, Clone, Debug)]
pub struct Endpoint {
    pub method: String,
    pub path: String,
    /// server | client | both
    pub found_in: String,
    pub server: Vec<String>,
    pub client: Vec<String>,
    pub hosts: Vec<String>,
}

#[derive(Serialize, Debug, Default, Clone)]
pub struct LangStat {
    pub files: usize,
    pub server_routes: usize,
    pub client_calls: usize,
    pub no_grammar: usize,
}

/// Where the API listens, from config or code: `port`, `base_path` (context path) or a full `url`.
#[derive(Serialize, Debug, Clone)]
pub struct Hint {
    pub kind: String,
    pub value: String,
    pub at: String,
}

/// A parsed file that looks like HTTP server code but where no route was recognised (input for the LLM step).
#[derive(Serialize, Debug, Clone)]
pub struct QuietFile {
    pub file: String,
    pub language: String,
    pub score: usize,
}

/// `app.use('/api', usersRouter)`: a prefix for routes that live in another file.
#[derive(Serialize, Debug, Clone)]
pub struct Mount {
    pub file: String,
    pub line: usize,
    pub path: String,
    pub target: String,
}

#[derive(Serialize, Debug, Default)]
pub struct EndpointReport {
    pub root: String,
    pub files_parsed: usize,
    pub languages: BTreeMap<String, LangStat>,
    pub endpoints: Vec<Endpoint>,
    pub hints: Vec<Hint>,
    pub quiet_files: Vec<QuietFile>,
    pub mounts: Vec<Mount>,
    /// Frontend page routes and links (see `pages.rs`); folder-based routing is added in Python.
    pub pages: Vec<crate::pages::PageRaw>,
    pub gaps: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Side {
    Server,
    Client,
}

#[derive(Debug)]
struct Raw {
    side: Side,
    methods: Vec<String>,
    path: String,
    base: Option<String>,
    line: usize,
}

#[derive(Clone, Debug)]
struct Binding {
    base: Option<String>,
    rest: String,
}

#[derive(Default)]
pub(crate) struct FileOut {
    raws: Vec<Raw>,
    bindings: HashMap<String, Vec<Binding>>,
    groups: HashMap<String, String>,
    mounts: Vec<(usize, String, String)>,
    pub(crate) pages: Vec<crate::pages::PageRaw>,
}

pub(crate) struct FileScan<'a> {
    pub(crate) src: &'a str,
    pub(crate) out: FileOut,
    routes_file: bool,
}

const VERBS: [&str; 7] = ["get", "post", "put", "patch", "delete", "head", "options"];
const VERB_OK: [&str; 11] = ["http", "mapping", "map", "method", "route", "async", "request", "api", "to", "handle", "del"];
const ROUTE_CORE: [&str; 10] = ["route", "mapping", "path", "url", "handle", "endpoint", "match", "resource", "resources", "method"];
const ROUTE_OK: [&str; 13] = ["routes", "any", "all", "api", "crow", "add", "to", "re", "func", "request", "http", "register", "rule"];
const GROUP_CORE: [&str; 9] = ["group", "prefix", "namespace", "scope", "nest", "blueprint", "router", "controller", "area"];
const GROUP_OK: [&str; 6] = ["route", "api", "new", "with", "set", "rest"];
const MOUNT: [&str; 4] = ["use", "include", "mount", "register"];
const MOUNT_OK: [&str; 6] = ["router", "routes", "blueprint", "app", "api", "url"];
const PATH_KEYS: [&str; 11] = ["value", "path", "paths", "url", "uri", "prefix", "url_prefix", "route", "template", "rule", "pattern"];
const SKIP_LANGS: [&str; 31] = [
    "batch",
    "html", "css", "scss", "sass", "less", "json", "jsonc", "json5", "yaml", "toml", "xml", "markdown", "csv", "ini",
    "properties", "svg", "dockerfile", "make", "cmake", "gitignore", "gitattributes", "diff", "bash", "powershell", "sql",
    "graphql", "proto", "hcl", "latex", "rst",
];

static CLIENT_RECV: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)http|axios|client|fetch|ajax|request|resttemplate|webclient|session|superagent|\bapi\b|\$http|\bgot\b|\bky\b").unwrap()
});
static TEST_FILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(^|/)(tests?|__tests__|specs?|e2e|cypress|testdata|fixtures?)/|\.(spec|test)\.\w+$|(Tests?|IT)\.(java|kt|cs|scala)$|_test\.(go|py|rb|exs?)$|(^|/)test_[^/]*\.py$").unwrap()
});
static EXPLICIT_VERBS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"\b(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\b|\b(Get|Post|Put|Patch|Delete)\b|["'](get|post|put|patch|delete)["']|\b(get|post|put|patch|delete)\s*\("#).unwrap()
});
static FETCH_METHOD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?i)method\s*[:=]\s*["'](\w+)["']"#).unwrap());
static INTERP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\$\{([^}]*)\}|#\{([^}]*)\}|\\\(([^)]*)\)").unwrap());
static BRACE_INTERP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\{([^{}]*)\}").unwrap());
static LEAD_INTERP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:\$\{([^}]*)\}|#\{([^}]*)\})").unwrap());
static LEAD_BRACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\{([^{}]*)\}").unwrap());
static PATH_CHARS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Za-z0-9_\-.~/{}:<>\[\]*$@]*$").unwrap());
static STATIC_FILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\.(html?|js|mjs|css|scss|png|jpe?g|gif|svg|ico|woff2?|ttf|map|txt|md|pdf|zip|xml|ya?ml|properties|java|ts|py|rb|go|php)$").unwrap()
});
static FS_OR_MIME: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(/(tmp|etc|usr|var|home|opt|dev|proc|bin|sbin|Users|Library|System)(/|$)|(application|text|image|multipart|audio|video|font)/)").unwrap()
});
static PARAM_FORMS: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    vec![
        (Regex::new(r"\{\s*\*?(\w+)[^}]*\}").unwrap(), "{$1}"),
        (Regex::new(r"<(?:\w+:)?(\w+)>").unwrap(), "{$1}"),
        (Regex::new(r"(^|/):(\w+)").unwrap(), "$1{$2}"),
        (Regex::new(r"\[(\w+)\]").unwrap(), "{$1}"),
    ]
});
static ANY_PARAM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\{[^}]*\}").unwrap());

pub fn endpoints(root: &Path, grammar_dir: Option<&Path>) -> EndpointReport {
    if let Some(d) = grammar_dir {
        let _ = tslp::configure(&tslp::PackConfig { cache_dir: Some(d.to_path_buf()), ..Default::default() });
    }
    let mut rep = EndpointReport { root: root.to_string_lossy().into_owned(), ..Default::default() };
    let mut grammars: HashMap<&'static str, Option<Language>> = HashMap::new();
    let mut files: Vec<(String, FileOut)> = Vec::new();
    for ent in crate::walk(root) {
        let p = ent.path();
        let rel = p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/");
        if TEST_FILE.is_match(&rel) {
            continue;
        }
        let fname = rel.rsplit('/').next().unwrap_or("").to_ascii_lowercase();
        if CONFIG_FILE.is_match(&fname) {
            if let Ok(src) = std::fs::read_to_string(p) {
                config_hints(&rel, &src, &mut rep.hints);
            }
        }
        let Some(lang) = tslp::detect_language(&p.to_string_lossy()) else { continue };
        if SKIP_LANGS.contains(&lang) {
            if lang == "html" {                                 // templates: links only (routerLink, href)
                if let Ok(src) = std::fs::read_to_string(p) {
                    crate::pages::links(&rel, &src, &mut rep.pages);
                }
            }
            continue;
        }
        let Ok(src) = std::fs::read_to_string(p) else { continue };
        code_hints(&rel, &src, &mut rep.hints);
        crate::pages::links(&rel, &src, &mut rep.pages);
        let stat = rep.languages.entry(lang.to_string()).or_default();
        let g = grammars.entry(lang).or_insert_with(|| tslp::get_language_with_deadline(lang, 120.0).ok());
        let Some(language) = g.clone() else {
            stat.no_grammar += 1;
            continue;
        };
        let mut parser = Parser::new();
        if parser.set_language(&language).is_err() {
            stat.no_grammar += 1;
            continue;
        }
        let Some(tree) = parser.parse(&src, None) else { continue };
        stat.files += 1;
        rep.files_parsed += 1;
        let routes_file = rel.rsplit('/').next().is_some_and(|n| n.to_ascii_lowercase().contains("route"));
        let mut f = FileScan { src: &src, out: FileOut::default(), routes_file };
        f.walk(tree.root_node(), 0);
        let mut out = f.out;
        for mut pg in std::mem::take(&mut out.pages) {
            pg.file = rel.clone();
            rep.pages.push(pg);
        }
        stat.server_routes += out.raws.iter().filter(|r| r.side == Side::Server).count();
        stat.client_calls += out.raws.iter().filter(|r| r.side == Side::Client).count();
        if out.raws.is_empty() {
            let score = SERVERISH.find_iter(&src).count();
            if score >= 2 {
                rep.quiet_files.push(QuietFile { file: rel.clone(), language: lang.to_string(), score });
            }
        }
        files.push((rel, out));
    }
    resolve_and_merge(&mut rep, &files);
    for (lang, s) in &rep.languages {
        if s.no_grammar > 0 {
            rep.gaps.push(format!("{} {lang} file(s) skipped: grammar could not be downloaded", s.no_grammar));
        } else if s.files >= 3 && s.server_routes == 0 && s.client_calls == 0 {
            rep.gaps.push(format!("{} {lang} file(s) parsed, no routes or API calls recognised", s.files));
        }
    }
    for (rel, f) in &files {
        for (line, path, target) in &f.mounts {
            rep.gaps.push(format!("{rel}:{line}: mount '{path}' -> {target} (prefix for routes in another file not applied)"));
            rep.mounts.push(Mount { file: rel.clone(), line: *line, path: path.clone(), target: target.clone() });
        }
    }
    rep.quiet_files.sort_by(|a, b| b.score.cmp(&a.score).then(a.file.cmp(&b.file)));
    rep.quiet_files.truncate(30);
    let mut seen = std::collections::HashSet::new();
    rep.hints.retain(|h| seen.insert((h.kind.clone(), h.value.clone())));
    rep
}

static CONFIG_FILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(application|bootstrap)[\w.-]*\.(ya?ml|properties)$|^\.env(\.[\w.-]+)?$|^appsettings[\w.-]*\.json$|^launchsettings\.json$|^config[\w.-]*\.(ya?ml|toml|json)$").unwrap()
});
static SERVERISH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(createServer|HttpServlet|WebServlet|doGet|doPost|ListenAndServe|serve_forever|BaseHTTPRequestHandler|do_GET|do_POST",
        r"|http_server|mg_http_\w+|MHD_\w+|civetweb|evhttp\w*|beast::http|req\.url|request\.(?:path|uri|url|method)|REQUEST_URI",
        r"|PATH_INFO|getRequestURI|getPathInfo|url-pattern|urlpatterns|HandlerFunc|on_request|handle_request|uri_path|http_method)\b",
        r"|strcmp\s*\([^)]*(?:uri|url|path)"
    ))
    .unwrap()
});
static LISTEN: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"\.listen\(\s*(\d{2,5})\b",
        r#"(?:ListenAndServe|\.Run|\.bind|\.Listen|run_simple|serve)\(\s*\(?\s*["'][\w.\-]*:(\d{2,5})["']"#,
        r"(?:app|uvicorn|web)\.run(?:_app)?\([^)]*\bport\s*=\s*(\d{2,5})",
        r"\bPORT\b[^\n]{0,20}?(?:\|\||\?\?|\bor\b|,)\s*['\x22]?(\d{2,5})",
    ]
    .iter()
    .map(|r| Regex::new(r).unwrap())
    .collect()
});
static BASE_PATH_CODE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?:UsePathBase|root_path\s*=|setContextPath|context_path\s*=)\(?\s*["'](/[\w\-./]*)["']"#).unwrap());
static URL_VALUE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::\]|\*|\+)(?::\d{2,5})?").unwrap());

fn code_hints(rel: &str, src: &str, out: &mut Vec<Hint>) {
    for (i, line) in src.lines().enumerate().filter(|(_, l)| l.len() < 500) {
        for re in LISTEN.iter() {
            if let Some(c) = re.captures(line) {
                out.push(Hint { kind: "port".into(), value: c[1].into(), at: format!("{rel}:{}", i + 1) });
            }
        }
        if let Some(c) = BASE_PATH_CODE.captures(line) {
            out.push(Hint { kind: "base_path".into(), value: c[1].into(), at: format!("{rel}:{}", i + 1) });
        }
    }
}

/// application.yml / .properties / .env / appsettings.json / launchSettings.json: server port, context path, URLs.
fn config_hints(rel: &str, src: &str, out: &mut Vec<Hint>) {
    let mut stack: Vec<(usize, String)> = vec![];       // YAML parent keys by indent
    for (i, raw) in src.lines().enumerate() {
        let line = raw.split(" #").next().unwrap_or("");
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("//") {
            continue;
        }
        let at = format!("{rel}:{}", i + 1);
        let indent = line.len() - line.trim_start().len();
        while stack.last().is_some_and(|(n, _)| *n >= indent) {
            stack.pop();
        }
        let Some((k, v)) = t.split_once(['=', ':']) else { continue };
        let key = k.trim().trim_matches(['"', '\'']).to_ascii_lowercase();
        let val = v.trim().trim_matches(['"', '\'', ',']).to_string();
        let full = stack.iter().map(|(_, s)| s.as_str()).chain([key.as_str()]).collect::<Vec<_>>().join(".");
        if val.is_empty() {
            stack.push((indent, key.clone()));
        }
        let num = val.trim_start_matches("${").split([':', '}']).filter(|x| x.chars().all(|c| c.is_ascii_digit()) && !x.is_empty()).last().map(str::to_string);
        if full == "server.port" || key == "port" && (stack.is_empty() && rel.contains(".env")) || key == "server_port" {
            if let Some(n) = num {
                out.push(Hint { kind: "port".into(), value: n, at: at.clone() });
            }
        }
        if full.ends_with("context-path") || full.ends_with("context_path") || full.ends_with("contextpath") || full.ends_with("base-path") || full.ends_with("pathbase") {
            if val.starts_with('/') {
                out.push(Hint { kind: "base_path".into(), value: val.trim_end_matches('/').to_string(), at: at.clone() });
            }
        }
        for m in URL_VALUE.find_iter(t) {
            if key.contains("url") || key.contains("urls") || key.contains("applicationurl") {
                out.push(Hint { kind: "url".into(), value: m.as_str().replace(['*', '+'], "localhost").replace("0.0.0.0", "localhost"), at: at.clone() });
            }
        }
    }
}

// ---- per-file scan -----------------------------------------------------------------------------------------

pub(crate) fn is_string(k: &str) -> bool {
    (k.contains("string") || k == "template_literal") && !k.contains("content") && !k.contains("fragment") && !k.contains("escape")
}

fn is_call_like(k: &str) -> bool {
    ["call", "invocation", "annotation", "decorator", "attribute", "macro"].iter().any(|w| k.contains(w))
        && !["argument", "name", "signature", "identifier", "type"].iter().any(|w| k.contains(w))
}

fn is_annotation(k: &str) -> bool {
    ["annotation", "decorator", "attribute"].iter().any(|w| k.contains(w))
}

fn is_binding(k: &str) -> bool {
    ["assignment", "declarator", "pair", "property", "field", "const", "var_spec", "let_decl", "static_item", "short_var"]
        .iter()
        .any(|w| k.contains(w))
        && !["identifier", "name", "access", "signature", "type", "list", "expression"].iter().any(|w| k.contains(w))
}

fn tokens(name: &str) -> Vec<String> {
    let mut out = vec![];
    for word in name.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()) {
        let ch: Vec<char> = word.chars().collect();
        let mut cur = String::new();
        for i in 0..ch.len() {
            let (c, prev, next) = (ch[i], i.checked_sub(1).map(|j| ch[j]), ch.get(i + 1).copied());
            let boundary = c.is_ascii_uppercase()
                && prev.is_some_and(|p| p.is_ascii_lowercase() || p.is_ascii_digit()
                    || (p.is_ascii_uppercase() && next.is_some_and(|n| n.is_ascii_lowercase())));
            if boundary && !cur.is_empty() {
                out.push(cur.to_ascii_lowercase());
                cur.clear();
            }
            cur.push(c);
        }
        if !cur.is_empty() {
            out.push(cur.to_ascii_lowercase());
        }
    }
    out
}

fn verb_of(t: &[String]) -> Option<String> {
    let v = t.iter().find(|x| VERBS.contains(&x.as_str()) || x.as_str() == "del")?;
    t.iter()
        .all(|x| VERBS.contains(&x.as_str()) || VERB_OK.contains(&x.as_str()))
        .then(|| if v == "del" { "DELETE".into() } else { v.to_ascii_uppercase() })
}

fn all_in(t: &[String], core: &[&str], ok: &[&str]) -> bool {
    !t.is_empty() && t.iter().any(|x| core.contains(&x.as_str())) && t.iter().all(|x| core.contains(&x.as_str()) || ok.contains(&x.as_str()))
}

pub(crate) fn last_ident(expr: &str) -> String {
    expr.rsplit(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$')).find(|s| !s.is_empty()).unwrap_or("").to_string()
}

struct Call<'t> {
    recv: String,
    name: String,
    toks: Vec<String>,
    args: Option<Node<'t>>,
    head_end: usize,
}

impl<'a> FileScan<'a> {
    pub(crate) fn text(&self, n: Node) -> &'a str {
        &self.src[n.byte_range()]
    }

    fn walk(&mut self, n: Node, depth: usize) {
        if depth > 600 {
            return;
        }
        let k = n.kind();
        if is_binding(k) {
            self.binding(n);
        }
        if is_call_like(k) {
            self.call(n);
        }
        self.page_node(n);
        let mut c = n.walk();
        let kids: Vec<Node> = n.children(&mut c).collect();
        for ch in kids {
            self.walk(ch, depth + 1);
        }
    }

    fn call_info<'t>(&self, n: Node<'t>) -> Call<'t> {
        let is_args = |k: &str| k.contains("argument") || k == "token_tree";
        let mut c = n.walk();
        let kids: Vec<Node<'t>> = n.children(&mut c).collect();
        let args = kids.iter().copied().filter(|ch| is_args(ch.kind())).last().or_else(|| {
            kids.iter().filter(|ch| ch.kind().contains("suffix")).find_map(|s| {
                let mut c2 = s.walk();
                let found = s.children(&mut c2).find(|g| is_args(g.kind()));
                found
            })
        });
        let head = match args {
            Some(a) => &self.src[n.start_byte()..a.start_byte()],
            None => {
                let t = self.text(n);
                &t[..t.find(|c: char| c == '(' || c == '"' || c == '\'' || c == '`' || c == '{' || c.is_whitespace()).unwrap_or(t.len())]
            }
        };
        let head = head.trim().trim_start_matches(['@', '#', '[', '!']).trim_end_matches(['!', '?', '(']);
        let mut depth = 0;
        let cleaned: String = head
            .chars()
            .filter(|&ch| {
                match ch {
                    '<' => depth += 1,
                    '>' if depth > 0 => {
                        depth -= 1;
                        return false;
                    }
                    _ => {}
                }
                depth == 0
            })
            .collect();
        let parts: Vec<&str> = cleaned.split(['.', ':', '-', '>', ' ', '\n']).filter(|s| !s.is_empty()).collect();
        let name = parts.last().copied().unwrap_or("").to_string();
        let recv = parts[..parts.len().saturating_sub(1)].join(".");
        Call { toks: tokens(&name), recv, name, args, head_end: args.map(|a| a.start_byte()).unwrap_or(n.end_byte()) }
    }

    /// (content after any leading base expression, leading base expression)
    pub(crate) fn string_value(&self, s: Node) -> (String, Option<String>) {
        let raw = self.text(s);
        let Some(q) = raw.find(['"', '\'', '`']) else { return (raw.to_string(), None) };
        let prefix = &raw[..q];
        let qc = raw.as_bytes()[q] as char;
        let n = raw[q..].chars().take_while(|&c| c == qc).count().min(3);
        let n = if n == 2 { 1 } else { n };
        let inner = raw[q + n..].strip_suffix(&qc.to_string().repeat(n)).unwrap_or(&raw[q + n..]);
        let braces = prefix.contains(['f', 'F', '$']);
        let (base, rest) = if let Some(m) = LEAD_INTERP.captures(inner) {
            (Some(m.get(1).or(m.get(2)).unwrap().as_str().to_string()), &inner[m.get(0).unwrap().end()..])
        } else if braces && LEAD_BRACE.is_match(inner) {
            let m = LEAD_BRACE.captures(inner).unwrap();
            (Some(m[1].to_string()), &inner[m.get(0).unwrap().end()..])
        } else {
            (None, inner)
        };
        let rest = INTERP.replace_all(rest, |c: &regex::Captures| format!("{{{}}}", last_ident(c.get(1).or(c.get(2)).or(c.get(3)).unwrap().as_str())));
        let rest = if braces { BRACE_INTERP.replace_all(&rest, |c: &regex::Captures| format!("{{{}}}", last_ident(&c[1]))).into_owned() } else { rest.into_owned() };
        (rest, base)
    }

    /// First direct positional (or path-named keyword) string argument that looks like a path.
    fn direct_path(&self, args: Node, lenient: bool) -> Option<(String, Option<String>)> {
        let mut c = args.walk();
        for ch in args.named_children(&mut c) {
            let k = ch.kind();
            let cand = if is_string(k) {
                Some(ch)
            } else if k.contains("binary") {
                let r = ch.named_child(ch.named_child_count().saturating_sub(1) as u32).filter(|r| is_string(r.kind()));
                if let (Some(r), Some(l)) = (r, ch.named_child(0)) {
                    let (v, _) = self.string_value(r);
                    if path_like(&v, lenient, true) {
                        return Some((v, Some(self.text(l).to_string())));
                    }
                }
                None
            } else if k.contains("pair") || k.contains("keyword") || k.contains("named") || k.contains("argument") {
                let n = ch.named_child_count();
                let key = (n >= 2).then(|| ch.named_child(0)).flatten().map(|kn| self.text(kn).to_ascii_lowercase());
                if key.as_deref().is_some_and(|k| !PATH_KEYS.contains(&k.trim_matches(['"', '\'']))) {
                    None
                } else {
                    ch.named_child(n.saturating_sub(1) as u32).filter(|v| is_string(v.kind()))
                }
            } else {
                None
            };
            if let Some(s) = cand {
                let (v, base) = self.string_value(s);
                if path_like(&v, lenient, base.is_some()) {
                    return Some((v, base));
                }
            }
        }
        None
    }

    fn binding<'t>(&mut self, n: Node<'t>) {
        if n.named_child_count() < 2 {
            return;
        }
        let unwrap = |x: Node<'t>| if x.kind().contains("list") && x.named_child_count() == 1 { x.named_child(0).unwrap() } else { x };
        let field = |names: &[&str]| names.iter().find_map(|f| n.child_by_field_name(f));
        let key = field(&["name", "key", "left", "pattern"]).unwrap_or_else(|| {
            let mut c = n.walk();
            let first_ident = n.named_children(&mut c).find(|x| x.kind().contains("identifier") || x.kind().contains("name"));
            first_ident.unwrap_or_else(|| n.named_child(0).unwrap())
        });
        let key = unwrap(key);
        let val = unwrap(field(&["value", "right"]).unwrap_or_else(|| n.named_child(n.named_child_count() as u32 - 1).unwrap()));
        let name = last_ident(self.text(key));
        if name.is_empty() || key.id() == val.id() {
            return;
        }
        if is_string(val.kind()) {
            let (rest, base) = self.string_value(val);
            if base.is_some() || rest.starts_with('/') || rest.starts_with("http") {
                self.out.bindings.entry(name).or_default().push(Binding { base, rest });
            }
        } else if is_call_like(val.kind()) {
            let ci = self.call_info(val);
            if all_in(&ci.toks, &GROUP_CORE, &GROUP_OK) {
                if let Some((p, _)) = ci.args.and_then(|a| self.direct_path(a, true)) {
                    let parent = self.out.groups.get(&last_ident(&ci.recv)).cloned().unwrap_or_default();
                    self.out.groups.insert(name, join(&parent, &p));
                }
            }
        }
    }

    fn call(&mut self, n: Node) {
        let k = n.kind();
        let ci = self.call_info(n);
        let verb = verb_of(&ci.toks);
        let routey = all_in(&ci.toks, &ROUTE_CORE, &ROUTE_OK);
        let fetch = ci.name == "fetch" || ci.name == "axios" || ci.name == "$http";
        let ann = is_annotation(k);
        if all_in(&ci.toks, &MOUNT, &MOUNT_OK) && !ann && verb.is_none() && !routey {
            if let (Some((p, _)), Some(args)) = (ci.args.and_then(|a| self.direct_path(a, false)).filter(|(p, _)| !p.contains('*')), ci.args) {
                let mut c = args.walk();
                let target = args.named_children(&mut c).filter(|x| !is_string(x.kind())).last().map(|x| self.text(x).to_string()).unwrap_or_default();
                self.out.mounts.push((n.start_position().row + 1, p, target));
            }
            return;
        }
        if verb.is_none() && !routey && !fetch {
            return;
        }
        let line = n.start_position().row + 1;
        let group_recv = self.out.groups.contains_key(&last_ident(&ci.recv));
        let client = fetch || (verb.is_some() && !ann && !group_recv && CLIENT_RECV.is_match(&ci.recv));
        if client {
            let Some(args) = ci.args else { return };
            let (path, base) = match self.direct_path(args, false) {
                Some(x) => x,
                None => match args.named_child(0) {
                    Some(a) if !is_string(a.kind()) && !a.kind().contains("literal") => (String::new(), Some(self.text(a).to_string())),
                    _ => return,
                },
            };
            let method = verb.unwrap_or_else(|| {
                FETCH_METHOD.captures(self.text(args)).map(|c| c[1].to_ascii_uppercase()).unwrap_or_else(|| "GET".into())
            });
            self.out.raws.push(Raw { side: Side::Client, methods: vec![method], path, base, line });
            return;
        }
        // DSL route files (Rails/Sinatra `get 'login'`) write paths without a leading slash
        if ann && is_class_level(n) {
            return;                                         // `@RequestMapping("/api")` on a class: a prefix, not a route
        }
        let lenient = ann || routey || (ci.recv.is_empty() && self.routes_file);
        let mut path = ci.args.and_then(|a| self.direct_path(a, lenient)).map(|(p, _)| p);
        if path.is_none() && verb.is_some() {
            path = self.chain_path(n, ci.head_end);       // router.route('/x').get(h)
        }
        let bare_attr = k.contains("annotation") || (k.contains("attribute") && n.parent().is_some_and(|p| p.kind().contains("attribute")));
        if path.is_none() && bare_attr && ci.args.is_none() {
            path = Some(String::new());                     // `@GetMapping` / `[HttpPost]` on the class prefix
        }
        let Some(path) = path.filter(|p| !p.starts_with("http")) else { return };   // server routes are never absolute URLs
        if routey && verb.is_none() && self.has_nested_routes(n) {
            return;                                         // a route block (Ktor `route("/api") { get(...) }`): prefix only
        }
        let methods = match verb {
            Some(v) => vec![v],
            None => {
                let args_text = ci.args.map(|a| self.text(a)).unwrap_or("");
                let mut v: Vec<String> = EXPLICIT_VERBS
                    .captures_iter(&args_text[..args_text.len().min(400)])
                    .map(|c| c.iter().skip(1).flatten().next().unwrap().as_str().to_ascii_uppercase())
                    .collect();
                if v.is_empty() {
                    v = self.chained_verbs(n);              // CROW_ROUTE(app, "/x").methods("POST"_method)
                }
                v.dedup();
                if v.is_empty() { vec!["ANY".into()] } else { v }
            }
        };
        let mut prefix = String::new();
        if ann {
            prefix = self.class_prefix(n);
        }
        prefix = join(&prefix, &self.ancestor_prefix(n));
        if let Some(g) = self.out.groups.get(&last_ident(&ci.recv)) {
            prefix = join(&prefix, g);
        }
        prefix = join(&prefix, &self.head_prefix(n, ci.head_end));
        self.out.raws.push(Raw { side: Side::Server, methods, path: join(&prefix, &path), base: None, line });
    }

    fn chained_verbs(&self, n: Node) -> Vec<String> {
        let mut cur = n.parent();
        for _ in 0..4 {
            let Some(a) = cur else { break };
            if is_call_like(a.kind()) {
                let ci = self.call_info(a);
                if n.end_byte() <= ci.head_end {
                    let t = ci.args.map(|x| self.text(x)).unwrap_or("");
                    return EXPLICIT_VERBS
                        .captures_iter(&t[..t.len().min(400)])
                        .map(|c| c.iter().skip(1).flatten().next().unwrap().as_str().to_ascii_uppercase())
                        .collect();
                }
            }
            cur = a.parent();
        }
        vec![]
    }

    fn calls_in_head<'t>(&self, n: Node<'t>, head_end: usize) -> Vec<Node<'t>> {
        let mut out = vec![];
        let mut stack: Vec<Node> = {
            let mut c = n.walk();
            n.children(&mut c).filter(|ch| ch.end_byte() <= head_end).collect()
        };
        while let Some(x) = stack.pop() {
            if is_call_like(x.kind()) {
                out.push(x);
            }
            let mut c = x.walk();
            stack.extend(x.children(&mut c));
        }
        out
    }

    fn chain_path(&self, n: Node, head_end: usize) -> Option<String> {
        self.calls_in_head(n, head_end).into_iter().find_map(|c| {
            let ci = self.call_info(c);
            if all_in(&ci.toks, &ROUTE_CORE, &ROUTE_OK) { ci.args.and_then(|a| self.direct_path(a, true)).map(|x| x.0) } else { None }
        })
    }

    fn head_prefix(&self, n: Node, head_end: usize) -> String {
        let mut p = String::new();
        for c in self.calls_in_head(n, head_end).into_iter().rev() {
            let ci = self.call_info(c);
            if all_in(&ci.toks, &GROUP_CORE, &GROUP_OK) {
                if let Some((x, _)) = ci.args.and_then(|a| self.direct_path(a, true)) {
                    p = join(&p, &x);
                }
            }
        }
        p
    }

    fn has_nested_routes(&self, n: Node) -> bool {
        let mut stack = vec![n];
        let mut seen = 0;
        while let Some(x) = stack.pop() {
            seen += 1;
            if seen > 5000 {
                return false;
            }
            if x.id() != n.id() && is_call_like(x.kind()) {
                let ci = self.call_info(x);
                if (verb_of(&ci.toks).is_some() || all_in(&ci.toks, &ROUTE_CORE, &ROUTE_OK))
                    && ci.args.and_then(|a| self.direct_path(a, false)).is_some()
                {
                    return true;
                }
            }
            let mut c = x.walk();
            stack.extend(x.children(&mut c));
        }
        false
    }

    /// Prefixes from enclosing route/group blocks: `route("/api") { ... }`, `Route::prefix('api')->group(fn () { ... })`.
    fn ancestor_prefix(&self, n: Node) -> String {
        let mut parts = vec![];
        let mut cur = n.parent();
        let mut hops = 0;
        while let Some(a) = cur {
            hops += 1;
            if hops > 40 {
                break;
            }
            if is_call_like(a.kind()) && !is_annotation(a.kind()) {
                let ci = self.call_info(a);
                let mut got = None;
                if all_in(&ci.toks, &GROUP_CORE, &GROUP_OK) || all_in(&ci.toks, &ROUTE_CORE, &ROUTE_OK) {
                    got = ci.args.and_then(|x| self.direct_path(x, true)).map(|x| x.0);
                }
                let head = self.head_prefix(a, ci.head_end);
                parts.push(join(&head, &got.unwrap_or_default()));
            }
            cur = a.parent();
        }
        parts.into_iter().rev().fold(String::new(), |acc, p| join(&acc, &p))
    }

    /// Class-level route annotation: Spring `@RequestMapping("/api")`, NestJS `@Controller('users')`, ASP.NET `[Route("api/x")]`.
    fn class_prefix(&self, n: Node) -> String {
        let mut cur = n.parent();
        while let Some(a) = cur {
            let k = a.kind();
            if is_class_like(k) {
                let mut heads: Vec<Node> = vec![];
                let mut c = a.walk();
                for ch in a.children(&mut c) {
                    if !ch.kind().contains("body") && a.child_by_field_name("body").map(|b| b.id()) != Some(ch.id()) {
                        heads.push(ch);
                    }
                }
                let mut s = a.prev_named_sibling();
                while let Some(x) = s.filter(|x| is_annotation(x.kind())) {
                    heads.push(x);
                    s = x.prev_named_sibling();
                }
                if let Some(p) = a.parent().filter(|p| p.kind().contains("decorated")) {
                    let mut c = p.walk();
                    heads.extend(p.children(&mut c).filter(|x| is_annotation(x.kind())));
                }
                let mut stack = heads;
                while let Some(x) = stack.pop() {
                    if is_call_like(x.kind()) {
                        let ci = self.call_info(x);
                        if all_in(&ci.toks, &ROUTE_CORE, &ROUTE_OK) || all_in(&ci.toks, &GROUP_CORE, &GROUP_OK) {
                            if let Some((p, _)) = ci.args.and_then(|g| self.direct_path(g, true)) {
                                return p;
                            }
                        }
                    }
                    let mut c = x.walk();
                    stack.extend(x.children(&mut c));
                }
                return String::new();
            }
            cur = a.parent();
        }
        String::new()
    }
}

fn is_class_like(k: &str) -> bool {
    (k.contains("class") || k.contains("impl") || k.contains("interface") || k.contains("object_declaration"))
        && !k.contains("body")
        && !k.contains("name")
}

/// True when an annotation decorates a class (it sits in the class header, not inside the class body).
fn is_class_level(n: Node) -> bool {
    let mut prev = n;
    let mut cur = n.parent();
    while let Some(a) = cur {
        if is_class_like(a.kind()) {
            let in_body = prev.kind().contains("body") || a.child_by_field_name("body").is_some_and(|b| b.id() == prev.id());
            return !in_body;
        }
        if a.kind().contains("body") || a.kind().contains("block") || a.kind().contains("function") || a.kind().contains("method") {
            return false;
        }
        prev = a;
        cur = a.parent();
    }
    // decorators that are siblings of the class they decorate (Python decorated_definition, Rust attribute items)
    n.parent().is_some_and(|p| p.kind().contains("decorated") && p.child_by_field_name("definition").is_some_and(|d| is_class_like(d.kind())))
}

fn path_like(s: &str, lenient: bool, has_base: bool) -> bool {
    if s.len() > 200 || s.chars().any(char::is_whitespace) || STATIC_FILE.is_match(s) || FS_OR_MIME.is_match(s) {
        return false;
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return true;
    }
    if !PATH_CHARS.is_match(s) || s.starts_with("//") {
        return false;
    }
    s.starts_with('/') || (has_base && (s.is_empty() || s.starts_with('/'))) || (lenient && !s.is_empty() && !s.contains("::"))
}

pub(crate) fn join(a: &str, b: &str) -> String {
    let (a, b) = (a.trim_end_matches('/'), b.trim_start_matches('/'));
    match (a.is_empty(), b.is_empty()) {
        (true, true) => String::new(),
        (true, false) => format!("/{b}"),
        (false, true) => if a.starts_with('/') || a.starts_with("http") { a.to_string() } else { format!("/{a}") },
        (false, false) => {
            let a = if a.starts_with('/') || a.starts_with("http") { a.to_string() } else { format!("/{a}") };
            format!("{a}/{b}")
        }
    }
}

fn normalize(p: &str) -> String {
    let mut s = p.to_string();
    for (re, rep) in PARAM_FORMS.iter() {
        s = re.replace_all(&s, *rep).into_owned();
    }
    let s = s.split('?').next().unwrap_or("").trim_end_matches('/').to_string();
    if s.is_empty() { "/".into() } else if s.starts_with('/') { s } else { format!("/{s}") }
}

fn split_host(url: &str) -> (Option<String>, String) {
    if let Some(rest) = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://")) {
        let scheme = if url.starts_with("https") { "https" } else { "http" };
        let (host, path) = rest.split_once('/').map(|(h, p)| (h, format!("/{p}"))).unwrap_or((rest, "/".into()));
        return (Some(format!("{scheme}://{host}")), path);
    }
    (None, url.to_string())
}

// ---- cross-file resolution and merge -------------------------------------------------------------------------

/// Resolve a base expression (`this.apiUrl`, `environment.apiUrl`, `BASE_URL`) through string bindings:
/// the same file first, then other files (preferring absolute localhost URLs).
fn resolve(expr: &str, file: usize, files: &[(String, FileOut)], depth: usize, skip_own: bool) -> Option<String> {
    if depth > 5 {
        return None;
    }
    let name = last_ident(expr);
    let pick = |own: bool| -> Option<(usize, Binding)> {
        let mut c: Vec<(usize, Binding)> = vec![];
        for (i, (_, f)) in files.iter().enumerate() {
            if (i == file) == own {
                if let Some(bs) = f.bindings.get(&name) {
                    c.extend(bs.iter().map(|b| (i, b.clone())));
                }
            }
        }
        c.sort_by_key(|(_, b)| (!b.rest.contains("localhost") as u8, !b.rest.starts_with("http") as u8, b.base.is_some() as u8));
        c.into_iter().next()
    };
    let (i, b) = if skip_own { pick(false)? } else { pick(true).or_else(|| pick(false))? };
    let head = match &b.base {
        // `apiUrl = `${environment.apiUrl}/auth`` refers to another binding of the same name: look elsewhere
        Some(x) => resolve(x, i, files, depth + 1, last_ident(x) == name)?,
        None => String::new(),
    };
    Some(format!("{head}{}", b.rest))
}

fn resolve_and_merge(rep: &mut EndpointReport, files: &[(String, FileOut)]) {
    #[derive(Default)]
    struct Row {
        method: String,
        path: String,
        server: Vec<String>,
        client: Vec<String>,
        hosts: Vec<String>,
    }
    let mut rows: BTreeMap<(String, String), Row> = BTreeMap::new();
    let mut unresolved: Vec<(String, String, String)> = vec![];
    for (i, (rel, f)) in files.iter().enumerate() {
        for r in &f.raws {
            let full = match &r.base {
                Some(b) => match resolve(b, i, files, 0, false) {
                    Some(h) => format!("{h}{}", r.path),
                    None if r.path.is_empty() => continue,
                    None => {
                        for m in &r.methods {
                            unresolved.push((m.clone(), normalize(&r.path), format!("{rel}:{}", r.line)));
                        }
                        continue;
                    }
                },
                None => r.path.clone(),
            };
            let (host, path) = split_host(&full);
            let path = normalize(&path);
            for m in &r.methods {
                let key = (ANY_PARAM.replace_all(&path, "{}").into_owned(), m.clone());
                let row = rows.entry(key).or_insert_with(|| Row { method: m.clone(), path: path.clone(), ..Default::default() });
                let at = format!("{rel}:{}", r.line);
                match r.side {
                    Side::Server => {
                        if !row.server.contains(&at) {
                            row.server.push(at);
                        }
                        row.path = path.clone();      // prefer the server's parameter names
                    }
                    Side::Client => {
                        if !row.client.contains(&at) {
                            row.client.push(at);
                        }
                    }
                }
                if let Some(h) = &host {
                    if !row.hosts.contains(h) {
                        row.hosts.push(h.clone());
                    }
                }
            }
        }
    }
    // client calls whose base could not be resolved: attach to a server route ending with the same path
    for (m, p, at) in unresolved {
        let pk = ANY_PARAM.replace_all(&p, "{}").into_owned();
        let hit = rows.iter_mut().find(|((k, km), r)| km == &m && !r.server.is_empty() && k.ends_with(&pk)).map(|(_, r)| r);
        match hit {
            Some(r) => r.client.push(at),
            None => {
                let r = rows.entry((pk, m.clone())).or_insert_with(|| Row { method: m, path: format!("…{p}"), ..Default::default() });
                r.client.push(at);
            }
        }
    }
    rep.endpoints = rows
        .into_values()
        .map(|r| Endpoint {
            found_in: match (r.server.is_empty(), r.client.is_empty()) {
                (false, false) => "both",
                (false, true) => "server",
                _ => "client",
            }
            .into(),
            method: r.method,
            path: r.path,
            server: r.server,
            client: r.client,
            hosts: r.hosts,
        })
        .collect();
    rep.endpoints.sort_by(|a, b| a.path.trim_start_matches('…').cmp(b.path.trim_start_matches('…')).then(a.method.cmp(&b.method)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(files: &[(&str, &str)]) -> EndpointReport {
        let d = std::env::temp_dir().join(format!("dast-ep-{}", std::process::id() as u64 * 1000 + files.len() as u64 + files[0].0.len() as u64));
        let _ = std::fs::remove_dir_all(&d);
        for (name, body) in files {
            let p = d.join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        }
        let grammars = Path::new(env!("CARGO_MANIFEST_DIR")).join("../grammars");
        let r = endpoints(&d, Some(&grammars));
        let _ = std::fs::remove_dir_all(&d);
        r
    }

    fn has(r: &EndpointReport, method: &str, path: &str, found_in: &str) -> bool {
        let ok = r.endpoints.iter().any(|e| e.method == method && e.path == path && e.found_in == found_in);
        if !ok {
            eprintln!("missing {method} {path} ({found_in}); got:");
            for e in &r.endpoints {
                eprintln!("  {} {} {} {:?} {:?}", e.method, e.path, e.found_in, e.server, e.client);
            }
            eprintln!("gaps: {:?}", r.gaps);
        }
        ok
    }

    #[test]
    fn spring_and_angular_client_merge() {
        let r = scan(&[
            ("backend/src/main/java/x/AuthController.java", r#"
                @RestController
                @RequestMapping("/api/v1/auth")
                public class AuthController {
                    @PostMapping("/login") public R login(@RequestBody LoginRequest r) { return null; }
                    @GetMapping("/{id}") public R one(@PathVariable Long id) { return null; }
                    @PutMapping(value = "/submit", consumes = MediaType.MULTIPART_FORM_DATA_VALUE) public R s() { return null; }
                    @GetMapping public R all() { return null; }
                    @RequestMapping(value = "/legacy", method = RequestMethod.DELETE) public R l() { return null; }
                }"#),
            ("frontend/src/environments/environment.ts", "export const environment = { production: false, apiUrl: 'http://localhost:8080/api/v1' };"),
            ("frontend/src/app/auth.service.ts", r#"
                export class AuthService {
                  private readonly apiUrl =
                    `${environment.apiUrl}/auth`;
                  login(b: any) { return this.http.post<Resp>(`${this.apiUrl}/login`, b); }
                  one(id: number) { return this.http.get(`${this.apiUrl}/${id}`); }
                }"#),
        ]);
        assert!(has(&r, "POST", "/api/v1/auth/login", "both"));
        assert!(has(&r, "GET", "/api/v1/auth/{id}", "both"));
        assert!(has(&r, "PUT", "/api/v1/auth/submit", "server"));
        assert!(has(&r, "GET", "/api/v1/auth", "server"));
        assert!(has(&r, "DELETE", "/api/v1/auth/legacy", "server"));
        assert!(r.endpoints.iter().any(|e| e.hosts == vec!["http://localhost:8080".to_string()]));
    }

    #[test]
    fn express_fastapi_flask_go() {
        let r = scan(&[
            ("server/routes/users.js", "router.get('/users/:id', show);\napp.post('/users', create);\nfetch('/api/items', { method: 'POST' });"),
            ("api/items.py", "router = APIRouter(prefix=\"/items\")\n\n@router.get(\"/{item_id}\")\nasync def read(item_id: int): ...\n\n@app.route(\"/login\", methods=[\"GET\", \"POST\"])\ndef login(): ...\n"),
            ("cmd/main.go", "package main\nfunc main() {\n api := r.Group(\"/api\")\n api.GET(\"/ping\", ping)\n http.HandleFunc(\"/health\", h)\n}\n"),
        ]);
        assert!(has(&r, "GET", "/users/{id}", "server"));
        assert!(has(&r, "POST", "/users", "server"));
        assert!(has(&r, "POST", "/api/items", "client"));
        assert!(has(&r, "GET", "/items/{item_id}", "server"));
        assert!(has(&r, "GET", "/login", "server") && has(&r, "POST", "/login", "server"));
        assert!(has(&r, "GET", "/api/ping", "server"));
        assert!(has(&r, "ANY", "/health", "server"));
    }

    #[test]
    fn csharp_cpp_rust_php_ruby_kotlin() {
        let r = scan(&[
            ("Controllers/OrdersController.cs", "[ApiController]\n[Route(\"api/orders\")]\npublic class OrdersController : ControllerBase {\n  [HttpGet(\"{id}\")] public IActionResult Get(int id) => Ok();\n  [HttpPost] public IActionResult Create() => Ok();\n}\n"),
            ("src/main.cpp", "int main() {\n  CROW_ROUTE(app, \"/hello\").methods(\"POST\"_method)([](){ return \"x\"; });\n  svr.Get(\"/status\", handler);\n}\n"),
            ("src/main.rs", "fn app() -> Router { Router::new().route(\"/users\", get(list).post(create)) }\n#[get(\"/hello/{name}\")]\nasync fn hello() -> String { String::new() }\n"),
            ("routes/web.php", "<?php\nRoute::get('/profile', [ProfileController::class, 'show']);\nRoute::prefix('admin')->group(function () {\n    Route::post('/login', [AdminController::class, 'login']);\n});\n"),
            ("config/routes.rb", "Rails.application.routes.draw do\n  get 'dashboard', to: 'home#index'\n  post '/session', to: 'sessions#create'\nend\n"),
            ("src/Application.kt", "fun Application.module() {\n  routing {\n    route(\"/api\") {\n      get(\"/users\") { call.respond(\"ok\") }\n    }\n  }\n}\n"),
        ]);
        assert!(has(&r, "GET", "/api/orders/{id}", "server"));
        assert!(has(&r, "POST", "/api/orders", "server"));
        assert!(has(&r, "POST", "/hello", "server"));
        assert!(has(&r, "GET", "/status", "server"));
        assert!(has(&r, "GET", "/users", "server") && has(&r, "POST", "/users", "server"));
        assert!(has(&r, "GET", "/hello/{name}", "server"));
        assert!(has(&r, "GET", "/profile", "server"));
        assert!(has(&r, "POST", "/admin/login", "server"));
        assert!(has(&r, "GET", "/dashboard", "server") && has(&r, "POST", "/session", "server"));
        assert!(has(&r, "GET", "/api/users", "server"));
    }
}
