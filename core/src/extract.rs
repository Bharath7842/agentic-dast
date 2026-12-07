//! Extraction: tree-sitter markup -> flat element list -> login form candidates with ranked Playwright locators,
//! plus a language-agnostic line scan for login routes, post-login redirects and login error texts.
//! Everything language-specific is data (extension tables, attribute names, keyword regexes).

use std::collections::{BTreeMap, HashMap};
use std::sync::LazyLock;

use regex::Regex;
use tree_sitter::{Node, Parser};

use crate::{Candidate, Field, Locator, RouteHit};

// ---------------------------------------------------------------------------------------------------------------
// Markup -> elements (one element model for every grammar)
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Grammar {
    Html,
    Jsx,
    Tsx,
}

/// HTML-like templates (Vue, Svelte, Angular, JSP, ERB, Blade, Razor, Jinja...) parse with the HTML grammar;
/// tree-sitter is error tolerant and template expressions are dropped as dynamic values.
pub fn grammar_for(ext: &str) -> Option<Grammar> {
    Some(match ext {
        "html" | "htm" | "xhtml" | "vue" | "svelte" | "jsp" | "jspx" | "erb" | "php" | "phtml" | "cshtml"
        | "razor" | "hbs" | "handlebars" | "mustache" | "ejs" | "njk" | "twig" | "jinja" | "jinja2" | "j2"
        | "tmpl" | "gohtml" | "tpl" | "liquid" | "astro" => Grammar::Html,
        "js" | "jsx" | "mjs" | "cjs" => Grammar::Jsx,
        "tsx" => Grammar::Tsx,
        _ => return None,
    })
}

#[derive(Debug, Clone)]
pub struct El {
    /// Tag as written (`input`, `TextField`, `el-input`).
    pub tag: String,
    /// Static attribute values only, keys lowercased. Bound/templated attributes are left out.
    pub attrs: HashMap<String, String>,
    /// Static inner text, for buttons, links and labels.
    pub text: String,
    pub line: usize,
    /// Index of the enclosing `<form>`.
    pub form: Option<usize>,
    /// Index of the enclosing `<label>` (or label container such as `mat-form-field`).
    pub label: Option<usize>,
}

impl El {
    fn attr(&self, k: &str) -> Option<&str> {
        self.attrs.get(k).map(|s| s.trim()).filter(|s| !s.is_empty())
    }
    fn low(&self) -> String {
        self.tag.to_ascii_lowercase()
    }
}

/// Elements whose label text labels the input inside them (and that Playwright `get_by_label` understands).
const LABEL_CONTAINERS: [&str; 2] = ["label", "mat-form-field"];

pub fn parse(src: &str, g: Grammar) -> Vec<El> {
    let lang: tree_sitter::Language = match g {
        Grammar::Html => tree_sitter_html::LANGUAGE.into(),
        Grammar::Jsx => tree_sitter_javascript::LANGUAGE.into(),
        Grammar::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
    };
    let mut p = Parser::new();
    if p.set_language(&lang).is_err() {
        return vec![];
    }
    let Some(tree) = p.parse(src, None) else { return vec![] };
    let mut out = Vec::new();
    walk(tree.root_node(), src.as_bytes(), g, (None, None), &mut out, 0);
    out
}

fn walk(n: Node, src: &[u8], g: Grammar, ctx: (Option<usize>, Option<usize>), out: &mut Vec<El>, depth: usize) {
    if depth > 400 {
        return;
    }
    let (mut form, mut label) = ctx;
    if let Some((tag, attrs)) = element_head(n, src, g) {
        let low = tag.to_ascii_lowercase();
        let wants_text = low == "button" || low == "label" || low == "a" || low == "mat-label" || low.contains("button")
            || attrs.get("role").is_some_and(|r| r == "button");
        let text = if wants_text { collect_text(n, src) } else { String::new() };
        if low == "mat-label" && !text.is_empty() {
            if let Some(l) = label.filter(|&l| out[l].text.is_empty()) {
                out[l].text = text.clone(); // <mat-form-field><mat-label>Email</mat-label><input matInput>
            }
        }
        let idx = out.len();
        out.push(El { tag, attrs, text, line: n.start_position().row + 1, form, label });
        if low == "form" {
            form = Some(idx);
        }
        if LABEL_CONTAINERS.contains(&low.as_str()) {
            label = Some(idx);
        }
    }
    for ch in kids(n) {
        walk(ch, src, g, (form, label), out, depth + 1);
    }
}

fn element_head(n: Node, src: &[u8], g: Grammar) -> Option<(String, HashMap<String, String>)> {
    let mut attrs = HashMap::new();
    if g == Grammar::Html {
        if n.kind() != "element" {
            return None;
        }
        let head = n.child(0).filter(|h| matches!(h.kind(), "start_tag" | "self_closing_tag"))?;
        let mut tag = None;
        for ch in kids(head) {
            match ch.kind() {
                "tag_name" => tag = Some(txt(ch, src)),
                "attribute" => {
                    if let Some((k, v)) = html_attr(ch, src) {
                        attrs.insert(k, v);
                    }
                }
                _ => {}
            }
        }
        return Some((tag?, attrs));
    }
    let head = match n.kind() {
        "jsx_element" => n.child_by_field_name("open_tag").or_else(|| n.child(0))?,
        "jsx_self_closing_element" => n,
        _ => return None,
    };
    let tag = txt(head.child_by_field_name("name")?, src);
    for ch in kids(head) {
        if ch.kind() == "jsx_attribute" {
            if let Some((k, v)) = jsx_attr(ch, src) {
                attrs.insert(k, v);
            }
        }
    }
    Some((tag, attrs))
}

fn html_attr(n: Node, src: &[u8]) -> Option<(String, String)> {
    let mut name = None;
    let mut val = String::new();
    for ch in kids(n) {
        match ch.kind() {
            "attribute_name" => name = Some(txt(ch, src).to_ascii_lowercase()),
            "attribute_value" => val = txt(ch, src),
            "quoted_attribute_value" => {
                val = kids(ch).into_iter().find(|c| c.kind() == "attribute_value").map(|c| txt(c, src)).unwrap_or_default()
            }
            _ => {}
        }
    }
    let name = name?;
    // Vue `:x` / `@x` / `v-bind:x`, Angular `[x]` / `(x)`, Svelte `bind:x` are runtime values.
    let bound = name.starts_with([':', '@', '[', '(']) || name.starts_with("v-bind") || name.starts_with("bind:");
    (!bound && !is_dynamic(&val)).then_some((name, val))
}

fn jsx_attr(n: Node, src: &[u8]) -> Option<(String, String)> {
    let name = txt(n.named_child(0)?, src).to_ascii_lowercase();
    let val = match n.named_child(1) {
        None => String::new(),
        Some(v) => static_jsx_value(v, src)?,
    };
    Some((name, val))
}

fn static_jsx_value(v: Node, src: &[u8]) -> Option<String> {
    match v.kind() {
        "string" => Some(unquote(&txt(v, src))),
        "template_string" if !kids(v).iter().any(|c| c.kind() == "template_substitution") => Some(unquote(&txt(v, src))),
        "jsx_expression" if v.named_child_count() == 1 => static_jsx_value(v.named_child(0)?, src),
        _ => None,
    }
}

/// Static text under a node: HTML `text`, `jsx_text`, and string literals in `{"..."}`.
fn collect_text(n: Node, src: &[u8]) -> String {
    fn go(n: Node, src: &[u8], acc: &mut Vec<String>, depth: usize) {
        if depth > 50 {
            return;
        }
        match n.kind() {
            "text" | "jsx_text" => acc.push(txt(n, src)),
            "jsx_expression" => {
                if let Some(s) = n.named_child(0).filter(|c| c.kind() == "string") {
                    acc.push(unquote(&txt(s, src)));
                }
                return;
            }
            _ => {}
        }
        for ch in kids(n) {
            go(ch, src, acc, depth + 1);
        }
    }
    let mut acc = Vec::new();
    go(n, src, &mut acc, 0);
    let joined = acc.into_iter().filter(|s| !is_dynamic(s)).collect::<Vec<_>>().join(" ");
    joined.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect()
}

fn is_dynamic(v: &str) -> bool {
    ["{", "<%", "@(", "${", "<?", "#{"].iter().any(|m| v.contains(m))
}

fn unquote(s: &str) -> String {
    s.trim_matches(|c| c == '"' || c == '\'' || c == '`').to_string()
}

fn kids(n: Node) -> Vec<Node> {
    let mut c = n.walk();
    n.children(&mut c).collect()
}

fn txt(n: Node, src: &[u8]) -> String {
    n.utf8_text(src).unwrap_or("").to_string()
}

// ---------------------------------------------------------------------------------------------------------------
// Elements -> login form candidates
// ---------------------------------------------------------------------------------------------------------------

static USER_HINT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)user|e-?mail|login|account|phone|mobile|ident|uname|member").unwrap());
static LOGIN_BTN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(log\s*-?\s*in|sign\s*-?\s*in|anmelden|connexion|iniciar)\b").unwrap());
static GENERIC_BTN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\b(continue|next|submit|enter|go)\b").unwrap());
static LOGIN_PATH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)log-?in|sign-?_?in|auth|session").unwrap());
static NOT_LOGIN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)regist|sign-?_?up|reset|forgot|change|new-?password|create|invite").unwrap());

const NOT_TEXT_TYPES: [&str; 8] = ["hidden", "checkbox", "radio", "submit", "button", "password", "file", "image"];

pub fn candidates(file: &str, els: &[El]) -> Vec<Candidate> {
    let mut label_for: HashMap<&str, &str> = HashMap::new();
    for e in els {
        if e.low() == "label" && !e.text.is_empty() {
            if let Some(id) = e.attr("for").or(e.attr("htmlfor")) {
                label_for.insert(id, e.text.as_str());
            }
        }
    }
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for (pw, e) in els.iter().enumerate() {
        if !is_password(e) || seen.contains(&e.form) {
            continue;
        }
        let g = e.form;
        seen.push(g);
        let members: Vec<usize> = (0..els.len()).filter(|&j| els[j].form == g).collect();
        let pw_count = members.iter().filter(|&&j| is_password(&els[j])).count();

        let user = members
            .iter()
            .copied()
            .filter(|&j| j < pw && is_text_input(&els[j]))
            .max_by_key(|&j| (user_hint(&els[j], &label_for), j))
            .or_else(|| members.iter().copied().find(|&j| j > pw && is_text_input(&els[j]) && user_hint(&els[j], &label_for)));
        let submit = members
            .iter()
            .copied()
            .filter(|&j| j > pw && is_button(&els[j]))
            .max_by_key(|&j| (button_score(&els[j]), std::cmp::Reverse(j)))
            .or_else(|| members.iter().copied().filter(|&j| is_button(&els[j])).max_by_key(|&j| button_score(&els[j])));

        let form_el = g.map(|f| &els[f]);
        let form_action = form_el.and_then(|f| f.attr("action")).map(str::to_string);
        let mut score = 5.0f32;
        let mut notes = Vec::new();
        if user.is_some() {
            score += 2.0;
        } else {
            notes.push("no username field next to the password field (two-step login?)".into());
        }
        if let Some(s) = submit {
            score += match button_score(&els[s]) {
                3 => 2.0,
                2 => 1.0,
                _ => 0.5,
            };
        }
        if LOGIN_PATH.is_match(file) {
            score += 2.0;
        }
        if form_action.as_deref().is_some_and(|a| LOGIN_PATH.is_match(a)) {
            score += 1.0;
        }
        let submit_text = submit.map(|s| button_name(&els[s])).unwrap_or_default();
        if NOT_LOGIN.is_match(file) || NOT_LOGIN.is_match(form_action.as_deref().unwrap_or("")) || NOT_LOGIN.is_match(&submit_text) {
            score -= 3.0;
            notes.push("looks like signup/reset, not login".into());
        }
        if pw_count > 1 {
            score -= 3.0;
            notes.push(format!("{pw_count} password fields: may be signup or change-password"));
        }
        out.push(Candidate {
            file: file.to_string(),
            line: form_el.map(|f| f.line).unwrap_or(e.line),
            score,
            form_action,
            form_method: form_el.and_then(|f| f.attr("method")).map(|m| m.to_ascii_lowercase()),
            username: user.map(|j| field(&els[j], els, &label_for, Kind::Input)),
            password: field(e, els, &label_for, Kind::Password),
            submit: submit.map(|j| field(&els[j], els, &label_for, Kind::Button)),
            notes,
        });
    }
    out
}

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    Input,
    Password,
    Button,
}

fn is_password(e: &El) -> bool {
    let t = e.low();
    e.attr("type").is_some_and(|v| v.eq_ignore_ascii_case("password"))
        || t == "password"
        || t.ends_with("passwordinput")
        || t.ends_with("passwordfield")
}

fn is_text_input(e: &El) -> bool {
    let t = e.low();
    let input_like = t == "input" || t.contains("input") || t.contains("textfield") || (t.ends_with("field") && t != "fieldset" && t != "mat-form-field");
    let ty = e.attr("type").unwrap_or("text").to_ascii_lowercase();
    input_like && !NOT_TEXT_TYPES.contains(&ty.as_str()) && !is_password(e)
}

fn is_button(e: &El) -> bool {
    let t = e.low();
    let ty = e.attr("type").unwrap_or("").to_ascii_lowercase();
    t == "button" || t.contains("button") || e.attr("role") == Some("button") || (t == "input" && (ty == "submit" || ty == "button"))
}

fn user_hint(e: &El, label_for: &HashMap<&str, &str>) -> bool {
    let keys = ["name", "id", "type", "autocomplete", "placeholder", "aria-label", "label", "data-testid", "formcontrolname", "v-model"];
    keys.iter().filter_map(|k| e.attr(k)).any(|v| USER_HINT.is_match(v))
        || e.attr("id").and_then(|id| label_for.get(id)).is_some_and(|l| USER_HINT.is_match(l))
}

fn button_name(e: &El) -> String {
    [Some(e.text.as_str()), e.attr("value"), e.attr("aria-label"), e.attr("title")]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or("")
        .to_string()
}

fn button_score(e: &El) -> u8 {
    let name = button_name(e);
    if LOGIN_BTN.is_match(&name) {
        3
    } else if e.attr("type") == Some("submit") || GENERIC_BTN.is_match(&name) {
        2
    } else {
        1
    }
}

/// Locators for one field, most stable first.
fn field(e: &El, els: &[El], label_for: &HashMap<&str, &str>, kind: Kind) -> Field {
    let mut v = Vec::new();
    if let Some(t) = e.attr("data-testid") {
        v.push(Locator::Testid { value: t.into() });
    }
    for k in ["data-test", "data-test-id", "data-cy", "data-qa"] {
        if let Some(t) = e.attr(k) {
            v.push(css(format!("[{k}=\"{}\"]", esc(t))));
        }
    }
    if kind == Kind::Button {
        let name = button_name(e);
        if !name.is_empty() {
            v.push(Locator::Role { role: "button".into(), value: name });
        }
    } else {
        let label = e
            .attr("aria-label")
            .map(str::to_string)
            .or_else(|| e.attr("id").and_then(|id| label_for.get(id)).map(|s| s.to_string()))
            .or_else(|| e.label.map(|l| els[l].text.clone()).filter(|t| !t.is_empty()))
            .or_else(|| e.attr("label").map(str::to_string));
        if let Some(l) = label {
            let l = l.trim_end_matches(|c: char| c == '*' || c == ':' || c.is_whitespace()).to_string();
            if !l.is_empty() {
                v.push(Locator::Label { value: l });
            }
        }
        if let Some(p) = e.attr("placeholder") {
            v.push(Locator::Placeholder { value: p.into() });
        }
    }
    if let Some(id) = e.attr("id") {
        let simple = id.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
            && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        v.push(css(if simple { format!("#{id}") } else { format!("[id=\"{}\"]", esc(id)) }));
    }
    for k in ["name", "formcontrolname"] {
        if let Some(n) = e.attr(k) {
            v.push(css(format!("[{k}=\"{}\"]", esc(n))));
        }
    }
    match kind {
        Kind::Password => v.push(css("input[type=\"password\"]".into())),
        Kind::Button if e.attr("type") == Some("submit") => v.push(css("[type=\"submit\"]".into())),
        Kind::Input if e.attr("type") == Some("email") => v.push(css("input[type=\"email\"]".into())),
        _ => {}
    }
    v.dedup();
    Field { line: e.line, tag: e.tag.clone(), locators: v }
}

fn css(value: String) -> Locator {
    Locator::Css { value }
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

// ---------------------------------------------------------------------------------------------------------------
// Any-language line scan: login routes, post-login redirects, login error texts
// ---------------------------------------------------------------------------------------------------------------

static LIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""([^"\n]{1,200})"|'([^'\n]{1,200})'|`([^`\n]{1,200})`"#).unwrap());
static PATHLIKE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^/?[A-Za-z0-9_\-.~/]+$").unwrap());
static REDIRECT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?i)(?:navigate(?:ByUrl)?|redirect(?:_to|to|url)?|push|replace|location(?:\.href)?\s*=|location\.assign|sendRedirect"#,
        r#"|RedirectToAction|router\.go|goto|header\(\s*["']Location:\s*|login_redirect_url|defaultSuccessUrl"#,
        r#"|successRedirect|success_url|successUrl|redirectTo|afterLogin\w*)\s*[:=(]?\s*\(?\s*\[?\s*["'`](/[A-Za-z0-9_\-./]*)["'`]"#
    ))
    .unwrap()
});
static MARKUP_TEXT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r">([^<>{}\n]{6,120})<").unwrap());
static ERR_WORD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(invalid|incorrect|wrong|bad|failed|unable to (?:log|sign)|not match|does ?n[o']t match|unauthori[sz]ed)\b").unwrap()
});
static ERR_SUBJECT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)password|credential|login|username|user name|e-?mail|sign[ -]?in|log[ -]?in").unwrap());

const LOGIN_SEGS: [&str; 8] = ["login", "log-in", "log_in", "signin", "sign-in", "sign_in", "authenticate", "logon"];
const NOT_SUCCESS: [&str; 8] = ["login", "logout", "signin", "sign-in", "register", "signup", "forgot", "reset"];

type Routes = BTreeMap<String, (usize, Vec<String>)>;

#[derive(Default)]
pub struct Hits {
    login: Routes,
    api: Routes,
    success: Routes,
    errors: Vec<String>,
}

impl Hits {
    /// `markup`: also read text between tags. `data_only`: config/i18n files, error texts only.
    pub fn scan(&mut self, file: &str, src: &str, markup: bool, data_only: bool) {
        for (i, line) in src.lines().enumerate() {
            if line.len() > 2000 {
                continue; // minified or generated
            }
            let at = format!("{file}:{}", i + 1);
            for c in LIT.captures_iter(line) {
                let s = c.get(1).or(c.get(2)).or(c.get(3)).map(|m| m.as_str()).unwrap_or("");
                self.error(s);
                if !data_only {
                    self.route(s, &at);
                }
            }
            if markup {
                for c in MARKUP_TEXT.captures_iter(line) {
                    self.error(&c[1]);
                }
            }
        }
        if data_only {
            return;
        }
        // Whole-file pass: redirect calls are often split over lines (`navigate([\n  '/dashboard'`).
        for c in REDIRECT.captures_iter(src) {
            let m = c.get(1).unwrap();
            if !segs(m.as_str()).iter().any(|s| NOT_SUCCESS.contains(&s.as_str())) {
                let line = src[..m.start()].matches('\n').count() + 1;
                add(&mut self.success, m.as_str(), &format!("{file}:{line}"));
            }
        }
    }

    fn route(&mut self, s: &str, at: &str) {
        if !s.contains('/') || !PATHLIKE.is_match(s) {
            return;
        }
        let parts = segs(s);
        if parts.iter().any(|p| p.starts_with('.')) || !parts.iter().any(|p| LOGIN_SEGS.contains(&p.as_str())) {
            return;
        }
        let path = if s.starts_with('/') { s.to_string() } else { format!("/{s}") };
        let first = parts.first().map(String::as_str).unwrap_or("");
        let is_api = parts.iter().any(|p| p == "api" || p == "graphql" || p == "rest")
            || (first.len() > 1 && first.starts_with('v') && first[1..].chars().all(|c| c.is_ascii_digit()));
        add(if is_api { &mut self.api } else { &mut self.login }, &path, at);
    }

    fn error(&mut self, s: &str) {
        let s = s.trim();
        if s.len() < 6 || s.len() > 120 || s.contains(['=', ';', '$', '{']) {
            return;
        }
        if ERR_WORD.is_match(s) && ERR_SUBJECT.is_match(s) && !self.errors.iter().any(|e| e == s) && self.errors.len() < 20 {
            self.errors.push(s.to_string());
        }
    }

    pub fn finish(self) -> (Vec<RouteHit>, Vec<RouteHit>, Vec<RouteHit>, Vec<String>) {
        (rank(self.login), rank(self.api), rank(self.success), self.errors)
    }
}

fn segs(p: &str) -> Vec<String> {
    p.split('/').filter(|s| !s.is_empty()).map(|s| s.to_ascii_lowercase()).collect()
}

fn add(m: &mut Routes, path: &str, at: &str) {
    let e = m.entry(path.to_string()).or_default();
    e.0 += 1;
    if e.1.len() < 5 {
        e.1.push(at.to_string());
    }
}

fn rank(m: Routes) -> Vec<RouteHit> {
    let mut v: Vec<RouteHit> = m.into_iter().map(|(path, (hits, refs))| RouteHit { path, hits, refs }).collect();
    v.sort_by(|a, b| b.hits.cmp(&a.hits).then(a.path.len().cmp(&b.path.len())));
    v.truncate(10);
    v
}
