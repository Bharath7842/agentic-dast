//! Frontend page routes, any framework. Runs in the same tree-sitter pass as the endpoint scan.
//!
//! - Router config objects: an object with `path` plus a page key (`component`, `element`, `children`,
//!   `loadChildren`, `redirectTo`, ...): Angular, Vue Router, React Router objects, and alike in any language.
//! - Route tags: `<Route path="/x" element={...}>` (React, Solid, Preact...), nested tags joined.
//! - Links and navigation: `routerLink="/x"`, `href="/x"`, `to="/x"`, `navigate(['/x'])`, `router.push('/x')`.
//!
//! Nesting (`children`), guards (`canActivate`, `beforeEnter`, `meta.requiresAuth`, `<ProtectedRoute>`) and lazy
//! child-route files (`loadChildren: () => import('./x.routes')`) are recorded. Folder-based routing (Next.js,
//! SvelteKit, Nuxt, Remix, Astro) is path-only and handled in Python.

use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;
use tree_sitter::Node;

use crate::endpoints::{is_string, join, last_ident, FileScan};

#[derive(Serialize, Debug, Clone)]
pub struct PageRaw {
    pub path: String,
    /// page | layout (page with children) | redirect | fallback | prefix (children only; may carry `lazy_import`) | link
    pub kind: String,
    pub target: Option<String>,
    pub guards: Vec<String>,
    pub component: String,
    pub file: String,
    pub line: usize,
    pub top_level: bool,
    pub lazy_import: Option<String>,
}

const PAGE_KEYS: [&str; 13] = [
    "component", "element", "loadcomponent", "children", "loadchildren", "redirectto", "redirect", "view", "views",
    "page", "render", "lazy", "components",
];
const SHOWS_PAGE: [&str; 9] = ["component", "element", "loadcomponent", "view", "views", "page", "render", "lazy", "components"];
const GUARD_KEYS: [&str; 8] = ["canactivate", "canmatch", "canactivatechild", "canload", "beforeenter", "middleware", "guards", "guard"];

static GUARD_META: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(requires?_?auth\w*|auth(?:enticated|orize|orized)?|roles?|protected|private|login_?required)\b").unwrap());
static GUARD_TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)(private|protected|auth|guard|secure|require)").unwrap());
static IMPORT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"import\(\s*["'`]([^"'`]+)["'`]\s*\)"#).unwrap());
static LINK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?:\brouterLink|\bhref|\bto|navigateByUrl|\bnavigate|\.push|\.replace|\bredirect|location\.href\s*=|location\.assign|\bgoto)"#,
        r#"\s*(?:=|\()?\s*\{?\s*\(?\s*\[?\s*["'`](/[A-Za-z0-9_\-./]*)["'`]"#
    ))
    .unwrap()
});
static NOT_PAGE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^/(api|v\d+|graphql|static|assets|public|images?|img|css|js|fonts?|favicon)(/|$)|\.\w{2,5}$").unwrap()
});

fn is_objectish(k: &str) -> bool {
    ["object", "dictionary", "hash", "table_constructor", "map_literal", "array_creation_expression", "struct_expression"]
        .iter()
        .any(|w| k.contains(w))
        && !["pattern", "type", "member", "creation_expression_"].iter().any(|w| k.contains(w))
}

/// Links and navigation targets in any text (code or templates): `routerLink="/x"`, `href="/x"`, `navigate(['/x'])`.
pub fn links(rel: &str, src: &str, out: &mut Vec<PageRaw>) {
    for c in LINK.captures_iter(src) {
        let m = c.get(1).unwrap();
        let p = m.as_str();
        if p.len() < 2 || p.starts_with("//") || NOT_PAGE.is_match(p) {
            continue;
        }
        let line = src[..m.start()].matches('\n').count() + 1;
        out.push(PageRaw {
            path: p.trim_end_matches('/').to_string(),
            kind: "link".into(),
            target: None,
            guards: vec![],
            component: String::new(),
            file: rel.to_string(),
            line,
            top_level: true,
            lazy_import: None,
        });
    }
}

struct RouteInfo {
    path: String,
    guards: Vec<String>,
}

impl<'a> FileScan<'a> {
    pub(crate) fn page_node(&mut self, n: Node) {
        let k = n.kind();
        if is_objectish(k) {
            self.route_object(n);
        } else if k == "jsx_self_closing_element" || k == "jsx_opening_element" {
            self.route_tag(n);
        }
    }

    /// key (lowercase, unquoted) -> value node, for `{ key: value }` style children of an object-like node.
    fn pairs<'t>(&self, obj: Node<'t>) -> Vec<(String, Node<'t>)> {
        let mut out = vec![];
        let mut c = obj.walk();
        for ch in obj.named_children(&mut c) {
            let k = ch.kind();
            if !(k.contains("pair") || k.contains("property") || k.contains("field") || k.contains("element_initializer")) || ch.named_child_count() < 2 {
                continue;
            }
            let key = ch.child_by_field_name("key").or_else(|| ch.named_child(0)).unwrap();
            let val = ch.child_by_field_name("value").or_else(|| ch.named_child(ch.named_child_count() as u32 - 1)).unwrap();
            let name = self.text(key).trim_matches(['"', '\'', '`', ':']).to_ascii_lowercase();
            out.push((name, val));
        }
        out
    }

    fn route_path<'t>(&self, obj: Node<'t>) -> Option<(String, Vec<(String, Node<'t>)>)> {
        let pairs = self.pairs(obj);
        let path = pairs.iter().find(|(k, _)| k == "path").map(|(_, v)| *v).filter(|v| is_string(v.kind()))?;
        if !pairs.iter().any(|(k, _)| PAGE_KEYS.contains(&k.as_str())) {
            return None;
        }
        let (p, base) = self.string_value(path);
        (base.is_none() && !p.contains(char::is_whitespace) && p.len() < 200).then_some((p, pairs))
    }

    /// The enclosing route object of a route object nested in `children: [...]` / `routes: [...]`.
    fn parent_route<'t>(&self, obj: Node<'t>) -> Option<Node<'t>> {
        let mut cur = obj.parent();
        let mut hops = 0;
        while let Some(a) = cur {
            hops += 1;
            if hops > 8 {
                return None;
            }
            let k = a.kind();
            if k.contains("pair") || k.contains("property") || k.contains("field") {
                let key = a.child_by_field_name("key").or_else(|| a.named_child(0))?;
                let name = self.text(key).trim_matches(['"', '\'']).to_ascii_lowercase();
                if name != "children" && name != "routes" {
                    return None;
                }
                let obj = a.parent()?;
                return self.route_path(obj).map(|_| obj);
            }
            cur = a.parent();
        }
        None
    }

    fn guards_of(&self, pairs: &[(String, Node<'_>)]) -> Vec<String> {
        let mut g = vec![];
        for (k, v) in pairs {
            if GUARD_KEYS.contains(&k.as_str()) {
                let mut c = v.walk();
                let items: Vec<Node> = v.named_children(&mut c).collect();
                if items.is_empty() || !v.kind().contains("array") && !v.kind().contains("list") {
                    g.push(last_ident(self.text(*v)));
                } else {
                    g.extend(items.iter().map(|i| last_ident(self.text(*i))));
                }
            } else if k == "meta" || k == "data" || k == "handle" {
                if let Some(m) = GUARD_META.find(self.text(*v)) {
                    g.push(format!("{k}.{}", m.as_str()));
                }
            }
        }
        g.retain(|x| !x.is_empty());
        g
    }

    fn route_info(&self, obj: Node, depth: usize) -> Option<RouteInfo> {
        let (own, pairs) = self.route_path(obj)?;
        let parent = if depth < 12 { self.parent_route(obj).and_then(|p| self.route_info(p, depth + 1)) } else { None };
        let (ppath, mut guards) = parent.map(|p| (p.path, p.guards)).unwrap_or_default();
        guards.extend(self.guards_of(&pairs));
        let path = if own.starts_with('/') { own } else { join(&ppath, &own) };
        Some(RouteInfo { path, guards })
    }

    fn route_object(&mut self, obj: Node) {
        let Some((own, pairs)) = self.route_path(obj) else { return };
        let Some(info) = self.route_info(obj, 0) else { return };
        let parent = self.parent_route(obj);
        let ppath = parent.and_then(|p| self.route_info(p, 0)).map(|p| p.path).unwrap_or_default();
        let get = |key: &str| pairs.iter().find(|(k, _)| k == key).map(|(_, v)| *v);
        let redirect = get("redirectto").or_else(|| get("redirect")).filter(|v| is_string(v.kind())).map(|v| self.string_value(v).0);
        let lazy = get("loadchildren").and_then(|v| IMPORT.captures(self.text(v)).map(|c| c[1].to_string()));
        let shows = pairs.iter().any(|(k, _)| SHOWS_PAGE.contains(&k.as_str()));
        let kind = if own.contains('*') {
            "fallback"
        } else if redirect.is_some() {
            "redirect"
        } else if shows && get("children").is_some() {
            "layout"
        } else if shows {
            "page"
        } else {
            "prefix"
        };
        let component = ["component", "element", "loadcomponent", "view", "page"]
            .iter()
            .find_map(|k| get(k))
            .map(|v| last_ident(self.text(v)))
            .unwrap_or_default();
        let target = redirect.map(|t| if t.starts_with('/') { t } else { join(&ppath, &t) });
        self.out.pages.push(PageRaw {
            path: if info.path.is_empty() { "/".into() } else { info.path },
            kind: kind.into(),
            target,
            guards: info.guards,
            component,
            file: String::new(),
            line: obj.start_position().row + 1,
            top_level: parent.is_none(),
            lazy_import: lazy,
        });
    }

    /// `<Route path="/x" element={<X/>}>`, `<PrivateRoute path=...>`; nested `<Route>` tags join their paths.
    fn route_tag(&mut self, n: Node) {
        let Some((name, attrs)) = self.jsx_tag(n) else { return };
        if !name.ends_with("Route") {
            return;
        }
        let Some(own) = attrs.iter().find(|(k, _)| k == "path").map(|(_, v)| v.clone()).or_else(|| attrs.iter().any(|(k, _)| k == "index").then(String::new)) else {
            return;
        };
        let mut guards: Vec<String> = vec![];
        let mut parents = vec![];
        let mut cur = n.parent();
        while let Some(a) = cur {
            if a.kind() == "jsx_element" {
                if let Some(open) = a.child_by_field_name("open_tag").filter(|o| o.id() != n.id()) {
                    if let Some((pn, pattrs)) = self.jsx_tag(open) {
                        if pn.ends_with("Route") {
                            if let Some((_, p)) = pattrs.iter().find(|(k, _)| k == "path") {
                                parents.push(p.clone());
                            }
                            if pn != "Route" && GUARD_TAG.is_match(&pn) {
                                guards.push(pn.clone());
                            }
                            if let Some(g) = self.element_guard(open) {
                                guards.push(g);
                            }
                        }
                    }
                }
            }
            cur = a.parent();
        }
        let base = parents.into_iter().rev().fold(String::new(), |acc, p| if p.starts_with('/') { p } else { join(&acc, &p) });
        let path = if own.starts_with('/') { own } else { join(&base, &own) };
        if name != "Route" && GUARD_TAG.is_match(&name) {
            guards.push(name.clone());
        }
        if let Some(g) = self.element_guard(n) {
            guards.push(g);
        }
        self.out.pages.push(PageRaw {
            path: if path.is_empty() { "/".into() } else { path },
            kind: "page".into(),
            target: None,
            guards,
            component: String::new(),
            file: String::new(),
            line: n.start_position().row + 1,
            top_level: true,
            lazy_import: None,
        });
    }

    fn jsx_tag(&self, n: Node) -> Option<(String, Vec<(String, String)>)> {
        let name = self.text(n.child_by_field_name("name")?).to_string();
        let mut attrs = vec![];
        let mut c = n.walk();
        for a in n.named_children(&mut c).filter(|a| a.kind() == "jsx_attribute") {
            let Some(k) = a.named_child(0) else { continue };
            let v = a.named_child(1).map(|v| {
                let v = if v.kind() == "jsx_expression" { v.named_child(0).unwrap_or(v) } else { v };
                if is_string(v.kind()) { self.string_value(v).0 } else { self.text(v).to_string() }
            });
            attrs.push((self.text(k).to_string(), v.unwrap_or_default()));
        }
        Some((name, attrs))
    }

    /// `element={<RequireAuth><Admin/></RequireAuth>}` names a guard wrapper.
    fn element_guard(&self, tag: Node) -> Option<String> {
        let (_, attrs) = self.jsx_tag(tag)?;
        let el = attrs.iter().find(|(k, _)| k == "element" || k == "component")?.1.clone();
        Regex::new(r"<\s*([A-Z]\w*(?:Auth|Guard|Protected|Private|Secure|Require)\w*|(?:Require|Protected|Private|Auth)\w+)")
            .unwrap()
            .captures(&el)
            .map(|c| c[1].to_string())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    fn pages(files: &[(&str, &str)]) -> Vec<super::PageRaw> {
        let d = std::env::temp_dir().join(format!("dast-pg-{}-{}", std::process::id(), files[0].0.len() * 31 + files.len()));
        let _ = std::fs::remove_dir_all(&d);
        for (name, body) in files {
            let p = d.join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        }
        let r = crate::endpoints::endpoints(&d, Some(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../grammars")));
        let _ = std::fs::remove_dir_all(&d);
        r.pages
    }

    fn find<'a>(ps: &'a [super::PageRaw], kind: &str, path: &str) -> &'a super::PageRaw {
        ps.iter().find(|p| p.kind == kind && p.path == path).unwrap_or_else(|| {
            panic!("no {kind} {path} in {:#?}", ps.iter().map(|p| (&p.kind, &p.path, &p.guards)).collect::<Vec<_>>())
        })
    }

    #[test]
    fn angular_nested_guards_redirects_lazy() {
        let ps = pages(&[
            ("src/app/app.routes.ts", r#"
export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'auth/login' },
  { path: 'auth', component: AuthLayout, children: [
      { path: 'login', component: Login, canActivate: [guestGuard], title: 'Sign In' },
  ]},
  { path: 'portal', component: PortalLayout, canActivate: [authGuard], children: [
      { path: 'dashboard', component: Dashboard, canActivate: [roleGuard] },
      { path: 'sender-id/:id', loadComponent: () => import('./sender').then(m => m.SenderDetail) },
  ]},
  { path: 'admin', loadChildren: () => import('./admin/admin.routes').then(m => m.ADMIN_ROUTES) },
  { path: '**', redirectTo: 'auth/login' },
];"#),
            ("src/app/layout.html", r#"<a routerLink="/portal/dashboard">Home</a> <a href="/help">Help</a> <img src="/assets/x.png">"#),
        ]);
        assert_eq!(find(&ps, "redirect", "/").target.as_deref(), Some("/auth/login"));
        assert_eq!(find(&ps, "page", "/auth/login").guards, vec!["guestGuard"]);
        assert_eq!(find(&ps, "page", "/portal/dashboard").guards, vec!["authGuard", "roleGuard"]);
        let d = find(&ps, "page", "/portal/sender-id/:id");
        assert_eq!((d.component.as_str(), d.guards.clone()), ("SenderDetail", vec!["authGuard".to_string()]));
        assert_eq!(find(&ps, "prefix", "/admin").lazy_import.as_deref(), Some("./admin/admin.routes"));
        find(&ps, "fallback", "/**");
        find(&ps, "link", "/portal/dashboard");
        find(&ps, "link", "/help");
        assert!(!ps.iter().any(|p| p.path.starts_with("/assets")));
    }

    #[test]
    fn vue_router_and_react_router() {
        let ps = pages(&[
            ("src/router/index.js", r#"
const routes = [
  { path: '/', component: Home },
  { path: '/account', component: Account, meta: { requiresAuth: true }, children: [
      { path: 'settings', component: Settings },
  ]},
  { path: '/admin', component: Admin, beforeEnter: adminOnly },
];
router.push('/account/settings');"#),
            ("web/src/App.jsx", r#"
export default function App() {
  return (<Routes>
    <Route path="/" element={<Layout />}>
      <Route index element={<Home />} />
      <Route path="orders" element={<RequireAuth><Orders /></RequireAuth>} />
      <Route path="orders/:id" element={<Order />} />
    </Route>
    <ProtectedRoute path="/billing" element={<Billing />} />
  </Routes>);
}"#),
            ("web/src/router.tsx", r#"const router = createBrowserRouter([{ path: "/reports", element: <Reports />, loader: reportsLoader }]);"#),
        ]);
        assert!(find(&ps, "layout", "/account").guards.contains(&"meta.requiresAuth".to_string()));
        assert!(find(&ps, "page", "/account/settings").guards.contains(&"meta.requiresAuth".to_string()));
        assert_eq!(find(&ps, "page", "/admin").guards, vec!["adminOnly"]);
        find(&ps, "link", "/account/settings");
        assert_eq!(find(&ps, "page", "/orders").guards, vec!["RequireAuth"]);
        find(&ps, "page", "/orders/:id");
        assert_eq!(find(&ps, "page", "/billing").guards, vec!["ProtectedRoute"]);
        find(&ps, "page", "/reports");
    }
}
