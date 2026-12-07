//! dast-core: deterministic source scan that tells the login agent where the login is.
//!
//! Output (`LoginMap`): ranked login form candidates with Playwright locators for the username field,
//! password field and submit button; login page routes; post-login redirect routes; login error texts.

pub mod endpoints;
pub mod pages;
mod extract;

use std::path::Path;

use ignore::WalkBuilder;
use serde::Serialize;

/// A Playwright locator. Python maps each variant to `page.get_by_*` / `page.locator`.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(tag = "by", rename_all = "lowercase")]
pub enum Locator {
    Testid { value: String },
    Label { value: String },
    Placeholder { value: String },
    Role { role: String, value: String },
    Text { value: String },
    Css { value: String },
}

#[derive(Serialize, Clone, Debug)]
pub struct Field {
    pub line: usize,
    pub tag: String,
    /// Most stable first.
    pub locators: Vec<Locator>,
}

#[derive(Serialize, Debug)]
pub struct Candidate {
    pub file: String,
    pub line: usize,
    pub score: f32,
    pub form_action: Option<String>,
    pub form_method: Option<String>,
    pub username: Option<Field>,
    pub password: Field,
    pub submit: Option<Field>,
    pub notes: Vec<String>,
}

#[derive(Serialize, Debug)]
pub struct RouteHit {
    pub path: String,
    pub hits: usize,
    pub refs: Vec<String>,
}

#[derive(Serialize, Debug)]
pub struct LoginMap {
    pub root: String,
    pub files_scanned: usize,
    pub candidates: Vec<Candidate>,
    pub login_routes: Vec<RouteHit>,
    pub api_routes: Vec<RouteHit>,
    pub success_routes: Vec<RouteHit>,
    pub error_texts: Vec<String>,
}

const SKIP_DIRS: [&str; 16] = [
    "node_modules", "dist", "build", "out", "target", "vendor", ".next", ".nuxt", "coverage", "__pycache__",
    "venv", ".venv", "env", "bower_components", "site-packages", ".git",
];
const CODE_EXT: [&str; 22] = [
    "py", "rb", "java", "kt", "kts", "go", "cs", "ts", "rs", "scala", "groovy", "ex", "exs", "clj", "swift", "dart",
    "cfm", "pl", "lua", "vb", "fs", "mts",
];
const DATA_EXT: [&str; 8] = ["json", "yml", "yaml", "properties", "po", "xlf", "toml", "ini"];
const MAX_BYTES: u64 = 1 << 20;

/// Source files under `root`: respects .gitignore, skips dependency/build folders and files over 1 MiB.
pub(crate) fn walk(root: &Path) -> impl Iterator<Item = ignore::DirEntry> {
    WalkBuilder::new(root)
        .require_git(false)
        .filter_entry(|e| !e.file_type().is_some_and(|t| t.is_dir()) || !SKIP_DIRS.contains(&e.file_name().to_string_lossy().as_ref()))
        .build()
        .flatten()
        .filter(|e| e.file_type().is_some_and(|t| t.is_file()) && e.metadata().map(|m| m.len() <= MAX_BYTES).unwrap_or(false))
        .filter(|e| !e.file_name().to_string_lossy().contains(".min."))
}

pub fn login_map(root: &Path) -> LoginMap {
    let mut files_scanned = 0;
    let mut candidates = Vec::new();
    let mut hits = extract::Hits::default();
    for ent in walk(root) {
        let p = ent.path();
        let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        let grammar = extract::grammar_for(&ext);
        let data_only = DATA_EXT.contains(&ext.as_str());
        if grammar.is_none() && !data_only && !CODE_EXT.contains(&ext.as_str()) {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(p) else { continue };
        files_scanned += 1;
        let rel = p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/");
        if let Some(g) = grammar {
            candidates.extend(extract::candidates(&rel, &extract::parse(&src, g)));
        }
        hits.scan(&rel, &src, grammar.is_some(), data_only);
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.file.cmp(&b.file)));
    candidates.truncate(10);
    let (login_routes, api_routes, success_routes, error_texts) = hits.finish();
    LoginMap {
        root: root.to_string_lossy().into_owned(),
        files_scanned,
        candidates,
        login_routes,
        api_routes,
        success_routes,
        error_texts,
    }
}

#[cfg(feature = "python")]
mod python {
    use std::path::PathBuf;

    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    /// Scan a source tree for login forms, routes, redirects and error texts -> JSON login map.
    #[pyfunction]
    fn login_map(py: Python<'_>, root: PathBuf) -> PyResult<String> {
        if !root.is_dir() {
            return Err(PyValueError::new_err(format!("not a directory: {}", root.display())));
        }
        let map = py.detach(|| super::login_map(&root));
        Ok(serde_json::to_string(&map).expect("login map serializes"))
    }

    /// REST endpoints (server routes + client API calls) in a source tree, any language -> JSON report.
    /// Grammars are downloaded on first use into `grammar_dir`.
    #[pyfunction]
    #[pyo3(signature = (root, grammar_dir=None))]
    fn endpoints(py: Python<'_>, root: PathBuf, grammar_dir: Option<PathBuf>) -> PyResult<String> {
        if !root.is_dir() {
            return Err(PyValueError::new_err(format!("not a directory: {}", root.display())));
        }
        let rep = py.detach(|| super::endpoints::endpoints(&root, grammar_dir.as_deref()));
        Ok(serde_json::to_string(&rep).expect("endpoint report serializes"))
    }

    #[pymodule]
    fn dast_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(login_map, m)?)?;
        m.add_function(wrap_pyfunction!(endpoints, m)?)?;
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn map_of(files: &[(&str, &str)]) -> LoginMap {
        let d = tempfile::tempdir().unwrap();
        for (name, body) in files {
            let p = d.path().join(name);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, body).unwrap();
        }
        login_map(d.path())
    }

    fn css(v: &str) -> Locator {
        Locator::Css { value: v.into() }
    }

    #[test]
    fn html_form_with_labels() {
        let m = map_of(&[(
            "templates/login.html",
            r#"<form action="/login" method="POST">
                 <label for="user">Username</label><input id="user" name="username" type="text">
                 <label>Password <input type="password" name="password" id="pw"></label>
                 <input type="hidden" name="csrf" value="{{ token }}">
                 <button type="submit">Sign in</button>
                 <p class="err">Invalid username or password</p>
               </form>"#,
        )]);
        let c = &m.candidates[0];
        assert_eq!(c.form_action.as_deref(), Some("/login"));
        let u = c.username.as_ref().unwrap();
        assert_eq!(u.locators[0], Locator::Label { value: "Username".into() });
        assert!(u.locators.contains(&css("#user")));
        assert_eq!(c.password.locators[0], Locator::Label { value: "Password".into() });
        let s = c.submit.as_ref().unwrap();
        assert_eq!(s.locators[0], Locator::Role { role: "button".into(), value: "Sign in".into() });
        assert!(m.login_routes.iter().any(|r| r.path == "/login"));
        assert_eq!(m.error_texts, vec!["Invalid username or password".to_string()]);
    }

    #[test]
    fn jsx_testids_routes_and_redirects() {
        let m = map_of(&[
            (
                "src/pages/Login.jsx",
                r#"export default function Login() {
                     const navigate = useNavigate();
                     const go = async () => { await api.post("/api/auth/login", body); navigate("/dashboard"); };
                     return (<div>
                       <input data-testid="email-input" placeholder="you@example.com" type="email" />
                       <input data-testid="password-input" type="password" id={dynId} />
                       <Button onClick={go}>{"Log in"}</Button>
                       {err && <span>Wrong email or password</span>}
                     </div>);
                   }"#,
            ),
            ("src/App.tsx", r#"const r = <Route path="/login" element={<Login />} />;"#),
        ]);
        let c = &m.candidates[0];
        assert_eq!(c.username.as_ref().unwrap().locators[0], Locator::Testid { value: "email-input".into() });
        assert_eq!(c.password.locators[0], Locator::Testid { value: "password-input".into() });
        assert!(!c.password.locators.iter().any(|l| matches!(l, Locator::Css { value } if value.starts_with('#'))));
        assert_eq!(c.submit.as_ref().unwrap().locators[0], Locator::Role { role: "button".into(), value: "Log in".into() });
        assert_eq!(m.login_routes[0].path, "/login");
        assert_eq!(m.api_routes[0].path, "/api/auth/login");
        assert_eq!(m.success_routes[0].path, "/dashboard");
        assert!(m.error_texts.contains(&"Wrong email or password".to_string()));
    }

    #[test]
    fn angular_translated_labels_fall_back_to_formcontrolname() {
        let m = map_of(&[
            (
                "src/app/pages/auth/login/login.html",
                r#"<form [formGroup]="loginForm" (ngSubmit)="onSubmit()">
                     <label class="form-label">{{ 'auth.login.user' | translate }}</label>
                     <input type="text" formControlName="usernameOrEmail" placeholder="admin_x">
                     <mat-form-field><mat-label>Password</mat-label>
                       <input matInput type="password" formControlName="password"></mat-form-field>
                     <button type="submit" [disabled]="busy()">Sign In</button>
                   </form>"#,
            ),
            ("src/app/pages/auth/login/login.ts", "void this.router.navigate([\n      '/portal/dashboard',\n    ]);"),
        ]);
        let c = &m.candidates[0];
        let u = &c.username.as_ref().unwrap().locators;
        assert_eq!(u[0], Locator::Placeholder { value: "admin_x".into() });
        assert!(u.contains(&css("[formcontrolname=\"usernameOrEmail\"]")));
        assert!(!u.iter().any(|l| matches!(l, Locator::Label { .. })), "translated label is dynamic");
        assert_eq!(c.password.locators[0], Locator::Label { value: "Password".into() });
        assert_eq!(m.success_routes[0].path, "/portal/dashboard");
    }

    #[test]
    fn signup_ranks_below_login() {
        let m = map_of(&[
            ("register.html", r#"<form><input name="email"><input type="password"><input type="password"><button>Create account</button></form>"#),
            ("login.html", r#"<form><input name="email"><input type="password"><button>Log in</button></form>"#),
        ]);
        assert_eq!(m.candidates[0].file, "login.html");
        assert!(m.candidates[1].score < m.candidates[0].score);
    }

    #[test]
    fn django_style_route_and_settings_redirect() {
        let m = map_of(&[
            ("urls.py", r#"urlpatterns = [path("accounts/login/", LoginView.as_view())]"#),
            ("settings.py", r#"LOGIN_REDIRECT_URL = "/home/""#),
        ]);
        assert_eq!(m.login_routes[0].path, "/accounts/login/");
        assert_eq!(m.success_routes[0].path, "/home/");
    }
}
