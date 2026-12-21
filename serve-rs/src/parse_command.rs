use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
use axum::Json;
use serde::{Deserialize, Serialize};

// AI Generated Boilerplate
// ───────────────────────────── NEW COMMAND TEMPLATE ─────────────────────────────
// Copy each step, replace `Example` / "example" with the new name, uncomment.
// Steps 1–4 are required; step 5 only if the browser must do something new.
//
// 1. `Command` enum: add a variant (carry parsed arguments in it if needed).
//        Example(Option<String>), // /example [arg]
//
// 2. `COMMANDS` table: add a row so it shows in /help.
//        ("/example [arg]", "what it does, in a few words"),
//
// 3. `parse()`: add a match arm on the lowercase name. `args` is the trimmed
//    text after the name ("" when none). Return Err for bad arguments.
//        "example" => match args {
//            "" => Command::Example(None),
//            a if a.len() <= 100 => Command::Example(Some(a.to_string())),
//            _ => return Err("usage: /example [arg]".to_string()),
//        },
//
// 4. `handle()`: add a match arm that builds the response. Use `.out(..)` for
//    normal Terminal lines, `.err(..)` for red ones, `.action(..)` for UI work.
//    `tab` (selected output tab) and `theme` (current scheme) are available.
//        Command::Example(arg) => res
//            .out(format!("example ran with {}", arg.as_deref().unwrap_or("nothing")))
//            .action(Action::Example { value: arg }),   // only if step 5
//
// 5. (Optional) New UI action:
//    a) `Action` enum: add a variant. Serializes as {"type":"example","value":...}
//           Example { value: Option<String> },
//    b) static/index.html, `applyAction(a)`: add a branch that does the work.
//           } else if (a.type === "example") {
//               /* use a.value */
//           }
//
// 6. (Recommended) `tests` module: assert parse("/example x") and handle(..).
//        assert_eq!(parse("/example x").unwrap(), Some(Command::Example(Some("x".into()))));
//
// Then run `cargo test` and `cargo build` from serve-rs/.
// ────────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tab {
    #[default]
    Camilla,
    Terminal,
}

// Color scheme
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Theme {
    Light,
    #[default]
    Dark,
}

/// Body of `POST /command`.
#[derive(Debug, Deserialize)]
pub struct CommandRequest {
    pub line: String,
    #[serde(default)]
    pub tab: Tab,
    #[serde(default)]
    pub theme: Theme,
    #[serde(default = "default_cols")]
    pub cols: usize,
}

fn default_cols() -> usize {
    80
}

/// One line for the Terminal tab.
#[derive(Debug, PartialEq, Serialize)]
pub struct OutputLine {
    pub text: String,
    pub kind: LineKind,
}

#[derive(Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")] // "out" / "err" --> CSS classes term-out / term-err
pub enum LineKind {
    Out,
    Err,
}

/// Instructions to do after printing
#[derive(Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")] // JSON: {"type":"clear_tab","tab":"terminal"}
pub enum Action {
    Ask { question: Option<String> },
    ClearTab { tab: Tab },
    SetTheme { theme: Theme },
    PickFile,
    LoadBuffer { content: String },
    SetPwd { pwd: String },
}

/// Reply to `POST /command`
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct CommandResponse {
    pub output: Vec<OutputLine>,
    pub actions: Vec<Action>,
}

impl CommandResponse {
    fn out(mut self, text: impl Into<String>) -> Self {
        self.output.push(OutputLine { text: text.into(), kind: LineKind::Out });
        self
    }
    fn err(mut self, text: impl Into<String>) -> Self {
        self.output.push(OutputLine { text: text.into(), kind: LineKind::Err });
        self
    }
    fn action(mut self, action: Action) -> Self {
        self.actions.push(action);
        self
    }
}

/// A parsed command.
#[derive(Debug, PartialEq)]
pub enum Command {
    Help,
    Ask(Option<String>),
    Clear,
    Theme(Option<Theme>),
    Load(Option<PathBuf>),
    Pwd,
    Cd(Option<String>),
    Ls { all: bool, long: bool, one: bool, paths: Vec<String> },
}

/// Usage and help text for `/help`; add a row here when adding a command.
const COMMANDS: &[(&str, &str)] = &[
    ("/help", "list commands"),
    ("/ask [question]", "run Camilla on the buffer"),
    ("/clear", "clear the selected output tab"),
    ("/theme [light|dark]", "switch color scheme"),
    ("/load [path]", "load a file; no path opens a picker"),
    ("/pwd", "print the working directory"),
    ("/cd [dir]", "change directory (~, -, .. work)"),
    ("/ls [-al1] [path...]", "list directory contents"),
];

/// Turn a typed line into a command. `Ok(None)` for a blank line.
pub fn parse(line: &str) -> Result<Option<Command>, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let body = trimmed.strip_prefix('/').unwrap_or(trimmed);
    let (name, args) = match body.split_once(char::is_whitespace) {
        Some((n, a)) => (n, a.trim()),
        None => (body, ""),
    };
    let cmd = match name.to_lowercase().as_str() {
        "help" => Command::Help,
        "ask" => Command::Ask((!args.is_empty()).then(|| args.to_string())),
        "clear" => Command::Clear,
        "theme" => match args.to_lowercase().as_str() {
            "" => Command::Theme(None),
            "light" => Command::Theme(Some(Theme::Light)),
            "dark" => Command::Theme(Some(Theme::Dark)),
            _ => return Err("usage: /theme [light|dark]".to_string()),
        },
        "load" => Command::Load(parse_path(args)?),
        "pwd" => Command::Pwd,
        "cd" => match split_args(args).as_slice() {
            [] => Command::Cd(None),
            [dir] => Command::Cd(Some(dir.clone())),
            _ => return Err("cd: too many arguments".to_string()),
        },
        "ls" => parse_ls(args)?,
        _ => return Err(format!("unknown command: {name} (try /help)")),
    };
    Ok(Some(cmd))
}

/// Parse /load's argument as a path in the running OS's syntax, absolute or relative:
/// Windows `C:\dir\file`, `\\server\share\file`, `src\main.c`; Linux/macOS `/dir/file`, `src/main.c`.
/// Relative paths are kept as typed, not resolved: what they're relative to is decided when /load is wired up.
/// Surrounding quotes are stripped so paths with spaces can be quoted. The file is not opened or checked.
fn parse_path(args: &str) -> Result<Option<PathBuf>, String> {
    let raw = match args.as_bytes() {
        [b'"', .., b'"'] | [b'\'', .., b'\''] if args.len() >= 2 => &args[1..args.len() - 1],
        _ => args,
    };
    if raw.is_empty() {
        return Ok(None);
    }
    Ok(Some(PathBuf::from(raw)))
}

/// Decide the output and UI actions for a command, given the page's state.
pub fn handle(cmd: Command, tab: Tab, theme: Theme, cols: usize) -> CommandResponse {
    let res = CommandResponse::default();
    match cmd {
        Command::Help => COMMANDS
            .iter()
            .fold(res, |r, (usage, help)| r.out(format!("{usage:<22}{help}"))),
        Command::Ask(question) => res
            .out("→ sent to Camilla")
            .action(Action::Ask { question }),
        Command::Clear => match tab {
            Tab::Camilla => res
                .out("cleared Camilla tab")
                .action(Action::ClearTab { tab: Tab::Camilla }),
            Tab::Terminal => res.action(Action::ClearTab { tab: Tab::Terminal }),
        },
        Command::Theme(wanted) => {
            let next = wanted.unwrap_or(match theme {
                Theme::Light => Theme::Dark,
                Theme::Dark => Theme::Light,
            });
            let name = if next == Theme::Light { "light" } else { "dark" };
            res.out(format!("theme: {name}")).action(Action::SetTheme { theme: next })
        }
        Command::Load(Some(path)) => load_file(res, &path),
        Command::Load(None) => res.out("load: choose a file…").action(Action::PickFile),
        Command::Pwd => res.out(cwd().display().to_string()),
        Command::Cd(dir) => cd(res, dir),
        Command::Ls { all, long, one, paths } => ls(res, all, long, one, &paths, cols),
    }
}

/// Largest file /load will read; bigger files are refused so the page doesn't freeze.
const MAX_LOAD_BYTES: u64 = 1024 * 1024; // 1 MiB
/// Extensions /load accepts, matching the Buffer's language selector.
const LOADABLE_EXTENSIONS: &[&str] = &["c", "py"];

/// /load <path>: check the extension, read the file, and send its text to the Buffer.
/// Relative paths resolve against the working directory (`cwd()`, changed by /cd), shown on the page as pwd.
fn load_file(res: CommandResponse, path: &Path) -> CommandResponse {
    let shown = path.display();
    let full = resolve(path);
    let path = full.as_path();
    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| LOADABLE_EXTENSIONS.contains(&e.to_lowercase().as_str()));
    if !ext_ok {
        return res
            .err(format!("load: file mismatch error: {shown} is not a .c or .py file"))
            .out("hint: you can only load files with the supported extensions .c or .py");
    }
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return res.err(format!("load: no such file: {shown}")),
        Err(e) => return res.err(format!("load: could not read {shown}: {e}")),
    };
    if !meta.is_file() {
        return res.err(format!("load: {shown} is not a file"));
    }
    if meta.len() > MAX_LOAD_BYTES {
        return res.err(format!("load: {shown} is too large ({} bytes; limit is 1 MiB)", meta.len()));
    }
    match std::fs::read_to_string(path) {
        Ok(content) => {
            let lines = content.split('\n').count();
            res.out(format!("load: loaded {shown} into the Buffer ({lines} lines)"))
                .action(Action::LoadBuffer { content })
        }
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => res.err(format!("load: {shown} is not UTF-8 text")),
        Err(e) => res.err(format!("load: could not read {shown}: {e}")),
    }
}

/// Folder that relative /load paths start from: where the running program's executable lives.
/// Falls back to the working directory if the executable's location can't be found.
pub fn base_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Reply to `GET /pwd`.
#[derive(Debug, Serialize)]
pub struct PwdResponse {
    pub pwd: String,
}

/// `GET /pwd` handler: the folder relative /load paths start from, for the page to display.
pub async fn pwd() -> Json<PwdResponse> {
    Json(PwdResponse { pwd: cwd().display().to_string() })
}

/// `POST /command` handler.
pub async fn command(Json(req): Json<CommandRequest>) -> Json<CommandResponse> {
    let res = match parse(&req.line) {
        Ok(Some(cmd)) => handle(cmd, req.tab, req.theme, req.cols.max(20)),
        Ok(None) => CommandResponse::default(),
        Err(msg) => CommandResponse::default().err(msg),
    };
    Json(res)
}

/// Current and previous working directory, shared by every request (one local user).
struct Dirs {
    cur: PathBuf,
    prev: Option<PathBuf>,
}

static DIRS: OnceLock<Mutex<Dirs>> = OnceLock::new();

fn dirs() -> MutexGuard<'static, Dirs> {
    DIRS.get_or_init(|| Mutex::new(Dirs { cur: base_dir(), prev: None }))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The working directory relative paths resolve against.
pub fn cwd() -> PathBuf {
    dirs().cur.clone()
}

/// $HOME on Linux/macOS, %USERPROFILE% on Windows.
fn home_dir() -> Option<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Expand a leading `~`, make relative paths absolute from cwd(), and fold `.`/`..` like bash's logical `cd`.
fn resolve(path: &Path) -> PathBuf {
    let expanded = match (path.strip_prefix("~"), home_dir()) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path.to_path_buf(),
    };
    let joined = if expanded.is_relative() { cwd().join(expanded) } else { expanded };
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Split arguments on whitespace, keeping '…' and "…" together; on Linux/macOS `\` escapes the next char.
fn split_args(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    let mut chars = args.chars();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => cur.push(c),
            (None, '\'' | '"') => { quote = Some(c); in_word = true; }
            (None, '\\') if !cfg!(windows) => {
                if let Some(next) = chars.next() { cur.push(next); }
                in_word = true;
            }
            (None, c) if c.is_whitespace() => {
                if in_word { out.push(std::mem::take(&mut cur)); in_word = false; }
            }
            (None, c) => { cur.push(c); in_word = true; }
        }
    }
    if in_word { out.push(cur); }
    out
}

/// /cd [dir]: no dir → home, `-` → previous dir (printed, like bash), `~` and `..` work.
fn cd(res: CommandResponse, dir: Option<String>) -> CommandResponse {
    let (target, shown, print) = match dir.as_deref() {
        None => match home_dir() {
            Some(h) => (h, "~".to_string(), false),
            None => return res.err("cd: HOME not set"),
        },
        Some("-") => match dirs().prev.clone() {
            Some(p) => (p, "-".to_string(), true),
            None => return res.err("cd: OLDPWD not set"),
        },
        Some(d) => (resolve(Path::new(d)), d.to_string(), false),
    };
    match std::fs::metadata(&target) {
        Ok(m) if m.is_dir() => {}
        Ok(_) => return res.err(format!("cd: {shown}: Not a directory")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return res.err(format!("cd: {shown}: No such file or directory")),
        Err(e) => return res.err(format!("cd: {shown}: {e}")),
    }
    let target = resolve(&target);
    {
        let mut d = dirs();
        let old = std::mem::replace(&mut d.cur, target.clone());
        d.prev = Some(old);
    }
    let pwd = target.display().to_string();
    let res = if print { res.out(pwd.clone()) } else { res };
    res.action(Action::SetPwd { pwd })
}

/// Parse /ls flags: -a, -l, -1 in any combination (-al, -la, -1a, -a -l …); everything else is a path.
fn parse_ls(args: &str) -> Result<Command, String> {
    let (mut all, mut long, mut one) = (false, false, false);
    let mut paths = Vec::new();
    let mut flags_done = false;
    for arg in split_args(args) {
        if !flags_done && arg == "--" { flags_done = true; continue; }
        if !flags_done && arg.len() > 1 && arg.starts_with('-') {
            for c in arg.chars().skip(1) {
                match c {
                    'a' => all = true,
                    'l' => long = true,
                    '1' => one = true,
                    _ => return Err(format!("ls: invalid option -- '{c}' (supported: -a, -l, -1)")),
                }
            }
        } else {
            paths.push(arg);
        }
    }
    Ok(Command::Ls { all, long, one, paths })
}

/// One name to list, with its metadata (not following symlinks).
struct Entry {
    name: String,
    path: PathBuf,
    meta: Option<std::fs::Metadata>,
}

/// /ls: like GNU ls on a terminal — sorted, columns by default, -1 one per line, -l long format, -a dotfiles.
fn ls(mut res: CommandResponse, all: bool, long: bool, one: bool, paths: &[String], cols: usize) -> CommandResponse {
    let args: Vec<String> = if paths.is_empty() { vec![".".to_string()] } else { paths.to_vec() };
    let mut files = Vec::new();
    let mut dirs_to_list = Vec::new();
    for arg in &args {
        let path = resolve(Path::new(arg));
        let stat = if long { std::fs::symlink_metadata(&path) } else { std::fs::metadata(&path) };
        match stat {
            Ok(m) if m.is_dir() => dirs_to_list.push((arg.clone(), path)),
            Ok(_) => files.push(Entry { name: arg.clone(), meta: std::fs::symlink_metadata(&path).ok(), path }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                res = res.err(format!("ls: cannot access '{arg}': No such file or directory"));
            }
            Err(e) => res = res.err(format!("ls: cannot access '{arg}': {e}")),
        }
    }
    sort_entries(&mut files);
    dirs_to_list.sort_by_key(|(a, _)| sort_key(a));
    let headers = args.len() > 1;
    let mut printed = false;
    if !files.is_empty() {
        for line in format_entries(&files, long, one, cols, false) { res = res.out(line); }
        printed = true;
    }
    for (arg, path) in dirs_to_list {
        if printed { res = res.out(""); }
        if headers { res = res.out(format!("{arg}:")); }
        printed = true;
        let read = match std::fs::read_dir(&path) {
            Ok(r) => r,
            Err(e) => { res = res.err(format!("ls: cannot open directory '{arg}': {e}")); continue; }
        };
        let mut entries: Vec<Entry> = read
            .filter_map(Result::ok)
            .map(|d| Entry { name: d.file_name().to_string_lossy().into_owned(), meta: std::fs::symlink_metadata(d.path()).ok(), path: d.path() })
            .filter(|e| all || !e.name.starts_with('.'))
            .collect();
        if all {
            entries.push(Entry { name: ".".into(), meta: std::fs::symlink_metadata(&path).ok(), path: path.clone() });
            let parent = path.join("..");
            entries.push(Entry { name: "..".into(), meta: std::fs::symlink_metadata(&parent).ok(), path: parent });
        }
        sort_entries(&mut entries);
        for line in format_entries(&entries, long, one, cols, true) { res = res.out(line); }
    }
    res
}

/// Sort like GNU ls in a UTF-8 locale: case-insensitive, leading dots ignored (so . and .. come first).
fn sort_key(name: &str) -> (String, String) {
    (name.trim_start_matches('.').to_lowercase(), name.to_string())
}

fn sort_entries(entries: &mut [Entry]) {
    entries.sort_by_key(|e| sort_key(&e.name));
}

/// Quote names the way GNU ls does on a terminal: 'my file', "it's"; plain names untouched.
fn quote_name(name: &str) -> (String, bool) {
    let plain = |c: char| c.is_alphanumeric() || "._-+,:@%/=^".contains(c);
    if !name.is_empty() && name.chars().all(plain) && !name.starts_with('~') {
        return (name.to_string(), false);
    }
    if !name.contains('\'') { (format!("'{name}'"), true) }
    else if !name.contains(['"', '$', '`', '\\']) { (format!("\"{name}\""), true) }
    else { (format!("'{}'", name.replace('\'', "'\\''")), true) }
}

/// Quote every name; if any needed quotes, GNU indents the rest by one space so columns line up.
fn shown_names(entries: &[Entry]) -> Vec<String> {
    let quoted: Vec<(String, bool)> = entries.iter().map(|e| quote_name(&e.name)).collect();
    let any = quoted.iter().any(|(_, q)| *q);
    quoted.into_iter().map(|(s, q)| if any && !q { format!(" {s}") } else { s }).collect()
}

fn format_entries(entries: &[Entry], long: bool, one: bool, cols: usize, total: bool) -> Vec<String> {
    if entries.is_empty() {
        return if long && total { vec!["total 0".to_string()] } else { Vec::new() };
    }
    if long { return long_format(entries, total); }
    if one { return entries.iter().map(|e| quote_name(&e.name).0).collect(); }
    let names = shown_names(entries);
    columns(&names, cols)
}

/// GNU `ls -C` layout: the most columns that fit `cols`, filled down each column, 2 spaces between.
fn columns(names: &[String], cols: usize) -> Vec<String> {
    let width = |s: &String| s.chars().count();
    let n = names.len();
    for ncols in (1..=n).rev() {
        let nrows = n.div_ceil(ncols);
        let used_cols = n.div_ceil(nrows);
        let widths: Vec<usize> = (0..used_cols)
            .map(|c| (0..nrows).filter_map(|r| names.get(c * nrows + r)).map(width).max().unwrap_or(0))
            .collect();
        let line_width = widths.iter().sum::<usize>() + 2 * (used_cols - 1);
        if line_width <= cols || ncols == 1 {
            return (0..nrows)
                .map(|r| {
                    let mut line = String::new();
                    for (c, w) in widths.iter().enumerate() {
                        if let Some(name) = names.get(c * nrows + r) {
                            line.push_str(name);
                            line.push_str(&" ".repeat(w - width(name) + 2));
                        }
                    }
                    line.trim_end().to_string()
                })
                .collect();
        }
    }
    Vec::new()
}

/// GNU `ls -l`: "total N" (1K blocks), then mode, links, owner, group, size, mtime, name[ -> target].
fn long_format(entries: &[Entry], total: bool) -> Vec<String> {
    let names = shown_names(entries);
    let now = chrono::Local::now();
    let rows: Vec<[String; 6]> = entries.iter().map(|e| long_fields(e, &now)).collect();
    let w = |i: usize| rows.iter().map(|r| r[i].chars().count()).max().unwrap_or(0);
    let (wl, wo, wg, ws) = (w(1), w(2), w(3), w(4));
    let mut out = Vec::new();
    if total {
        let kib: u64 = entries.iter().filter_map(|e| e.meta.as_ref()).map(blocks_kib).sum();
        out.push(format!("total {kib}"));
    }
    for ((r, e), name) in rows.iter().zip(entries).zip(&names) {
        let mut line = format!("{} {:>wl$} {:<wo$} {:<wg$} {:>ws$} {} {}", r[0], r[1], r[2], r[3], r[4], r[5], name);
        if e.meta.as_ref().is_some_and(|m| m.file_type().is_symlink()) {
            if let Ok(target) = std::fs::read_link(&e.path) {
                line.push_str(" -> ");
                line.push_str(&quote_name(&target.to_string_lossy()).0);
            }
        }
        out.push(line);
    }
    out
}

/// The six text columns of one `ls -l` row before the name.
fn long_fields(e: &Entry, now: &chrono::DateTime<chrono::Local>) -> [String; 6] {
    let Some(m) = e.meta.as_ref() else {
        return ["??????????".into(), "?".into(), "?".into(), "?".into(), "?".into(), "           ?".into()];
    };
    let (links, owner, group) = owner_fields(m);
    let date = m.modified().map(|t| {
        let t: chrono::DateTime<chrono::Local> = t.into();
        let six_months = chrono::Duration::seconds(31_556_952 / 2);
        if *now - t < six_months && t <= *now + chrono::Duration::hours(1) {
            t.format("%b %e %H:%M").to_string()
        } else {
            t.format("%b %e  %Y").to_string()
        }
    }).unwrap_or_else(|_| "           ?".into());
    [mode_string(m), links, owner, group, m.len().to_string(), date]
}

/// File type + rwx permissions, e.g. drwxr-xr-x, -rw-r--r--, lrwxrwxrwx (setuid/setgid/sticky as s/S, t/T).
#[cfg(unix)]
fn mode_string(m: &std::fs::Metadata) -> String {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    let ft = m.file_type();
    let kind = if ft.is_dir() { 'd' } else if ft.is_symlink() { 'l' } else if ft.is_char_device() { 'c' }
        else if ft.is_block_device() { 'b' } else if ft.is_fifo() { 'p' } else if ft.is_socket() { 's' } else { '-' };
    let mode = m.permissions().mode();
    let bit = |mask: u32, c: char| if mode & mask != 0 { c } else { '-' };
    let special = |x: char, set: bool, on: char, off: char| match (set, x != '-') {
        (true, true) => on, (true, false) => off, (false, _) => x,
    };
    let mut s = String::with_capacity(10);
    s.push(kind);
    s.push(bit(0o400, 'r')); s.push(bit(0o200, 'w')); s.push(special(bit(0o100, 'x'), mode & 0o4000 != 0, 's', 'S'));
    s.push(bit(0o040, 'r')); s.push(bit(0o020, 'w')); s.push(special(bit(0o010, 'x'), mode & 0o2000 != 0, 's', 'S'));
    s.push(bit(0o004, 'r')); s.push(bit(0o002, 'w')); s.push(special(bit(0o001, 'x'), mode & 0o1000 != 0, 't', 'T'));
    s
}

/// Windows has no rwx bits: show the type and read-only flag the way Git Bash / Cygwin ls roughly does.
#[cfg(not(unix))]
fn mode_string(m: &std::fs::Metadata) -> String {
    let kind = if m.is_dir() { 'd' } else if m.file_type().is_symlink() { 'l' } else { '-' };
    let perms = if m.permissions().readonly() { "r--r--r--" } else { "rw-rw-rw-" };
    format!("{kind}{perms}")
}

/// Hard links, owner name, group name (numeric ids if the name lookup fails).
#[cfg(unix)]
fn owner_fields(m: &std::fs::Metadata) -> (String, String, String) {
    use std::os::unix::fs::MetadataExt;
    let owner = uzers::get_user_by_uid(m.uid()).map(|u| u.name().to_string_lossy().into_owned()).unwrap_or_else(|| m.uid().to_string());
    let group = uzers::get_group_by_gid(m.gid()).map(|g| g.name().to_string_lossy().into_owned()).unwrap_or_else(|| m.gid().to_string());
    (m.nlink().to_string(), owner, group)
}

#[cfg(not(unix))]
fn owner_fields(_m: &std::fs::Metadata) -> (String, String, String) {
    ("1".into(), "-".into(), "-".into())
}

/// Disk usage in 1 KiB blocks, for the "total" line.
#[cfg(unix)]
fn blocks_kib(m: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    m.blocks().div_ceil(2)
}

#[cfg(not(unix))]
fn blocks_kib(m: &std::fs::Metadata) -> u64 {
    m.len().div_ceil(1024)
}
