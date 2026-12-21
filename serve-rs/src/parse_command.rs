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
}

/// Usage and help text for `/help`; add a row here when adding a command.
const COMMANDS: &[(&str, &str)] = &[
    ("/help", "list commands"),
    ("/ask [question]", "run Camilla on the buffer"),
    ("/clear", "clear the selected output tab"),
    ("/theme [light|dark]", "switch color scheme"),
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
        _ => return Err(format!("unknown command: {name} (try /help)")),
    };
    Ok(Some(cmd))
}

/// Decide the output and UI actions for a command, given the page's state.
pub fn handle(cmd: Command, tab: Tab, theme: Theme) -> CommandResponse {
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
    }
}

/// `POST /command` handler.
pub async fn command(Json(req): Json<CommandRequest>) -> Json<CommandResponse> {
    let res = match parse(&req.line) {
        Ok(Some(cmd)) => handle(cmd, req.tab, req.theme),
        Ok(None) => CommandResponse::default(),
        Err(msg) => CommandResponse::default().err(msg),
    };
    Json(res)
}